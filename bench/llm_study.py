"""LLM на dev: подсказка имён и правка меток говорящих по тексту (DiarizationLM без дообучения).

uv run python -m bench.study names cloud:deepseek/deepseek-v4-flash   # регулярки против моделей
uv run python -m bench.study relabel cloud:deepseek/deepseek-v4-flash # ΔcpWER от правки меток
uv run --extra llm python -m bench.study names                        # локальные модели-кандидаты (MLX)

Модель «cloud:<id>» — OpenRouter (bench/cloud_llm.py): только открытые наборы, параллельно по записям;
в результат пишутся токены, стоимость и баланс до и после. Без префикса — локальная модель mlx-lm.

Ручная разметка имён лежит вне репозитория: $GIGAAMX_BENCH_DATA/labels/names.json,
{"<запись>": {"<говорящий эталона>": ["<имя>", "<другая форма>"]}}.
Записи без ключа проверены: свидетельств имени в них нет.
В результаты попадают только счёты, без имён и цитат.
"""

from __future__ import annotations

import copy
import gc
import json
import time
from pathlib import Path

from .build import files_of
from .formats import load_manifest, read_ref, read_rttm
from .metrics import bootstrap, cpwer, ratio
from .run import bench_cache
from .sources import data_dir

CANDIDATES = {
    "mlx-community/Qwen3-4B-Instruct-2507-4bit": "apache-2.0",
    "Vikhrmodels/QVikhr-3-4B-Instruction-MLX_4bit": "apache-2.0",
    "mlx-community/gemma-3-4b-it-qat-4bit": "gemma",
}


def _recs(sets, split="dev"):
    from .build import MANIFEST

    return [r for r in load_manifest(MANIFEST) if r.split == split and r.set in sets]


def _result(rec):
    from .systems import run_gigaamx

    return run_gigaamx(files_of(rec)["wav"], bench_cache()).result


def _models_dir() -> Path:
    from gigaamx import Config

    return Config().models_dir


def _peak_gb() -> float:
    import mlx.core as mx

    get = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return round(get() / 2**30, 2)


def _reset_peak() -> None:
    import mlx.core as mx

    (getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory)()


def _norm_name(s: str) -> str:
    return s.strip().lower().replace("ё", "е")


def score_names(suggestions, spk_to_ref: dict, truth: dict[str, str | list[str]]) -> dict:
    """Предложение верно, если говорящий системы — это говорящий эталона с таким именем
    (в разметке у говорящего может быть несколько форм имени: полная и уменьшительные)."""

    def forms(ref: str | None) -> set[str]:
        v = truth.get(ref or "", [])
        return {_norm_name(x) for x in ([v] if isinstance(v, str) else v)}

    correct = sum(1 for s in suggestions if _norm_name(s.name) in forms(spk_to_ref.get(s.speaker)))
    return {"suggested": len(suggestions), "correct": correct, "labeled": len(truth)}


def _open_model(spec: str):
    """«cloud:<id>» → CloudLLM, иначе локальная модель из <models>/llm."""
    if spec.startswith("cloud:"):
        from .cloud_llm import CloudLLM

        return CloudLLM(spec.removeprefix("cloud:"))
    from gigaamx.llm import LocalLLM, model_dir

    _reset_peak()
    return LocalLLM(model_dir(_models_dir(), spec))


def _map(fn, items, cloud: bool):
    """Облако — параллельно по записям, локальная модель — по одной (она одна на GPU)."""
    if not cloud:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=12) as pool:
        return list(pool.map(fn, items))


def _cost(llm, spec: str, seconds: float) -> dict:
    if spec.startswith("cloud:"):
        return {"seconds": round(seconds, 1), **{k: round(v, 6) for k, v in llm.usage.items()}}
    return {"seconds": round(seconds, 1), "peak_gb": _peak_gb()}


def _open_only(recs) -> None:
    if any(r.private for r in recs):
        raise RuntimeError("Приватные записи в облачную модель не передаются")


def study_names(*models: str, split: str = "dev") -> dict:
    from gigaamx.llm import suggest_names
    from gigaamx.names import find_names

    from .study import majority

    models = models or tuple(CANDIDATES)
    labels = json.loads((data_dir() / "labels" / "names.json").read_text(encoding="utf-8"))
    recs = _recs(("live",), split)
    cases = []
    for rec in recs:
        res = _result(rec)
        maj = majority(res.turns, read_rttm(files_of(rec)["rttm"]))
        cases.append((rec.id, res.utterances, {k: v[0] for k, v in maj.items()}, labels.get(rec.id, {})))

    def score(found) -> dict:
        rows = [{"rec": c[0], **score_names(f, c[2], c[3])} for c, f in zip(cases, found, strict=True)]
        total = {k: sum(r[k] for r in rows) for k in ("suggested", "correct", "labeled")}
        return {
            **total,
            "precision": total["correct"] / total["suggested"] if total["suggested"] else None,
            "recall": total["correct"] / total["labeled"] if total["labeled"] else None,
            "rows": rows,
        }

    out = {"recordings": len(cases), "labeled_speakers": sum(len(c[3]) for c in cases), "methods": {}}
    t0 = time.perf_counter()
    out["methods"]["regex"] = {**score([find_names(c[1]) for c in cases]), "seconds": time.perf_counter() - t0}
    cloud = [m for m in models if m.startswith("cloud:")]
    if cloud:
        from .cloud_llm import balance

        _open_only(recs)
        out["balance_before"] = balance()
    for spec in models:
        t0 = time.perf_counter()
        llm = _open_model(spec)
        found = _map(lambda c, llm=llm: suggest_names(llm, c[1]), cases, spec.startswith("cloud:"))
        out["methods"][spec.split("/")[-1]] = {
            **score(found),
            **_cost(llm, spec, time.perf_counter() - t0),
            "model": spec,
            "license": CANDIDATES.get(spec),
        }
        del llm
        gc.collect()
    if cloud:
        out["balance_after"] = balance()
    return out


def study_relabel(*models: str, sets=("synth", "live"), n_boot: int = 2000) -> dict:
    """cpWER до и после правки меток; парный бутстреп по записям. Живой эталон текста — сырой GigaAM,
    поэтому там смотрим только разницу, не абсолютный уровень."""
    from gigaamx.llm import DEFAULT_MODEL, relabel

    models = models or (DEFAULT_MODEL,)
    recs = _recs(sets)
    base = []
    for rec in recs:
        res = _result(rec)
        ref = read_ref(files_of(rec)["ref"])
        before = cpwer(ref, [(w.start, w.end, w.speaker, w.text) for w in res.words])
        base.append((rec, ref, before, res.words))
    out: dict = {"models": {}}
    if any(m.startswith("cloud:") for m in models):
        from .cloud_llm import balance

        _open_only(recs)
        out["balance_before"] = balance()
    b, a = ratio("err_before", "len"), ratio("err_after", "len")
    for spec in models:
        llm = _open_model(spec)
        t_all = time.perf_counter()

        def one(item, llm=llm):
            rec, ref, before, words = item
            words = copy.deepcopy(words)  # у каждой модели своя копия: relabel меняет слова на месте
            t0 = time.perf_counter()
            changed = relabel(llm, words)
            sec = time.perf_counter() - t0
            after = cpwer(ref, [(w.start, w.end, w.speaker, w.text) for w in words])
            return {
                "rec": rec.id,
                "set": rec.set,
                "duration": rec.duration,
                "words": len(words),
                "changed": changed,
                "seconds": round(sec, 1),
                "len": before["length"],
                "err_before": before["errors"],
                "err_after": after["errors"],
            }

        # результаты gigaamx посчитаны заранее по одному (конвейер не рассчитан на потоки), LLM — параллельно
        rows = _map(one, base, spec.startswith("cloud:"))
        res = {"sets": {}, **_cost(llm, spec, time.perf_counter() - t_all)}
        for st in sets:
            part = [r for r in rows if r["set"] == st]
            if not part:
                continue
            res["sets"][st] = {
                "n": len(part),
                "cpwer_before": b(part),
                "cpwer_after": a(part),
                "delta": list(bootstrap(part, lambda xs: a(xs) - b(xs), n=n_boot)),
                "changed_share": sum(r["changed"] for r in part) / max(1, sum(r["words"] for r in part)),
            }
        res["rows"] = rows
        out["models"][spec.split("/")[-1]] = res
        del llm
        gc.collect()
    if "balance_before" in out:
        from .cloud_llm import balance

        out["balance_after"] = balance()
    return out
