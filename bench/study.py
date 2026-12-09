"""Исследования на dev-части эталона: пороги и калибровки, которые потом замораживаются в коде.

uv run python -m bench.study phantom     # косинус фантомов и живых тихих участников, подбор --phantom-cosine
uv run python -m bench.study hint        # окно порогов для подсказки числа говорящих
uv run python -m bench.study confidence  # логистическая калибровка уверенности в говорящем
uv run python -m bench.study profiles    # порог узнавания голоса между записями
uv run python -m bench.study summary      # сводка встречи против эталона
uv run python -m bench.study names cloud:<id>     # имена: регулярки против LLM (облако — только эталон)
uv run python -m bench.study relabel cloud:<id>   # правка меток LLM (DiarizationLM без дообучения)

Пишет bench/results/study-<имя>.json. Test здесь не читается.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .build import MANIFEST, files_of
from .formats import load_manifest, read_ref, read_rttm
from .metrics import cpwer, der, word_speaker_correct
from .run import RESULTS, bench_cache

SPLIT = "dev"


def dev_recordings(sets=("synth", "live"), split: str = SPLIT):
    return [r for r in load_manifest(MANIFEST) if r.split == split and r.set in sets]


def cached(wav: Path, num_speakers: int | None = None):
    """(Diarization варианта, загрузчик признаков) из кэша эталона — без моделей."""
    from gigaamx import Config
    from gigaamx.cache import params_key, source_key
    from gigaamx.diarize import (
        DiarFeatures,
        Diarization,
        clustering_key_params,
        features_key_params,
        variant_key,
    )

    cfg = Config()
    cfg.diarization.num_speakers = num_speakers
    key = source_key(wav)
    feat_key = params_key(**features_key_params(cfg.models_dir))
    var_name = f"diarvar-{params_key(features=feat_key, **clustering_key_params(cfg.diarization))}.json"
    root = bench_cache() / key
    variants = json.loads((root / var_name).read_text())
    diar = Diarization.from_json(variants[variant_key(cfg.diarization)]["diarization"])
    return diar, (lambda: DiarFeatures.load(root / f"diar-{feat_key}.npz"))


def majority(turns, ref_turns) -> dict[str, tuple[str | None, float]]:
    """Кластер → (говорящий эталона с наибольшим перекрытием, доля этого перекрытия в речи кластера)."""
    out = {}
    for spk in {t.speaker for t in turns}:
        ov: Counter = Counter()
        total = 0.0
        for t in turns:
            if t.speaker != spk:
                continue
            total += t.duration
            for s, e, r in ref_turns:
                x = min(t.end, e) - max(t.start, s)
                if x > 0:
                    ov[r] += x
        best = ov.most_common(1)
        out[spk] = (best[0][0], best[0][1] / total) if best and total else (None, 0.0)
    return out


# ---------- фантомы ----------


def phantom_cases(recs) -> list[dict]:
    from gigaamx.config import CleanupConfig
    from gigaamx.postprocess import _unit, profile_speakers

    cfg = CleanupConfig()
    cases = []
    for rec in recs:
        f = files_of(rec)
        diar, _ = cached(f["wav"])
        ref_turns = read_rttm(f["rttm"])
        prof = profile_speakers(diar.turns, diar.centroids, diar.n_embeddings)
        maj = majority(diar.turns, ref_turns)

        def is_cand(p):
            return p.share < cfg.phantom_max_share or (
                p.max_turn < cfg.phantom_short_turn and p.share < cfg.phantom_short_turn_max_share
            )

        valid = [p for p in prof.values() if not is_cand(p)]
        for p in prof.values():
            if not is_cand(p):
                continue
            u = _unit(p.centroid) if p.n_embeddings >= cfg.phantom_min_embeddings else None
            sims = {
                v.label: float(u @ _unit(v.centroid)) for v in valid if u is not None and _unit(v.centroid) is not None
            }
            own_ref, purity = maj[p.label]
            owners = [v.label for v in valid if maj[v.label][0] == own_ref]
            kind = "phantom" if owners else "live"
            nearest = max(sims, key=sims.get) if sims else None
            cases.append(
                {
                    "rec": rec.id,
                    "set": rec.set,
                    "kind": kind,  # phantom — у этого голоса уже есть крупный кластер; live — нет
                    "share": round(p.share, 4),
                    "n_emb": p.n_embeddings,
                    "purity": round(purity, 3),
                    "cos_own": round(max(sims[o] for o in owners if o in sims), 4) if owners and sims else None,
                    "cos_nearest": round(sims[nearest], 4) if nearest else None,
                    "nearest_is_own": nearest in owners if nearest else None,
                }
            )
    return cases


def sweep(recs, values, key: str = "phantom_min_cosine") -> dict:
    """Для каждой записи и значения порога — ошибки DER (collar 0,25) и cpWER, из кэша."""
    from .systems import run_gigaamx

    out = defaultdict(dict)
    for rec in recs:
        f = files_of(rec)
        ref_turns, ref_segs = read_rttm(f["rttm"]), read_ref(f["ref"])
        for v in values:
            o = run_gigaamx(f["wav"], bench_cache(), **{key: v})
            d = der(ref_turns, o.turns, rec.duration, collar=0.25)
            cp = cpwer(ref_segs, o.words)
            out[rec.id][v] = {"der_err": d["miss"] + d["fa"] + d["conf"], "der_tot": d["total"], **cp}
    return out


def loro(table: dict, values, metric: str) -> dict:
    """Перекрёстная проверка «без одной записи»: порог выбирается на остальных записях dev."""

    def err(recs, v):
        if metric == "cpwer":
            return sum(table[r][v]["errors"] for r in recs) / sum(table[r][v]["length"] for r in recs)
        return sum(table[r][v]["der_err"] for r in recs) / sum(table[r][v]["der_tot"] for r in recs)

    recs = list(table)
    chosen, held_err, held_len = [], 0.0, 0.0
    for r in recs:
        rest = [x for x in recs if x != r]
        best = min(values, key=lambda v: (err(rest, v), abs(v - 0.65)))
        chosen.append(best)
        if metric == "cpwer":
            held_err += table[r][best]["errors"]
            held_len += table[r][best]["length"]
        else:
            held_err += table[r][best]["der_err"]
            held_len += table[r][best]["der_tot"]
    return {
        "chosen": dict(Counter(chosen)),
        "cv_error": held_err / held_len,
        "by_value": {v: err(recs, v) for v in values},
    }


def study_phantom() -> dict:
    recs = dev_recordings()
    cases = phantom_cases(recs)
    values = [round(x, 2) for x in np.arange(0.40, 0.951, 0.05)]
    table = sweep(recs, values)
    res = {"cases": cases}
    for kind in ("phantom", "live"):
        cs = [c[("cos_own" if kind == "phantom" else "cos_nearest")] for c in cases if c["kind"] == kind]
        cs = [x for x in cs if x is not None]
        res[f"cos_{kind}"] = {
            "n": len(cs),
            "quantiles": dict(
                zip(
                    ("min", "p10", "p50", "p90", "max"),
                    np.percentile(cs, [0, 10, 50, 90, 100]).round(3).tolist(),
                    strict=True,
                )
            )
            if cs
            else None,
        }
    ph = [c["cos_own"] for c in cases if c["kind"] == "phantom" and c["cos_own"] is not None]
    lv = [c["cos_nearest"] for c in cases if c["kind"] == "live" and c["cos_nearest"] is not None]
    if ph and lv:  # AUC: вероятность, что фантом ближе к своему, чем живой тихий — к ближайшему
        res["auc"] = float(np.mean([[float(a > b) + 0.5 * float(a == b) for b in lv] for a in ph]))
    res["cv_cpwer"] = loro(table, values, "cpwer")
    res["cv_der"] = loro(table, values, "der")
    res["values"] = values
    return res


# ---------- подсказка числа говорящих ----------


def study_hint() -> dict:
    from gigaamx.hint import count_curve, speaker_hint

    recs = dev_recordings()
    rows = []
    for rec in recs:
        diar, load = cached(files_of(rec)["wav"])
        feat = load()
        rows.append(
            {
                "rec": rec.id,
                "set": rec.set,
                "n_ref": rec.n_speakers,
                "n_auto": len({t.speaker for t in diar.turns}),
                "curve": count_curve(feat.seg, feat.emb),
            }
        )
    grid = []
    for lo in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
        for hi in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3):
            acc = np.mean([speaker_hint(r["curve"], lo, hi)["likely"] == r["n_ref"] for r in rows])
            grid.append({"lo": lo, "hi": hi, "acc": float(acc)})
    best = max(grid, key=lambda g: (g["acc"], -abs(g["lo"] - 0.5) - abs(g["hi"] - 1.1)))
    for r in rows:
        h = speaker_hint(r["curve"], best["lo"], best["hi"])
        r["likely"], r["possible"] = h["likely"], h["possible"]
    return {
        "grid": grid,
        "best": best,
        "acc_auto": float(np.mean([r["n_auto"] == r["n_ref"] for r in rows])),
        "acc_hint": float(np.mean([r["likely"] == r["n_ref"] for r in rows])),
        "acc_hint_or_possible": float(np.mean([r["n_ref"] in (r["likely"], r["possible"]) for r in rows])),
        "rows": [{k: v for k, v in r.items() if k != "curve"} for r in rows],
    }


# ---------- уверенность ----------


def word_features(rec):
    """(margin|None, overlap, correct) для слов записи при настройках по умолчанию."""
    from gigaamx.confidence import margins, voice_track

    from .systems import run_gigaamx

    f = files_of(rec)
    o = run_gigaamx(f["wav"], bench_cache())
    res = o.result
    diar, load = cached(f["wav"])
    feat = load()
    track = voice_track(feat.seg, feat.seg_window, feat.emb, rec.duration)
    cents = {name: diar.centroids.get(raw) for raw, name in res.speaker_names.items() if raw in diar.centroids}
    words = [w for w in res.words if not w.is_punct]
    m = margins(track, [(w.start, w.end) for w in words], [w.speaker for w in words], cents)
    ref = read_ref(f["ref"])
    ow = [(w.start, w.end, w.speaker, w.text) for w in words]
    ok = word_speaker_correct(ref, ow, cpwer(ref, ow)["assignment"])
    return [(mm, w.overlap, c) for mm, w, c in zip(m, words, ok, strict=True) if c is not None]


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50) -> np.ndarray:
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-x @ w))
        g = x.T @ (p - y) + l2 * w
        h = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w))
        w -= np.linalg.solve(h, g)
    return w


def design(feats) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[1.0, m if m is not None else 0.0, float(ov), float(m is None)] for m, ov, _ in feats])
    y = np.array([float(c) for *_, c in feats])
    return x, y


def calibration_table(p: np.ndarray, y: np.ndarray, doubt: float) -> dict:
    bins = np.linspace(0, 1, 11)
    rel = []
    for a, b in itertools.pairwise(bins):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.sum():
            rel.append(
                {
                    "bin": [round(a, 1), round(b, 1)],
                    "n": int(m.sum()),
                    "p_mean": float(p[m].mean()),
                    "acc": float(y[m].mean()),
                }
            )
    low = p < doubt
    ece = sum(r["n"] * abs(r["p_mean"] - r["acc"]) for r in rel) / len(p)
    return {
        "reliability": rel,
        "ece": ece,
        "doubt": doubt,
        "share_doubtful": float(low.mean()),
        "err_doubtful": float(1 - y[low].mean()) if low.any() else None,
        "err_confident": float(1 - y[~low].mean()) if (~low).any() else None,
    }


def study_confidence() -> dict:
    recs = dev_recordings()
    feats = [x for rec in recs for x in word_features(rec)]
    x, y = design(feats)
    w = fit_logistic(x, y)
    p = 1 / (1 + np.exp(-x @ w))
    # порог сомнения: ~10% самых неуверенных слов dev
    doubt = float(np.round(np.quantile(p, 0.10), 2))
    return {
        "coef": w.round(3).tolist(),
        "n_words": len(y),
        "base_error": float(1 - y.mean()),
        **calibration_table(p, y, doubt),
    }


def main(argv=None) -> int:
    from gigaamx.cli import _quiet_libraries

    _quiet_libraries()
    name = (argv or sys.argv[1:] or ["phantom"])[0]
    from .llm_study import study_names, study_relabel
    from .product_study import study_profiles, study_summary

    fn = {
        "phantom": study_phantom,
        "hint": study_hint,
        "confidence": study_confidence,
        "names": study_names,
        "relabel": study_relabel,
        "summary": study_summary,
        "profiles": study_profiles,
    }[name]
    res = fn(*(argv or sys.argv[1:])[1:])
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"study-{name}.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    summary = {k: v for k, v in res.items() if k not in ("cases", "rows", "grid", "reliability")}
    for key in ("methods", "models"):
        if key in summary:
            summary[key] = {m: {k: x for k, x in v.items() if k != "rows"} for m, v in res[key].items()}
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
