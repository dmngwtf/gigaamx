"""Таблицы для README.md, README.ru.md и docs/report.md из bench/results/*.json.

Таблица вставляется между маркерами <!-- bench:<имя>:<язык> --> и <!-- /bench:<имя>:<язык> -->.
Руками числа в эти блоки не вписываются: `uv run python -m bench tables` перезаписывает их.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .formats import load_manifest
from .run import RESULTS

ROOT = Path(__file__).parent.parent
DOCS = {"en": [ROOT / "README.md"], "ru": [ROOT / "README.ru.md", ROOT / "docs" / "report.md"]}

SET_NAMES = {
    "en": {
        "synth": "synthetic",
        "stereo": "synthetic stereo calls",
        "live": "real calls (DataHive)",
        "private": "private",
    },
    "ru": {
        "synth": "синтетика",
        "stereo": "синтетические стерео-звонки",
        "live": "реальные звонки (DataHive)",
        "private": "приватные",
    },
}
SYSTEM_NAMES = {
    "en": {
        "gigaamx": "gigaamx 0.5 (defaults)",
        "naive": "pyannote 3.1 + GigaAM, word by overlap",
        "gigastt": "gigastt --diarization",
        "stereo-split": "gigaamx --stereo-split",
        "all-off": "gigaamx, all cleanup off",
        "hint-n": "gigaamx -n <hint>",
        "llm-relabel": "gigaamx + LLM relabel",
    },
    "ru": {
        "gigaamx": "gigaamx 0.5 (по умолчанию)",
        "naive": "pyannote 3.1 + GigaAM, слово по перекрытию",
        "gigastt": "gigastt --diarization",
        "stereo-split": "gigaamx --stereo-split",
        "all-off": "gigaamx, вся очистка выключена",
        "hint-n": "gigaamx -n <подсказка>",
        "llm-relabel": "gigaamx + правка меток LLM",
    },
}
STEP_NAMES = {
    "en": {
        "no-phantoms": "phantom merging (voice + context)",
        "no-phantom-voice": "phantom merging by voice",
        "no-phantom-context": "phantom merging by context",
        "no-micro": "micro-turn removal (<0.1 s)",
        "no-flips": "A–B–A flip smoothing",
        "no-merge-gap": "gap merging (≤0.5 s)",
        "no-sentence": "words back to sentence owner",
        "bc-keep": "backchannels as asides (vs separate turns)",
        "bc-drop": "backchannels dropped (vs asides)",
        "all-off": "all of the above",
        "stereo-split": "stereo mode (vs mono diarization)",
    },
    "ru": {
        "no-phantoms": "слияние фантомов (голос + контекст)",
        "no-phantom-voice": "слияние фантомов по голосу",
        "no-phantom-context": "слияние фантомов по контексту",
        "no-micro": "удаление микрореплик (<0,1 с)",
        "no-flips": "сглаживание перескоков A–B–A",
        "no-merge-gap": "склейка пауз (≤0,5 с)",
        "no-sentence": "возврат слов хозяину предложения",
        "bc-keep": "реакции во вставках (против отдельных реплик)",
        "bc-drop": "реакции убраны (против вставок)",
        "all-off": "всё перечисленное",
        "stereo-split": "стерео-режим (против моно-диаризации)",
    },
}
HEAD = {
    "en": {
        "system": "System",
        "set": "Set",
        "der25": "DER, collar ±0.25 s",
        "der00": "DER, no collar",
        "jer25": "JER",
        "cpwer": "cpWER",
        "tcpwer": "tcpWER",
        "wer": "WER",
        "spk": "Speaker count right",
        "step": "Step",
        "dder": "ΔDER when off",
        "dcp": "ΔcpWER when off",
        "split": "Split",
        "recs": "Recordings",
        "hours": "Hours",
        "spk_n": "Speakers",
        "labeling": "Reference",
        "license": "License",
    },
    "ru": {
        "system": "Система",
        "set": "Набор",
        "der25": "DER, допуск ±0,25 с",
        "der00": "DER без допуска",
        "jer25": "JER",
        "cpwer": "cpWER",
        "tcpwer": "tcpWER",
        "wer": "WER",
        "spk": "Число говорящих угадано",
        "step": "Шаг",
        "dder": "ΔDER без шага",
        "dcp": "ΔcpWER без шага",
        "split": "Часть",
        "recs": "Записей",
        "hours": "Часов",
        "spk_n": "Говорящих",
        "labeling": "Эталон",
        "license": "Лицензия",
    },
}
LABELING = {
    "en": {
        "synthetic-exact": "exact (synthetic)",
        "channel-vad+asr-uncorrected": "who-when: per-channel VAD; text: GigaAM per channel, uncorrected",
        "manual-scratch": "manual, from scratch",
        "manual-corrected": "manual correction of system output",
    },
    "ru": {
        "synthetic-exact": "точный (синтетика)",
        "channel-vad+asr-uncorrected": "кто когда — VAD по каналам; текст — GigaAM по каналам без правки",
        "manual-scratch": "ручной, с нуля",
        "manual-corrected": "ручная правка вывода системы",
    },
}


def pct(v, lang: str, signed: bool = False) -> str:
    if v is None:
        return "—"
    s = f"{v * 100:+.1f}" if signed else f"{v * 100:.1f}"
    return s.replace(".", ",") if lang == "ru" else s


def ci(triple, lang: str, signed: bool = False) -> str:
    if not triple or triple[0] is None:
        return "—"
    v, lo, hi = triple
    if lo is None or hi is None:
        return pct(v, lang, signed)
    dash = "…"
    return f"{pct(v, lang, signed)} ({pct(lo, lang, signed)}{dash}{pct(hi, lang, signed)})"


def _table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def load(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def table_data(lang: str) -> str:
    from .build import MANIFEST

    h = HEAD[lang]
    recs = load_manifest(MANIFEST)
    rows = []
    for set_name in ("synth", "stereo", "live"):
        for split in ("dev", "test"):
            rs = [r for r in recs if r.set == set_name and r.split == split]
            if not rs:
                continue
            spk = sorted({r.n_speakers for r in rs})
            rows.append(
                [
                    SET_NAMES[lang][set_name],
                    split,
                    str(len(rs)),
                    pct(sum(r.duration for r in rs) / 3600 / 100, lang),
                    f"{spk[0]}–{spk[-1]}" if len(spk) > 1 else str(spk[0]),
                    LABELING[lang].get(rs[0].labeling, rs[0].labeling),
                    rs[0].license,
                ]
            )
    return _table([h["set"], h["split"], h["recs"], h["hours"], h["spk_n"], h["labeling"], h["license"]], rows)


def table_main(lang: str, split: str = "test") -> str:
    res = load(split)
    if not res:
        return "_нет результатов_" if lang == "ru" else "_no results yet_"
    h = HEAD[lang]
    rows = []
    for set_name, systems in res["summary"].items():
        for name in ("gigaamx", "naive", "gigastt", "stereo-split", "hint-n", "llm-relabel", "all-off"):
            s = systems.get(name)
            if not s:
                continue
            cp = "—" if set_name == "live" else ci(s["cpwer"], lang)  # эталонный текст — выход GigaAM
            rows.append(
                [
                    SET_NAMES[lang][set_name],
                    SYSTEM_NAMES[lang].get(name, name),
                    ci(s["der25"], lang),
                    ci(s["der00"], lang),
                    ci(s["jer25"], lang),
                    cp,
                    "—" if set_name == "live" else ci(s["tcpwer"], lang),
                    pct(s["spk_exact"][0], lang),
                ]
            )
    head = [h["set"], h["system"], h["der25"], h["der00"], h["jer25"], h["cpwer"], h["tcpwer"], h["spk"]]
    return _table(head, rows)


def table_ablation(lang: str, split: str = "test") -> str:
    res = load(split)
    if not res:
        return "_нет результатов_" if lang == "ru" else "_no results yet_"
    h = HEAD[lang]
    rows = []
    for set_name, deltas in res["deltas"].items():
        for name in STEP_NAMES[lang]:
            d = deltas.get(name)
            if not d:
                continue
            rows.append(
                [
                    SET_NAMES[lang][set_name],
                    STEP_NAMES[lang][name],
                    ci(d["der25"], lang, True),
                    ci(d["cpwer"], lang, True),
                ]
            )
    return _table([h["set"], h["step"], h["dder"], h["dcp"]], rows)


TABLES = {"data": table_data, "main": table_main, "ablation": table_ablation}


def update(extra: dict | None = None) -> list[Path]:
    """Перезаписывает блоки между маркерами во всех документах; возвращает изменённые файлы."""
    tables = {**TABLES, **(extra or {})}
    changed = []
    for lang, paths in DOCS.items():
        for path in paths:
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            new = text
            for name, fn in tables.items():
                pat = re.compile(rf"(<!-- bench:{name}:{lang} -->\n).*?(\n<!-- /bench:{name}:{lang} -->)", re.S)
                if pat.search(new):
                    body = fn(lang)
                    new = pat.sub(lambda m, b=body: m.group(1) + b + m.group(2), new)
            if new != text:
                path.write_text(new, encoding="utf-8")
                changed.append(path)
    return changed
