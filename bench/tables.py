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
    },
    "ru": {
        "gigaamx": "gigaamx 0.5 (по умолчанию)",
        "naive": "pyannote 3.1 + GigaAM, слово по перекрытию",
        "gigastt": "gigastt --diarization",
        "stereo-split": "gigaamx --stereo-split",
        "all-off": "gigaamx, вся очистка выключена",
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
        "vs_der": "ΔDER ±0.25 s vs gigaamx",
        "vs_der0": "ΔDER, no collar",
        "vs_cp": "ΔcpWER vs gigaamx",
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
        "vs_der": "ΔDER ±0,25 с относительно gigaamx",
        "vs_der0": "ΔDER без допуска",
        "vs_cp": "ΔcpWER относительно gigaamx",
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


def num(v, lang: str, digits: int = 1) -> str:
    if v is None:
        return "—"
    s = f"{v:.{digits}f}"
    return s.replace(".", ",") if lang == "ru" else s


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
                    num(sum(r.duration for r in rs) / 3600, lang, 2),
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
        for name in ("gigaamx", "naive", "gigastt", "stereo-split", "all-off"):
            s = systems.get(name)
            if not s:
                continue
            cp = "—" if set_name == "live" else ci(s["cpwer"], lang)  # эталонный текст — выход GigaAM
            title = SYSTEM_NAMES[lang].get(name, name)
            total = systems["gigaamx"]["n"] if "gigaamx" in systems else s["n"]
            if s["n"] < total:
                title += f" ({s['n']} {'из' if lang == 'ru' else 'of'} {total})"
            rows.append(
                [
                    SET_NAMES[lang][set_name],
                    title,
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


def table_compare(lang: str, split: str = "test") -> str:
    """Базовые системы минус gigaamx на тех же записях: плюс значит, что базовая система хуже."""
    res = load(split)
    if not res:
        return "_нет результатов_" if lang == "ru" else "_no results yet_"
    h = HEAD[lang]
    rows = []
    for set_name, deltas in res["deltas"].items():
        for name in ("naive", "gigastt"):
            d = deltas.get(name)
            if not d:
                continue
            # на живых звонках эталонный текст — выход GigaAM: честна только разница с тем же распознаванием
            cp = "—" if set_name == "live" and name == "gigastt" else ci(d["cpwer"], lang, True)
            rows.append(
                [
                    SET_NAMES[lang][set_name],
                    SYSTEM_NAMES[lang][name],
                    ci(d["der25"], lang, True),
                    ci(d["der00"], lang, True),
                    cp,
                ]
            )
    return _table([h["set"], h["system"], h["vs_der"], h["vs_der0"], h["vs_cp"]], rows)


PRODUCT = {
    "en": {
        "feature": "Feature",
        "metric": "Metric (test)",
        "value": "Value",
        "hint": "Speaker-count hint",
        "hint_m": "top-1 correct, recordings",
        "hint_auto": "pyannote's own count",
        "hint2": "right count among «likely» and «possible»",
        "conf": "Speaker confidence",
        "ece": "calibration error (ECE), words",
        "doubt": "words flagged doubtful / their speaker error",
        "rest": "speaker error of the other words",
        "share": "Meeting summary",
        "share_m": "speech-share error, p.p.",
        "inter": "interruptions found / correct (±1 s, who and whom)",
        "longest": "longest monologue found",
        "names": "Names from the text",
        "names_m": "correct of suggested · correct of named speakers",
        "voices": "Voice profiles",
        "voices_m": "own voice recognised / stranger accepted, at cosine",
    },
    "ru": {
        "feature": "Функция",
        "metric": "Метрика (test)",
        "value": "Значение",
        "hint": "Подсказка числа говорящих",
        "hint_m": "угадано с первого варианта, записи",
        "hint_auto": "собственный выбор pyannote",
        "hint2": "верное число среди «скорее» и «возможно»",
        "conf": "Уверенность в говорящем",
        "ece": "ошибка калибровки (ECE), слова",
        "doubt": "доля сомнительных слов / ошибка говорящего в них",
        "rest": "ошибка говорящего в остальных словах",
        "share": "Сводка встречи",
        "share_m": "ошибка долей речи, п. п.",
        "inter": "перебивания: полнота / точность (±1 с, кто и кого)",
        "longest": "самый длинный монолог найден",
        "names": "Имена по тексту",
        "names_m": "верных из предложенных · верных из названных в разметке",
        "voices": "Голосовые профили",
        "voices_m": "свой голос узнан / чужой принят, при косинусе",
    },
}


def table_product(lang: str) -> str:
    st = load("test-studies")
    if not st:
        return "_нет результатов_" if lang == "ru" else "_no results yet_"
    t = PRODUCT[lang]
    sets = SET_NAMES[lang]
    rows = []
    h = st["hint"]
    rows.append([t["hint"], f"{t['hint_m']} ({h['n']})", ci(h["acc_hint"], lang)])
    rows.append(["", t["hint_auto"], ci(h["acc_auto"], lang)])
    rows.append(["", t["hint2"], ci(h["acc_hint_or_possible"], lang)])
    c = st["confidence"]
    rows.append([t["conf"], f"{t['ece']} ({c['n_words']})", pct(c["ece"], lang)])
    rows.append(["", t["doubt"], f"{pct(c['share_doubtful'], lang)} / {pct(c['err_doubtful'], lang)}"])
    rows.append(["", t["rest"], pct(c["err_confident"], lang)])
    sm = st["summary"]["sets"]
    stereo_mode = " · стерео-режим" if lang == "ru" else " · stereo mode"
    keys = (("synth", sets["synth"]), ("live/stereo-split", sets["live"] + stereo_mode), ("live", sets["live"]))
    for key, label in keys:
        x = sm.get(key)
        if not x:
            continue
        share = [v / 100 for v in x["share_error_pp"]]
        rows.append([t["share"] if key == "synth" else "", f"{t['share_m']}: {label}", ci(share, lang)])
        rows.append(
            [
                "",
                f"{t['inter']}: {label}",
                f"{pct(x['interruptions_recall'][0], lang)} / {pct(x['interruptions_precision'][0], lang)}",
            ]
        )
        if key == "synth":
            rows.append(["", f"{t['longest']}: {label}", ci(x["longest_correct"], lang)])
    nm = st["names"]["methods"]
    for name, v in nm.items():
        label = {"regex": "rules" if lang == "en" else "правила"}.get(name, name)
        rows.append(
            [
                t["names"] if name == "regex" else "",
                f"{t['names_m']}: {label}",
                f"{v['correct']}/{v['suggested']} · {v['correct']}/{v['labeled']}",
            ]
        )
    pr = st["profiles"]
    a = pr["at_threshold"]
    rows.append(
        [
            t["voices"],
            f"{t['voices_m']} {num(pr['threshold'], lang, 2)} ({pr['speakers']})",
            f"{pct(a['tar'], lang)} / {num(a['far'] * 100, lang, 2)}",
        ]
    )
    return _table([t["feature"], t["metric"], t["value"]], rows)


def table_llm(lang: str) -> str:
    rel = load("study-relabel")
    if not rel:
        return "_нет результатов_" if lang == "ru" else "_no results yet_"
    head = (
        ["Model", "Set (dev)", "cpWER before", "cpWER after", "Δ, p.p. (95% CI)", "Words relabelled, %", "Cost"]
        if lang == "en"
        else ["Модель", "Набор (dev)", "cpWER до", "cpWER после", "Δ, п. п. (95% ДИ)", "Переназначено слов, %", "Цена"]
    )
    rows = []
    for model, v in rel["models"].items():
        for i, (set_name, x) in enumerate(v["sets"].items()):
            live = set_name == "live"  # эталонный текст живых звонков — выход GigaAM: абсолютный cpWER не показываем
            rows.append(
                [
                    model if i == 0 else "",
                    SET_NAMES[lang][set_name],
                    "—" if live else pct(x["cpwer_before"], lang),
                    "—" if live else pct(x["cpwer_after"], lang),
                    ci(x["delta"], lang, True),
                    pct(x["changed_share"], lang),
                    f"${v.get('cost', 0):.3f}" if i == 0 else "",
                ]
            )
    return _table(head, rows)


RELABEL_TRACES = (  # (трейс, модель, способ) в порядке таблицы
    ("qwen3.5-9b-chat", "qwen3.5-9b", "chat"),
    ("qwen3.8-flash-chat", "qwen3.8-flash", "chat"),
    ("deepseek-v4-flash-chat", "deepseek-v4-flash", "chat"),
    ("qwen3.5-9b-ask", "qwen3.5-9b", "ask"),
    ("qwen3.8-flash-ask", "qwen3.8-flash", "ask"),
    ("deepseek-v4-flash-ask", "deepseek-v4-flash", "ask"),
    ("DiarizationLM-Gemma-4-E4B-v2-mlx-4bit-dlm", "DiarizationLM-Gemma-4-E4B-v2", "dlm"),
)
RELABEL_METHODS = {
    "en": {"chat": "rewrite text", "ask": "ask about doubtful span", "dlm": "authors' format"},
    "ru": {"chat": "переписать текст", "ask": "спросить о сомнительном", "dlm": "формат авторов"},
}
RELABEL_GATES = {
    "en": {
        "raw": "All edits",
        "local5": "Runs ≤ 5 words (LG-TPST)",
        "doubt": "Doubtful words only",
        "local5+doubt": "Both",
    },
    "ru": {
        "raw": "Все правки",
        "local5": "Участки до 5 слов (LG-TPST)",
        "doubt": "Только сомнительные слова",
        "local5+doubt": "Оба условия",
    },
}


def _pp2(v: float, lang: str) -> str:
    """Δ в процентных пунктах с двумя знаками: дельты правки говорящих меньше 0,1 п. п."""
    x = round(v * 100, 2)
    s = "0.00" if x == 0 else f"{x:+.2f}"
    return s.replace(".", ",") if lang == "ru" else s


def table_relabel(lang: str) -> str:
    """Δ cpWER на dev, реальные звонки / синтетика, при каждом шлюзе; жирным — выбранное правилом."""
    chosen = (load("relabel-select") or {}).get("chosen") or {}
    gates = RELABEL_GATES[lang]
    head = (["Model", "Method"] if lang == "en" else ["Модель", "Способ"]) + list(gates.values())
    rows = []
    for name, model, method in RELABEL_TRACES:
        r = load(f"relabel-gates-{name}")
        if not r:
            continue
        cells = []
        for g in gates:
            cell = " / ".join(_pp2(r["sets"][st]["gates"][g]["delta"][0], lang) for st in ("live", "synth"))
            cells.append(f"**{cell}**" if (chosen.get("trace"), chosen.get("gate")) == (name, g) else cell)
        rows.append([model, RELABEL_METHODS[lang][method], *cells])
    return _table(head, rows) if rows else ("_нет результатов_" if lang == "ru" else "_no results yet_")


def table_relabel_test(lang: str) -> str:
    r = load("relabel-test")
    if not r:
        return "_нет результатов_" if lang == "ru" else "_no results yet_"
    (gate,) = {g for x in r["sets"].values() for g in x["gates"]}
    head = (
        ["Set (test)", "cpWER before", "cpWER after", "Δ, p.p. (95% CI)", "Words relabelled"]
        if lang == "en"
        else ["Набор (test)", "cpWER до", "cpWER после", "Δ, п. п. (95% ДИ)", "Переназначено слов"]
    )
    rows = []
    for st, x in r["sets"].items():
        g = x["gates"][gate]
        live = st == "live"  # эталонный текст живых звонков — выход GigaAM: абсолютный cpWER не показываем
        v, lo, hi = g["delta"]
        rows.append(
            [
                SET_NAMES[lang][st],
                "—" if live else num(x["cpwer_before"] * 100, lang, 2),
                "—" if live else num(g["cpwer"] * 100, lang, 2),
                f"{_pp2(v, lang)} ({_pp2(lo, lang)}…{_pp2(hi, lang)})",
                str(g["changed"]),
            ]
        )
    return _table(head, rows)


HEADLINE_SYSTEMS = ("gigaamx", "naive", "gigastt")
HEADLINE_HEAD = {
    "en": ["Test split", "gigaamx 0.5", "pyannote 3.1 + GigaAM, WhisperX word rule", "gigastt 2.23"],
    "ru": ["Часть test", "gigaamx 0.5", "pyannote 3.1 + GigaAM, слова по правилу WhisperX", "gigastt 2.23"],
}
HEADLINE_ROWS = (  # (набор, метрика, меньше — лучше, подпись en, подпись ru)
    (
        "synth",
        "cpwer",
        True,
        "Who said what, cpWER %: synthetic dialogues",
        "Кто что сказал, cpWER %: синтетические диалоги",
    ),
    (
        "stereo",
        "cpwer",
        True,
        "Who said what, cpWER %: synthetic stereo calls",
        "Кто что сказал, cpWER %: синтетические стерео-звонки",
    ),
    (
        "live",
        "der25",
        True,
        "Who spoke when, DER ±0.25 s %: real calls",
        "Кто когда говорил, DER ±0,25 с %: реальные звонки",
    ),
    (
        "stereo",
        "der25",
        True,
        "Who spoke when, DER ±0.25 s %: synthetic stereo calls",
        "Кто когда говорил, DER ±0,25 с %: синтетические стерео-звонки",
    ),
    (
        "live",
        "spk_exact",
        False,
        "Speaker count right, % of recordings: real calls",
        "Число говорящих угадано, % записей: реальные звонки",
    ),
)


def table_headline(lang: str, split: str = "test") -> str:
    """Короткое сравнение для начала README: gigaamx и две базы, лучшее в строке жирным."""
    res = load(split)
    if not res:
        return "_нет результатов_" if lang == "ru" else "_no results yet_"
    rows = []
    for set_name, metric, lower, label_en, label_ru in HEADLINE_ROWS:
        systems = res["summary"][set_name]
        vals = {n: round(systems[n][metric][0] * 100, 1) for n in HEADLINE_SYSTEMS if n in systems}
        best = (min if lower else max)(vals.values())
        cells = []
        for n in HEADLINE_SYSTEMS:
            if n not in vals:
                cells.append("—")
                continue
            cell = pct(vals[n] / 100, lang)
            if vals[n] == best:
                cell = f"**{cell}**"
            total = systems["gigaamx"]["n"]
            if systems[n]["n"] < total:
                cell += f" ({systems[n]['n']} {'из' if lang == 'ru' else 'of'} {total})"
            if n == "gigaamx" and set_name == "stereo" and metric == "cpwer" and "stereo-split" in systems:
                split_v = pct(systems["stereo-split"][metric][0], lang)
                cell += f"; {split_v} {'со' if lang == 'ru' else 'with'} `--stereo-split`"
            cells.append(cell)
        rows.append([label_ru if lang == "ru" else label_en, *cells])
    return _table(HEADLINE_HEAD[lang], rows)


TABLES = {
    "headline": table_headline,
    "data": table_data,
    "main": table_main,
    "ablation": table_ablation,
    "compare": table_compare,
    "product": table_product,
    "llm": table_llm,
    "relabel": table_relabel,
    "relabeltest": table_relabel_test,
}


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
                # блок между метками может быть пустым (только что добавленные метки)
                pat = re.compile(rf"(<!-- bench:{name}:{lang} -->\n)(?:.*?\n)?(<!-- /bench:{name}:{lang} -->)", re.S)
                if pat.search(new):
                    body = fn(lang)
                    new = pat.sub(lambda m, b=body: m.group(1) + b + "\n" + m.group(2), new)
            if new != text:
                path.write_text(new, encoding="utf-8")
                changed.append(path)
    return changed
