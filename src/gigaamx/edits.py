"""Ручные правки говорящих поверх пересчёта из кэша: перенос, слияние, разделение.

Правка — словарь, правки применяются по порядку:
    {"op": "move", "start": 12.3, "end": 15.8, "to": "SPEAKER_01"}   слова с серединой в [start, end]
    {"op": "move", ..., "from": "SPEAKER_00"}                         только слова этого говорящего
    {"op": "merge", "source": "SPEAKER_02", "target": "SPEAKER_00"}  все реплики source → target
Разделение — перенос к новому говорящему: "to": "NEW_1" (метки NEW_k заводит окно).

Метки — внутренние (SPEAKER_xx до переименования в «Спикер N»), потому что номера «Спикер N»
зависят от порядка первого появления, а его меняют сами правки. Правки применяются после
сглаживания по предложениям, чтобы автоматика их не отменила.
"""

from __future__ import annotations

from .types import Turn, Word

OPS = ("move", "merge")


def validate(edit: dict) -> dict:
    op = edit.get("op")
    if op == "move":
        start, end, to = float(edit["start"]), float(edit["end"]), str(edit["to"])
        if not end > start or not to:
            raise ValueError("Правка move: нужен отрезок start < end и говорящий to")
        out = {"op": op, "start": round(start, 3), "end": round(end, 3), "to": to}
        if edit.get("from"):
            out["from"] = str(edit["from"])
        return out
    if op == "merge":
        source, target = str(edit["source"]), str(edit["target"])
        if not source or not target or source == target:
            raise ValueError("Правка merge: нужны разные source и target")
        return {"op": op, "source": source, "target": target}
    raise ValueError(f"Неизвестная правка: {op!r}. Есть: {', '.join(OPS)}")


def _cut(turns: list[Turn], start: float, end: float) -> list[Turn]:
    out = []
    for t in turns:
        if t.end <= start or t.start >= end:
            out.append(t)
            continue
        if t.start < start:
            out.append(Turn(t.start, start, t.speaker))
        if t.end > end:
            out.append(Turn(end, t.end, t.speaker))
    return out


def apply(words: list[Word], turns: list[Turn], edits: list[dict]) -> tuple[list[Turn], int]:
    """Меняет говорящих у слов на месте; возвращает новые реплики (без наложений) и число слов,
    у которых правки сменили говорящего."""
    before = [w.speaker for w in words]
    turns = list(turns)
    for e in edits:
        e = validate(e)
        if e["op"] == "merge":
            for w in words:
                if w.speaker == e["source"]:
                    w.speaker = e["target"]
            turns = [Turn(t.start, t.end, e["target"] if t.speaker == e["source"] else t.speaker) for t in turns]
        else:
            hit = [
                w
                for w in words
                if e["start"] <= (w.start + w.end) / 2 <= e["end"] and e.get("from", w.speaker) == w.speaker
            ]
            for w in hit:
                w.speaker = e["to"]
            if hit:
                a, b = min(w.start for w in hit), max(w.end for w in hit)
                turns = [*_cut(turns, a, b), Turn(a, b, e["to"])]
    turns.sort(key=lambda t: (t.start, t.end))
    return turns, sum(1 for w, s in zip(words, before, strict=True) if w.speaker != s)
