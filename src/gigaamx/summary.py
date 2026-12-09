"""Сводка встречи по готовому диалогу: доли речи, перебивания, реакции, самый длинный монолог.

Перебивание: B начинает говорить, пока говорит A, и A замолкает не позже чем через yield_after секунд
после начала B. Считается по разметке с наложениями (в моно-записи распознавание даёт один поток слов,
наложений в нём почти нет). Реакции слушателей («угу» во вставках) перебиваниями не считаются.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from .types import Turn, Utterance, Word


@dataclass
class Summary:
    shares: dict[str, float] = field(default_factory=dict)  # доля речи по разметке без наложений
    seconds: dict[str, float] = field(default_factory=dict)
    interruptions: list[dict] = field(default_factory=list)  # [{"who": B, "whom": A, "count": n}]
    backchannels: list[dict] = field(default_factory=list)  # [{"who": слушатель, "whom": говорящий, "count": n}]
    longest: dict | None = None  # {"speaker", "start", "seconds"}

    def to_dict(self) -> dict:
        return asdict(self)


def speech_turns(words: list[Word], max_gap: float = 0.5) -> list[Turn]:
    """Реплики по словам: подряд идущие слова одного говорящего с паузами не длиннее max_gap."""
    by_spk: dict[str, list[Word]] = defaultdict(list)
    for w in words:
        if w.speaker is not None and not w.is_punct:
            by_spk[w.speaker].append(w)
    out = []
    for spk, ws in by_spk.items():
        ws.sort(key=lambda w: w.start)
        cur = Turn(ws[0].start, ws[0].end, spk)
        for w in ws[1:]:
            if w.start - cur.end <= max_gap:
                cur = Turn(cur.start, max(cur.end, w.end), spk)
            else:
                out.append(cur)
                cur = Turn(w.start, w.end, spk)
        out.append(cur)
    return sorted(out, key=lambda t: (t.start, t.end))


def interruption_events(
    turns: list[Turn],
    min_overlap: float = 0.3,
    yield_after: float = 1.5,
    ignore: set[tuple[float, float]] = frozenset(),
) -> list[tuple[float, str, str]]:
    """(когда, кто перебил, кого). turns — с наложениями (по одному списку на всех)."""
    out = []
    for b in turns:
        if (b.start, b.end) in ignore:
            continue
        for a in turns:
            if a.speaker == b.speaker or (a.start, a.end) in ignore:
                continue
            if (
                a.start < b.start < a.end
                and min(a.end, b.end) - b.start >= min_overlap
                and a.end - b.start <= yield_after
            ):
                out.append((b.start, b.speaker, a.speaker))
                break
    return out


def interruptions(
    turns: list[Turn],
    min_overlap: float = 0.3,
    yield_after: float = 1.5,
    ignore: set[tuple[float, float]] = frozenset(),
) -> Counter:
    """(кто перебил, кого) → сколько раз."""
    return Counter((who, whom) for _, who, whom in interruption_events(turns, min_overlap, yield_after, ignore))


def summarize(
    utterances: list[Utterance], words: list[Word], turns: list[Turn], overlap_turns: list[Turn] | None = None
) -> Summary:
    seconds: dict[str, float] = defaultdict(float)
    for t in turns:
        seconds[t.speaker] += t.duration
    total = sum(seconds.values()) or 1.0
    wturns = sorted(overlap_turns, key=lambda t: (t.start, t.end)) if overlap_turns else speech_turns(words)
    inter = interruptions(wturns, ignore=_aside_turns(wturns, utterances))
    bc: Counter = Counter()
    for u in utterances:
        for a in u.asides:
            bc[(a.speaker, u.speaker)] += 1
    longest = max(utterances, key=lambda u: u.end - u.start, default=None)
    return Summary(
        shares={s: round(v / total, 4) for s, v in sorted(seconds.items(), key=lambda kv: -kv[1])},
        seconds={s: round(v, 1) for s, v in sorted(seconds.items(), key=lambda kv: -kv[1])},
        interruptions=[{"who": w, "whom": m, "count": n} for (w, m), n in inter.most_common()],
        backchannels=[{"who": w, "whom": m, "count": n} for (w, m), n in bc.most_common()],
        longest={
            "speaker": longest.speaker,
            "start": round(longest.start, 1),
            "seconds": round(longest.end - longest.start, 1),
        }
        if longest
        else None,
    )


def _aside_turns(wturns: list[Turn], utterances: list[Utterance]) -> set[tuple[float, float]]:
    spans = [(a.start, a.end, a.speaker) for u in utterances for a in u.asides]
    out = set()
    for t in wturns:
        if any(s == t.speaker and t.start < e + 0.05 and t.end > b - 0.05 for b, e, s in spans):
            out.add((t.start, t.end))
    return out


def format_summary(s: Summary, top: int = 3) -> list[str]:
    def num(x: float) -> str:
        return f"{x:.0f}"

    lines = ["Доля речи: " + ", ".join(f"{k} {num(v * 100)}%" for k, v in s.shares.items())]
    if s.interruptions:
        lines.append(
            "Перебивания: " + "; ".join(f"{x['who']} → {x['whom']}: {x['count']}" for x in s.interruptions[:top])
        )
    if s.backchannels:
        lines.append(
            "Поддакивания: " + "; ".join(f"{x['who']} → {x['whom']}: {x['count']}" for x in s.backchannels[:top])
        )
    if s.longest:
        m, sec = divmod(int(s.longest["seconds"]), 60)
        dur = f"{m} мин {sec} с" if m else f"{sec} с"
        lines.append(f"Самый длинный монолог: {s.longest['speaker']}, {dur}")
    return lines
