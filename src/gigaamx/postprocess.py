"""Очистка диаризации до распознавания (чистые функции, без моделей).

- фантомные спикеры: малая доля речи или только ультракороткие реплики → слияние с похожим
  по голосу (косинус центроидов) либо, если эмбеддинг ненадёжен, по контексту;
- микрореплики и перескоки A–B–A короче порога;
- склейка реплик одного говорящего через короткие паузы;
- участки наложения речи (для пометок и отчёта).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .config import CleanupConfig
from .types import Turn


@dataclass
class SpeakerProfile:
    label: str
    duration: float
    share: float
    n_turns: int
    max_turn: float
    n_embeddings: int
    centroid: np.ndarray | None


@dataclass
class MergePlan:
    source: str
    method: str  # "голос" | "контекст"
    target: str | None  # для «контекста» цель выбирается для каждой реплики отдельно
    similarity: float | None


@dataclass
class Merge:
    source: str
    target: str
    method: str
    similarity: float | None
    duration: float
    share: float


def profile_speakers(turns: list[Turn], centroids: dict, n_embeddings: dict) -> dict[str, SpeakerProfile]:
    by_spk: dict[str, list[Turn]] = defaultdict(list)
    for t in turns:
        by_spk[t.speaker].append(t)
    durations = {s: sum(t.duration for t in ts) for s, ts in by_spk.items()}
    total = sum(durations.values()) or 1.0
    return {
        s: SpeakerProfile(
            label=s,
            duration=durations[s],
            share=durations[s] / total,
            n_turns=len(ts),
            max_turn=max(t.duration for t in ts),
            n_embeddings=int(n_embeddings.get(s, 0)),
            centroid=centroids.get(s),
        )
        for s, ts in by_spk.items()
    }


def _unit(v) -> np.ndarray | None:
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if np.isfinite(v).all() and n > 0 else None


def plan_phantom_merges(
    profiles: dict[str, SpeakerProfile], cfg: CleanupConfig, min_speakers: int = 1
) -> list[MergePlan]:
    """Решает, кого из кандидатов слить. Кандидаты разбираются от крупных к мелким: живой тихий
    участник (уверенный голос, ни на кого не похожий) становится валидным раньше, чем дойдёт
    очередь до мелких фантомов, которые могут оказаться его же обрывками."""
    min_speakers = max(1, min_speakers)
    if not cfg.phantoms or len(profiles) <= min_speakers:
        return []

    def candidate(p: SpeakerProfile) -> bool:
        only_short = p.max_turn < cfg.phantom_short_turn and p.share < cfg.phantom_short_turn_max_share
        return p.share < cfg.phantom_max_share or only_short

    valid = [p for p in profiles.values() if not candidate(p)]
    candidates = sorted((p for p in profiles.values() if candidate(p)), key=lambda p: -p.duration)
    if not valid:  # все мелкие — опорой берём самого разговорчивого
        valid, candidates = candidates[:1], candidates[1:]

    plans: list[MergePlan] = []
    remaining = len(profiles)
    for p in candidates:
        if remaining <= min_speakers:
            break
        u = _unit(p.centroid) if p.n_embeddings >= cfg.phantom_min_embeddings else None
        if u is None:
            if cfg.phantom_context:
                plans.append(MergePlan(p.label, "контекст", None, None))
                remaining -= 1
            continue
        if not cfg.phantom_voice:
            valid.append(p)
            continue
        sims = [(float(u @ uv), v.label) for v in valid if (uv := _unit(v.centroid)) is not None]
        best = max(sims) if sims else None
        if best is not None and best[0] >= cfg.phantom_min_cosine:
            plans.append(MergePlan(p.label, "голос", best[1], round(best[0], 3)))
            remaining -= 1
        else:
            valid.append(p)  # уверенный и непохожий голос — живой участник
    return plans


def context_target(
    turn: Turn, regular: list[Turn], allowed: set[str], durations: dict[str, float], window: float
) -> str | None:
    """Хозяин реплики без надёжного эмбеддинга. Тот, кто говорит одновременно, им быть не может
    (это слушатель отвечает «угу» поверх говорящего). Из остальных — ближайший по времени."""
    busy = {r.speaker for r in regular if r.speaker in allowed and min(r.end, turn.end) - max(r.start, turn.start) > 0}
    best = None
    for r in regular:
        if r.speaker not in allowed or r.speaker in busy:
            continue
        gap = max(r.start - turn.end, turn.start - r.end, 0.0)
        if gap <= window and (best is None or gap < best[0]):
            best = (gap, r.speaker)
    if best is not None:
        return best[1]
    pool = sorted(s for s in allowed if s not in busy) or sorted(allowed)
    return max(pool, key=lambda s: durations.get(s, 0.0)) if pool else None


def apply_phantom_merges(
    exclusive: list[Turn],
    regular: list[Turn],
    plans: list[MergePlan],
    profiles: dict[str, SpeakerProfile],
    window: float,
) -> tuple[list[Turn], list[Turn], list[Merge]]:
    if not plans:
        return exclusive, regular, []
    direct = {p.source: p.target for p in plans if p.target}
    by_context = {p.source for p in plans if p.target is None}
    allowed = set(profiles) - set(direct) - by_context
    durations = {s: p.duration for s, p in profiles.items()}
    votes: dict[str, Counter] = defaultdict(Counter)

    def relabel(turns: list[Turn], vote: bool) -> list[Turn]:
        out = []
        for t in turns:
            spk = t.speaker
            if spk in direct:
                spk = direct[spk]
            elif spk in by_context:
                spk = context_target(t, regular, allowed, durations, window)
                if spk is None:
                    continue
                if vote:
                    votes[t.speaker][spk] += t.duration
            out.append(Turn(t.start, t.end, spk))
        return out

    new_exclusive = merge_gaps(relabel(exclusive, vote=True), 0.0)
    new_regular = merge_per_speaker(relabel(regular, vote=False), 0.0)
    merges = []
    for p in plans:
        target = p.target or (votes[p.source].most_common(1)[0][0] if votes[p.source] else "—")
        prof = profiles[p.source]
        merges.append(Merge(p.source, target, p.method, p.similarity, round(prof.duration, 2), round(prof.share, 4)))
    return new_exclusive, new_regular, merges


def merge_gaps(turns: list[Turn], max_gap: float) -> list[Turn]:
    """Склейка соседних по времени реплик одного говорящего через паузу ≤ max_gap.
    Для разметки без наложений (между склеиваемыми репликами никто не говорит)."""
    out: list[Turn] = []
    for t in sorted(turns, key=lambda t: (t.start, t.end)):
        if out and out[-1].speaker == t.speaker and t.start - out[-1].end <= max_gap:
            out[-1] = Turn(out[-1].start, max(out[-1].end, t.end), t.speaker)
        else:
            out.append(Turn(t.start, t.end, t.speaker))
    return out


def merge_per_speaker(turns: list[Turn], max_gap: float) -> list[Turn]:
    """То же для разметки с наложениями: склейка внутри каждого говорящего."""
    by_spk: dict[str, list[Turn]] = defaultdict(list)
    for t in turns:
        by_spk[t.speaker].append(t)
    out = [m for ts in by_spk.values() for m in merge_gaps(ts, max_gap)]
    return sorted(out, key=lambda t: (t.start, t.end))


def drop_micro_turns(turns: list[Turn], min_turn: float) -> tuple[list[Turn], int]:
    kept = [t for t in turns if t.duration >= min_turn]
    return kept, len(turns) - len(kept)


def smooth_flips(turns: list[Turn], flip_max: float, max_gap: float) -> tuple[list[Turn], int]:
    """A–B–A, где B не длиннее flip_max и примыкает к обоим A (паузы ≤ max_gap) → A.
    Категориальный аналог медианного фильтра: короткие отдельные реплики, отделённые
    тишиной, не трогает."""
    out = list(turns)
    changed = 0
    for i in range(1, len(out) - 1):
        a, b, c = out[i - 1], out[i], out[i + 1]
        if (
            a.speaker == c.speaker != b.speaker
            and b.duration <= flip_max
            and b.start - a.end <= max_gap
            and c.start - b.end <= max_gap
        ):
            out[i] = Turn(b.start, b.end, a.speaker)
            changed += 1
    return merge_gaps(out, max_gap), changed


def clean_turns(exclusive: list[Turn], cfg: CleanupConfig) -> tuple[list[Turn], int, int]:
    """(реплики, убрано микрореплик, сглажено перескоков)."""
    turns, micro = drop_micro_turns(exclusive, cfg.min_turn)
    turns = merge_gaps(turns, cfg.merge_gap)
    turns, flips = smooth_flips(turns, cfg.flip_max, cfg.merge_gap)
    return turns, micro, flips


def overlap_regions(turns: list[Turn]) -> list[tuple[float, float]]:
    """Участки, где одновременно активны два говорящих и больше."""
    events = []
    for t in turns:
        if t.end > t.start:
            events.append((t.start, 1, t.speaker))
            events.append((t.end, -1, t.speaker))
    events.sort(key=lambda e: (e[0], e[1]))  # на стыке сначала конец, потом начало
    active: Counter = Counter()
    regions, opened = [], None
    for time, delta, spk in events:
        before = sum(1 for v in active.values() if v > 0)
        active[spk] += delta
        after = sum(1 for v in active.values() if v > 0)
        if before < 2 <= after:
            opened = time
        elif before >= 2 > after and opened is not None:
            if time > opened:
                regions.append((opened, time))
            opened = None
    return regions


def speech_duration(turns: list[Turn]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for t in sorted(turns, key=lambda t: t.start):
        if cur_e is None or t.start > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = t.start, t.end
        else:
            cur_e = max(cur_e, t.end)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def overlap_ratio(turns: list[Turn]) -> float:
    speech = speech_duration(turns)
    return sum(e - s for s, e in overlap_regions(turns)) / speech if speech > 0 else 0.0
