"""Стерео-режим для записей звонков: каждый канал — отдельный говорящий.

Каналы распознаются раздельно. Слово, которое попало в канал только эхом соседа (утечка), тише
соседнего канала на тех же кадрах — такие слова отбрасываются, поэтому текст не дублируется.
Настоящее наложение (оба говорят) сохраняется в обоих каналах.
"""

from __future__ import annotations

import numpy as np

from .types import Word


def normalize_levels(levels_db: list[np.ndarray]) -> list[np.ndarray]:
    """Уровни относительно громкой речи своего канала (99-й перцентиль: хватает 1% кадров речи): разное усиление
    линии и микрофона не должно выглядеть как перевес одного канала."""
    return [lv - np.percentile(lv, 99) if lv.size else lv for lv in levels_db]


def call_layout(levels_db: list[np.ndarray], bleed_db: float = 6.0) -> tuple[bool, float, float]:
    """Похоже ли стерео на запись звонка «по каналу на собеседника».

    У звонка в большинстве кадров речи один канал заметно громче другого, причём громким бывает
    то левый, то правый. У стереомикрофона разница мала или всегда в пользу одного канала
    (корреляция для этого не годится: у разнесённых микрофонов она низкая из-за фазы).
    Возвращает (звонок?, доля кадров с перевесом левого, правого)."""
    a, b = normalize_levels(levels_db[:2])
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    loud = np.maximum(a, b)
    if n == 0:
        return False, 0.0, 0.0
    speech = loud > np.percentile(loud, 99) - 30.0
    if speech.sum() < 50:  # меньше секунды речи — судить не по чему
        return False, 0.0, 0.0
    diff = (a - b)[speech]
    left, right = float(np.mean(diff > bleed_db)), float(np.mean(diff < -bleed_db))
    return (left + right >= 0.5 and min(left, right) >= 0.03), left, right


def filter_bleed(
    words_by_channel: list[list[Word]], levels_db: list[np.ndarray], frame: float, bleed_db: float, collar: float = 0.05
) -> tuple[list[Word], int]:
    levels_db = normalize_levels(levels_db)
    kept: list[Word] = []
    dropped = 0
    for c, words in enumerate(words_by_channel):
        for w in words:
            i0 = max(0, int((w.start - collar) / frame))
            i1 = max(i0 + 1, int(np.ceil((w.end + collar) / frame)))
            own = float(np.mean(levels_db[c][i0:i1])) if i0 < len(levels_db[c]) else -120.0
            other = max(
                (float(np.mean(levels_db[o][i0:i1])) if i0 < len(levels_db[o]) else -120.0)
                for o in range(len(levels_db))
                if o != c
            )
            if own < other - bleed_db:
                dropped += 1
                continue
            kept.append(Word(w.text, w.start, w.end, speaker=f"CH{c + 1}"))
    kept.sort(key=lambda w: (w.start, w.end))
    return kept, dropped
