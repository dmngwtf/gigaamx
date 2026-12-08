"""Подсказка числа говорящих: при каком числе кластеров разбиение устойчиво к порогу.

pyannote 3.1 режет дендрограмму эмбеддингов одним порогом (0,7046) и считает «крупные» кластеры.
Здесь та же дендрограмма (те же эмбеддинги, метод и min_cluster_size, что в AgglomerativeClustering)
режется сеткой порогов. Число говорящих, которое держится на самом широком диапазоне порогов,
и есть подсказка: «скорее 3», а если второе по ширине плато не намного уже — «возможно 4».
Считается без моделей за доли секунды и кэшируется вместе с вариантами диаризации.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

GRID_STEP = 0.01
GRID = tuple(round(x, 2) for x in np.arange(0.30, 1.40 + 1e-9, GRID_STEP))
# Окно порогов и доля второго плато подобраны на dev-части эталона (bench/study.py → hint).
HINT_LO = 0.65
HINT_HI = 0.90
HINT_SECOND = 0.5


def clustering_embeddings(seg: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """Эмбеддинги, на которых учится кластеризация pyannote (как filter_embeddings): говорящий один
    говорит не меньше 20% окна, эмбеддинг без NaN. Нормированы на единичную длину."""
    single = np.sum(seg, axis=2, keepdims=True) == 1
    clean = np.sum(seg * single, axis=1)
    active = clean >= 0.2 * seg.shape[1]
    valid = ~np.any(np.isnan(emb), axis=2)
    x = emb[active & valid].astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x[norms[:, 0] > 0] / norms[norms[:, 0] > 0]


def count_curve(
    seg: np.ndarray, emb: np.ndarray, method: str = "centroid", min_cluster_size: int = 12, grid=GRID
) -> list[list]:
    """[[порог, число крупных кластеров], …] — как AgglomerativeClustering без заданного числа говорящих."""
    from scipy.cluster.hierarchy import fcluster, linkage

    x = clustering_embeddings(seg, emb)
    if len(x) < 2:
        return [[float(t), 1] for t in grid]
    z = linkage(x, method=method, metric="euclidean")
    mcs = min(min_cluster_size, max(1, round(0.1 * len(x))))
    out = []
    for t in grid:
        labels = fcluster(z, t, criterion="distance")
        out.append([float(t), max(1, int(np.sum(np.bincount(labels) >= mcs)))])
    return out


def speaker_hint(
    curve: list[list], lo: float = HINT_LO, hi: float = HINT_HI, second: float = HINT_SECOND, max_n: int = 10
) -> dict | None:
    """{"likely": 3, "possible": 4 | None, "plateaus": [[n, от, до], …]} по ширине плато в окне [lo, hi]."""
    window = [(t, n) for t, n in curve if lo - 1e-9 <= t <= hi + 1e-9 and n <= max_n]
    if not window:
        return None
    width: Counter = Counter()
    span: dict[int, list[float]] = {}
    for t, n in window:
        width[n] += 1
        s = span.setdefault(n, [t, t])
        s[0], s[1] = min(s[0], t), max(s[1], t)
    ranked = sorted(width.items(), key=lambda kv: (-kv[1], kv[0]))
    likely = ranked[0][0]
    possible = ranked[1][0] if len(ranked) > 1 and ranked[1][1] >= second * ranked[0][1] else None
    plateaus = [[n, round(span[n][0], 2), round(span[n][1], 2)] for n, _ in ranked]
    return {"likely": likely, "possible": possible, "plateaus": plateaus}


def format_hint(h: dict | None) -> str | None:
    if not h:
        return None
    text = f"скорее {h['likely']}"
    return text + (f", возможно {h['possible']}" if h.get("possible") else "")
