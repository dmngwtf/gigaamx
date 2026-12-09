"""Уверенность в говорящем для слов и реплик.

Голосовая дорожка: для каждого шага 0,1 с — средний единичный эмбеддинг WeSpeaker тех локальных
говорящих pyannote, которые активны в этот момент в окнах сегментации (10 с с шагом 1 с; кадры
с наложением не берутся). Считается один раз из кэшированных признаков и лежит в кэше рядом с ними.

Для слова: эмбеддинг его отрезка сравнивается с центроидами итоговых говорящих; запас (margin) —
насколько сходство с назначенным говорящим больше, чем с лучшим из остальных. Если голосовых данных
на отрезке нет или слово попало в наложение речи, это отдельные признаки. Коэффициент при наложении
положительный: в эталоне слово из наложения считается верным при любом из звучащих говорящих. Вероятность «говорящий
верен» — логистическая регрессия по этим признакам; коэффициенты подобраны на dev-части эталона
(bench/study.py → confidence) и заморожены здесь.
"""

from __future__ import annotations

import math

import numpy as np

STEP = 0.1
# p = sigmoid(b0 + b1·margin + b2·overlap + b3·нет_данных); см. bench/study.py
COEF = (0.205, 6.867, 1.584, 0.553)
# Ниже — сомнительное слово (подсветка в окне). На test под порог попало 6,8% слов, ошибка говорящего
# в них 36% против 3,4% в остальных (docs/report.md). Слова без голосовых данных (p ≈ 0,68) тоже сомнительные.
DOUBT = 0.70


def voice_track(seg: np.ndarray, seg_window: tuple, emb: np.ndarray, duration: float, step: float = STEP):
    """(T, D) float16: средний единичный эмбеддинг активного голоса на шаге; NaN — голоса нет."""
    from scipy import sparse

    c_n, f_n, k_n = seg.shape
    start, dur, hop = seg_window
    t_n = max(1, math.ceil(duration / step))
    e = emb.astype(np.float64)
    norms = np.linalg.norm(e, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = e / norms
    valid = np.isfinite(e).all(axis=-1) & (norms[..., 0] > 0)
    single = seg.sum(axis=2) == 1  # (C, F): кадры без наложения
    frame_t = (np.arange(f_n) + 0.5) * dur / f_n
    rows, cols = [], []
    for c in range(c_n):
        t0 = start + c * hop
        steps = ((t0 + frame_t) / step).astype(np.int64)
        for k in range(k_n):
            if not valid[c, k]:
                continue
            m = (seg[c, :, k] > 0) & single[c]
            if not m.any():
                continue
            s = np.unique(steps[m])
            s = s[(s >= 0) & (s < t_n)]
            rows.append(s)
            cols.append(np.full(len(s), c * k_n + k))
    if not rows:
        return np.full((t_n, emb.shape[-1]), np.nan, dtype=np.float16)
    r, cidx = np.concatenate(rows), np.concatenate(cols)
    m = sparse.csr_matrix((np.ones(len(r)), (r, cidx)), shape=(t_n, c_n * k_n))
    flat = np.nan_to_num(e.reshape(c_n * k_n, -1))
    acc = m @ flat
    cnt = np.asarray(m.sum(axis=1)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        track = acc / cnt[:, None]
    track[cnt == 0] = np.nan
    return track.astype(np.float16)


def margins(track: np.ndarray, spans: list[tuple[float, float]], speakers: list[str], centroids: dict, step=STEP):
    """Для каждого отрезка (start, end) с назначенным говорящим — запас сходства или None."""
    labels = [s for s in centroids if centroids[s] is not None]
    if track is None or len(labels) < 2:
        return [None] * len(spans)
    cmat = np.stack([np.asarray(centroids[s], dtype=np.float64) for s in labels])
    cmat /= np.linalg.norm(cmat, axis=1, keepdims=True)
    tr = track.astype(np.float64)
    ok = np.isfinite(tr).all(axis=1)
    csum = np.concatenate([np.zeros((1, tr.shape[1])), np.cumsum(np.where(ok[:, None], tr, 0.0), axis=0)])
    ccnt = np.concatenate([[0], np.cumsum(ok)])
    index = {s: i for i, s in enumerate(labels)}
    out: list[float | None] = []
    for (a, b), spk in zip(spans, speakers, strict=True):
        i0 = min(len(tr), max(0, int(a / step)))
        i1 = min(len(tr), max(i0 + 1, math.ceil(b / step)))
        n = ccnt[i1] - ccnt[i0]
        if n == 0 or spk not in index:
            out.append(None)
            continue
        v = (csum[i1] - csum[i0]) / n
        sims = cmat @ (v / (np.linalg.norm(v) or 1.0))
        own = sims[index[spk]]
        other = np.max(np.delete(sims, index[spk]))
        out.append(float(own - other))
    return out


def probability(margin: float | None, overlap: bool, coef=COEF) -> float:
    b0, b1, b2, b3 = coef
    z = b0 + b2 * float(overlap) + (b3 if margin is None else b1 * margin)
    return 1.0 / (1.0 + math.exp(-z))
