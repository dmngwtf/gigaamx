"""Метрики эталона.

- DER и JER — pyannote.metrics. collar здесь — допуск на КАЖДОЙ стороне границы эталона, как в md-eval
  и DIHARD («collar 0,25» = ±0,25 с). pyannote.metrics принимает полную ширину окна, поэтому туда
  передаётся 2 × collar.
- cpWER и tcpWER — MeetEval, слова гипотезы и эталона проходят через bench.normalize.
- ошибка говорящего у слов (для калибровки уверенности) — по назначению говорящих из cpWER.
- доверительные интервалы — бутстреп по записям; для разниц систем — парный бутстреп.
"""

from __future__ import annotations

import bisect
import math
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import numpy as np

from .formats import Seg
from .normalize import normalize

Turns = list[tuple[float, float, str]]  # (start, end, speaker)
HypWord = tuple[float, float, str, str]  # (start, end, speaker, text)


def _annotation(turns: Turns):
    from pyannote.core import Annotation, Segment

    ann = Annotation()
    for i, (s, e, spk) in enumerate(turns):
        if e > s:
            ann[Segment(s, e), i] = spk
    return ann


def _uem(duration: float):
    from pyannote.core import Segment, Timeline

    return Timeline([Segment(0.0, duration)])


def der(ref: Turns, hyp: Turns, duration: float, collar: float = 0.0) -> dict:
    """Компоненты DER в секундах: total (речь эталона), miss, fa, conf."""
    from pyannote.metrics.diarization import DiarizationErrorRate

    metric = DiarizationErrorRate(collar=2 * collar, skip_overlap=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = metric(_annotation(ref), _annotation(hyp), uem=_uem(duration), detailed=True)
    return {
        "total": float(c["total"]),
        "miss": float(c["missed detection"]),
        "fa": float(c["false alarm"]),
        "conf": float(c["confusion"]),
    }


def der_value(c: dict) -> float:
    return (c["miss"] + c["fa"] + c["conf"]) / c["total"] if c["total"] > 0 else 0.0


def jer(ref: Turns, hyp: Turns, duration: float, collar: float = 0.0) -> float:
    from pyannote.metrics.diarization import JaccardErrorRate

    metric = JaccardErrorRate(collar=2 * collar, skip_overlap=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(metric(_annotation(ref), _annotation(hyp), uem=_uem(duration)))


def _seglst(rows: list[dict]):
    from meeteval.io import SegLST

    return SegLST(rows)


def ref_rows(ref: list[Seg], session: str = "s") -> list[dict]:
    rows = []
    for s in ref:
        text = normalize(s.words)
        if text:
            rows.append(
                {"session_id": session, "speaker": s.speaker, "start_time": s.start, "end_time": s.end, "words": text}
            )
    return rows


def hyp_rows(words: Sequence[HypWord], session: str = "s") -> list[dict]:
    rows = []
    for s, e, spk, text in words:
        t = normalize(text)
        if t and spk is not None:
            rows.append({"session_id": session, "speaker": spk, "start_time": s, "end_time": max(e, s), "words": t})
    return rows


def _empty_hyp(ref: list[dict]) -> list[dict]:
    # MeetEval не принимает пустую гипотезу: подставляем говорящего без слов
    return [{"session_id": ref[0]["session_id"], "speaker": "_", "start_time": 0.0, "end_time": 0.0, "words": ""}]


@contextmanager
def _any_speaker_count() -> Iterator[None]:
    """MeetEval отказывается считать cpWER и tcpWER, если говорящих больше 20 (защита от ошибки во
    входных данных). Назначение говорящих там ищется венгерским алгоритмом, для правильности счёта
    предел не нужен. Здесь он снят: gigastt на части записей выдаёт 25+ говорящих, и все слова
    лишних говорящих честно уходят во вставки. Остальной код функции тот же, что в MeetEval 0.4."""
    import meeteval.wer.wer.cp as cp

    original = cp._minimum_permutation_word_error_rate

    def unlimited(reference, hypothesis, distance_fn, siso_error_rate, missing=None):
        missing = cp.SegLST([]) if missing is None else missing
        assignment, distance, _ = cp._minimum_permutation_assignment(reference, hypothesis, distance_fn, missing)
        missed, falarm = max(0, len(reference) - len(hypothesis)), max(0, len(hypothesis) - len(reference))
        if assignment:
            reference, hypothesis = cp.apply_cp_assignment(
                assignment, reference=reference, hypothesis=hypothesis, missing=missing
            )
        er = sum(
            [siso_error_rate(r, hypothesis[speaker]) for speaker, r in reference.items()], start=cp.ErrorRate.zero()
        )
        assert distance == er.errors, (distance, er)
        return cp.CPErrorRate(
            er.errors,
            er.length,
            insertions=er.insertions,
            deletions=er.deletions,
            substitutions=er.substitutions,
            missed_speaker=missed,
            falarm_speaker=falarm,
            scored_speaker=len(reference),
            assignment=assignment,
            reference_self_overlap=None,
            hypothesis_self_overlap=None,
        )

    cp._minimum_permutation_word_error_rate = unlimited
    try:
        yield
    finally:
        cp._minimum_permutation_word_error_rate = original


def cpwer(ref: list[Seg], words: Sequence[HypWord]) -> dict:
    """errors, length и назначение говорящих (эталон → гипотеза)."""
    from meeteval.wer.api import cpwer as _cpwer

    r, h = ref_rows(ref), hyp_rows(words)
    with _any_speaker_count():
        res = next(iter(_cpwer(_seglst(r), _seglst(h or _empty_hyp(r))).values()))
    return {
        "errors": int(res.errors),
        "length": int(res.length),
        "ins": int(res.insertions),
        "del": int(res.deletions),
        "sub": int(res.substitutions),
        "assignment": [list(a) for a in res.assignment],
    }


def tcpwer(ref: list[Seg], words: Sequence[HypWord], collar: float = 5.0) -> dict:
    from meeteval.wer.api import tcpwer as _tcpwer

    r, h = ref_rows(ref), hyp_rows(words)
    with _any_speaker_count():
        res = next(iter(_tcpwer(_seglst(r), _seglst(h or _empty_hyp(r)), collar=collar).values()))
    return {"errors": int(res.errors), "length": int(res.length)}


def plain_wer(ref: list[Seg], words: Sequence[HypWord]) -> dict:
    """WER без учёта говорящих: все слова по времени (качество ASR отдельно от диаризации)."""
    import meeteval

    r = " ".join(normalize(s.words) for s in sorted(ref, key=lambda s: s.start))
    h = " ".join(normalize(w[3]) for w in sorted(words, key=lambda w: w[0]))
    res = meeteval.wer.wer.siso.siso_word_error_rate(r, h)
    return {"errors": int(res.errors), "length": int(res.length)}


def word_speaker_correct(
    ref: list[Seg], words: Sequence[HypWord], assignment: list[list[str]], tolerance: float = 0.5
) -> list[bool | None]:
    """Для каждого слова гипотезы: верен ли говорящий (None — слово не сопоставить с эталоном).

    Говорящий гипотезы переводится в говорящего эталона по назначению из cpWER. Слово верно, если
    его середина попадает в сегмент этого говорящего эталона (± tolerance: таймкоды ASR приблизительны);
    при наложении годится любой из говорящих."""
    hyp2ref = {h: r for r, h in assignment if r is not None and h is not None}
    segs = sorted(ref, key=lambda s: s.start)
    starts = [s.start for s in segs]
    out: list[bool | None] = []
    for s, e, spk, text in words:
        if not normalize(text):
            out.append(None)
            continue
        mid = (s + e) / 2
        lo = bisect.bisect_left(starts, mid - 60.0)
        near = [g for g in segs[lo : bisect.bisect_right(starts, mid + tolerance)] if g.end + tolerance >= mid]
        if not near:
            out.append(None)
            continue
        inside = {g.speaker for g in near if g.start <= mid <= g.end}
        cands = inside or {g.speaker for g in near}
        out.append(hyp2ref.get(spk) in cands)
    return out


# ---------- агрегирование и бутстреп ----------


def bootstrap(
    items: Sequence, stat: Callable[[Sequence], float], n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(значение, нижняя, верхняя граница) по перевыборкам записей с возвращением."""
    value = stat(items)
    if len(items) < 2:
        return value, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = np.arange(len(items))
    samples = [stat([items[i] for i in rng.choice(idx, len(idx))]) for _ in range(n)]
    lo, hi = np.nanpercentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return value, float(lo), float(hi)


def ratio(num_key: str, den_key: str) -> Callable[[Sequence[dict]], float]:
    """Доля по корпусу: сумма числителей / сумма знаменателей (как DER и WER по корпусу)."""

    def stat(rows):
        den = sum(r[den_key] for r in rows)
        return sum(r[num_key] for r in rows) / den if den else math.nan

    return stat


def mean(key: str) -> Callable[[Sequence[dict]], float]:
    def stat(rows):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else math.nan

    return stat
