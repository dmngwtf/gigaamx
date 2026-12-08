"""Выравнивание слов GigaAM с диаризацией и сборка диалога (чистые функции).

Слово получает говорящего по максимальному перекрытию с эксклюзивной разметкой (интервал слова
расширяется на collar: таймкоды CTC/RNNT — это кадры эмиссии токенов, они короче звучания).
Затем короткие «чужие» вкрапления внутри предложения отдаются хозяину предложения, слова
собираются в высказывания, а реакции слушателей обрабатываются по выбранной политике.
"""

from __future__ import annotations

import bisect
import itertools
import re

from .types import Aside, Turn, Utterance, Word

SENTENCE_END = (".", "!", "?", "…")
_TRAILING = "»\"')]—– "
BACKCHANNELS = {
    "угу",
    "ага",
    "мгм",
    "хм",
    "мм",
    "ммм",
    "м",
    "э",
    "эм",
    "ну",
    "да",
    "ок",
    "окей",
    "ясно",
    "понятно",
    "yeah",
    "yes",
    "ok",
    "okay",
    "mhm",
    "uh",
    "huh",
    "hmm",
}


def assign_speakers(words: list[Word], turns: list[Turn], collar: float = 0.1) -> None:
    """turns — без наложений, отсортированы. Слова вне реплик получают ближайшего говорящего."""
    if not turns:
        return
    starts = [t.start for t in turns]
    for w in words:
        a, b = w.start - collar, w.end + collar
        j = bisect.bisect_left(starts, b)  # реплики [0, j) начинаются раньше конца слова
        best, best_ov = None, 0.0
        k = j - 1
        while k >= 0 and turns[k].end > a:
            ov = min(b, turns[k].end) - max(a, turns[k].start)
            if ov > best_ov:
                best, best_ov = turns[k].speaker, ov
            k -= 1
        if best is None:
            prev = turns[j - 1] if j > 0 else None
            nxt = turns[j] if j < len(turns) else None
            d_prev = w.start - prev.end if prev else float("inf")
            d_next = nxt.start - w.end if nxt else float("inf")
            best = prev.speaker if d_prev <= d_next else nxt.speaker
        w.speaker = best


def sentences(words: list[Word], gap: float = 0.5):
    """Предложения по пунктуации; пауза длиннее gap тоже граница (ASR не всегда ставит точку)."""
    cur: list[Word] = []
    for w in words:
        if cur and w.start - cur[-1].end >= gap:
            yield cur
            cur = []
        cur.append(w)
        if w.text.rstrip(_TRAILING).endswith(SENTENCE_END):
            yield cur
            cur = []
    if cur:
        yield cur


def smooth_sentences(words: list[Word], max_words: int = 3, max_seconds: float = 1.5, gap: float = 0.5) -> int:
    """Вкрапление другого говорящего в середине предложения (≤ max_words слов и < max_seconds)
    отдаётся хозяину предложения — тому, кто произнёс большую его часть. На краю предложения
    граница диаризации дрожит на одно-два слова, поэтому там порог вдвое строже: более длинный
    кусок на краю — это настоящая смена говорящего в участке без пунктуации (перебивание)."""
    changed = 0
    for sent in sentences(words, gap):
        runs: list[list[Word]] = []
        for w in sent:
            if runs and runs[-1][0].speaker == w.speaker:
                runs[-1].append(w)
            else:
                runs.append([w])
        if len(runs) < 2:
            continue
        weight: dict[str, float] = {}
        for w in sent:
            weight[w.speaker] = weight.get(w.speaker, 0.0) + max(w.end - w.start, 0.05)
        owner = max(weight, key=weight.get)
        for i, run in enumerate(runs):
            edge = i == 0 or i == len(runs) - 1
            limit_words = max(1, max_words - 1) if edge else max_words
            limit_seconds = max_seconds / 2 if edge else max_seconds
            if run[0].speaker != owner and len(run) <= limit_words and run[-1].end - run[0].start < limit_seconds:
                for w in run:
                    w.speaker = owner
                    changed += 1
    return changed


def attach_punctuation(words: list[Word]) -> None:
    """Отдельно стоящие знаки («—») принадлежат тому же, кто сказал предыдущее слово."""
    for prev, w in itertools.pairwise(words):
        if w.is_punct:
            w.speaker = prev.speaker


def mark_overlap(words: list[Word], regions: list[tuple[float, float]]) -> int:
    starts = [s for s, _ in regions]
    n = 0
    for w in words:
        mid = (w.start + w.end) / 2
        i = bisect.bisect_right(starts, mid) - 1
        w.overlap = i >= 0 and regions[i][0] <= mid < regions[i][1]
        n += w.overlap
    return n


def build_utterances(words: list[Word], paragraph_gap: float = 4.0) -> list[Utterance]:
    out: list[Utterance] = []
    for w in words:
        if out and out[-1].speaker == w.speaker and w.start - out[-1].end < paragraph_gap:
            out[-1].words.append(w)
            out[-1].end = max(out[-1].end, w.end)
        else:
            out.append(Utterance(w.speaker, w.start, w.end, [w]))
    return out


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def is_backchannel(u: Utterance, max_words: int = 4, max_seconds: float = 2.0) -> bool:
    toks = [t for w in u.words for t in _tokens(w.text)]
    return 0 < len(toks) <= max_words and all(t in BACKCHANNELS for t in toks) and u.end - u.start <= max_seconds


def _short(u: Utterance) -> str:
    return " ".join(re.findall(r"\w+(?:-\w+)*", " ".join(w.text for w in u.words).lower()))


def apply_backchannels(
    utts: list[Utterance],
    mode: str = "compact",
    paragraph_gap: float = 4.0,
    max_gap: float = 2.0,
) -> tuple[list[Utterance], int]:
    """Реакции слушателя («угу», «да-да») сразу после чужой речи (пауза < max_gap).
    compact — вставка «(Спикер 2: угу)» в реплику говорящего, текст сохраняется всегда;
    drop — удаляется, но только посреди чужого монолога (говорящий продолжает после реакции):
    «Ок.» в конце обсуждения — согласие, его не трогаем; keep — как есть.
    Ответ на вопрос («Да.» после «…?») реакцией не считается. Реплики говорящего, разорванные
    реакцией, склеиваются обратно."""
    if mode == "keep":
        return utts, 0
    if mode not in ("compact", "drop"):
        raise ValueError(f"Неизвестный режим бэкченнелов: {mode}")
    out: list[Utterance] = []
    n = 0
    for i, u in enumerate(utts):
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.speaker != u.speaker
            and u.start - prev.end < max_gap
            and is_backchannel(u)
            and not prev.spoken_text.rstrip(_TRAILING).endswith("?")
        ):
            nxt = utts[i + 1] if i + 1 < len(utts) else None
            resumes = nxt is not None and nxt.speaker == prev.speaker and nxt.start - u.end < paragraph_gap
            if mode == "compact" or resumes:
                n += 1
                if mode == "compact":
                    prev.asides.append(Aside(u.speaker, _short(u), u.start, u.end))
                continue
        if prev is not None and prev.speaker == u.speaker and u.start - prev.end < paragraph_gap:
            prev.words.extend(u.words)
            prev.asides.extend(u.asides)
            prev.end = max(prev.end, u.end)
            continue
        out.append(u)
    return out, n


def rename_speakers(
    utts: list[Utterance], names: list[str] | None = None, order: list[str] | None = None
) -> dict[str, str]:
    """Метки → «Спикер N» (или имена из names) в порядке первого появления, включая вставки."""
    if order is None:
        first: dict[str, float] = {}
        for u in utts:
            for spk, t in [(u.speaker, u.start)] + [(a.speaker, a.start) for a in u.asides]:
                first[spk] = min(first.get(spk, t), t)
        order = sorted(first, key=first.get)
    names = names or []
    mapping = {lab: (names[i] if i < len(names) and names[i] else f"Спикер {i + 1}") for i, lab in enumerate(order)}
    for u in utts:
        u.speaker = mapping.get(u.speaker, u.speaker)
        for w in u.words:
            w.speaker = u.speaker
        for a in u.asides:
            a.speaker = mapping.get(a.speaker, a.speaker)
    return mapping
