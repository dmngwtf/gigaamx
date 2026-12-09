"""Имена говорящих по тексту без LLM: обращения («Что, Борис, как дела?») и представления («меня зовут Анна»).

Кому принадлежит имя, решает правило, а не догадка: при обращении — собеседнику (в разговоре двоих —
второму, иначе тому, кто ответил), при представлении — тому, кто говорит. Каждая подсказка — с дословной
цитатой; имя применяется только после подтверждения человеком.

На dev-части эталона правила точнее локальных и облачных LLM (docs/report.md, «Имена»), поэтому LLM здесь
не нужна; gigaamx.llm переиспользует resolve_names для экспериментов.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .types import Utterance

NAME_RE = re.compile(r"^[А-ЯЁA-Z][а-яёa-z]+(?:-[А-ЯЁA-Z][а-яёa-z]+)?$")


@dataclass
class NameSuggestion:
    speaker: str
    name: str
    quote: str
    quote_speaker: str  # кто произнёс цитату
    start: float  # время реплики с цитатой

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower().replace("ё", "е")).strip()


def _same_name(token: str, name: str) -> bool:
    """«Гош» и «Гоша», «Тань» и «Таня»: звательная и уменьшительная формы с общим началом."""
    a, b = _norm(token), _norm(name)
    if a == b:
        return True
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k >= 3 and k >= min(len(a), len(b)) - 1


def _find(quote: str, name: str, utterances: list[Utterance]) -> Utterance | None:
    """Реплика с цитатой: дословно или, если модель чуть переписала, по большинству слов цитаты и имени."""
    q = _norm(quote)
    if len(q) < 3:
        return None
    for u in utterances:
        if q in _norm(u.spoken_text):
            return u
    qt = set(q.split())
    best, score = None, 0.0
    for u in utterances:
        toks = _norm(u.spoken_text).split()
        if not any(_same_name(t, name) for t in toks):
            continue
        sc = len(qt & set(toks)) / len(qt)
        if sc > score:
            best, score = u, sc
    return best if score >= 0.6 else None


def addressee(u: Utterance, utterances: list[Utterance], min_share: float = 0.1) -> str | None:
    """К кому обращаются в реплике u: в разговоре двоих — ко второму, иначе к тому, кто ответил следующим
    (если ответа нет — к тому, кто говорил перед этим). Говорящие с долей речи меньше min_share не в счёт:
    это обычно обрывки чужого голоса."""
    dur: Counter = Counter()
    for v in utterances:
        dur[v.speaker] += v.end - v.start
    total = sum(dur.values()) or 1.0
    main = [s for s, d in dur.items() if d / total >= min_share]
    others = [s for s in main if s != u.speaker]
    if len(main) == 2 and len(others) == 1:
        return others[0]
    k = utterances.index(u)
    for v in [*utterances[k + 1 :], *reversed(utterances[:k])]:
        if v.speaker != u.speaker and v.speaker in main:
            return v.speaker
    return None


def resolve_names(evidence: list[dict], utterances: list[Utterance]) -> list[NameSuggestion]:
    """Доказательства {name, quote, kind} → по одному имени на говорящего.

    Цитата должна быть в тексте, имя — в цитате. Представление относится к тому, кто говорит; обращение —
    к собеседнику (см. addressee). Если доказательств несколько, побеждает имя с большим числом голосов;
    одно имя не достаётся двоим."""
    votes: Counter = Counter()
    first: dict[tuple[str, str], NameSuggestion] = {}
    for d in evidence:
        name, quote = str(d.get("name", "")).strip(), str(d.get("quote", "")).strip()
        kind = _norm(str(d.get("kind", "")))
        if not NAME_RE.match(name):
            continue
        u = _find(quote, name, utterances)
        if u is None or not any(_same_name(t, name) for t in _norm(quote).split()):
            continue
        spk = u.speaker if kind.startswith("представ") else addressee(u, utterances)
        if spk is None:
            continue
        votes[(spk, name)] += 1
        if (spk, name) not in first:
            first[(spk, name)] = NameSuggestion(spk, name, quote, u.speaker, round(u.start, 1))
    out: dict[str, NameSuggestion] = {}
    taken: set[str] = set()
    for (spk, name), _ in sorted(votes.items(), key=lambda kv: (-kv[1], first[kv[0]].start)):
        if spk not in out and name not in taken:
            out[spk] = first[(spk, name)]
            taken.add(name)
    return sorted(out.values(), key=lambda s: s.start)


# обращение посреди фразы: «Что, Борис, как дела?», «я без понятия, Вера, нету»
# (после тире — нет: тире в расшифровке отделяет реплики внутри фразы: «— Слышу.»;
# и не перечисление: «Франция, Израиль, Турция» — за словом снова идёт слово с большой буквы)
VOC_MID = re.compile(r",\s+([А-ЯЁ][а-яё]{2,})(?=\s*(?:[.!?…]|,(?!\s*[А-ЯЁ])|$))")
# обращение в начале фразы: «Олег, ты тут?» — только если слово встречается и посреди фразы
VOC_START = re.compile(r"(?:^|[.!?…]\s+)([А-ЯЁ][а-яё]{2,}),\s")
# представление: «меня зовут Анна»; «это Олег» — только в начале фразы («Алло, это Олег»)
INTRO = re.compile(r"меня зовут\s+([А-ЯЁ][а-яё]+)|(?:^|[.!?…]\s+)(?:[Аа]лл[оё],?\s+)?[Ээ]то\s+([А-ЯЁ][а-яё]+)")
QUOTED = re.compile(r"«[^»]*»")
NOT_NAMES = {
    "Да", "Нет", "Ну", "Так", "Вот", "Ладно", "Хорошо", "Слушай", "Слушайте", "Смотри", "Смотрите", "Привет",
    "Здравствуйте", "Спасибо", "Пожалуйста", "Короче", "Ага", "Угу", "Окей", "Ок", "Понятно", "Ясно", "Кстати",
    "Подожди", "Погоди", "Извини", "Извините", "Честно", "Конечно", "Блин", "Господи", "Боже", "Мам", "Пап",
    "Ребята", "Коллеги", "Друзья", "Слышишь", "Алло", "Алё", "Всё", "Все", "Тоже", "Значит", "Типа", "Просто",
}  # fmt: skip


def _around(text: str, a: int, b: int, words: int = 4) -> str:
    """Цитата вокруг имени: его предложение, но не больше words слов с каждой стороны."""
    start = max(text.rfind(c, 0, a) for c in ".!?…") + 1
    ends = [i for i in (text.find(c, b) for c in ".!?…") if i >= 0]
    end = min(ends) + 1 if ends else len(text)
    left = text[start:a].split()[-words:]
    right = text[b:end].split()[:words]
    return " ".join([*left, text[a:b] + (right.pop(0) if right and not right[0][0].isalnum() else ""), *right]).strip()


def find_names(utterances: list[Utterance]) -> list[NameSuggestion]:
    """Обращения и представления по шаблонам; говорящий — по правилу resolve_names."""
    texts = [QUOTED.sub(" ", u.spoken_text) for u in utterances]  # пересказ чужих слов не в счёт
    mid = {m.group(1) for t in texts for m in VOC_MID.finditer(t)} - NOT_NAMES
    evidence = []
    for t in texts:
        for m in VOC_MID.finditer(t):
            if m.group(1) in mid:
                quote = _around(t, m.start(1), m.end(1))
                evidence.append({"name": m.group(1), "quote": quote, "kind": "обращение"})
        for m in VOC_START.finditer(t):
            if m.group(1) in mid:
                evidence.append({"name": m.group(1), "quote": _around(t, m.start(1), m.end(1)), "kind": "обращение"})
        for m in INTRO.finditer(t):
            name = m.group(1) or m.group(2)
            if name not in NOT_NAMES:
                evidence.append({"name": name, "quote": m.group(0).strip(" .!?…"), "kind": "представление"})
    return resolve_names(evidence, utterances)
