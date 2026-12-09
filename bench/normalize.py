"""Нормализация русского текста для WER: одна функция на эталон и гипотезу.

Правила (порядок важен):
1. регистр — нижний, «ё» → «е»;
2. числа цифрами → количественные числительные в именительном падеже («2024» → «две тысячи
   двадцать четыре»); падеж эталона («в двадцать четвёртом году») этим не восстанавливается,
   такие расхождения остаются ошибками;
3. дефис и тире — пробел («что-то» → «что то»), остальная пунктуация убирается;
4. пробелы схлопываются.
"""

from __future__ import annotations

import re

_UNITS_M = ["", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_UNITS_F = ["", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_TEENS = [
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
]
_TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
_HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]
# (форма для 1, для 2–4, для 5+), женский ли род
_SCALES = [
    (("тысяча", "тысячи", "тысяч"), True),
    (("миллион", "миллиона", "миллионов"), False),
    (("миллиард", "миллиарда", "миллиардов"), False),
]


def _plural(n: int, forms: tuple[str, str, str]) -> str:
    a, b = n % 10, n % 100
    if a == 1 and b != 11:
        return forms[0]
    if 2 <= a <= 4 and not 12 <= b <= 14:
        return forms[1]
    return forms[2]


def _triple(n: int, feminine: bool) -> list[str]:
    words = [_HUNDREDS[n // 100]]
    rest = n % 100
    if 10 <= rest < 20:
        words.append(_TEENS[rest - 10])
    else:
        words.append(_TENS[rest // 10])
        words.append((_UNITS_F if feminine else _UNITS_M)[rest % 10])
    return [w for w in words if w]


def number_to_words(n: int) -> str:
    """Количественное числительное, именительный падеж, мужской род. 0 ≤ n < 10^12."""
    if n == 0:
        return "ноль"
    if not 0 < n < 10**12:
        raise ValueError(f"Число вне диапазона: {n}")
    words = _triple(n % 1000, feminine=False)
    n //= 1000
    for forms, feminine in _SCALES:
        if n == 0:
            break
        part = n % 1000
        if part:
            words = [*_triple(part, feminine), _plural(part, forms), *words]
        n //= 1000
    return " ".join(words)


def _digits(m: re.Match) -> str:
    s = m.group(0)
    if len(s) > 12:  # номер телефона или код: по цифрам
        return " ".join(number_to_words(int(d)) for d in s)
    return f" {number_to_words(int(s))} "


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", text)  # «10 000» → «10000»
    text = re.sub(r"\d+", _digits, text)
    text = re.sub(r"[-‐‑‒–—―]", " ", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


def words(text: str) -> list[str]:
    return normalize(text).split()
