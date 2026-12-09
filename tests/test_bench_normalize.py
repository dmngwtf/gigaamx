"""Нормализация текста для WER: одна функция для эталона и гипотезы."""

import pytest

from bench.normalize import normalize, number_to_words


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "ноль"),
        (1, "один"),
        (11, "одиннадцать"),
        (21, "двадцать один"),
        (100, "сто"),
        (101, "сто один"),
        (1000, "одна тысяча"),
        (2000, "две тысячи"),
        (2024, "две тысячи двадцать четыре"),
        (5000, "пять тысяч"),
        (11000, "одиннадцать тысяч"),
        (21000, "двадцать одна тысяча"),
        (1_000_000, "один миллион"),
        (3_500_000, "три миллиона пятьсот тысяч"),
        (2_000_000_000, "два миллиарда"),
    ],
)
def test_number_to_words(n, words):
    assert number_to_words(n) == words


def test_case_yo_punctuation():
    assert normalize("Ёлка, Ёж и ЁЖИК!") == "елка еж и ежик"
    assert normalize("«Да», — сказал он... Хорошо?") == "да сказал он хорошо"


def test_hyphen_splits_words_on_both_sides():
    assert normalize("что-то кто-нибудь") == "что то кто нибудь"
    assert normalize("что то") == normalize("что-то")


def test_digits_become_words():
    assert normalize("В 2024 году было 3 встречи") == "в две тысячи двадцать четыре году было три встречи"
    assert normalize("10 000 рублей") == "десять тысяч рублей"
    assert normalize("5%") == "пять"


def test_long_digit_strings_read_digit_by_digit():
    assert normalize("89161234567890") == " ".join(
        [
            "восемь",
            "девять",
            "один",
            "шесть",
            "один",
            "два",
            "три",
            "четыре",
            "пять",
            "шесть",
            "семь",
            "восемь",
            "девять",
            "ноль",
        ]
    )


def test_whitespace_and_empty():
    assert normalize("  \n угу   ага \t") == "угу ага"
    assert normalize("— … !") == ""
    assert normalize("") == ""


def test_latin_kept():
    assert normalize("Отправь PDF на e-mail") == "отправь pdf на e mail"
