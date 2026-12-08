"""Метрики эталона на игрушечных разметках с известным ответом."""

import math

import pytest

from bench.formats import Recording, Seg, load_manifest, read_ref, read_rttm, save_manifest, write_ref, write_rttm
from bench.metrics import bootstrap, cpwer, der, der_value, jer, plain_wer, ratio, tcpwer, word_speaker_correct

REF = [(0.0, 4.0, "A"), (4.0, 8.0, "B")]


def test_der_perfect_and_permutation_invariant():
    c = der(REF, [(0.0, 4.0, "x"), (4.0, 8.0, "y")], 10.0)
    assert der_value(c) == 0.0
    assert c["total"] == pytest.approx(8.0)


def test_der_components():
    # B целиком приписан A: 4 с путаницы; лишняя секунда речи на 8–9 — ложная тревога
    c = der(REF, [(0.0, 9.0, "x")], 10.0)
    assert c["conf"] == pytest.approx(4.0)
    assert c["fa"] == pytest.approx(1.0)
    assert der_value(c) == pytest.approx(5.0 / 8.0)


def test_collar_is_per_side():
    # граница сдвинута на 0,2 с: с допуском ±0,25 с ошибки нет, без допуска — 0,2 с путаницы
    hyp = [(0.0, 4.2, "x"), (4.2, 8.0, "y")]
    assert der_value(der(REF, hyp, 10.0, collar=0.25)) == 0.0
    assert der(REF, hyp, 10.0, collar=0.0)["conf"] == pytest.approx(0.2)


def test_jer_perfect_and_missing_speaker():
    assert jer(REF, [(0.0, 4.0, "x"), (4.0, 8.0, "y")], 10.0) == pytest.approx(0.0)
    assert jer(REF, [(0.0, 4.0, "x")], 10.0) == pytest.approx(0.5)  # B не найден: его JER = 1


SEGS = [Seg("A", 0.0, 2.0, "Привет, как дела?"), Seg("B", 2.5, 3.5, "Хорошо.")]


def test_cpwer_perfect_and_speaker_error():
    words = [(0.1, 0.5, "x", "привет"), (0.6, 1.0, "x", "как"), (1.1, 1.5, "x", "дела"), (2.6, 3.2, "y", "хорошо")]
    r = cpwer(SEGS, words)
    assert (r["errors"], r["length"]) == (0, 4)
    assert sorted(map(tuple, r["assignment"])) == [("A", "x"), ("B", "y")]
    # «дела» ушло другому говорящему: удаление у A и вставка у B
    words[2] = (1.1, 1.5, "y", "дела")
    assert cpwer(SEGS, words)["errors"] == 2
    assert plain_wer(SEGS, words)["errors"] == 0  # без говорящих текст тот же


def test_cpwer_empty_hypothesis():
    r = cpwer(SEGS, [])
    assert (r["errors"], r["length"]) == (4, 4)


def test_cpwer_many_hypothesis_speakers():
    # 25 говорящих в гипотезе: MeetEval сам отказывается, эталон считает; лишние слова — вставки
    words = [(0.1, 0.5, "x", "привет"), (0.6, 1.0, "x", "как"), (1.1, 1.5, "x", "дела"), (2.6, 3.2, "y", "хорошо")]
    extra = [(5.0 + i, 5.5 + i, f"z{i}", "да") for i in range(23)]
    r = cpwer(SEGS, words + extra)
    assert (r["errors"], r["length"], r["ins"]) == (23, 4, 23)
    assert sorted(tuple(a) for a in r["assignment"] if a[0]) == [("A", "x"), ("B", "y")]
    assert tcpwer(SEGS, words + extra, collar=1.0)["errors"] == 23


def test_tcpwer_penalizes_time_shift():
    words = [(0.1, 0.5, "x", "привет"), (0.6, 1.0, "x", "как"), (1.1, 1.5, "x", "дела"), (2.6, 3.2, "y", "хорошо")]
    assert tcpwer(SEGS, words, collar=1.0)["errors"] == 0
    late = [(w[0] + 30, w[1] + 30, w[2], w[3]) for w in words]
    assert tcpwer(SEGS, late, collar=1.0)["errors"] > 0


def test_word_speaker_correct():
    words = [(0.1, 0.5, "x", "привет"), (1.1, 1.5, "y", "дела"), (2.6, 3.2, "y", "хорошо"), (2.6, 3.2, "y", "—")]
    ok = word_speaker_correct(SEGS, words, [["A", "x"], ["B", "y"]])
    assert ok == [True, False, True, None]


def test_bootstrap_interval_contains_value():
    rows = [{"e": e, "n": 10} for e in (1, 2, 3, 4, 5, 6)]
    value, lo, hi = bootstrap(rows, ratio("e", "n"), n=500)
    assert value == pytest.approx(0.35)
    assert lo <= value <= hi
    v1, lo1, hi1 = bootstrap(rows[:1], ratio("e", "n"))
    assert v1 == pytest.approx(0.1)
    assert math.isnan(lo1)
    assert math.isnan(hi1)


def test_formats_roundtrip(tmp_path):
    write_rttm(tmp_path / "a.rttm", "a", [(1.0, 2.5, "S1"), (0.0, 1.0, "S2")])
    assert read_rttm(tmp_path / "a.rttm") == [(0.0, 1.0, "S2"), (1.0, 2.5, "S1")]
    write_ref(tmp_path / "a.ref.json", SEGS)
    assert read_ref(tmp_path / "a.ref.json") == SEGS
    rec = Recording("a", "synth", "dev", "test", "CC0", "synthetic-exact", 10.0, 2)
    save_manifest(tmp_path / "m.json", [rec], {"version": 1})
    assert load_manifest(tmp_path / "m.json") == [rec]
