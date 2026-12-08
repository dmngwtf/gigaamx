from gigaamx.align import (
    apply_backchannels,
    assign_speakers,
    attach_punctuation,
    build_utterances,
    is_backchannel,
    mark_overlap,
    rename_speakers,
    smooth_sentences,
)
from gigaamx.types import Turn as T
from gigaamx.types import Utterance, Word


def W(text, start, end, speaker=None):
    return Word(text, start, end, speaker)


def utts_from(rows):
    """rows: (speaker, start, end, text) → высказывания со словами, равномерно по времени."""
    out = []
    for spk, s, e, text in rows:
        toks = text.split()
        step = (e - s) / len(toks)
        words = [W(t, s + i * step, s + (i + 1) * step, spk) for i, t in enumerate(toks)]
        out.append(Utterance(spk, s, e, words))
    return out


# ---------- назначение говорящего ----------


def test_word_goes_to_max_overlap():
    words = [W("слово", 4.8, 5.4)]
    assign_speakers(words, [T(0, 5, "A"), T(5, 10, "B")], collar=0.1)
    assert words[0].speaker == "B"


def test_word_in_gap_goes_to_nearest_turn():
    words = [W("эм", 6.0, 6.3), W("так", 7.6, 7.8)]
    assign_speakers(words, [T(0, 5, "A"), T(8, 10, "B")], collar=0.1)
    assert [w.speaker for w in words] == ["A", "B"]


def test_word_before_first_and_after_last_turn():
    words = [W("а", 0.0, 0.1), W("всё", 20.0, 20.3)]
    assign_speakers(words, [T(1, 5, "A"), T(5, 10, "B")])
    assert [w.speaker for w in words] == ["A", "B"]


def test_timestamp_drift_does_not_flip_boundary_words():
    turns = [T(0, 3, "A"), T(3, 6, "B")]
    drift = 0.15  # кадры эмиссии CTC/RNNT запаздывают относительно звучания
    words = [W("конец", 2.6 + drift, 2.9 + drift), W("начало", 3.1 + drift, 3.4 + drift)]
    assign_speakers(words, turns, collar=0.1)
    assert [w.speaker for w in words] == ["A", "B"]


def test_zero_length_word_uses_collar():
    words = [W("и", 2.0, 2.0)]
    assign_speakers(words, [T(0, 2.0, "A"), T(2.05, 5, "B")], collar=0.1)
    assert words[0].speaker == "A"


# ---------- сглаживание внутри предложений ----------


def test_short_foreign_run_inside_sentence_goes_to_owner():
    words = [
        W("Я", 0.0, 0.2, "A"),
        W("понял.", 0.2, 0.5, "A"),
        W("Да,", 0.6, 0.8, "A"),
        W("здесь", 0.8, 1.1, "B"),
        W("просто", 1.1, 1.4, "A"),
        W("две", 1.4, 1.6, "A"),
        W("полоски.", 1.6, 2.0, "A"),
    ]
    assert smooth_sentences(words) == 1
    assert {w.speaker for w in words} == {"A"}


def test_word_left_at_end_of_previous_turn_moves_to_sentence_owner():
    words = [
        W("нужны.", 0.0, 0.4, "A"),
        W("Он", 0.5, 0.7, "A"),
        W("будет", 0.8, 1.0, "B"),
        W("отправлять", 1.0, 1.5, "B"),
        W("с", 1.5, 1.6, "B"),
        W("корпоративного", 1.6, 2.3, "B"),
        W("ящика.", 2.3, 2.7, "B"),
    ]
    smooth_sentences(words)
    assert [w.speaker for w in words] == ["A"] + ["B"] * 6


def test_interruption_without_punctuation_is_kept():
    words = [W(t, i * 0.4, i * 0.4 + 0.35, "A") for i, t in enumerate(["мы", "тогда", "решили"])]
    words += [
        W(t, 1.2 + i * 0.4, 1.2 + i * 0.4 + 0.35, "B")
        for i, t in enumerate(["подожди", "а", "кто", "будет", "платить"])
    ]
    assert smooth_sentences(words) == 0
    assert [w.speaker for w in words] == ["A"] * 3 + ["B"] * 5


def test_short_edge_jitter_at_sentence_start_is_fixed():
    words = [W("Ну", 0.0, 0.2, "C"), W("вот,", 0.25, 0.5, "A"), W("давай", 0.6, 0.9, "A"), W("ниже.", 0.9, 1.3, "A")]
    assert smooth_sentences(words) == 1
    assert {w.speaker for w in words} == {"A"}


def test_punctuation_follows_previous_word():
    words = [W("так", 0, 0.3, "A"), W("—", 0.3, 0.3, "B"), W("ну", 0.4, 0.6, "B")]
    attach_punctuation(words)
    assert [w.speaker for w in words] == ["A", "A", "B"]


def test_mark_overlap():
    words = [W("а", 1.0, 1.2), W("б", 8.5, 8.9), W("в", 11, 11.2)]
    assert mark_overlap(words, [(8.0, 10.0)]) == 1
    assert [w.overlap for w in words] == [False, True, False]


# ---------- высказывания и реакции слушателей ----------


def test_long_pause_starts_new_utterance():
    words = [W("раз.", 0, 0.5, "A"), W("два.", 0.8, 1.2, "A"), W("три.", 6.0, 6.4, "A")]
    assert [len(u.words) for u in build_utterances(words, paragraph_gap=4.0)] == [2, 1]


def monologue_with_uhhuh():
    return utts_from(
        [
            ("A", 0.0, 3.0, "Мы сделали отчёт и"),
            ("B", 3.2, 3.5, "Угу."),
            ("A", 3.6, 6.0, "отправили его клиенту."),
        ]
    )


def test_backchannel_compact_becomes_aside_and_monologue_is_rejoined():
    utts, n = apply_backchannels(monologue_with_uhhuh(), "compact")
    assert n == 1
    assert len(utts) == 1
    assert utts[0].text == "Мы сделали отчёт и (B: угу) отправили его клиенту."


def test_backchannel_drop():
    utts, n = apply_backchannels(monologue_with_uhhuh(), "drop")
    assert n == 1
    assert len(utts) == 1
    assert utts[0].text == "Мы сделали отчёт и отправили его клиенту."


def test_backchannel_keep():
    utts, n = apply_backchannels(monologue_with_uhhuh(), "keep")
    assert n == 0
    assert len(utts) == 3


def test_answer_to_question_is_not_a_backchannel():
    utts = utts_from([("A", 0, 1.5, "Ты отправил?"), ("B", 1.7, 2.0, "Да."), ("A", 2.2, 3.0, "Отлично.")])
    out, n = apply_backchannels(utts, "compact")
    assert n == 0
    assert [u.speaker for u in out] == ["A", "B", "A"]


def test_reply_with_content_is_not_a_backchannel():
    (u,) = utts_from([("B", 0, 2.0, "Угу. Слушай, а кто платит?")])
    assert not is_backchannel(u)
    (u,) = utts_from([("B", 0, 0.8, "Да-да-да.")])
    assert is_backchannel(u)


def test_rename_by_first_appearance_including_asides():
    utts, _ = apply_backchannels(monologue_with_uhhuh(), "compact")
    utts += utts_from([("C", 10, 12, "Можно вопрос?")])
    mapping = rename_speakers(utts, ["Анна"])
    assert mapping == {"A": "Анна", "B": "Спикер 2", "C": "Спикер 3"}
    assert utts[0].asides[0].speaker == "Спикер 2"
    assert all(w.speaker == "Анна" for w in utts[0].words)


def test_late_reply_is_not_a_backchannel():
    utts = utts_from([("A", 0, 3.0, "Давайте начнём."), ("B", 18.0, 18.4, "Да.")])
    out, n = apply_backchannels(utts, "compact")
    assert n == 0
    assert [u.speaker for u in out] == ["A", "B"]


def test_drop_keeps_final_acknowledgement_but_compact_folds_it():
    utts = utts_from([("A", 0, 3.0, "Тогда отправляем в пятницу."), ("B", 3.2, 3.6, "Ок.")])
    dropped, n_drop = apply_backchannels(
        utts_from([("A", 0, 3.0, "Тогда отправляем в пятницу."), ("B", 3.2, 3.6, "Ок.")]), "drop"
    )
    assert n_drop == 0
    assert [u.speaker for u in dropped] == ["A", "B"]
    folded, n_comp = apply_backchannels(utts, "compact")
    assert n_comp == 1
    assert folded[0].text.endswith("(B: ок)")


def test_pause_closes_sentence_without_punctuation():
    words = [W("встретимся", 0.0, 0.6, "A"), W("в", 0.6, 0.7, "A"), W("понедельник", 0.7, 1.3, "A")]
    words += [W("Хорошо,", 2.0, 2.4, "B"), W("понял.", 2.4, 2.8, "B")]
    assert smooth_sentences(words, gap=0.5) == 0
    assert [w.speaker for w in words] == ["A"] * 3 + ["B"] * 2
