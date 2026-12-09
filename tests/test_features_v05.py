"""Новые функции 0.5: подсказка числа говорящих, уверенность, правки, голосовые профили, сводка, LLM-разбор."""

import json
import stat

import numpy as np
import pytest

from gigaamx import confidence, edits, hint, summary
from gigaamx.llm import compact, parse_compact, transfer
from gigaamx.names import find_names, resolve_names
from gigaamx.types import Aside, Turn, Utterance, Word
from gigaamx.voices import VoiceStore

# ---------- подсказка числа говорящих ----------


def _blobs(centers, per=40, noise=0.08, seed=0):
    rng = np.random.default_rng(seed)
    pts = [c + rng.normal(0, noise, (per, len(c))) for c in centers]
    return np.concatenate(pts)


def _features_from_points(x):
    """Каждый эмбеддинг — отдельное окно с одним активным говорящим на всё окно."""
    n, d = x.shape
    seg = np.zeros((n, 10, 3), dtype=np.float32)
    seg[:, :, 0] = 1
    emb = np.full((n, 3, d), np.nan, dtype=np.float32)
    emb[:, 0] = x
    return seg, emb


def test_count_curve_finds_stable_three():
    eye = np.eye(8)
    seg, emb = _features_from_points(_blobs([eye[0], eye[1], eye[2]]))
    curve = hint.count_curve(seg, emb)
    h = hint.speaker_hint(curve)
    assert h["likely"] == 3
    assert hint.format_hint(h).startswith("скорее 3")


def test_hint_reports_second_plateau_when_close():
    curve = [[round(0.5 + 0.01 * i, 2), 3 if i < 30 else 4] for i in range(61)]
    h = hint.speaker_hint(curve, lo=0.5, hi=1.1, second=0.5)
    assert (h["likely"], h["possible"]) == (4, 3)
    assert hint.format_hint(h) == "скорее 4, возможно 3"
    assert hint.speaker_hint([[0.2, 2]], lo=0.5, hi=1.1) is None


def test_clustering_embeddings_filters_like_pyannote():
    seg = np.zeros((2, 10, 3), dtype=np.float32)
    seg[0, :, 0] = 1  # один говорящий всё окно
    seg[1, :1, 1] = 1  # говорит 10% окна — меньше 20%
    emb = np.ones((2, 3, 4), dtype=np.float32)
    emb[0, 2] = np.nan
    assert hint.clustering_embeddings(seg, emb).shape == (1, 4)


# ---------- уверенность в говорящем ----------


def test_voice_track_and_margins():
    # два окна по 10 с, шаг 10 с: в первом говорит A, во втором B
    seg = np.zeros((2, 100, 3), dtype=np.float32)
    seg[0, :, 0] = 1
    seg[1, :, 1] = 1
    emb = np.full((2, 3, 4), np.nan, dtype=np.float32)
    a, b = np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0, 0])
    emb[0, 0], emb[1, 1] = a, b
    track = confidence.voice_track(seg, (0.0, 10.0, 10.0), emb, duration=20.0)
    assert track.shape[0] == 200
    m = confidence.margins(track, [(1.0, 1.5), (12.0, 12.4), (1.0, 1.5)], ["A", "B", "B"], {"A": a, "B": b})
    assert m[0] == pytest.approx(1.0, abs=1e-3)
    assert m[1] == pytest.approx(1.0, abs=1e-3)
    assert m[2] == pytest.approx(-1.0, abs=1e-3)  # слово в голосе A приписано B
    assert confidence.margins(track, [(25.0, 26.0)], ["A"], {"A": a, "B": b}) == [None]


def test_probability_orders_cases():
    p_good = confidence.probability(0.4, False)
    p_bad = confidence.probability(-0.3, False)
    assert p_good > confidence.DOUBT > p_bad
    assert 0.0 < confidence.probability(None, False) < 1.0


# ---------- правки ----------


def _words():
    return [
        Word("раз", 0.0, 0.4, "A"),
        Word("два", 0.5, 0.9, "A"),
        Word("три", 1.0, 1.4, "B"),
        Word("четыре", 1.5, 1.9, "B"),
    ]


def test_edit_move_and_split_to_new_speaker():
    words = _words()
    turns, changed = edits.apply(
        words, [Turn(0, 0.9, "A"), Turn(1.0, 1.9, "B")], [{"op": "move", "start": 0.45, "end": 1.0, "to": "NEW_1"}]
    )
    assert [w.speaker for w in words] == ["A", "NEW_1", "B", "B"]
    assert changed == 1
    assert Turn(0.5, 0.9, "NEW_1") in turns
    assert all(not (t.speaker == "A" and t.end > 0.5) for t in turns)


def test_edit_merge_then_move_in_order():
    words = _words()
    _, changed = edits.apply(
        words,
        [],
        [{"op": "merge", "source": "B", "target": "A"}, {"op": "move", "start": 1.5, "end": 1.9, "to": "B"}],
    )
    assert [w.speaker for w in words] == ["A", "A", "A", "B"]
    assert changed == 1


def test_edit_move_only_from_one_speaker():
    words = _words()
    _, changed = edits.apply(words, [], [{"op": "move", "start": 0.0, "end": 1.9, "to": "C", "from": "B"}])
    assert [w.speaker for w in words] == ["A", "A", "C", "C"]  # слова A в том же отрезке не тронуты
    assert changed == 2


def test_edit_validation():
    with pytest.raises(ValueError, match="move"):
        edits.validate({"op": "move", "start": 2, "end": 1, "to": "A"})
    with pytest.raises(ValueError, match="merge"):
        edits.validate({"op": "merge", "source": "A", "target": "A"})
    with pytest.raises(ValueError, match="Неизвестная"):
        edits.validate({"op": "delete"})


# ---------- голосовые профили ----------


def test_voice_profiles_opt_in_match_and_forget(tmp_path):
    store = VoiceStore(tmp_path / "voices.json")
    with pytest.raises(PermissionError):
        store.add("Анна", [1, 0, 0])
    store.set_enabled(True)
    assert stat.S_IMODE((tmp_path / "voices.json").stat().st_mode) == 0o600
    store.add("Анна", [1, 0, 0])
    store.add("Борис", [0, 1, 0])
    store.add("Анна", [0.9, 0.1, 0])  # уточнение того же профиля
    assert [(p["name"], p["recordings"]) for p in store.list()] == [("Анна", 2), ("Борис", 1)]
    got = store.match({"Спикер 1": [0.1, 1, 0], "Спикер 2": [1, 0.05, 0], "Спикер 3": [0, 0, 1]})
    assert got["Спикер 1"]["name"] == "Борис"
    assert got["Спикер 2"]["name"] == "Анна"
    assert "Спикер 3" not in got
    assert "embedding" not in json.dumps(store.list())
    pid = store.list()[1]["id"]
    assert store.delete(pid)
    store.set_enabled(False)
    assert store.match({"Спикер 2": [1, 0, 0]}) == {}
    store.delete_all()
    assert not (tmp_path / "voices.json").exists()


# ---------- сводка встречи ----------


def test_summary_interruptions_backchannels_longest():
    words = [
        Word("а", 0.0, 4.0, "A"),
        Word("б", 3.2, 6.0, "B"),  # B вступил, A замолчал через 0,8 с — перебивание
        Word("в", 7.0, 12.0, "A"),
        Word("угу", 9.0, 9.3, "B"),  # реакция во вставке — не перебивание
        Word("г", 12.5, 13.0, "B"),
    ]
    utts = [
        Utterance("A", 0.0, 4.0, [words[0]]),
        Utterance("B", 3.2, 6.0, [words[1]]),
        Utterance("A", 7.0, 12.0, [words[2]], [Aside("B", "угу", 9.0, 9.3)]),
        Utterance("B", 12.5, 13.0, [words[4]]),
    ]
    turns = [Turn(0, 3.2, "A"), Turn(3.2, 6.0, "B"), Turn(7.0, 12.0, "A"), Turn(12.5, 13.0, "B")]
    s = summary.summarize(utts, words, turns)
    assert s.interruptions == [{"who": "B", "whom": "A", "count": 1}]
    assert s.backchannels == [{"who": "B", "whom": "A", "count": 1}]
    assert s.longest == {"speaker": "A", "start": 7.0, "seconds": 5.0}
    assert s.shares["A"] == pytest.approx(8.2 / 11.5, abs=1e-3)
    text = "\n".join(summary.format_summary(s))
    assert "Перебивания: B → A: 1" in text
    assert "Самый длинный монолог: A, 5 с" in text


# ---------- LLM: разбор ответа и проверка цитат (без модели) ----------


def _u(spk, start, text):
    words = [Word(t, start + 0.3 * k, start + 0.3 * k + 0.25) for k, t in enumerate(text.split())]
    return Utterance(spk, start, start + 0.3 * len(words), words)


def _dialog():
    return [
        _u("Спикер 1", 0.0, "Алло. Что, Борис, как дела? Да нормально."),  # ответ склеился в ту же реплику
        _u("Спикер 2", 5.0, "Я без понятия, Вера, нету."),
        _u("Спикер 1", 9.0, "Вчера Юля звонила."),
        _u("Спикер 2", 12.0, "Ну давай."),
    ]


def test_resolve_names_gives_address_to_the_other_speaker():
    utts = _dialog()
    evidence = [
        {"name": "Борис", "quote": "Что, Борис, как дела?", "kind": "обращение"},
        {"name": "Вера", "quote": "без понятия, Вера", "kind": "обращение"},
        {"name": "Анна", "quote": "Анна, привет", "kind": "обращение"},  # цитаты нет в тексте
        {"name": "Олег", "quote": "Вчера Юля звонила", "kind": "обращение"},  # имени нет в цитате
    ]
    got = resolve_names(evidence, utts)
    assert [(s.speaker, s.name, s.quote_speaker) for s in got] == [
        ("Спикер 2", "Борис", "Спикер 1"),
        ("Спикер 1", "Вера", "Спикер 2"),
    ]


def test_resolve_names_introduction_and_votes():
    utts = [_u("Спикер 1", 0.0, "Здравствуйте, меня зовут Анна."), _u("Спикер 2", 3.0, "Добрый день.")]
    got = resolve_names([{"name": "Анна", "quote": "меня зовут Анна", "kind": "представление"}], utts)
    assert [(s.speaker, s.name) for s in got] == [("Спикер 1", "Анна")]


def test_find_names_by_rules():
    got = find_names(_dialog())
    assert [(s.speaker, s.name) for s in got] == [("Спикер 2", "Борис"), ("Спикер 1", "Вера")]
    assert [s.quote for s in got] == ["Что, Борис, как дела?", "Я без понятия, Вера, нету."]
    # тире разделяет реплики, «это …» посреди фразы — не представление
    noise = [
        _u("Спикер 1", 0.0, "Что делаешь? — Кушаю. Там, это Россия. Франция, Израиль, Турция."),
        _u("Спикер 2", 4.0, "Ага."),
    ]
    assert find_names(noise) == []


def test_parse_json_list_survives_truncation():
    from gigaamx.llm import _parse_json_list

    text = '```json\n[\n {"name": "Борис", "quote": "Что, Борис", "kind": "обращение"},\n {"name": "Са'
    assert _parse_json_list(text) == [{"name": "Борис", "quote": "Что, Борис", "kind": "обращение"}]


def test_compact_parse_and_transfer():
    words = [Word("привет", 0, 1, "A"), Word("как", 1, 2, "A"), Word("дела", 2, 3, "B"), Word("хорошо", 3, 4, "B")]
    text = compact(words, {"A": 1, "B": 2})
    assert text == "<spk:1> привет как <spk:2> дела хорошо"
    reply = "<spk:1> привет как дела <spk:2> хорошо"
    assert parse_compact(reply)[2] == ("дела", 1)
    labels = transfer([w.text for w in words], parse_compact(reply))
    assert labels == [1, 1, 1, 2]
    # модель потеряла слово: остальные метки переносятся, потерянное остаётся без метки
    assert transfer([w.text for w in words], parse_compact("<spk:1> привет <spk:2> дела хорошо")) == [1, None, 2, 2]


def test_relabel_survives_renumbering():
    from gigaamx.llm import relabel

    class Fake:
        def chat(self, system, user, max_tokens):
            # модель назвала говорящих наоборот и перенесла «дела» к первому по смыслу
            return "<spk:2> привет как дела <spk:1> хорошо"

    words = [Word("привет", 0, 1, "B"), Word("как", 1, 2, "B"), Word("дела", 2, 3, "A"), Word("хорошо", 3, 4, "A")]
    assert relabel(Fake(), words) == 1
    assert [w.speaker for w in words] == ["B", "B", "B", "A"]


def test_locality_gate_keeps_long_runs_acoustic():
    from gigaamx.llm import locality_gate

    before = ["A"] * 10
    after = ["B", "B", "A", "A", "B", "B", "B", "B", "B", "B"]
    # участок из 2 слов принят, из 6 — нет
    assert locality_gate(before, after, max_span=5) == ["B", "B"] + ["A"] * 8


def test_dlm_format_roundtrip_and_segments():
    from gigaamx.llm import DLM_SUFFIX, dlm_segments, dlm_text, parse_dlm

    texts, ids = ["Привет,", "как", "дела?", "Нормально."], [1, 1, 2, 2]
    prompt = dlm_text(texts, ids) + DLM_SUFFIX
    assert prompt == "<speaker:1> Привет, как <speaker:2> дела? Нормально. --> "
    assert parse_dlm("<speaker:1> Привет, как дела? <speaker:2> Нормально. [eod] мусор") == [
        ("Привет,", 1),
        ("как", 1),
        ("дела?", 1),
        ("Нормально.", 2),
    ]
    segs = dlm_segments(texts * 50, ids * 50, 0, 200, max_chars=300)
    assert segs[0][0] == 0
    assert segs[-1][1] == 200
    assert all(b > a for a, b in segs)
    assert all(len(dlm_text((texts * 50)[a:b], (ids * 50)[a:b])) + len(DLM_SUFFIX) <= 300 for a, b in segs)


def test_apply_proposals_confidence_gate():
    from gigaamx.llm import Chunk, apply_proposals

    words = [Word("а", 0, 1, "A", confidence=0.95), Word("б", 1, 2, "A", confidence=0.4)]
    chunks = [Chunk([0, 1], "", "", ["B", "B"])]
    assert apply_proposals(words, chunks, max_confidence=0.7) == 1
    assert [w.speaker for w in words] == ["A", "B"]


def test_ask_prompt_hides_label_of_doubtful_span():
    from gigaamx.llm import ask_prompt, doubtful_spans

    ws = [
        Word("Ты", 0, 1, "A", confidence=0.99),
        Word("придёшь?", 1, 2, "A", confidence=0.99),
        Word("Да,", 2, 3, "A", confidence=0.3),
        Word("конечно.", 3, 4, "B", confidence=0.99),
    ]
    assert doubtful_spans(ws, 0.7) == [(2, 3)]
    assert ask_prompt(ws, 2, 3, 40, {"A": 1, "B": 2}) == "<spk:1> Ты придёшь? ⟦Да,⟧ <spk:2> конечно."
