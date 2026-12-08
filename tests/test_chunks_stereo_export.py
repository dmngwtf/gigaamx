import itertools
import json

import numpy as np
import pytest

from gigaamx.asr import clean_chunk_words, collapse_repeats, pad_short, split_long
from gigaamx.audio import SR, frame_db
from gigaamx.cache import params_key, source_key
from gigaamx.config import AsrConfig, Config
from gigaamx.export import srt_cues, srt_time, to_txt
from gigaamx.stereo import call_layout, filter_bleed
from gigaamx.types import Aside, Utterance, Word

rng = np.random.default_rng(0)


def noise(seconds, amp=0.3):
    return (rng.standard_normal(int(seconds * SR)) * amp).astype(np.float32)


# ---------- нарезка длинных кусков ----------


def test_long_chunk_is_cut_inside_pause():
    audio = noise(30)
    audio[int(12.0 * SR) : int(12.5 * SR)] = 0.0  # пауза
    pieces = split_long(audio, 0, len(audio), 20 * SR)
    assert len(pieces) == 2
    cut = pieces[0][1] / SR
    assert 12.0 <= cut <= 12.5
    assert pieces[0][0] == 0
    assert pieces[-1][1] == len(audio)


def test_long_chunk_without_pauses_still_respects_limit():
    audio = noise(45)
    pieces = split_long(audio, 0, len(audio), 20 * SR)
    assert all(e - s <= 20 * SR for s, e in pieces)
    assert all(a[1] == b[0] for a, b in itertools.pairwise(pieces))


def test_short_chunk_padded_into_silence():
    ((s, e),) = pad_short([(int(1.0 * SR), int(1.3 * SR))], 10 * SR, SR, guard=int(0.05 * SR))
    assert e - s == SR
    assert s == int(0.65 * SR)


def test_short_chunk_at_file_start_extends_right():
    ((s, e),) = pad_short([(int(0.05 * SR), int(0.35 * SR))], 10 * SR, SR, guard=0)
    assert (s, e) == (0, SR)


def test_padding_never_overlaps_neighbours():
    spans = [(0, int(2.0 * SR)), (int(2.1 * SR), int(2.3 * SR)), (int(2.4 * SR), 5 * SR)]
    out = pad_short(spans, 5 * SR, SR, guard=int(0.02 * SR))
    for a, b in itertools.pairwise(out):
        assert a[1] <= b[0]


# ---------- фильтр мусора ----------


def words(text, start=0.0, step=0.3):
    return [Word(t, start + i * step, start + (i + 1) * step) for i, t in enumerate(text.split())]


def test_punctuation_only_chunk_dropped():
    assert clean_chunk_words([Word("—", 0, 0.1)], 1.0, AsrConfig())[:2] == ([], "только знаки")


def test_implausibly_dense_text_dropped():
    ws = words("абвгдежзийклмнопрстуфхцчшщ " * 3)
    assert clean_chunk_words(ws, 1.5, AsrConfig())[1] == "слишком плотный текст"


def test_normal_speech_kept():
    ws = words("Ну, чтобы мы в это время всё равно занимались делом.")
    out, reason, removed = clean_chunk_words(ws, 4.6, AsrConfig())
    assert out == ws
    assert reason is None
    assert removed == 0


def test_repetition_loop_collapsed():
    ws = words("да " * 10 + "хорошо")
    out, removed = collapse_repeats(ws, max_repeats=6)
    assert [w.text for w in out] == ["да", "да", "да", "хорошо"]
    assert removed == 7


def test_natural_repetition_kept():
    ws = words("нет, нет, нет, нет")
    assert collapse_repeats(ws, 6) == (ws, 0)


# ---------- стерео ----------


def level(seconds, segments, frame=0.02):
    """Уровни в dB по кадрам: тишина -90, в segments — заданный уровень."""
    db = np.full(int(seconds / frame), -90.0)
    for s, e, v in segments:
        db[int(s / frame) : int(e / frame)] = v
    return db


def test_bleed_from_other_channel_is_dropped_and_overlap_kept():
    ch0 = level(5, [(0, 2, -10), (3, 4, -12)])
    ch1 = level(5, [(0, 2, -40), (3, 4, -11)])  # 0–2 с: в ch1 только эхо ch0; 3–4 с: оба говорят
    by_ch = [
        [Word("привет", 0.5, 1.0), Word("так", 3.2, 3.5)],
        [Word("привет", 0.5, 1.0), Word("подожди", 3.3, 3.8)],
    ]
    kept, dropped = filter_bleed(by_ch, [ch0, ch1], 0.02, bleed_db=6.0)
    assert dropped == 1
    assert [(w.text, w.speaker) for w in kept] == [("привет", "CH1"), ("так", "CH1"), ("подожди", "CH2")]


def dual_levels(pattern, frame_s=1.0, frame=0.02):
    """pattern: список (левый dB, правый dB) по секундам."""
    n = int(frame_s / frame)
    return [np.repeat([p[0] for p in pattern], n).astype(float), np.repeat([p[1] for p in pattern], n).astype(float)]


def test_call_layout_detects_alternating_channels():
    is_call, left, right = call_layout(dual_levels([(-10, -30), (-30, -12)] * 10))
    assert is_call
    assert left > 0.4
    assert right > 0.4


def test_identical_channels_are_not_a_call():
    assert not call_layout(dual_levels([(-10, -10), (-20, -21)] * 10))[0]


def test_one_sided_level_difference_is_not_a_call():
    # стереомикрофон ближе к одному краю: правый всегда громче
    assert not call_layout(dual_levels([(-25, -12), (-30, -20)] * 10))[0]


def test_too_little_speech_is_not_judged():
    assert call_layout(dual_levels([(-10, -40)], frame_s=0.5)) == (False, 0.0, 0.0)


def test_frame_db_levels():
    x = np.concatenate([np.zeros(SR // 2, np.float32), np.full(SR // 2, 0.1, np.float32)])
    db = frame_db(x, 0.02)
    assert db[0] < -100
    assert db[-1] == pytest.approx(-20.0, abs=0.1)


# ---------- экспорт ----------


def long_utterance():
    ws = [Word(f"слово{i}", i * 0.5, i * 0.5 + 0.4, "Анна") for i in range(40)]
    return Utterance("Анна", 0, 20, ws, [Aside("Борис", "угу", 3.1, 3.3)])


def test_srt_cues_split_by_time_and_length():
    cues = srt_cues([long_utterance()])
    assert len(cues) > 2
    for start, end, text in cues:
        assert end - start <= 7.0 + 0.5
        assert text.startswith("Анна: ")
        assert len(text) <= 84 + len("Анна: ")
    assert any("(Борис: угу)" in text for _, _, text in cues)


def test_srt_time_and_txt():
    assert srt_time(3723.456) == "01:02:03,456"
    u = Utterance("Анна", 65.2, 66, [Word("Привет.", 65.2, 66)])
    assert to_txt([u]) == "[00:01:05] Анна: Привет.\n"


# ---------- кэш и конфиг ----------


def test_source_key_depends_on_content_not_name(tmp_path):
    a, b, c = tmp_path / "a.m4a", tmp_path / "b.m4a", tmp_path / "c.m4a"
    a.write_bytes(b"x" * 5_000_000)
    b.write_bytes(b"x" * 5_000_000)
    c.write_bytes(b"x" * 4_999_999 + b"y")
    assert source_key(a) == source_key(b) != source_key(c)


def test_params_key_ignores_order():
    assert params_key(a=1, b=[1, 2]) == params_key(b=[1, 2], a=1) != params_key(a=2, b=[1, 2])


def test_preset_and_overrides():
    cfg = Config.from_preset("call", threshold=0.8, backchannels="drop")
    assert cfg.diarization.max_speakers == 2
    assert cfg.diarization.threshold == 0.8
    assert cfg.align.backchannels == "drop"
    assert Config.from_preset("auto").diarization.max_speakers is None  # пресеты не протекают друг в друга
    with pytest.raises(ValueError, match="Нет пресета"):
        Config.from_preset("podcast")
    with pytest.raises(ValueError, match="Неизвестный параметр"):
        Config.from_preset("auto", no_such_option=1)
    json.dumps(cfg.to_dict())


def test_call_with_different_channel_gains_is_still_a_call():
    # линия на 12 дБ тише микрофона: без нормировки правый никогда бы «не перевешивал»
    assert call_layout(dual_levels([(-10, -42), (-30, -24)] * 10))[0]


def test_bleed_filter_normalizes_channel_gain():
    ch0 = level(5, [(0, 2, -10), (3, 4, -12)])
    ch1 = level(5, [(0, 2, -52), (3, 4, -23)])  # тот же звонок, канал на 12 дБ тише
    by_ch = [[Word("так", 3.2, 3.5)], [Word("привет", 0.5, 1.0), Word("подожди", 3.3, 3.8)]]
    kept, dropped = filter_bleed(by_ch, [ch0, ch1], 0.02, bleed_db=6.0)
    assert dropped == 1
    assert {w.text for w in kept} == {"так", "подожди"}


def test_source_key_sees_change_in_the_middle(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    data = bytearray(b"x" * 3_000_000)
    a.write_bytes(bytes(data))
    data[1_500_000] = ord("y")
    b.write_bytes(bytes(data))
    assert source_key(a) != source_key(b)
    # выборочный режим (большие файлы): изменение внутри выбранного блока тоже видно
    c = tmp_path / "c.wav"
    data[1_500_000] = ord("x")
    data[10] = ord("z")
    c.write_bytes(bytes(data))
    assert source_key(a, full_limit=1024) != source_key(c, full_limit=1024)
    assert source_key(a, full_limit=1024) == source_key(a, full_limit=1024)


def test_raw_chunks_roundtrip_and_filters_after_cache():
    from gigaamx.asr import RawChunk, finalize

    chunks = [RawChunk(0.0, 2.0, words("Добрый день, коллеги.")), RawChunk(3.0, 3.5, [Word("—", 3.1, 3.1)])]
    restored = [RawChunk.from_json(json.loads(json.dumps(c.to_json()))) for c in chunks]
    out, stats = finalize(restored, AsrConfig())
    assert [w.text for w in out] == ["Добрый", "день,", "коллеги."]
    assert stats.dropped == {"только знаки": 1}


def test_cli_rejects_bad_speaker_bounds_early():
    from gigaamx.cli import build_config, parse_args

    with pytest.raises(ValueError, match="не меньше 1"):
        build_config(parse_args(["x.m4a", "-n", "0"]))
    with pytest.raises(ValueError, match="больше максимума"):
        build_config(parse_args(["x.m4a", "-p", "call", "--min-speakers", "3"]))
    assert build_config(parse_args(["x.m4a", "-p", "call", "-n", "3"])).diarization.num_speakers == 3
