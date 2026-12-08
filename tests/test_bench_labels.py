import json

import pytest

from bench.build import private_recordings
from bench.formats import read_ref, read_rttm
from bench.labels import add_recording, turns_from_utterances

EXPORT = {
    "labeling": "manual-corrected",
    "edits": [{"op": "move", "start": 2.0, "end": 2.6, "to": "SPEAKER_01"}],
    "utterances": [
        {
            "speaker": "Анна",
            "start": 0.0,
            "end": 1.6,
            "text": "Добрый день, Борис.",
            "words": [
                {"text": "Добрый", "start": 0.0, "end": 0.4},
                {"text": "день,", "start": 0.45, "end": 0.8},
                {"text": "Борис.", "start": 0.9, "end": 1.6},
            ],
            "asides": [{"speaker": "Борис Петров", "text": "угу", "start": 1.0, "end": 1.2}],
        },
        {
            "speaker": "Борис Петров",
            "start": 2.0,
            "end": 2.6,
            "text": "Здравствуйте.",
            "words": [{"text": "Здравствуйте.", "start": 2.0, "end": 2.6}],
        },
    ],
}


def test_turns_follow_words_and_keep_asides():
    turns = turns_from_utterances(EXPORT["utterances"])
    assert turns == [(0.0, 1.6, "Анна"), (1.0, 1.2, "Борис_Петров"), (2.0, 2.6, "Борис_Петров")]


def test_add_recording_lands_in_private_set(tmp_path, monkeypatch):
    src = tmp_path / "Встреча с Борисом.m4a"
    src.write_bytes(b"\x00" * 64)
    export = tmp_path / "t.json"
    export.write_text(json.dumps(EXPORT, ensure_ascii=False), encoding="utf-8")
    private = tmp_path / "private"
    monkeypatch.setenv("GIGAAMX_BENCH_PRIVATE", str(private))

    rttm = add_recording(export, src, split="dev")

    assert "Борис" not in rttm.name  # имя файла записи наружу не попадает
    (rec,) = private_recordings()
    assert (rec.split, rec.labeling, rec.private) == ("dev", "manual-corrected", True)
    assert rec.n_speakers == 2
    assert len(read_rttm(rttm)) == 3
    kinds = [s.kind for s in read_ref(rttm.with_suffix(".ref.json"))]
    assert kinds.count("backchannel") == 1


def test_unedited_transcript_needs_checked(tmp_path, monkeypatch):
    src = tmp_path / "a.wav"
    src.write_bytes(b"\x00" * 64)
    export = tmp_path / "t.json"
    export.write_text(json.dumps({**EXPORT, "labeling": "system", "edits": []}), encoding="utf-8")
    monkeypatch.setenv("GIGAAMX_BENCH_PRIVATE", str(tmp_path / "p"))
    with pytest.raises(SystemExit):
        add_recording(export, src)
    assert add_recording(export, src, checked=True).exists()
