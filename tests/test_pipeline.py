"""Оркестрация Transcriber с подменёнными моделями: все фазы, кэш, имена, отчёт, экспорт."""

import json
import wave

import numpy as np
import pytest

import gigaamx.diarize as diarize
import gigaamx.pipeline as pipeline
from gigaamx import Config, Transcriber
from gigaamx.asr import AsrStats, RawChunk
from gigaamx.types import Turn as T
from gigaamx.types import Word

SR = 16000


def unit(*xs):
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


DIAR = diarize.Diarization(
    # A говорит, фантом P — обрывок голоса A, B отвечает
    turns=[T(0, 4, "SPEAKER_00"), T(4, 4.5, "SPEAKER_02"), T(4.5, 6, "SPEAKER_00"), T(6.5, 9.5, "SPEAKER_01")],
    exclusive=[T(0, 4, "SPEAKER_00"), T(4, 4.5, "SPEAKER_02"), T(4.5, 6, "SPEAKER_00"), T(6.5, 9.5, "SPEAKER_01")],
    centroids={"SPEAKER_00": unit(1, 0, 0), "SPEAKER_01": unit(0, 1, 0), "SPEAKER_02": unit(0.9, 0, 0.44)},
    n_embeddings={"SPEAKER_00": 40, "SPEAKER_01": 30, "SPEAKER_02": 5},
)
CHUNKS = [
    RawChunk(
        0.0,
        6.0,
        [
            Word(t, 0.5 * i, 0.5 * i + 0.4)
            for i, t in enumerate(["Мы", "закончили", "отчёт", "и", "сегодня", "отправим", "его", "клиенту."])
        ],
    ),
    RawChunk(6.5, 9.5, [Word("Отлично,", 6.6, 7.0), Word("спасибо.", 7.1, 7.6)]),
]


class FakeFeatures:
    device = "cpu"

    def save(self, path):
        path.write_bytes(b"fake")


class FakeGigaAM:
    runs = 0

    def __init__(self, cfg, models_dir):
        pass

    def transcribe(self, audio, progress=None):
        FakeGigaAM.runs += 1
        return CHUNKS, AsrStats(chunks=2, longest_chunk=6.0)

    def close(self):
        pass


@pytest.fixture
def fake_models(monkeypatch, tmp_path):
    calls = {"features": 0}

    def compute_features(audio, models_dir, device="mps", progress=None):
        calls["features"] += 1
        return FakeFeatures()

    monkeypatch.setattr(diarize, "compute_features", compute_features)
    monkeypatch.setattr(diarize, "cluster", lambda features, cfg: DIAR)
    monkeypatch.setattr(diarize, "features_key_params", lambda models_dir: {"fake": 1})
    monkeypatch.setattr(diarize.DiarFeatures, "load", classmethod(lambda cls, path: FakeFeatures()))
    monkeypatch.setattr(pipeline, "GigaAM", FakeGigaAM)
    FakeGigaAM.runs = 0

    src = tmp_path / "встреча.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.random.default_rng(0).standard_normal(10 * SR) * 3000).astype("<i2").tobytes())
    return src, calls


def run(src, tmp_path, **overrides):
    cfg = Config.from_preset("auto", **overrides)
    cfg.cache_dir = tmp_path / "cache"
    return Transcriber(cfg).run(src)


def test_all_phases_cache_and_names(fake_models, tmp_path):
    src, calls = fake_models
    first = run(src, tmp_path)
    assert [p.name for p in first.report.phases] == [
        "Подготовка",
        "Диаризация",
        "Очистка",
        "Распознавание",
        "Выравнивание",
    ]
    assert (first.report.speakers_raw, first.report.speakers_final) == (3, 2)
    assert first.report.merges[0]["method"] == "голос"
    assert first.report.merges[0]["target"] == "Спикер 1"
    assert [u.speaker for u in first.utterances] == ["Спикер 1", "Спикер 2"]
    assert {w.speaker for w in first.words} == {"Спикер 1", "Спикер 2"}
    assert {t.speaker for t in first.turns} <= {"Спикер 1", "Спикер 2"}

    second = run(src, tmp_path, names=["Анна", "Борис"])
    assert calls["features"] == 1
    assert FakeGigaAM.runs == 1
    assert all(p.cached for p in second.report.phases if p.name in ("Подготовка", "Диаризация", "Распознавание"))
    assert [u.speaker for u in second.utterances] == ["Анна", "Борис"]
    assert [u.text for u in second.utterances] == [u.text for u in first.utterances]


def test_fixed_speaker_count_disables_phantom_merge(fake_models, tmp_path):
    src, _ = fake_models
    result = run(src, tmp_path, num_speakers=3)
    assert result.report.merges == []
    assert result.report.speakers_raw == 3


def test_export_writes_all_formats(fake_models, tmp_path):
    src, _ = fake_models
    result = run(src, tmp_path)
    paths = result.export(tmp_path / "out", formats=["txt", "md", "json", "srt"])
    assert [p.suffix for p in paths] == [".txt", ".md", ".json", ".srt"]
    data = json.loads(paths[2].read_text(encoding="utf-8"))
    assert data["speakers"] == ["Спикер 1", "Спикер 2"]
    assert data["report"]["merges"][0]["source"] == "SPEAKER_02"
    assert paths[0].read_text(encoding="utf-8").startswith("[00:00:00] Спикер 1: Мы закончили отчёт")


def test_empty_audio_returns_empty_result(tmp_path, monkeypatch):
    src = tmp_path / "пусто.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"")
    result = run(src, tmp_path)
    assert result.utterances == []
    assert "В записи нет звука" in result.report.notes
