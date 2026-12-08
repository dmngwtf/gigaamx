"""Общие подделки для тестов: pyannote и GigaAM заменены, остальной пайплайн настоящий."""

import wave
from typing import ClassVar

import numpy as np
import pytest

import gigaamx.diarize as diarize
import gigaamx.pipeline as pipeline
from gigaamx.asr import AsrStats, RawChunk
from gigaamx.types import Turn as T
from gigaamx.types import Word

SR = 16000


@pytest.fixture(autouse=True)
def _own_data_dir(tmp_path, monkeypatch):
    """Голосовые профили и прочие данные пользователя тесты не трогают."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))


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


def _fake_features():
    """Окна по 1 с: 0–6 с звучит голос A, 6,5–9,5 с — голос B (как в DIAR)."""
    seg = np.zeros((10, 10, 3), dtype=np.float32)
    emb = np.full((10, 3, 3), np.nan, dtype=np.float32)
    for c in range(10):
        if c < 6:
            seg[c, :, 0], emb[c, 0] = 1, unit(1, 0, 0)
        elif c >= 7 or c == 6:
            seg[c, 5:, 1], emb[c, 1] = 1, unit(0, 1, 0)
    return seg, emb


class FakeFeatures:
    device = "cpu"
    seg, emb = _fake_features()
    seg_window = (0.0, 1.0, 1.0)

    def save(self, path):
        path.write_bytes(b"fake")


class FakeGigaAM:
    calls: ClassVar[dict] = {}

    def __init__(self, cfg, models_dir):
        pass

    def transcribe(self, audio, progress=None):
        FakeGigaAM.calls["asr"] += 1
        if progress:
            progress.update("распознавание", 1, 1)
        return CHUNKS, AsrStats(chunks=2, longest_chunk=6.0)

    def close(self):
        pass


@pytest.fixture
def fake_models(monkeypatch, tmp_path):
    calls = {"features": 0, "asr": 0}

    def compute_features(audio, models_dir, device="mps", progress=None):
        calls["features"] += 1
        return FakeFeatures()

    monkeypatch.setattr(diarize, "compute_features", compute_features)
    monkeypatch.setattr(diarize, "cluster", lambda features, cfg: DIAR)
    monkeypatch.setattr(diarize, "features_key_params", lambda models_dir: {"fake": 1})
    monkeypatch.setattr(diarize.DiarFeatures, "load", classmethod(lambda cls, path: FakeFeatures()))
    monkeypatch.setattr(pipeline, "GigaAM", FakeGigaAM)
    FakeGigaAM.calls = calls
    return write_wav(tmp_path / "встреча.wav"), calls


def write_wav(path, seconds=10, seed=0):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.random.default_rng(seed).standard_normal(seconds * SR) * 3000).astype("<i2").tobytes())
    return path
