"""Золотой тест: разрезанная диаризация (признаки → кэш → кластеризация) против штатного
SpeakerDiarization.apply. Нужны модели и запись: GIGAAMX_GOLDEN=путь/к/записи (≈30 с работы)."""

import os
from pathlib import Path

import numpy as np
import pytest

AUDIO = os.environ.get("GIGAAMX_GOLDEN")
pytestmark = pytest.mark.skipif(not AUDIO, reason="задайте GIGAAMX_GOLDEN=путь к записи")


def test_split_pipeline_matches_stock_apply(tmp_path):
    import torch

    from gigaamx.audio import SR, decode, read_wav
    from gigaamx.config import DiarizationConfig, default_models_dir
    from gigaamx.diarize import DiarFeatures, _load_pipeline, cluster, compute_features

    wav = decode(Path(AUDIO), tmp_path / "a.wav", 1)
    audio = read_wav(wav)[: 60 * SR]
    features = compute_features(audio, default_models_dir(), "cpu")
    features.save(tmp_path / "f.npz")
    features = DiarFeatures.load(tmp_path / "f.npz")  # через кэш на диске

    pipeline = _load_pipeline(default_models_dir(), "cpu")
    file = {"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": SR}
    for kwargs in ({}, {"num_speakers": 2}):
        stock = pipeline(file, **kwargs)
        ours = cluster(features, DiarizationConfig(**kwargs))
        ref = [
            (round(s.start, 4), round(s.end, 4), k)
            for s, _, k in stock.speaker_diarization.itertracks(yield_label=True)
        ]
        ref_x = [
            (round(s.start, 4), round(s.end, 4), k)
            for s, _, k in stock.exclusive_speaker_diarization.itertracks(yield_label=True)
        ]
        assert sorted((round(t.start, 4), round(t.end, 4), t.speaker) for t in ours.turns) == sorted(ref)
        assert sorted((round(t.start, 4), round(t.end, 4), t.speaker) for t in ours.exclusive) == sorted(ref_x)
        labels = stock.speaker_diarization.labels()
        assert np.allclose(np.array([ours.centroids[k] for k in labels]), stock.speaker_embeddings)
