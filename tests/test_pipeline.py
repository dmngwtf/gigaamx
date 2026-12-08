"""Оркестрация Transcriber с подменёнными моделями: все фазы, кэш, имена, отчёт, экспорт."""

import json
import wave

import pytest

from gigaamx import Config, Transcriber

SR = 16000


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
    assert calls["asr"] == 1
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


def test_rerun_from_cache_key_without_source(fake_models, tmp_path):
    """История пересчитывает запись по ключу кэша, даже если исходник удалили или переместили."""
    src, calls = fake_models
    first = run(src, tmp_path)
    assert first.cache_key
    src.unlink()
    cfg = Config.from_preset("auto", num_speakers=2)
    cfg.cache_dir = tmp_path / "cache"
    again = Transcriber(cfg).run(src, key=first.cache_key)
    assert (calls["features"], calls["asr"]) == (1, 1)
    assert again.cache_key == first.cache_key
    assert [u.text for u in again.utterances] == [u.text for u in first.utterances]
    with pytest.raises(FileNotFoundError):
        Transcriber(cfg).run(src, key="нет-такого-ключа")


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
