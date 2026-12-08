"""Загрузчик моделей и поиск каталога моделей — без сети (snapshot_download подменён)."""

import os

import huggingface_hub
import pytest
from httpx2 import Request, Response
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

import gigaamx.config as config
import gigaamx.download as dl


def http_error(cls, status):
    return cls("boom", response=Response(status, request=Request("GET", "https://huggingface.co/x")))


@pytest.fixture
def fake_hub(monkeypatch):
    """snapshot_download пишет обязательные файлы; закрытые репо падают с 403 из списка gated_fail."""
    state = {"calls": [], "gated_fail": set(), "token": "hf_test", "offline_seen": []}

    def snapshot_download(repo, local_dir, allow_patterns):
        from huggingface_hub import constants

        state["offline_seen"].append(constants.HF_HUB_OFFLINE)
        state["calls"].append(repo)
        if repo in state["gated_fail"]:
            raise http_error(GatedRepoError, 403)
        for name in allow_patterns:
            if name not in ("LICENSE", "tokenizer.model") or not repo.endswith("v4-e2e-ctc-mlx"):
                (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
                (local_dir / name).write_text("x")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: state["token"])
    return state


def test_downloads_everything_into_expected_layout(fake_hub, tmp_path):
    problems = dl.download_models(tmp_path, ["v3_rnnt", "v4_ctc"], log=lambda *_: None)
    assert problems == []
    assert (tmp_path / "pyannote/segmentation-3.0/pytorch_model.bin").is_file()
    assert (tmp_path / "pyannote/speaker-diarization-3.1/config.yaml").is_file()
    assert (tmp_path / "gigaam-v3-e2e-rnnt-mlx/tokenizer.model").is_file()
    assert (tmp_path / "gigaam-v4-e2e-ctc-mlx/weights.safetensors").is_file()  # без tokenizer.model — так и должно быть
    assert dl.missing_models(tmp_path, ["v3_rnnt", "v4_ctc"]) == []
    assert all(flag is False for flag in fake_hub["offline_seen"])  # офлайн-режим снят на время скачивания


def test_second_run_skips_complete_models(fake_hub, tmp_path):
    dl.download_models(tmp_path, ["v3_rnnt"], log=lambda *_: None)
    first = len(fake_hub["calls"])
    dl.download_models(tmp_path, ["v3_rnnt"], log=lambda *_: None)
    assert len(fake_hub["calls"]) == first


def test_gated_repo_gives_agree_link_and_other_models_still_download(fake_hub, tmp_path):
    fake_hub["gated_fail"] = {"pyannote/segmentation-3.0"}
    problems = dl.download_models(tmp_path, ["v3_rnnt"], log=lambda *_: None)
    assert len(problems) == 1
    assert "https://huggingface.co/pyannote/segmentation-3.0" in problems[0]
    assert "Agree and access repository" in problems[0]
    assert (tmp_path / "gigaam-v3-e2e-rnnt-mlx/weights.safetensors").is_file()


def test_gated_repos_without_token_list_agree_links_and_explain_token_once(fake_hub, tmp_path):
    fake_hub["token"] = None
    fake_hub["gated_fail"] = {"pyannote/speaker-diarization-3.1", "pyannote/segmentation-3.0"}
    problems = dl.download_models(tmp_path, ["v3_rnnt"], log=lambda *_: None)
    text = "\n".join(problems)
    assert "https://huggingface.co/pyannote/speaker-diarization-3.1" in text
    assert "https://huggingface.co/pyannote/segmentation-3.0" in text
    assert text.count("huggingface.co/settings/tokens") == 1
    assert "HF_TOKEN" in problems[-1]
    assert "hf auth login" in problems[-1]


def test_rejected_token_on_open_repo():
    msg = dl.explain_error(dl.VAD, http_error(HfHubHTTPError, 401), has_token=True)
    assert "токен не принят" in msg


def test_online_restores_offline_flag(monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with dl.online():
        assert constants.HF_HUB_OFFLINE is False
        assert os.environ["HF_HUB_OFFLINE"] == "0"
    assert constants.HF_HUB_OFFLINE is True
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_models_dir_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv("GIGAAMX_MODELS", str(tmp_path / "custom"))
    assert config.default_models_dir() == tmp_path / "custom"

    monkeypatch.delenv("GIGAAMX_MODELS")
    clone = tmp_path / "clone"
    (clone / "src/gigaamx").mkdir(parents=True)
    monkeypatch.setattr(config, "__file__", str(clone / "src/gigaamx/config.py"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    assert config.default_models_dir() == tmp_path / "share/gigaamx/models"  # клон без models/

    (clone / "models").mkdir()
    assert config.default_models_dir() == clone / "models"


def test_cli_download_flag_without_audio(monkeypatch, tmp_path):
    from gigaamx import cli

    calls = []
    monkeypatch.setattr(dl, "run", lambda models_dir, models: calls.append((models_dir, models)) or 0)
    monkeypatch.setenv("GIGAAMX_MODELS", str(tmp_path))
    assert cli.main(["--download-models", "--model", "v4_rnnt"]) == 0
    assert calls == [(tmp_path, ["v4_rnnt"])]
    with pytest.raises(SystemExit, match="Укажите файл"):
        cli.main([])
