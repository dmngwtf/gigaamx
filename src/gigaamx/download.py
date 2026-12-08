"""gigaamx-download: веса GigaAM (MLX), VAD и pyannote 3.1 в каталог моделей.

Пакет работает офлайн (HF_HUB_OFFLINE=1). Загрузчик снимает этот режим только на время скачивания.
Закрытые модели pyannote требуют токен Hugging Face и принятых условий на странице модели.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .asr import HF_REPOS, MODEL_DIRS
from .config import default_models_dir

TOKEN_HELP = (
    "Токен: https://huggingface.co/settings/tokens → Create new token, тип Read "
    "(для fine-grained включите «Read access to contents of all public gated repos you can access»).\n"
    "  Передать: hf auth login   или   HF_TOKEN=hf_… gigaamx-download"
)


@dataclass(frozen=True)
class Asset:
    repo: str
    subdir: str
    files: tuple[str, ...]  # обязательные: по ним видно, что модель уже скачана
    optional: tuple[str, ...] = ()
    gated: bool = False
    size_mb: int = 1  # примерный объём: для полосы прогресса в окне


PYANNOTE = (
    Asset("pyannote/speaker-diarization-3.1", "pyannote/speaker-diarization-3.1", ("config.yaml",), gated=True),
    Asset(
        "pyannote/segmentation-3.0",
        "pyannote/segmentation-3.0",
        ("config.yaml", "pytorch_model.bin"),
        ("LICENSE",),
        gated=True,
        size_mb=6,
    ),
    Asset(
        "pyannote/wespeaker-voxceleb-resnet34-LM",
        "pyannote/wespeaker-voxceleb-resnet34-LM",
        ("config.yaml", "pytorch_model.bin"),
        size_mb=27,
    ),
)
VAD = Asset("aystream/GigaAM-VAD-mlx", "gigaam-vad-mlx", ("config.json", "weights.safetensors"), size_mb=5)
ASR_SIZE_MB = {"v3_rnnt": 890, "v3_ctc": 884, "v4_rnnt": 476, "v4_ctc": 470}


def asr_asset(model: str) -> Asset:
    files = ("config.json", "weights.safetensors")
    # у v4 CTC словарь символов лежит в config.json, у остальных — SentencePiece
    optional = ("tokenizer.model",)
    if model != "v4_ctc":
        files, optional = (*files, "tokenizer.model"), ()
    return Asset(HF_REPOS[model], MODEL_DIRS[model], files, optional, size_mb=ASR_SIZE_MB[model])


def assets_for(models: list[str]) -> list[Asset]:
    return [*PYANNOTE, VAD, *(asr_asset(m) for m in models)]


def is_complete(asset: Asset, models_dir: Path) -> bool:
    return all((models_dir / asset.subdir / f).is_file() for f in asset.files)


@contextmanager
def online():
    """Временно снимает офлайн-режим huggingface_hub (флаг читается при каждом запросе)."""
    old_env = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import constants

    old = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = False
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = old
        if old_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old_env


def _status(error: Exception) -> int | None:
    return getattr(getattr(error, "response", None), "status_code", None)


def is_gated_denial(asset: Asset, error: Exception) -> bool:
    from huggingface_hub.errors import GatedRepoError

    return isinstance(error, GatedRepoError) or (asset.gated and _status(error) in (401, 403))


def explain_error(asset: Asset, error: Exception, has_token: bool) -> str:
    """Что сделать пользователю, чтобы скачивание прошло. Как передать токен, download_models пишет один раз."""
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    url = f"https://huggingface.co/{asset.repo}"
    status = _status(error)
    # с токеном 401 значит «токен не принят» (Hugging Face считает запрос анонимным), 403 — условия не приняты
    if has_token and status == 401:
        return f"{asset.repo}: токен не принят (истёк или опечатка).\n  {TOKEN_HELP}"
    if is_gated_denial(asset, error):
        if not has_token:
            return f"{asset.repo}: закрытая модель. Примите условия: {url} → «Agree and access repository»."
        return (
            f"{asset.repo}: доступ закрыт. Откройте {url} под тем же аккаунтом, что и токен, "
            "и нажмите «Agree and access repository» (одобряется сразу), затем повторите."
        )
    if status == 401:
        return f"{asset.repo}: токен не принят (истёк или опечатка).\n  {TOKEN_HELP}"
    if isinstance(error, RepositoryNotFoundError):
        return f"{asset.repo}: репозиторий не найден ({url})."
    if isinstance(error, HfHubHTTPError):
        return f"{asset.repo}: ошибка Hugging Face {status or ''}: {str(error)[:200]}"
    return f"{asset.repo}: не удалось скачать ({type(error).__name__}: {str(error)[:200]}). Проверьте сеть."


def download_models(
    models_dir: Path, models: list[str], log=print, token: str | None = None, on_asset=None
) -> list[str]:
    """Скачивает недостающие веса. Возвращает список проблем (пустой — всё на месте).

    token — токен Hugging Face только на этот вызов (окно приложения), иначе берётся сохранённый.
    on_asset(asset) вызывается перед скачиванием каждой модели.
    """
    from huggingface_hub import get_token, snapshot_download

    models_dir = Path(models_dir).expanduser()
    models_dir.mkdir(parents=True, exist_ok=True)
    problems = []
    need_token = False
    with online():
        token = token or None
        has_token = token is not None or get_token() is not None
        for asset in assets_for(models):
            target = models_dir / asset.subdir
            if is_complete(asset, models_dir):
                log(f"✓ {asset.repo}: уже есть")
                continue
            log(f"↓ {asset.repo} → {target}")
            if on_asset:
                on_asset(asset)
            try:
                kwargs = {"token": token} if token else {}
                snapshot_download(
                    asset.repo, local_dir=target, allow_patterns=[*asset.files, *asset.optional], **kwargs
                )
            except Exception as e:
                problems.append(explain_error(asset, e, has_token))
                need_token |= not has_token and is_gated_denial(asset, e)
                continue
            if not is_complete(asset, models_dir):
                problems.append(f"{asset.repo}: после скачивания нет файлов {', '.join(asset.files)}")
    if need_token:
        problems.append(f"Затем нужен токен Hugging Face.\n  {TOKEN_HELP}")
    return problems


def missing_models(models_dir: Path, models: list[str]) -> list[str]:
    return [a.repo for a in assets_for(models) if not is_complete(a, Path(models_dir))]


def run(models_dir: Path, models: list[str]) -> int:
    print(f"Каталог моделей: {models_dir}")
    problems = download_models(models_dir, models)
    if problems:
        print("\nНе всё скачалось:", file=sys.stderr)
        for p in problems:
            print(f"! {p}", file=sys.stderr)
        return 1
    print("Готово: модели на месте, дальше всё работает без сети.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gigaamx-download", description="Скачать веса GigaAM (MLX), VAD и pyannote 3.1.")
    ap.add_argument(
        "--model",
        action="append",
        choices=list(MODEL_DIRS),
        help="какую GigaAM скачать (можно несколько раз), по умолчанию v3_rnnt",
    )
    ap.add_argument("--models-dir", type=Path, help=f"куда класть (по умолчанию {default_models_dir()})")
    args = ap.parse_args(argv)
    return run(args.models_dir or default_models_dir(), args.model or ["v3_rnnt"])


if __name__ == "__main__":
    sys.exit(main())
