"""Локальная расшифровка русской речи по говорящим: GigaAM (MLX) + pyannote speaker-diarization-3.1.

from gigaamx import Config, Transcriber
result = Transcriber(Config.from_preset("meeting", num_speakers=3)).run("встреча.m4a")
result.export(formats=["md", "json"])
"""

import os

# До первого импорта torch / huggingface_hub / pyannote: фолбек неподдержанных MPS-операций на CPU,
# работа строго с локальными моделями и без телеметрии pyannote.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

from importlib.metadata import PackageNotFoundError, version

from .config import PRESETS, Config
from .pipeline import Result, Transcriber

try:
    __version__ = version("gigaamx")
except PackageNotFoundError:  # запуск из исходников без установки
    __version__ = "0+unknown"

__all__ = ["PRESETS", "Config", "Result", "Transcriber", "__version__"]
