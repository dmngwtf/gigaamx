"""Детерминированный аудиовход: любой формат → 16 кГц PCM WAV через ffmpeg.

Декодирование в PCM с фиксированной частотой убирает дрейф таймкодов VBR-форматов: pyannote и GigaAM
читают один и тот же массив отсчётов.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 16000
AUDIO_VERSION = 2  # меняется вместе с параметрами декодирования: сбрасывает кэш стадий


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Не найден {name}. Установите: brew install ffmpeg")
    return path


def probe_channels(src: Path) -> int:
    out = subprocess.run(
        [
            _tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels",
            "-of",
            "csv=p=0",
            str(src),
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"В файле нет аудиодорожки или он повреждён: {src}\n{out.stderr.strip()}")
    return int(out.stdout.strip().split(",")[0])


def decode(src: Path, dst: Path, channels: int = 1) -> Path:
    """Первая аудиодорожка → WAV 16 кГц, s16le, mono (или stereo). Запись атомарная."""
    tmp = dst.with_name(dst.name + ".part")
    cmd = [
        _tool("ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-vn",
        # таймлайн по меткам контейнера: тишина вместо сдвинутого начала, без дрейфа VBR
        "-af",
        "aresample=async=1:first_pts=0",
        "-ac",
        str(channels),
        "-ar",
        str(SR),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(tmp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg не смог декодировать {src}:\n{res.stderr.strip()[-800:]}")
    tmp.replace(dst)
    return dst


def read_wav(path: Path) -> np.ndarray:
    """float32 в [-1, 1]: форма (n,) для моно, (n, каналы) для многоканального."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != SR:
            raise ValueError(f"Ожидался WAV 16 кГц s16le: {path}")
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    x = data.astype(np.float32) / 32768.0
    return x.reshape(-1, ch) if ch > 1 else x


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))


def frame_db(x: np.ndarray, frame: float = 0.02, sr: int = SR) -> np.ndarray:
    """Уровень в dBFS по кадрам длиной frame секунд."""
    hop = max(1, int(sr * frame))
    n = len(x) // hop
    if n == 0:
        return np.full(1, rms_db(x))
    frames = x[: n * hop].reshape(n, hop).astype(np.float64)
    return 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)
