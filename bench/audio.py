"""Звук для эталона: декодирование, энергетический VAD, запись WAV."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 16000


def decode_bytes(data: bytes, channels: int = 1) -> np.ndarray:
    """Любой формат (mp3, ogg…) из памяти → float32 16 кГц; (n,) или (n, каналы)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Нужен ffmpeg")
    res = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", str(channels), "-ar", str(SR), "-f", "s16le", "-"],
        input=data,
        capture_output=True,
        check=True,
    )
    x = np.frombuffer(res.stdout, dtype="<i2").astype(np.float32) / 32768.0
    return x.reshape(-1, channels) if channels > 1 else x


def decode_file(path: Path, channels: int = 1) -> np.ndarray:
    return decode_bytes(Path(path).read_bytes(), channels)


def write_wav(path: Path, x: np.ndarray) -> None:
    x = np.asarray(x, dtype=np.float32)
    ch = 1 if x.ndim == 1 else x.shape[1]
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2")
    tmp = Path(path).with_name(Path(path).name + ".part")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    tmp.replace(path)


def frame_db(x: np.ndarray, frame: float = 0.01) -> np.ndarray:
    hop = int(SR * frame)
    n = len(x) // hop
    if n == 0:
        return np.full(1, -120.0)
    f = x[: n * hop].reshape(n, hop).astype(np.float64)
    return 20 * np.log10(np.sqrt(np.mean(f**2, axis=1)) + 1e-9)


def activity(
    x: np.ndarray,
    frame: float = 0.01,
    rel_peak_db: float = 40.0,
    above_floor_db: float = 10.0,
    min_gap: float = 0.25,
    min_dur: float = 0.08,
    pad: float = 0.03,
) -> list[tuple[float, float]]:
    """Участки речи одного диктора без посторонних голосов: кадры громче max(пик − rel_peak_db,
    шумовой пол + above_floor_db); паузы короче min_gap склеиваются."""
    db = frame_db(x, frame)
    if db.size == 0:
        return []
    peak = float(np.percentile(db, 99))
    floor = float(np.percentile(db, 10))
    thr = max(peak - rel_peak_db, floor + above_floor_db)
    on = db > thr
    segs: list[list[float]] = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            s, e = i * frame, j * frame
            if segs and s - segs[-1][1] < min_gap:
                segs[-1][1] = e
            else:
                segs.append([s, e])
            i = j
        else:
            i += 1
    dur = len(x) / SR
    return [(max(0.0, s - pad), min(dur, e + pad)) for s, e in segs if e - s >= min_dur]


def snr_db(x: np.ndarray) -> float:
    db = frame_db(x)
    return float(np.percentile(db, 95) - np.percentile(db, 10))
