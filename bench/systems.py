"""Системы, которые сравнивает эталон: gigaamx, голая базовая линия и варианты с выключенными шагами.

Каждая система — функция (запись, кэш) → Output: разметка для DER и слова с говорящими для cpWER.
Все варианты gigaamx пересчитываются из одного кэша (признаки pyannote и слова GigaAM считаются один раз).
"""

from __future__ import annotations

import bisect
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from gigaamx import Config, Transcriber


class Unsupported(Exception):
    """Система не берёт эту запись (например, слишком длинную). В результатах она отмечается как пропуск."""


@dataclass
class Output:
    turns: list[tuple[float, float, str]]  # для DER
    words: list[tuple[float, float, str, str]]  # (start, end, speaker, text) для cpWER
    n_speakers: int
    seconds: float = 0.0
    asides: list[tuple[float, float, str]] = field(default_factory=list)  # реакции, свёрнутые во вставки
    extra: dict = field(default_factory=dict)
    result: object = None  # Result gigaamx, если система — gigaamx


def _config(cache_dir: Path, **overrides) -> Config:
    cfg = Config.from_preset(overrides.pop("preset", "auto"), **overrides)
    cfg.cache_dir = cache_dir
    return cfg


def run_gigaamx(wav: Path, cache_dir: Path, **overrides) -> Output:
    t0 = time.perf_counter()
    res = Transcriber(_config(cache_dir, **overrides)).run(wav)
    sec = time.perf_counter() - t0
    words = [(w.start, w.end, w.speaker, w.text) for w in res.words]
    asides = [(a.start, a.end, a.speaker) for u in res.utterances for a in u.asides]
    return Output(
        turns=[(t.start, t.end, t.speaker) for t in res.turns],
        words=words,
        n_speakers=res.report.speakers_final,
        seconds=sec,
        asides=asides,
        extra={"overlap_turns": [(t.start, t.end, t.speaker) for t in res.overlap_turns]},
        result=res,
    )


def assign_by_overlap(words, turns) -> list[str]:
    """Как assign_word_speakers в WhisperX: говорящий с наибольшим перекрытием со словом
    (разметка с наложениями); слова вне реплик — ближайшему говорящему (fill_nearest)."""
    turns = sorted(turns)
    starts = [t[0] for t in turns]
    out = []
    for w in words:
        a, b = w.start, w.end
        j = bisect.bisect_left(starts, b)
        ov: dict[str, float] = {}
        k = j - 1
        while k >= 0 and k > j - 200:
            s, e, spk = turns[k]
            if e > a:
                ov[spk] = ov.get(spk, 0.0) + min(b, e) - max(a, s)
            k -= 1
        best = max(ov, key=ov.get) if ov and max(ov.values()) > 0 else None
        if best is None and turns:
            mid = (a + b) / 2
            best = min(turns, key=lambda t: max(t[0] - mid, mid - t[1], 0.0))[2]
        out.append(best)
    return out


def run_naive(wav: Path, cache_dir: Path) -> Output:
    """pyannote 3.1 как есть + слова GigaAM по перекрытию — то, что делает большинство обёрток."""
    t0 = time.perf_counter()
    res = Transcriber(_config(cache_dir)).run(wav)
    raw = [(t.start, t.end, t.speaker) for t in res.raw_turns]
    spk = assign_by_overlap(res.words, raw)
    sec = time.perf_counter() - t0
    words = [(w.start, w.end, s, w.text) for w, s in zip(res.words, spk, strict=True)]
    return Output(turns=raw, words=words, n_speakers=len({s for s in spk if s}), seconds=sec)


def gigastt_binary() -> str | None:
    """gigastt из PATH или из каталога инструментов эталона (релиз с GitHub, sha256 сверен)."""
    import os

    from .sources import data_dir

    env = os.environ.get("GIGASTT_BIN")
    if env:
        return env
    found = sorted((data_dir() / "tools").glob("gigastt-*/x/gigastt"))
    return str(found[-1]) if found else shutil.which("gigastt")


class _Gigastt:
    """Локальный сервер gigastt: в релизе 2.23.0 говорящих выдаёт только POST /v1/transcribe?diarization=true."""

    proc = None
    port = 0

    @classmethod
    def url(cls) -> str:
        import atexit
        import json
        import socket
        import urllib.request

        if cls.proc is None:
            binary = Path(gigastt_binary())
            models = binary.parent.parent / "models"
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                cls.port = s.getsockname()[1]
            cmd = [
                str(binary),
                "serve",
                "--model-dir",
                str(models),
                "--model-variant",
                "e2e_rnnt",
                "--port",
                str(cls.port),
            ]
            cls.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env={"GIGASTT_OFFLINE": "1", "PATH": "/usr/bin:/bin"},
            )
            atexit.register(cls.proc.terminate)
            for _ in range(240):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/v1/models", timeout=2) as r:
                        if json.load(r).get("diarization"):
                            break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("gigastt не поднялся")
        return f"http://127.0.0.1:{cls.port}"


GIGASTT_MAX_SECONDS = 1800


def run_gigastt(wav: Path, cache_dir: Path) -> Output:
    """gigastt 2.23.0 (Rust, GigaAM v3 e2e RNNT в ONNX + WeSpeaker): моно-смесь во FLAC (без потерь, укладывается
    в лимит запроса 50 МБ), диаризация на сервере. Ответ кэшируется."""
    import json

    out_path = cache_dir / "gigastt" / (wav.stem + ".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if not out_path.exists():
        probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)]
        if float(subprocess.run(probe, capture_output=True, text=True, check=True).stdout) > GIGASTT_MAX_SECONDS:
            raise Unsupported(f"gigastt 2.23.0 принимает до {GIGASTT_MAX_SECONDS} с (HTTP 413 audio_too_long)")
        flac = out_path.with_suffix(".flac")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav), "-ac", "1", "-c:a", "flac", str(flac)],
            check=True,
        )
        url = _Gigastt.url() + "/v1/transcribe?diarization=true&segments=true"
        subprocess.run(
            ["curl", "-sf", "-m", "3600", "-X", "POST", url, "-H", "Content-Type: application/octet-stream",
             "--data-binary", f"@{flac}", "-o", str(out_path)],
            check=True,
        )  # fmt: skip
        flac.unlink()
        (out_path.with_suffix(".sec")).write_text(f"{time.perf_counter() - t0:.3f}")
    data = json.loads(out_path.read_text())
    words = [(float(w["start"]), float(w["end"]), str(w.get("speaker", "?")), w["word"]) for w in data.get("words", [])]
    turns = [(float(s["start"]), float(s["end"]), str(s.get("speaker", "?"))) for s in data.get("segments", [])]
    sec_path = out_path.with_suffix(".sec")
    sec = float(sec_path.read_text()) if sec_path.exists() else time.perf_counter() - t0
    return Output(turns=turns, words=words, n_speakers=len({w[2] for w in words}), seconds=sec)


@dataclass
class System:
    name: str
    title: str
    run: Callable[[Path, Path], Output]
    sets: tuple[str, ...] = ("synth", "stereo", "live", "private")
    group: str = "main"  # main | ablation | product


def _g(**kw) -> Callable[[Path, Path], Output]:
    return lambda wav, cache: run_gigaamx(wav, cache, **kw)


SYSTEMS: list[System] = [
    System("gigaamx", "gigaamx 0.5, настройки по умолчанию", _g()),
    System("naive", "pyannote 3.1 + GigaAM, слово по перекрытию", run_naive),
    # выключение шагов по одному
    System("no-phantoms", "без слияния фантомов", _g(phantoms=False), group="ablation"),
    System("no-phantom-voice", "без слияния по голосу", _g(phantom_voice=False), group="ablation"),
    System("no-phantom-context", "без слияния по контексту", _g(phantom_context=False), group="ablation"),
    System("no-micro", "без удаления микрореплик", _g(min_turn=0.0), group="ablation"),
    System("no-flips", "без сглаживания перескоков", _g(flip_max=0.0), group="ablation"),
    System("no-merge-gap", "без склейки пауз ≤0,5 с", _g(merge_gap=0.0), group="ablation"),
    System("no-sentence", "без возврата слов хозяину предложения", _g(smooth_sentences=False), group="ablation"),
    System("bc-keep", "реакции отдельными репликами", _g(backchannels="keep"), group="ablation"),
    System("bc-drop", "реакции убраны", _g(backchannels="drop"), group="ablation"),
    System(
        "all-off",
        "все шаги очистки выключены",
        _g(phantoms=False, min_turn=0.0, flip_max=0.0, merge_gap=0.0, smooth_sentences=False, backchannels="keep"),
        group="ablation",
    ),
    System("stereo-split", "стерео-режим: канал — говорящий", _g(stereo_split=True), sets=("stereo", "live")),
]


def available(names: list[str] | None = None) -> list[System]:
    systems = list(SYSTEMS)
    if gigastt_binary():
        systems.append(
            System("gigastt", "gigastt 2.23.0, diarization=true", run_gigastt, sets=("synth", "stereo", "live"))
        )
    return [s for s in systems if names is None or s.name in names]
