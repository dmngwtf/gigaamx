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
    return shutil.which("gigastt")


def run_gigastt(wav: Path, cache_dir: Path) -> Output:
    """gigastt (Rust, ONNX GigaAM + WeSpeaker): transcribe --diarization -f json."""
    import json

    out_path = cache_dir / "gigastt" / (wav.stem + ".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if not out_path.exists():
        subprocess.run(
            [gigastt_binary(), "transcribe", str(wav), "--diarization", "-f", "json", "-o", str(out_path)],
            check=True,
            capture_output=True,
        )
    sec = time.perf_counter() - t0
    data = json.loads(out_path.read_text())
    words, turns = [], []
    for seg in data.get("segments", []):
        spk = str(seg.get("speaker", "?"))
        turns.append((float(seg["start"]), float(seg["end"]), spk))
        for w in seg.get("words") or []:
            words.append(
                (float(w["start"]), float(w["end"]), str(w.get("speaker", spk)), w.get("word") or w.get("text", ""))
            )
        if not seg.get("words"):
            words.append((float(seg["start"]), float(seg["end"]), spk, seg.get("text", "")))
    return Output(turns=turns, words=words, n_speakers=len({t[2] for t in turns}), seconds=sec)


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
        systems.append(System("gigastt", "gigastt --diarization", run_gigastt))
    return [s for s in systems if names is None or s.name in names]
