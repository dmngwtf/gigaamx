"""Оркестрация: Подготовка → Диаризация → Очистка → Распознавание → Выравнивание (→ экспорт).

Дорогие стадии (признаки pyannote, слова GigaAM) кэшируются, остальное пересчитывается
на каждом запуске, поэтому смена числа спикеров, порогов или пресета занимает секунды.
"""

from __future__ import annotations

import copy
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import align, postprocess
from .asr import ASR_VERSION, AsrStats, GigaAM, RawChunk, finalize
from .audio import AUDIO_VERSION, SR, decode, frame_db, probe_channels, read_wav
from .cache import StageCache, params_key, source_key
from .config import Config
from .memory import free_mlx, free_torch
from .report import Phase, Report
from .types import Turn, Utterance, Word

if TYPE_CHECKING:
    import numpy as np


class Progress:
    """Строки фаз в stderr; проценты долгих шагов — только в терминале."""

    def __init__(self, quiet: bool = False, stream=sys.stderr):
        self.quiet, self.stream = quiet, stream
        self.tty = hasattr(stream, "isatty") and stream.isatty()
        self._line = False
        self.pending: list[str] = []  # предупреждения из глубины пайплайна попадают в отчёт

    def _clear(self):
        if self._line:
            self.stream.write("\r\033[K")
            self._line = False

    def phase_start(self, name: str):
        if not self.quiet and self.tty:
            self._clear()
            self.stream.write(f"▸ {name}…")
            self.stream.flush()
            self._line = True

    def phase_end(self, name: str, seconds: float, cached: bool):
        if not self.quiet:
            self._clear()
            note = " (кэш)" if cached else ""
            self.stream.write(f"✓ {name}: {seconds:.1f} с{note}\n".replace(".", ","))
            self.stream.flush()

    def update(self, step: str, done: int, total: int):
        if not self.quiet and self.tty and total:
            self._clear()
            self.stream.write(f"  {step} {100 * done // total}%")
            self.stream.flush()
            self._line = True

    def note(self, msg: str):
        self.pending.append(msg)

    def drain(self) -> list[str]:
        out, self.pending = self.pending, []
        return out


@dataclass
class Result:
    source: Path
    duration: float
    utterances: list[Utterance]
    words: list[Word]
    turns: list[Turn]
    speaker_names: dict[str, str]
    report: Report
    config: Config
    cache_key: str = ""  # каталог стадий в config.cache_dir: по нему запись пересчитывается без исходника

    def export(self, out_dir: Path | None = None, formats=("txt", "json", "srt")) -> list[Path]:
        from .export import write

        out_dir = Path(out_dir).expanduser() if out_dir else self.source.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        return write(self, out_dir / f"{self.source.stem}.speakers", formats)


class Transcriber:
    def __init__(self, config: Config | None = None, progress: Progress | None = None):
        self.config = config or Config()
        self.progress = progress or Progress(quiet=True)

    @contextmanager
    def _phase(self, report: Report, name: str):
        self.progress.phase_start(name)
        state = {"cached": False}
        t0 = time.perf_counter()
        try:
            yield state
        finally:
            sec = time.perf_counter() - t0
            report.phases.append(Phase(name, round(sec, 3), state["cached"]))
            report.notes.extend(self.progress.drain())
            self.progress.phase_end(name, sec, state["cached"])

    def _note(self, report: Report, msg: str):
        report.notes.append(msg)

    def run(self, src, key: str | None = None) -> Result:
        """key — ключ кэша из прошлого Result.cache_key: файл не хэшируется и может отсутствовать,
        если нужные стадии уже в кэше (так история пересчитывает перемещённые записи)."""
        cfg = self.config
        src = Path(src).expanduser().resolve()
        if key is None:
            if not src.is_file():
                raise FileNotFoundError(f"Нет файла: {src}")
            key = source_key(src)
        cache = StageCache(cfg.cache_dir, key, cfg.use_cache)
        report = Report(source=str(src), backchannel_mode=cfg.align.backchannels, asr_model=cfg.asr.model)

        with self._phase(report, "Подготовка") as ph:
            stereo = None
            if cfg.stereo_split:
                if not cache.has(_wav_name(2)) and probe_channels(src) < 2:
                    self._note(report, "Запись моно — стерео-режим пропущен")
                else:
                    from .stereo import call_layout

                    stereo = self._wav(cache, src, 2, ph)
                    is_call, left, right = call_layout([frame_db(stereo[:, c]) for c in range(2)], cfg.stereo_bleed_db)
                    if not is_call:
                        self._note(
                            report,
                            "Каналы не похожи на звонок «по каналу на собеседника» "
                            f"(левый громче в {left:.0%} кадров речи, "
                            f"правый — в {right:.0%}). Использована обычная диаризация.",
                        )
                        stereo = None
            # при откате из стерео берём тот же моно-WAV, что и в обычном режиме: кэш стадий общий
            audio = None if stereo is not None else self._wav(cache, src, 1, ph)
            duration = len(stereo if stereo is not None else audio) / SR
        report.duration = duration

        if duration < 0.1:
            self._note(report, "В записи нет звука")
            return Result(src, duration, [], [], [], {}, report, cfg, key)
        if stereo is not None:
            utts, words, turns, names = self._run_stereo(stereo, cache, report)
        else:
            utts, words, turns, names = self._run_diarized(audio, cache, report)
        return Result(src, duration, utts, words, turns, names, report, cfg, key)

    def _wav(self, cache: StageCache, src: Path, channels: int, ph) -> np.ndarray:
        name = _wav_name(channels)
        if cache.has(name):
            ph["cached"] = True
        else:
            if not src.is_file():
                raise FileNotFoundError(f"Нет файла: {src}")
            decode(src, cache.path(name), channels)
        return read_wav(cache.dir / name)

    # ---------- обычный режим: pyannote + GigaAM ----------

    def _run_diarized(self, audio, cache: StageCache, report: Report):
        from .diarize import (
            DiarFeatures,
            Diarization,
            cluster,
            clustering_key_params,
            compute_features,
            features_key_params,
            likely_variants,
            variant_key,
        )

        cfg = self.config
        with self._phase(report, "Диаризация") as ph:
            feat_key = params_key(**features_key_params(cfg.models_dir))
            feat_name = f"diar-{feat_key}.npz"
            var_name = f"diarvar-{params_key(features=feat_key, **clustering_key_params(cfg.diarization))}.json"
            variants = cache.load_json(var_name) if cache.has(var_name) else {}
            key = variant_key(cfg.diarization)
            if key in variants:
                diar = Diarization.from_json(variants[key]["diarization"])
                report.device = variants[key]["device"]
                ph["cached"] = True
            else:
                if cache.has(feat_name):
                    features = DiarFeatures.load(cache.dir / feat_name)
                    ph["cached"] = True
                else:
                    features = compute_features(audio, cfg.models_dir, cfg.diarization.device, self.progress)
                    features.save(cache.path(feat_name))
                    free_torch()
                report.device = features.device
                diar = cluster(features, cfg.diarization)
                variants[key] = {"diarization": diar.to_json(), "device": features.device}
                n_auto = len({t.speaker for t in diar.turns})
                for alt in likely_variants(cfg.diarization, n_auto):
                    alt_key = variant_key(alt)
                    if alt_key not in variants:
                        variants[alt_key] = {"diarization": cluster(features, alt).to_json(), "device": features.device}
                cache.save_json(var_name, variants)
                del features
            report.notes.extend(diar.notes)

        with self._phase(report, "Очистка"):
            profiles = postprocess.profile_speakers(diar.turns, diar.centroids, diar.n_embeddings)
            report.speakers_raw = len(profiles)
            fixed = cfg.diarization.num_speakers is not None
            min_spk = cfg.diarization.num_speakers or cfg.diarization.min_speakers or 1
            plans = [] if fixed else postprocess.plan_phantom_merges(profiles, cfg.cleanup, min_spk)
            exclusive, regular, merges = postprocess.apply_phantom_merges(
                diar.exclusive, diar.turns, plans, profiles, cfg.cleanup.context_window
            )
            exclusive, report.micro_removed, report.flips_smoothed = postprocess.clean_turns(exclusive, cfg.cleanup)
            regions = postprocess.overlap_regions(regular)
            report.overlap_ratio = postprocess.overlap_ratio(regular)

        words = self._asr([audio], cache, report)[0]

        with self._phase(report, "Выравнивание"):
            words = [copy.copy(w) for w in words]
            if words and not exclusive:
                exclusive = [Turn(0.0, len(audio) / SR, "SPEAKER_00")]
                self._note(
                    report,
                    "Диаризация не нашла речи (запись слишком короткая или тихая) — текст отнесён к одному говорящему",
                )
            align.assign_speakers(words, exclusive, cfg.align.collar)
            if cfg.align.smooth_sentences:
                report.words_reassigned = align.smooth_sentences(
                    words, cfg.align.flip_words, cfg.align.flip_seconds, cfg.align.sentence_gap
                )
            align.attach_punctuation(words)
            report.overlap_words = align.mark_overlap(words, regions)
            utts = align.build_utterances(words, cfg.align.paragraph_gap)
            utts, report.backchannels = align.apply_backchannels(
                utts, cfg.align.backchannels, cfg.align.paragraph_gap, cfg.align.backchannel_gap
            )
            names = align.rename_speakers(utts, cfg.names)
            _relabel_rest(names, words, exclusive)

        spoken = {u.speaker for u in utts} | {a.speaker for u in utts for a in u.asides}
        report.speakers_final = len(spoken)
        report.silent_speakers = len({t.speaker for t in exclusive} - spoken)
        report.merges = [{**asdict(m), "target": names.get(m.target, m.target)} for m in merges]
        return utts, words, exclusive, names

    # ---------- стерео: канал = говорящий ----------

    def _run_stereo(self, stereo, cache: StageCache, report: Report):
        from .stereo import filter_bleed

        cfg = self.config
        report.mode = "стерео"
        channels = [stereo[:, c].copy() for c in range(stereo.shape[1])]
        words_by_ch = self._asr(channels, cache, report, prefix="ch")

        with self._phase(report, "Выравнивание"):
            frame = 0.02
            levels = [frame_db(ch, frame) for ch in channels]
            words, report.stereo_bleed_dropped = filter_bleed(words_by_ch, levels, frame, cfg.stereo_bleed_db)
            word_turns = postprocess.merge_per_speaker(
                [Turn(w.start, w.end, w.speaker) for w in words if not w.is_punct], 0.3
            )
            regions = postprocess.overlap_regions(word_turns)
            report.overlap_ratio = postprocess.overlap_ratio(word_turns)
            report.overlap_words = align.mark_overlap(words, regions)
            utts = align.build_utterances(words, cfg.align.paragraph_gap)
            utts, report.backchannels = align.apply_backchannels(
                utts, cfg.align.backchannels, cfg.align.paragraph_gap, cfg.align.backchannel_gap
            )
            names = align.rename_speakers(utts, cfg.names, order=[f"CH{c + 1}" for c in range(len(channels))])
            _relabel_rest(names, words, word_turns)
        report.speakers_raw = report.speakers_final = len({u.speaker for u in utts})
        return utts, words, word_turns, names

    # ---------- распознавание с кэшем ----------

    def _asr(self, audios: list, cache: StageCache, report: Report, prefix: str = "") -> list[list[Word]]:
        import importlib.metadata

        cfg = self.config
        # Ключ — только то, что влияет на сырой выход модели. Фильтры мусора применяются после кэша.
        key = params_key(
            v=ASR_VERSION,
            audio=AUDIO_VERSION,
            gigaam=importlib.metadata.version("gigaam-mlx"),
            model=cfg.asr.model,
            max_chunk=cfg.asr.max_chunk,
            min_chunk=cfg.asr.min_chunk,
            vad_pad=cfg.asr.vad_pad,
            vad_merge_gap=cfg.asr.vad_merge_gap,
            silence_db=cfg.asr.silence_db,
        )
        names = [f"asr-{prefix}{i}-{key}.json" if prefix else f"asr-{key}.json" for i in range(len(audios))]
        results: list[list[Word]] = []
        total = AsrStats()
        with self._phase(report, "Распознавание") as ph:
            engine = None
            try:
                for audio, name in zip(audios, names, strict=True):
                    if cache.has(name):
                        data = cache.load_json(name)
                        chunks, stats = [RawChunk.from_json(r) for r in data["chunks"]], AsrStats(**data["stats"])
                    else:
                        if engine is None:
                            free_torch()
                            engine = GigaAM(cfg.asr, cfg.models_dir)
                        chunks, stats = engine.transcribe(audio, self.progress)
                        cache.save_json(name, {"chunks": [c.to_json() for c in chunks], "stats": asdict(stats)})
                    words, stats = finalize(chunks, cfg.asr, stats)
                    results.append(words)
                    total.chunks += stats.chunks
                    total.longest_chunk = max(total.longest_chunk, stats.longest_chunk)
                    total.collapsed_repeats += stats.collapsed_repeats
                    for k, v in stats.dropped.items():
                        total.dropped[k] = total.dropped.get(k, 0) + v
            finally:
                if engine is not None:
                    engine.close()
                free_mlx()
            ph["cached"] = engine is None
        report.asr_chunks, report.asr_longest_chunk = total.chunks, total.longest_chunk
        report.asr_dropped, report.asr_collapsed = total.dropped, total.collapsed_repeats
        return results


def _wav_name(channels: int) -> str:
    return f"{'stereo' if channels == 2 else 'mono'}-a{AUDIO_VERSION}.wav"


def wav_path(cache_dir: Path, key: str) -> Path:
    """Нормализованный моно-WAV записи в кэше (для плеера, когда исходник недоступен)."""
    return Path(cache_dir).expanduser() / key / _wav_name(1)


def _relabel_rest(names: dict[str, str], words: list[Word], turns: list[Turn]) -> None:
    """Те же имена в Result.words и Result.turns; метки, которых нет в диалоге, получают следующие номера."""
    for label in sorted({w.speaker for w in words} | {t.speaker for t in turns}):
        if label is not None and label not in names and label not in names.values():
            names[label] = f"Спикер {len(names) + 1}"
    for w in words:
        w.speaker = names.get(w.speaker, w.speaker)
    for i, t in enumerate(turns):
        turns[i] = Turn(t.start, t.end, names.get(t.speaker, t.speaker))
