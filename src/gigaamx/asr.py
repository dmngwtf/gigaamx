"""GigaAM (MLX): нарезка по VAD, батчевое распознавание с таймкодами слов, фильтр мусора.

Используются функции gigaam-mlx 0.4.1 (коммит закреплён в pyproject): segment_audio_vad, compute_mel,
model.encode / decode_batch / decode_with_timestamps, frames_to_words. Цикл повторяет
transcribe_file, но работает с массивом в памяти и своей нарезкой.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import SR, rms_db
from .config import AsrConfig
from .memory import free_mlx
from .types import Word

ASR_VERSION = 2
MEL_BUCKET_FRAMES = 256
MODEL_DIRS = {
    "v3_rnnt": "gigaam-v3-e2e-rnnt-mlx",
    "v3_ctc": "gigaam-v3-e2e-ctc-mlx",
    "v4_rnnt": "gigaam-v4-e2e-rnnt-mlx",
    "v4_ctc": "gigaam-v4-e2e-ctc-mlx",
}
HF_REPOS = {
    "v3_rnnt": "aystream/GigaAM-v3-e2e-rnnt-mlx",
    "v3_ctc": "aystream/GigaAM-v3-e2e-ctc-mlx",
    "v4_rnnt": "aystream/GigaAM-v4-e2e-rnnt-mlx",
    "v4_ctc": "aystream/GigaAM-v4-e2e-ctc-mlx",
}


@dataclass
class AsrStats:
    chunks: int = 0
    silent: int = 0
    longest_chunk: float = 0.0
    dropped: dict[str, int] = field(default_factory=dict)
    collapsed_repeats: int = 0


@dataclass
class RawChunk:
    """Сырой результат GigaAM по куску: кэшируется до фильтров, чтобы их можно было подбирать без модели."""

    start: float
    end: float
    words: list[Word]

    def to_json(self) -> list:
        return [self.start, self.end, [[w.text, w.start, w.end] for w in self.words]]

    @classmethod
    def from_json(cls, row: list) -> RawChunk:
        return cls(row[0], row[1], [Word(t, a, b) for t, a, b in row[2]])


# ---------- нарезка (чистые функции) ----------


def split_long(
    audio: np.ndarray, start: int, end: int, max_len: int, min_silence: int = int(0.3 * SR)
) -> list[tuple[int, int]]:
    """Режет [start, end) на куски не длиннее max_len в самом тихом окне второй половины куска."""
    pieces = []
    s = start
    while end - s > max_len:
        lo, hi = s + max_len // 2, s + max_len
        win = np.abs(audio[lo:hi]).astype(np.float64)
        if len(win) > min_silence:
            csum = np.concatenate([[0.0], np.cumsum(win)])
            energy = csum[min_silence:] - csum[:-min_silence]
            cut = lo + int(np.argmin(energy)) + min_silence // 2
        else:
            cut = hi
        cut = min(max(cut, s + 1), hi)
        pieces.append((s, cut))
        s = cut
    pieces.append((s, end))
    return pieces


def pad_short(spans: list[tuple[int, int]], total: int, min_len: int, guard: int) -> list[tuple[int, int]]:
    """Расширяет куски короче min_len за счёт тишины вокруг, не заходя на соседей ближе guard."""
    out: list[tuple[int, int]] = []
    for i, (s, e) in enumerate(spans):
        if e - s < min_len:
            lo = out[-1][1] + guard if out else 0
            hi = spans[i + 1][0] - guard if i + 1 < len(spans) else total
            lo, hi = min(max(lo, 0), s), max(min(hi, total), e)
            need = min_len - (e - s)
            right = min(need - min(need // 2, s - lo), hi - e)
            left = min(need - right, s - lo)
            s, e = s - left, e + right
        out.append((s, e))
    return out


# ---------- фильтр мусора (чистые функции) ----------


def _norm(text: str) -> str:
    return re.sub(r"[^\w-]+", "", text.lower())


def collapse_repeats(words: list[Word], max_repeats: int, keep: int = 3) -> tuple[list[Word], int]:
    """Зацикливание («да да да …» больше max_repeats раз подряд) сворачивает до keep повторов."""
    out: list[Word] = []
    removed = 0
    i = 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and _norm(words[j + 1].text) and _norm(words[j + 1].text) == _norm(words[i].text):
            j += 1
        run = j - i + 1
        if run > max_repeats:
            out.extend(words[i : i + keep])
            removed += run - keep
        else:
            out.extend(words[i : j + 1])
        i = j + 1
    return out, removed


def clean_chunk_words(words: list[Word], chunk_seconds: float, cfg: AsrConfig) -> tuple[list[Word], str | None, int]:
    """(слова, причина отбрасывания куска или None, сколько повторов свёрнуто)."""
    if not words:
        return [], None, 0
    if all(w.is_punct for w in words):
        return [], "только знаки", 0
    chars = sum(ch.isalnum() for w in words for ch in w.text)
    if chunk_seconds >= 1.0 and chars / chunk_seconds > cfg.max_chars_per_sec:
        return [], "слишком плотный текст", 0
    words, removed = collapse_repeats(words, cfg.max_repeats)
    return words, None, removed


def finalize(chunks: list[RawChunk], cfg: AsrConfig, stats: AsrStats | None = None) -> tuple[list[Word], AsrStats]:
    """Фильтр мусора по кускам → общий список слов по времени."""
    stats = stats or AsrStats()
    stats.dropped, stats.collapsed_repeats = {}, 0
    words: list[Word] = []
    for ch in chunks:
        kept, reason, removed = clean_chunk_words(
            [Word(w.text, w.start, w.end) for w in ch.words], ch.end - ch.start, cfg
        )
        if reason:
            stats.dropped[reason] = stats.dropped.get(reason, 0) + 1
        stats.collapsed_repeats += removed
        words.extend(kept)
    words.sort(key=lambda w: (w.start, w.end))
    return words, stats


# ---------- модель ----------


class GigaAM:
    def __init__(self, cfg: AsrConfig, models_dir: Path):
        if cfg.model not in MODEL_DIRS:
            raise ValueError(f"Неизвестная модель {cfg.model!r}. Есть: {', '.join(MODEL_DIRS)}")
        model_dir = Path(models_dir) / MODEL_DIRS[cfg.model]
        vad_dir = Path(models_dir) / "gigaam-vad-mlx"
        for path in (model_dir, vad_dir):
            if not (path / "weights.safetensors").exists():
                raise FileNotFoundError(f"Нет весов {path}. Скачайте: gigaamx-download --model {cfg.model}")

        from gigaam_mlx import load_model, load_vad_model

        with warnings.catch_warnings():
            # config.json в репо v3 RNNT подписан как ctc; загрузчик определяет архитектуру по тензорам
            warnings.simplefilter("ignore")
            self.model, self.tokenizer = load_model(cfg.model, repo_id=str(model_dir))
        self.vad = load_vad_model(repo_id=str(vad_dir))
        self.cfg = cfg

    def close(self) -> None:
        self.model = self.tokenizer = self.vad = None
        free_mlx()

    def plan_chunks(self, audio: np.ndarray) -> list[tuple[int, int]]:
        from gigaam_mlx.vad import segment_audio_vad

        cfg = self.cfg
        raw = segment_audio_vad(
            audio, self.vad, pad=cfg.vad_pad, merge_gap=cfg.vad_merge_gap, strict_limit_duration=cfg.max_chunk
        )
        max_len = int(cfg.max_chunk * SR)
        spans = [p for c in raw for p in split_long(audio, c["start_sample"], c["end_sample"], max_len)]
        return pad_short(spans, len(audio), int(cfg.min_chunk * SR), guard=int(0.05 * SR))

    def transcribe(self, audio: np.ndarray, progress=None) -> tuple[list[RawChunk], AsrStats]:
        import mlx.core as mx
        from gigaam_mlx.audio import WIN_LENGTH, compute_mel
        from gigaam_mlx.timestamps import compute_frame_shift, frames_to_words

        cfg, stats = self.cfg, AsrStats()
        spans = []
        for s, e in self.plan_chunks(audio):
            if e - s < WIN_LENGTH or rms_db(audio[s:e]) < cfg.silence_db:
                stats.silent += 1
            else:
                spans.append((s, e))
        stats.chunks = len(spans)
        stats.longest_chunk = max(((e - s) / SR for s, e in spans), default=0.0)

        order = sorted(range(len(spans)), key=lambda i: spans[i][1] - spans[i][0], reverse=True)
        chunks: dict[int, RawChunk] = {}
        done = 0
        for b in range(0, len(order), max(1, cfg.batch_size)):
            items = [(i, compute_mel(audio[spans[i][0] : spans[i][1]])) for i in order[b : b + cfg.batch_size]]
            items = [(i, m) for i, m in items if m.shape[0] > 0]
            if not items:
                continue
            if len(items) == 1:
                enc, seq_len = self.model.encode(mx.array(items[0][1][np.newaxis]))
                mx.eval(enc)
                seq_lens = [int(seq_len)]
                decoded = [self.model.decode_with_timestamps(enc, seq_lens[0])]
            else:
                lens = [m.shape[0] for _, m in items]
                pad_t = math.ceil(max(lens) / MEL_BUCKET_FRAMES) * MEL_BUCKET_FRAMES
                batch = np.zeros((len(items), pad_t, items[0][1].shape[1]), dtype=np.float32)
                for j, (_, m) in enumerate(items):
                    batch[j, : m.shape[0]] = m
                enc, out_lens = self.model.encode(mx.array(batch), lengths=mx.array(lens, dtype=mx.int32))
                mx.eval(enc, out_lens)
                seq_lens = [int(v) for v in out_lens.tolist()]
                decoded = self.model.decode_batch(enc, seq_lens)

            for (i, _), (tokens, frames), seq_len in zip(items, decoded, seq_lens, strict=True):
                s, e = spans[i]
                t0, t1 = s / SR, e / SR
                shift = compute_frame_shift(e - s, seq_len)
                words = []
                for w in frames_to_words(self.tokenizer, tokens, frames, shift):
                    ws = min(max(t0 + w["start"], t0), t1)
                    words.append(Word(w["text"], round(ws, 3), round(min(max(t0 + w["end"], ws), t1), 3)))
                chunks[i] = RawChunk(round(t0, 3), round(t1, 3), words)

            done += len(items)
            if progress is not None:
                progress.update("распознавание", done, len(spans))
            if mx.get_cache_memory() > 3 * 1024**3:
                mx.clear_cache()

        return [chunks[i] for i in sorted(chunks)], stats
