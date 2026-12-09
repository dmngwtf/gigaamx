"""Синтетические разговоры из записей отдельных дикторов (Common Voice 17.0 ru, CC0).

Правильный ответ известен точно: кто, когда и что сказал. Задаются число говорящих, доля переходов
с наложением, частота реакций слушателя («да», «ну», «так») и наличие тихого участника.

Как собирается запись:
- дикторы test-сплита CV делятся на dev и test по хешу client_id — пересечений между частями нет;
- клипы обрезаются по энергии (тишина по краям), шумные и короткие отбрасываются;
- реплика — 1–4 клипа одного диктора подряд с паузами 0,15–0,6 с; следующий говорящий выбирается
  по весам (у разговора есть «главные» участники), переход с наложением начинается до конца
  предыдущей реплики на 0,2–1,5 с;
- реакция — короткое слово того же диктора, вырезанное из другого его клипа по таймкодам GigaAM
  с уточнением границ по энергии; звучит поверх чужой реплики;
- тихий участник говорит 2–4 раза по одному клипу;
- громкость дикторов отличается на ±4 дБ, добавлен розовый шум с SNR 30 дБ.

Ограничение: каждый диктор записан своим микрофоном, поэтому голоса различаются ещё и каналом —
это проще настоящей встречи в одной комнате.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import SR, activity, decode_bytes, snr_db
from .formats import Seg
from .normalize import normalize

# реакции слушателя в эталоне; что из них система считает реакцией — решает gigaamx.align.BACKCHANNELS
BC_WORDS = {"да", "ну", "так", "ага", "угу", "ясно", "понятно", "хорошо", "ладно", "конечно", "точно", "верно"}


@dataclass
class Clip:
    id: str
    speaker: str
    text: str
    audio: np.ndarray  # обрезано по краям речи
    act: list[tuple[float, float]]  # участки речи внутри клипа
    kind: str = "turn"
    level: float = 0.0  # RMS исходного клипа: реакция звучит с той же громкостью, что и клип, из которого вырезана

    @property
    def duration(self) -> float:
        return len(self.audio) / SR


@dataclass
class Params:
    n_speakers: int
    duration: float
    overlap: float  # доля переходов с наложением
    bc_per_min: float  # реакций слушателей в минуту речи
    quiet: bool  # один участник почти молчит
    seed: int
    stereo: bool = False


@dataclass
class Conversation:
    audio: np.ndarray  # (n,) или (n, 2)
    segs: list[Seg]
    turns: list[tuple[float, float, str]]
    recipe: list[dict] = field(default_factory=list)


def split_of(speaker: str) -> str:
    return "dev" if int(hashlib.sha1(speaker.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def _trim(x: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]] | None:
    act = activity(x)
    if not act:
        return None
    s, e = int(act[0][0] * SR), int(act[-1][1] * SR)
    return x[s:e], [(a - act[0][0], b - act[0][0]) for a, b in act]


def load_cv(src_dir: Path, min_clips: int = 10) -> dict[str, list[Clip]]:
    """Клипы дикторов, у которых не меньше min_clips записей, после обрезки и фильтра."""
    import pyarrow.parquet as pq

    files = sorted(Path(src_dir).glob("ru/test-*.parquet"))
    meta = []
    for f in files:
        meta += pq.read_table(f, columns=["client_id", "path"]).to_pylist()
    counts: dict[str, int] = {}
    for r in meta:
        counts[r["client_id"]] = counts.get(r["client_id"], 0) + 1
    keep = {s for s, n in counts.items() if n >= min_clips}
    pool: dict[str, list[Clip]] = {}
    for f in files:
        for r in pq.read_table(f, columns=["client_id", "path", "audio", "sentence"]).to_pylist():
            if r["client_id"] not in keep or not normalize(r["sentence"]):
                continue
            x = decode_bytes(r["audio"]["bytes"])
            if snr_db(x) < 25.0:
                continue
            trimmed = _trim(x)
            if trimmed is None:
                continue
            audio, act = trimmed
            if not 1.0 <= len(audio) / SR <= 12.0:
                continue
            spk = hashlib.sha1(r["client_id"].encode()).hexdigest()[:10]
            clip_id = Path(r["path"]).stem
            pool.setdefault(spk, []).append(Clip(clip_id, spk, r["sentence"].strip(), audio, act, level=_rms(audio)))
    return {s: sorted(c, key=lambda c: c.id) for s, c in pool.items() if len(c) >= min_clips - 2}


def clip_words(clips: list[Clip], cache: Path, models_dir: Path | None = None) -> dict[str, list[list]]:
    """Слова GigaAM с таймкодами для каждого клипа (для вырезания реакций). Кэшируется в JSON."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [c for c in clips if c.id not in done]
    if todo:
        from gigaamx.asr import GigaAM
        from gigaamx.config import AsrConfig, default_models_dir

        engine = GigaAM(AsrConfig(), models_dir or default_models_dir())
        gap = np.zeros(int(0.8 * SR), dtype=np.float32)
        try:
            for b in range(0, len(todo), 60):
                batch = todo[b : b + 60]
                parts, offsets, t = [], [], 0.0
                for c in batch:
                    offsets.append(t)
                    parts += [c.audio, gap]
                    t += c.duration + len(gap) / SR
                chunks, _ = engine.transcribe(np.concatenate(parts))
                words = [w for ch in chunks for w in ch.words]
                for c, off in zip(batch, offsets, strict=True):
                    done[c.id] = [
                        [w.text, round(w.start - off, 3), round(w.end - off, 3)]
                        for w in words
                        if off <= (w.start + w.end) / 2 < off + c.duration
                    ]
                cache.write_text(json.dumps(done, ensure_ascii=False))
        finally:
            engine.close()
    return done


def backchannels(clips: list[Clip], words: dict[str, list[list]]) -> list[Clip]:
    """Короткие слова-реакции, вырезанные из клипов: слово есть и в тексте CV, и в выходе GigaAM.

    Таймкоды RNNT — моменты выдачи токенов, а не границы звука: слово занимает отрезок от конца
    предыдущего слова до своей отметки. Края затем подрезаются по энергии."""
    from .audio import frame_db

    out = []
    for c in clips:
        ref = set(normalize(c.text).split())
        ws = words.get(c.id, [])
        for k, (text, s, e) in enumerate(ws):
            w = normalize(text)
            if w not in BC_WORDS or w not in ref:
                continue
            left = ws[k - 1][2] + 0.02 if k else 0.0
            a, b = max(left, e - 0.6), min(c.duration, e + 0.08)
            seg = c.audio[int(a * SR) : int(b * SR)].copy()
            db = frame_db(seg)
            loud = np.flatnonzero(db > db.max() - 30.0)
            if loud.size == 0:
                continue
            seg = seg[int(loud[0] * 0.01 * SR) : int((loud[-1] + 1) * 0.01 * SR)]
            if not 0.15 <= len(seg) / SR <= 0.7:
                continue
            fade = min(len(seg) // 4, int(0.012 * SR))
            if fade > 0:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                seg[:fade] *= ramp
                seg[-fade:] *= ramp[::-1]
            out.append(
                Clip(f"{c.id}@{s:.2f}", c.speaker, w, seg, [(0.0, len(seg) / SR)], kind="backchannel", level=c.level)
            )
    return out


def verify_backchannels(bcs: list[Clip], cache: Path, models_dir: Path | None = None) -> list[Clip]:
    """Оставляет вырезки, которые GigaAM отдельно от контекста распознаёт ровно как то же слово:
    иначе неизвестно, что именно звучит в вырезке (захвачен кусок соседнего слова или звук обрезан)."""
    done = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [b for b in bcs if b.id not in done]
    if todo:
        from gigaamx.asr import GigaAM
        from gigaamx.config import AsrConfig, default_models_dir

        engine = GigaAM(AsrConfig(), models_dir or default_models_dir())
        gap = np.zeros(int(0.8 * SR), dtype=np.float32)
        try:
            for b in todo:
                chunks, _ = engine.transcribe(np.concatenate([gap, b.audio, gap]))
                done[b.id] = normalize(" ".join(w.text for ch in chunks for w in ch.words))
        finally:
            engine.close()
        cache.write_text(json.dumps(done, ensure_ascii=False))
    return [b for b in bcs if done.get(b.id) == b.text]


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec))
    spec[1:] /= np.sqrt(f[1:])
    x = np.fft.irfft(spec, n).astype(np.float32)
    return x / _rms(x)


def _bandpass(x: np.ndarray, lo: float = 300.0, hi: float = 3400.0) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    spec[(freqs < lo) | (freqs > hi)] = 0
    return np.fft.irfft(spec, len(x)).astype(np.float32)


def make_conversation(
    speakers: list[str], pool: dict[str, list[Clip]], bcs: dict[str, list[Clip]], p: Params
) -> Conversation:
    rng = np.random.default_rng(p.seed)
    quiet = speakers[-1] if p.quiet and len(speakers) >= 3 else None
    main = [s for s in speakers if s != quiet]
    weights = np.maximum(rng.dirichlet(np.full(len(main), 2.0)), 0.12)
    weights /= weights.sum()
    queues = {s: list(rng.permutation(len(pool[s]))) for s in speakers}
    gains = {s: 10 ** (rng.uniform(-4.0, 4.0) / 20) for s in speakers}

    placed: list[tuple[str, float, Clip]] = []
    turns: list[tuple[float, float, str]] = []
    quiet_left = int(rng.integers(2, 5)) if quiet else 0
    t, prev, prev_end = 0.5, None, 0.0
    while t < p.duration:
        if quiet and quiet_left and prev is not None and rng.random() < 0.12:
            spk, n_clips = quiet, 1
            quiet_left -= 1
        else:
            alive = [s for s in main if queues[s]]
            cand = [s for s in alive if s != prev]
            if not cand:  # собеседникам больше нечего сказать
                break
            w = np.array([weights[main.index(s)] for s in cand])
            spk = cand[int(rng.choice(len(cand), p=w / w.sum()))]
            n_clips = min(int(rng.geometric(0.5)), 4)
        if not queues[spk]:
            continue
        if prev is None:
            start = t
        elif rng.random() < p.overlap:
            prev_dur = turns[-1][1] - turns[-1][0]
            start = prev_end - rng.uniform(0.2, max(0.25, min(1.5, 0.5 * prev_dur)))
        else:
            start = prev_end + (rng.uniform(0.1, 0.9) if rng.random() > 0.1 else rng.uniform(1.0, 2.5))
        cur = start
        for k in range(n_clips):
            if not queues[spk]:
                break
            clip = pool[spk][int(queues[spk].pop())]
            if k:
                cur += rng.uniform(0.15, 0.6)
            placed.append((spk, cur, clip))
            cur += clip.duration
        turns.append((start, cur, spk))
        prev, prev_end, t = spk, max(prev_end, cur), max(prev_end, cur)

    # реакции слушателей поверх длинных реплик
    bc_spans: list[tuple[float, float]] = []
    for start, end, spk in list(turns):
        if end - start < 2.5:
            continue
        for _ in range(int(rng.poisson(p.bc_per_min * (end - start) / 60))):
            listeners = [s for s in speakers if s != spk and bcs.get(s)]
            if not listeners:
                break
            who = listeners[int(rng.integers(len(listeners)))]
            bc = bcs[who][int(rng.integers(len(bcs[who])))]
            at = rng.uniform(start + 1.0, max(start + 1.0, end - 0.5 - bc.duration))
            span = (at, at + bc.duration)
            others = [x for x in turns if x[2] not in (spk, who) and x[0] < span[1] and x[1] > span[0]]
            if others or any(a < span[1] + 1.0 and b > span[0] - 1.0 for a, b in bc_spans):
                continue
            bc_spans.append(span)
            placed.append((who, at, bc))

    total = max(s + c.duration for _, s, c in placed) + 0.6
    n = int(total * SR)
    tracks = {s: np.zeros(n, dtype=np.float32) for s in speakers}
    for spk, at, clip in placed:
        i = int(at * SR)
        tracks[spk][i : i + len(clip.audio)] += clip.audio * (0.07 * gains[spk] / clip.level)
    speech_rms = _rms(sum(tracks.values()))
    if p.stereo:
        a, b = speakers[0], speakers[1]
        delay = int(0.03 * SR)

        def channel(own, other):
            bleed = np.concatenate([np.zeros(delay, np.float32), other[:-delay]]) * 10 ** (-28 / 20)
            x = _bandpass(own + bleed)
            return x + _pink(n, rng) * speech_rms * 10 ** (-35 / 20)

        audio = np.stack([channel(tracks[a], tracks[b]), channel(tracks[b], tracks[a])], axis=1)
    else:
        audio = sum(tracks.values()) + _pink(n, rng) * speech_rms * 10 ** (-30 / 20)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.9:
        audio *= 0.9 / peak

    first = {}
    for s, at, _ in placed:
        first[s] = min(first.get(s, at), at)
    labels = {s: f"S{i + 1}" for i, s in enumerate(sorted(first, key=first.get))}
    segs = [Seg(labels[s], round(at, 3), round(at + c.duration, 3), c.text, c.kind) for s, at, c in placed]
    rttm = []
    for s, at, c in placed:
        rttm += [(round(at + a, 3), round(at + b, 3), labels[s]) for a, b in c.act]
    recipe = [{"clip": c.id, "speaker": labels[s], "at": round(at, 3), "kind": c.kind} for s, at, c in placed]
    return Conversation(audio.astype(np.float32), sorted(segs, key=lambda x: x.start), sorted(rttm), recipe)


def conditions(n: int, stereo: bool = False) -> list[dict]:
    """Сетка условий: число говорящих × наложения × реакции × тихий участник (для n=32 — полный перебор)."""
    out = []
    for i in range(n):
        if stereo:
            out.append({"n_speakers": 2, "overlap": [0.08, 0.2][i % 2], "bc_per_min": [2.0, 5.0][(i // 2) % 2]})
            continue
        n_spk = [2, 3, 4, 5][i % 4]
        out.append(
            {
                "n_speakers": n_spk,
                "overlap": [0.05, 0.25][(i // 4) % 2],
                "bc_per_min": [1.0, 4.0][(i // 8) % 2],
                "quiet": bool((i // 16) % 2) and n_spk >= 3,
            }
        )
    return out
