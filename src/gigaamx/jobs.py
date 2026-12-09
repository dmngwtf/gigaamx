"""Очередь расшифровок и события для окна приложения.

Один рабочий поток: PyTorch (MPS) и MLX делят память, две тяжёлые задачи параллельно только мешают
друг другу. Пересчёт из кэша идёт через ту же очередь и занимает доли секунды.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import os
import shutil
import threading
import time
import traceback
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from .config import Config
from .download import assets_for, download_models, is_complete
from .export import to_json, to_md, to_srt, to_txt
from .history import History, Job
from .pipeline import Progress, Transcriber
from .types import Aside, Utterance, Word
from .voices import VoiceStore

PHASES = ["Подготовка", "Диаризация", "Очистка", "Распознавание", "Выравнивание"]
EXPORT_FORMATS = ("txt", "md", "srt", "json", "rttm")
# что меняет разметку говорящих: после такого пересчёта ручные правки к ней уже не относятся
DIARIZATION_SETTINGS = ("preset", "num_speakers", "stereo_split")


class EventBus:
    """Рассылка событий из рабочих потоков всем открытым окнам (SSE)."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self._queues: set[asyncio.Queue] = set()

    def publish(self, event: dict) -> None:
        loop = self.loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._fanout, event)

    def _fanout(self, event: dict) -> None:
        for q in list(self._queues):
            if q.full():  # окно не успевает читать: старые события прогресса не важны
                q.get_nowait()
            q.put_nowait(event)

    async def subscribe(self):
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self._queues.add(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._queues.discard(q)


class UiProgress(Progress):
    """Фазы и проценты пайплайна → события окна (не чаще 5 раз в секунду на шаг)."""

    def __init__(self, emit):
        super().__init__(quiet=True)
        self.emit = emit
        self.phase: str | None = None
        self._last = 0.0

    def phase_start(self, name: str):
        self.phase = name
        self.emit(phase=name, state="start", percent=None)

    def phase_end(self, name: str, seconds: float, cached: bool):
        self.emit(phase=name, state="end", seconds=round(seconds, 2), cached=cached)

    def update(self, step: str, done: int, total: int):
        now = time.monotonic()
        if total and (now - self._last > 0.2 or done == total):
            self._last = now
            self.emit(phase=self.phase, state="progress", step=step, percent=round(100 * done / total, 1))


# ---------- результат: хранение, показ, экспорт ----------


def speaker_stats(result) -> list[dict]:
    """Говорящие в порядке появления в диалоге с долей речи по разметке диаризации."""
    seconds: dict[str, float] = defaultdict(float)
    for t in result.turns:
        seconds[t.speaker] += t.duration
    order: list[str] = []
    for u in result.utterances:
        for spk in [u.speaker, *(a.speaker for a in u.asides)]:
            if spk not in order:
                order.append(spk)
    total = sum(seconds[s] for s in order) or 1.0
    return [{"label": s, "seconds": round(seconds[s], 1), "share": round(seconds[s] / total, 4)} for s in order]


def result_payload(result) -> dict:
    data = to_json(result)
    data["speaker_stats"] = speaker_stats(result)
    data["cache_key"] = result.cache_key
    return data


def _is_punct(text: str) -> bool:
    return not any(ch.isalnum() for ch in text)


def utterance_parts(u: dict) -> list[dict]:
    """Текст реплики кусками: слова говорящего и вставки слушателей («угу») по времени.

    У слов говорящего — время и уверенность в говорящем: окно подсвечивает сомнительные места
    и по времени переносит выделенные слова другому говорящему."""
    words = list(u.get("words", []))
    while words and _is_punct(words[-1]["text"]):
        words.pop()
    tokens = [(w["start"], None, w["text"].strip(), w) for w in words if w["text"].strip()]
    tokens += [(a["start"], a["speaker"], a["text"], a) for a in u.get("asides", [])]
    tokens.sort(key=lambda t: t[0])
    parts: list[dict] = []
    for _, aside, text, src in tokens:
        if aside is not None:
            parts.append({"aside": aside, "t": text, "s": src["start"], "e": src["end"]})
            continue
        word = [text, src["start"], src["end"], src.get("speaker_confidence")]
        if parts and "aside" not in parts[-1]:
            parts[-1]["w"].append(word)
        else:
            parts.append({"w": [word]})
    return parts


def transcript_view(job: Job) -> dict | None:
    from .confidence import DOUBT

    data = job.result
    if not data:
        return None
    report = data.get("report", {})
    return {
        "duration": data.get("duration"),
        "doubt": DOUBT,
        "speakers": data.get("speaker_stats", []),
        "utterances": [
            {"speaker": u["speaker"], "start": u["start"], "end": u["end"], "parts": utterance_parts(u)}
            for u in data.get("utterances", [])
        ],
        "report": {
            k: report.get(k)
            for k in (
                "mode",
                "speakers_raw",
                "speakers_final",
                "merges",
                "overlap_ratio",
                "backchannels",
                "backchannel_mode",
                "notes",
                "phases",
                "speaker_hint",
                "summary",
                "voice_matches",
                "name_suggestions",
                "words_edited",
                "labels",
            )
        },
    }


def restore_utterances(data: dict, names: dict[str, str]) -> list[Utterance]:
    def name(label: str) -> str:
        return names.get(label) or label

    out = []
    for u in data.get("utterances", []):
        spk = name(u["speaker"])
        words = [
            Word(w["text"], w["start"], w["end"], spk, bool(w.get("overlap")), w.get("speaker_confidence"))
            for w in u.get("words", [])
        ]
        asides = [Aside(name(a["speaker"]), a["text"], a["start"], a["end"]) for a in u.get("asides", [])]
        out.append(Utterance(spk, u["start"], u["end"], words, asides))
    return out


def render(job: Job, fmt: str) -> str:
    """Экспорт сохранённого результата с текущими именами спикеров, тем же форматом, что и CLI."""
    import json

    if fmt not in EXPORT_FORMATS:
        raise ValueError(f"Неизвестный формат: {fmt}")
    data = job.result or {}
    utts = restore_utterances(data, job.names)
    if fmt == "txt":
        return to_txt(utts)
    if fmt == "md":
        return to_md(utts, job.title)
    if fmt == "srt":
        return to_srt(utts)
    if fmt == "rttm":
        return to_rttm(utts, job.title)
    out = copy.deepcopy({k: v for k, v in data.items() if k not in ("speaker_stats", "cache_key")})
    edits = job.settings.get("edits") or []
    out["edits"] = edits
    # для эталона: исправленный человеком вывод системы считается отдельно от разметки с нуля
    out["labeling"] = "manual-corrected" if edits else "system"

    def name(label):
        return job.names.get(label) or label

    out["speakers"] = sorted({name(s) for s in out.get("speakers", [])})
    for u in out.get("utterances", []):
        u["speaker"] = name(u["speaker"])
        for a in u.get("asides", []):
            a["speaker"] = name(a["speaker"])
    for m in out.get("report", {}).get("merges", []):
        m["target"] = name(m["target"])
    return json.dumps(out, ensure_ascii=False, indent=1)


def to_rttm(utts: list[Utterance], title: str, max_gap: float = 0.5) -> str:
    """Разметка говорящих по словам (реплики одного говорящего с паузами до max_gap склеены).
    В RTTM поля разделены пробелами, поэтому пробелы в названии и именах заменены на «_»."""
    turns: list[list] = []
    for u in utts:
        for w in u.words:
            if w.is_punct:
                continue
            if turns and turns[-1][2] == u.speaker and w.start - turns[-1][1] <= max_gap:
                turns[-1][1] = max(turns[-1][1], w.end)
            else:
                turns.append([w.start, w.end, u.speaker])
    file_id = "_".join(title.split()) or "audio"
    return "".join(
        f"SPEAKER {file_id} 1 {a:.3f} {b - a:.3f} <NA> <NA> {'_'.join(spk.split())} <NA> <NA>\n"
        for a, b, spk in sorted(turns)
    )


def friendly_error(error: Exception) -> str:
    text = str(error).strip() or type(error).__name__
    if isinstance(error, (FileNotFoundError, RuntimeError, ValueError)):
        return text[:800]
    return f"{type(error).__name__}: {text[:600]}"


# ---------- очередь ----------


class Worker:
    def __init__(self, history: History, bus: EventBus, models_dir: Path | None = None, cache_dir: Path | None = None):
        self.history, self.bus = history, bus
        self.models_dir, self.cache_dir = models_dir, cache_dir
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gigaamx-worker")
        self.live: dict[str, dict] = {}  # текущая фаза идущей задачи: окно, открытое посреди прогона
        self.busy = threading.Event()

    def config_for(self, settings: dict) -> Config:
        cfg = Config.from_preset(settings.get("preset") or "auto", num_speakers=settings.get("num_speakers"))
        cfg.apply(stereo_split=bool(settings.get("stereo_split")), backchannels=settings.get("backchannels"))
        cfg.edits = list(settings.get("edits") or [])
        cfg.voices = VoiceStore().enabled
        if self.models_dir:
            cfg.models_dir = Path(self.models_dir)
        if self.cache_dir:
            cfg.cache_dir = Path(self.cache_dir)
        return cfg

    def enqueue(self, job_id: str) -> Future:
        return self.pool.submit(self._process, job_id, None)

    def tune(self, job_id: str, settings: dict) -> Future:
        return self.pool.submit(self._process, job_id, settings)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def voice_of(self, job_id: str, speaker: str) -> Future:
        """Центроид голоса говорящего, пересчитанный из кэша. В историю голоса не пишутся:
        профиль появляется, только когда человек сам его сохраняет."""

        def work():
            job = self.history.get(job_id)
            res = Transcriber(self.config_for(job.settings)).run(job.source, key=job.cache_key)
            if speaker not in res.centroids:
                raise RuntimeError("У этого говорящего слишком мало речи, чтобы запомнить голос")
            return res.centroids[speaker]

        return self.pool.submit(work)

    def _publish_job(self, job_id: str) -> None:
        job = self.history.get(job_id)
        if job is not None:
            self.bus.publish({"type": "job", "job": job.summary()})

    def _process(self, job_id: str, new_settings: dict | None):
        job = self.history.get(job_id)
        if job is None:  # удалили, пока ждала в очереди
            return None
        tuning = new_settings is not None
        settings = {**job.settings, **(new_settings or {})}
        if not tuning:
            self.history.update(job_id, status="running", error=None)
            self._publish_job(job_id)

        live = {"done": {}}

        def emit(**event):
            if event.get("state") == "end":
                live["done"][event["phase"]] = {"seconds": event["seconds"], "cached": event["cached"]}
            if not tuning:
                live.update(event)
                self.live[job_id] = live
            self.bus.publish({"type": "progress", "id": job_id, "tuning": tuning, **event})

        self.busy.set()
        try:
            result = Transcriber(self.config_for(settings), UiProgress(emit)).run(job.source, key=job.cache_key)
        except Exception as e:
            traceback.print_exc()
            if tuning:
                raise RuntimeError(friendly_error(e)) from e
            self.history.update(job_id, status="error", error=friendly_error(e))
            self._publish_job(job_id)
            return None
        finally:
            self.busy.clear()
            self.live.pop(job_id, None)
        if self.history.get(job_id) is None:
            return None
        payload = result_payload(result)
        self.history.update(
            job_id,
            status="done",
            error=None,
            settings=settings,
            result=payload,
            duration=result.duration,
            speakers=result.report.speakers_final,
            cache_key=result.cache_key,
        )
        self._publish_job(job_id)
        return payload


# ---------- скачивание моделей из окна ----------


def dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, f))
    return total


def environment(models_dir: Path, model: str = "v3_rnnt") -> dict:
    from huggingface_hub import get_token

    missing = [a for a in assets_for([model]) if not is_complete(a, models_dir)]
    ffmpeg = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
    return {
        "ffmpeg": ffmpeg,
        "models_dir": str(models_dir),
        "missing": [a.repo for a in missing],
        "download_mb": sum(a.size_mb for a in missing),
        "gated": [f"https://huggingface.co/{a.repo}" for a in missing if a.gated],
        "token_saved": get_token() is not None,
        "ready": ffmpeg and not missing,
    }


def window_problems(problems: list[str], model: str, has_token: bool) -> list[str]:
    """Тексты для терминала → одна строка для окна: ссылки и поле токена там уже на экране."""
    from huggingface_hub import get_token

    gated = tuple(f"{a.repo}:" for a in assets_for([model]) if a.gated)
    denied = [p for p in problems if p.startswith(gated)]
    rest = [p for p in problems if not p.startswith(gated) and not p.startswith("Затем нужен токен")]
    if not denied:
        return rest
    if any("токен не принят" in p for p in denied):
        line = "Hugging Face не принял токен: скопируйте его целиком, нужен тип Read."
    elif has_token or get_token() is not None:
        line = (
            "Hugging Face не дал доступ к pyannote: "
            "примите условия на обеих страницах под тем же аккаунтом, что и токен."
        )
    else:
        line = "Нужен доступ к pyannote: примите условия на обеих страницах и вставьте токен."
    return [line, *rest]


class ModelDownloads:
    def __init__(self, bus: EventBus, models_dir: Path):
        self.bus, self.models_dir = bus, Path(models_dir)
        self.state: dict = {"status": "idle"}
        self._lock = threading.Lock()

    def _publish(self) -> None:
        self.bus.publish({"type": "download", **self.state})

    def start(self, token: str | None, model: str = "v3_rnnt") -> dict:
        with self._lock:
            if self.state.get("status") == "running":
                return self.state
            missing = [a for a in assets_for([model]) if not is_complete(a, self.models_dir)]
            base = {a.subdir: dir_size(self.models_dir / a.subdir) for a in missing}
            self.state = {
                "status": "running",
                "done_mb": 0,
                "total_mb": sum(a.size_mb for a in missing),
                "current": None,
                "problems": [],
            }
        done = threading.Event()

        def measure():
            got = sum(max(0, dir_size(self.models_dir / a.subdir) - base[a.subdir]) for a in missing)
            self.state["done_mb"] = min(round(got / 1e6), self.state["total_mb"])

        def poll():
            while not done.wait(0.5):
                measure()
                self._publish()

        def on_asset(asset):
            self.state["current"] = asset.repo
            self._publish()

        def work():
            try:
                problems = download_models(
                    self.models_dir, [model], log=lambda *_: None, token=token, on_asset=on_asset
                )
            except Exception as e:
                traceback.print_exc()
                problems = [friendly_error(e)]
            problems = window_problems(problems, model, has_token=bool(token))
            done.set()
            measure()
            self.state.update(status="error" if problems else "done", problems=problems, current=None)
            self._publish()

        threading.Thread(target=poll, daemon=True).start()
        threading.Thread(target=work, daemon=True, name="gigaamx-download").start()
        self._publish()
        return self.state
