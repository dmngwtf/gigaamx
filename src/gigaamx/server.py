"""Локальный сервер окна gigaamx: API поверх Transcriber, история, события SSE и статика.

Запуск: `gigaamx ui` (откроет браузер) или из приложения gigaamx.app, которое передаёт --parent-pid
и показывает страницу в своём окне. Сервер слушает только 127.0.0.1.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import AsyncIterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import default_cache_dir, default_data_dir, default_models_dir
from .edits import validate as validate_edit
from .history import History, Job
from .jobs import (
    DIARIZATION_SETTINGS,
    EventBus,
    ModelDownloads,
    Worker,
    environment,
    render,
    transcript_view,
)
from .pipeline import wav_path
from .voices import VoiceStore

WEB_DIR = Path(__file__).parent / "web"
# что WebKit играет сам; остальное (ogg, opus, wma, mkv…) — из нормализованного WAV в кэше
PLAYABLE = {
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".caf": "audio/x-caf",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
}


class OpenPaths(BaseModel):
    paths: list[str] = Field(min_length=1)


class Tuning(BaseModel):
    preset: Literal["auto", "call", "interview", "meeting"] = "auto"
    num_speakers: int | None = Field(default=None, ge=1, le=10)
    stereo_split: bool = False
    backchannels: Literal["compact", "drop", "keep"] = "compact"


class Edits(BaseModel):
    edits: list[dict] = Field(max_length=2000)


class VoiceSettings(BaseModel):
    enabled: bool


class VoiceSave(BaseModel):
    speaker: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=60)


class Names(BaseModel):
    names: dict[str, str]


class ExportRequest(BaseModel):
    format: Literal["txt", "md", "srt", "json", "rttm"]


class DownloadRequest(BaseModel):
    token: str | None = Field(default=None, max_length=200)
    model: Literal["v3_rnnt", "v3_ctc", "v4_rnnt", "v4_ctc"] = "v3_rnnt"


class RevealRequest(BaseModel):
    path: str


def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 1000):
        candidate = path.with_name(f"{path.stem} {i}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Не удалось подобрать имя для {path}")


def create_app(
    history_dir: Path | None = None,
    models_dir: Path | None = None,
    cache_dir: Path | None = None,
    export_dir: Path | None = None,
    allowed_hosts: set[str] | None = None,
    on_ready=None,
    exit_on_shutdown: bool = False,
) -> FastAPI:
    history = History(history_dir or default_data_dir() / "history")
    models_dir = Path(models_dir or default_models_dir())
    cache_dir = Path(cache_dir or default_cache_dir())
    export_dir = Path(export_dir or Path.home() / "Downloads")
    bus = EventBus()
    worker = Worker(history, bus, models_dir, cache_dir)
    downloads = ModelDownloads(bus, models_dir)
    exported: set[str] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bus.loop = asyncio.get_running_loop()
        history.mark_interrupted()
        if on_ready:
            on_ready()
        yield
        worker.shutdown()
        if exit_on_shutdown and worker.busy.is_set():
            history.mark_interrupted()
            history.close()
            os._exit(0)  # поток с MLX/PyTorch не прерывается; ждать его конца при выходе нет смысла
        history.close()

    app = FastAPI(title="gigaamx", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.history, app.state.worker, app.state.bus = history, worker, bus

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Чужой сайт в браузере не должен управлять сервером: проверяем Host (DNS rebinding)
        # и требуем свой заголовок у изменяющих запросов (его нельзя послать без CORS, а CORS мы не даём).
        if allowed_hosts is not None and request.headers.get("host") not in allowed_hosts:
            return PlainTextResponse("Неверный Host", status_code=403)
        if request.method not in ("GET", "HEAD") and request.headers.get("x-gigaamx") != "1":
            return PlainTextResponse("Нет заголовка X-Gigaamx", status_code=403)
        return await call_next(request)

    def get_job(job_id: str) -> Job:
        job = history.get(job_id)
        if job is None:
            raise HTTPException(404, "Нет такой расшифровки")
        return job

    def job_view(job: Job) -> dict:
        return {
            **job.summary(),
            "settings": job.settings,
            "names": job.names,
            "live": worker.live.get(job.id),
            "transcript": transcript_view(job),
        }

    def submit(job: Job) -> dict:
        worker.enqueue(job.id)
        bus.publish({"type": "job", "job": job.summary()})
        return job.summary()

    @app.get("/api/env")
    def env() -> dict:
        return environment(models_dir)

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        return [j.summary() for j in history.list()]

    @app.post("/api/jobs")
    def open_paths(req: OpenPaths) -> list[dict]:
        out, known = [], {j.source: j for j in history.list() if j.status != "error"}
        for raw in req.paths:
            path = Path(raw).expanduser()
            if not path.is_file():
                continue
            path = path.resolve()
            if str(path) in known:  # тот же файл ещё раз — открываем готовую расшифровку
                out.append(known[str(path)].summary())
                continue
            out.append(submit(history.add(path.stem, path)))
        if not out:
            raise HTTPException(400, "Это не файлы записей")
        return out

    @app.post("/api/upload")
    async def upload(request: Request, name: Annotated[str, Query(min_length=1, max_length=255)]) -> dict:
        safe = Path(name).name.strip()
        if not safe or safe.startswith("."):
            raise HTTPException(400, "Неверное имя файла")
        target = history.upload_dir() / safe
        with open(target, "wb") as f:
            async for chunk in request.stream():
                await run_in_threadpool(f.write, chunk)
        if target.stat().st_size == 0:
            shutil.rmtree(target.parent, ignore_errors=True)
            raise HTTPException(400, "Пустой файл")
        return submit(history.add(Path(safe).stem, target, owned=True))

    @app.get("/api/jobs/{job_id}")
    def read_job(job_id: str) -> dict:
        return job_view(get_job(job_id))

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        job = history.delete(job_id)
        if job is None:
            raise HTTPException(404, "Нет такой расшифровки")
        if job.cache_key and not history.uses_cache_key(job.cache_key):
            shutil.rmtree(cache_dir / job.cache_key, ignore_errors=True)
        bus.publish({"type": "deleted", "id": job_id})
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/retry")
    def retry(job_id: str) -> dict:
        job = get_job(job_id)
        if job.status in ("queued", "running"):
            return job.summary()
        history.update(job_id, status="queued", error=None)
        return submit(get_job(job_id))

    async def recompute(job: Job, settings: dict) -> dict:
        if job.status != "done":
            raise HTTPException(409, "Расшифровка ещё не готова")
        started = time.perf_counter()
        try:
            await asyncio.wrap_future(worker.tune(job.id, settings))
        except RuntimeError as e:
            raise HTTPException(422, str(e)) from e
        return {**job_view(get_job(job.id)), "tuned_in": round(time.perf_counter() - started, 2)}

    @app.post("/api/jobs/{job_id}/tune")
    async def tune(job_id: str, req: Tuning) -> dict:
        job = get_job(job_id)
        settings = req.model_dump()
        edits = job.settings.get("edits") or []
        # правки ссылаются на разметку говорящих; другая разметка — правки к ней не относятся
        changed = any(settings[k] != job.settings.get(k) for k in DIARIZATION_SETTINGS)
        settings["edits"] = [] if changed else edits
        view = await recompute(job, settings)
        return {**view, "edits_dropped": len(edits) if changed else 0}

    @app.put("/api/jobs/{job_id}/edits")
    async def set_edits(job_id: str, req: Edits) -> dict:
        job = get_job(job_id)
        if job.settings.get("stereo_split"):
            raise HTTPException(409, "В стерео-режиме говорящий задан каналом: правки не нужны")
        try:
            edits = [validate_edit(e) for e in req.edits]
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(422, f"Неверная правка: {e}") from e
        return await recompute(job, {**job.settings, "edits": edits})

    @app.get("/api/voices")
    def voices() -> dict:
        store = VoiceStore()
        return {"enabled": store.enabled, "profiles": store.list()}

    @app.put("/api/voices")
    def voices_settings(req: VoiceSettings) -> dict:
        VoiceStore().set_enabled(req.enabled)
        return voices()

    @app.delete("/api/voices")
    def voices_forget_all() -> dict:
        VoiceStore().delete_all()
        return voices()

    @app.delete("/api/voices/{profile_id}")
    def voices_forget(profile_id: str) -> dict:
        if not VoiceStore().delete(profile_id):
            raise HTTPException(404, "Нет такого голоса")
        return voices()

    @app.post("/api/jobs/{job_id}/voices")
    async def voices_save(job_id: str, req: VoiceSave) -> dict:
        job = get_job(job_id)
        store = VoiceStore()
        if not store.enabled:
            raise HTTPException(409, "Узнавание голосов выключено")
        try:
            embedding = await asyncio.wrap_future(worker.voice_of(job.id, req.speaker))
        except RuntimeError as e:
            raise HTTPException(422, str(e)) from e
        store.add(req.name.strip(), embedding)
        return voices()

    @app.post("/api/jobs/{job_id}/voices/match")
    async def voices_match(job_id: str) -> dict:
        job = get_job(job_id)
        return await recompute(job, dict(job.settings))

    @app.put("/api/jobs/{job_id}/names")
    def set_names(job_id: str, req: Names) -> dict:
        get_job(job_id)
        names = {k: v.strip()[:60] for k, v in req.names.items() if v and v.strip() and v.strip() != k}
        history.update(job_id, names=names)
        return {"names": names}

    @app.post("/api/jobs/{job_id}/export")
    def export(job_id: str, req: ExportRequest) -> dict:
        job = get_job(job_id)
        if job.status != "done":
            raise HTTPException(409, "Расшифровка ещё не готова")
        export_dir.mkdir(parents=True, exist_ok=True)
        path = _unique(export_dir / f"{job.title}.speakers.{req.format}")
        path.write_text(render(job, req.format), encoding="utf-8")
        exported.add(str(path))
        return {"path": str(path)}

    @app.post("/api/jobs/{job_id}/copy")
    def copy_text(job_id: str, req: ExportRequest) -> dict:
        job = get_job(job_id)
        text = render(job, req.format)
        # pbcopy без UTF-8 в окружении портит кириллицу (у приложений из Finder LANG не задан)
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), env={**os.environ, "LANG": "en_US.UTF-8"}, check=True)
        return {"chars": len(text)}

    @app.post("/api/reveal")
    def reveal(req: RevealRequest) -> dict:
        if req.path not in exported:  # показываем в Finder только то, что сами сохранили
            raise HTTPException(404, "Файл не найден")
        subprocess.run(["open", "-R", req.path], check=False)
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/audio")
    def audio(job_id: str) -> FileResponse:
        job = get_job(job_id)
        src = Path(job.source)
        if src.is_file() and src.suffix.lower() in PLAYABLE:
            return FileResponse(src, media_type=PLAYABLE[src.suffix.lower()])
        if job.cache_key and wav_path(cache_dir, job.cache_key).is_file():
            return FileResponse(wav_path(cache_dir, job.cache_key), media_type="audio/wav")
        raise HTTPException(404, "Звук недоступен: исходный файл перемещён")

    @app.get("/api/models")
    def download_state() -> dict:
        return downloads.state

    @app.post("/api/models/download")
    def download(req: DownloadRequest) -> dict:
        return downloads.start(req.token, req.model)

    @app.get("/api/events", response_class=EventSourceResponse)
    async def events() -> AsyncIterable[ServerSentEvent]:
        yield ServerSentEvent(data={"type": "hello"}, event="hello")
        async for event in bus.subscribe():
            yield ServerSentEvent(data=event, event=event["type"])

    app.frontend("/", directory=WEB_DIR)
    return app


# ---------- запуск ----------


def _watch_parent(parent_pid: int) -> None:
    """Приложение закрыли или оно упало: сервер и его ffmpeg уходят вместе с ним."""
    while True:
        time.sleep(1)
        if os.getppid() != parent_pid:
            os.killpg(os.getpgrp(), signal.SIGKILL)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gigaamx ui", description="Окно gigaamx: история, спикеры, экспорт.")
    ap.add_argument("--port", type=int, default=0, help="порт на 127.0.0.1 (по умолчанию свободный)")
    ap.add_argument("--no-open", action="store_true", help="не открывать браузер")
    ap.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)  # из gigaamx.app
    args = ap.parse_args(argv)

    import uvicorn

    if args.parent_pid:
        os.setpgrp()  # своя группа процессов: приложение гасит её целиком вместе с ffmpeg
        threading.Thread(target=_watch_parent, args=(args.parent_pid,), daemon=True).start()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # быстрый перезапуск на том же порту
    sock.bind(("127.0.0.1", args.port))
    sock.listen(128)  # до старта uvicorn подключения ждут в очереди, а не получают отказ
    port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"

    def ready():
        print(f"GIGAAMX_URL={url}", flush=True)
        if not args.parent_pid:
            print(f"Окно gigaamx: {url}  (остановить: Ctrl+C)", file=sys.stderr, flush=True)
            if not args.no_open:
                webbrowser.open(url)

    app = create_app(
        allowed_hosts={f"127.0.0.1:{port}", f"localhost:{port}"},
        on_ready=ready,
        exit_on_shutdown=True,
    )
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=1))
    server.run(sockets=[sock])
    return 0


if __name__ == "__main__":
    sys.exit(main())
