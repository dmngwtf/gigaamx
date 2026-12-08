"""История расшифровок окна приложения: SQLite в ~/.local/share/gigaamx/history.

Результат хранится целиком (как в экспорте JSON), поэтому прошлые расшифровки открываются
мгновенно, без загрузки моделей. Имена спикеров лежат отдельно и накладываются при показе и экспорте.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_SETTINGS = {"preset": "auto", "num_speakers": None, "stereo_split": False, "backchannels": "compact"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    owned INTEGER NOT NULL DEFAULT 0,
    created REAL NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    duration REAL,
    speakers INTEGER,
    cache_key TEXT,
    settings TEXT NOT NULL,
    names TEXT NOT NULL DEFAULT '{}',
    result TEXT
)
"""
_JSON_FIELDS = ("settings", "names", "result")


@dataclass
class Job:
    id: str
    title: str
    source: str
    owned: bool  # файл загружен через окно и лежит в каталоге истории
    created: float
    status: str  # queued | running | done | error
    error: str | None = None
    duration: float | None = None
    speakers: int | None = None
    cache_key: str | None = None
    settings: dict = field(default_factory=lambda: dict(DEFAULT_SETTINGS))
    names: dict = field(default_factory=dict)  # метка («Спикер 1») → имя
    result: dict | None = None

    def summary(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "created": self.created,
            "status": self.status,
            "error": self.error,
            "duration": self.duration,
            "speakers": self.speakers,
            "source_exists": Path(self.source).is_file(),
        }


class History:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser()
        self.uploads = self.root / "uploads"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.root / "history.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._db:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _row(self, row: sqlite3.Row | None) -> Job | None:
        if row is None:
            return None
        data = dict(row)
        for key in _JSON_FIELDS:
            data[key] = json.loads(data[key]) if data[key] else None
        data["owned"] = bool(data["owned"])
        data["names"] = data["names"] or {}
        data["settings"] = {**DEFAULT_SETTINGS, **(data["settings"] or {})}
        return Job(**data)

    def add(self, title: str, source: Path, owned: bool = False, settings: dict | None = None) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            title=title,
            source=str(source),
            owned=owned,
            created=time.time(),
            status="queued",
            settings={**DEFAULT_SETTINGS, **(settings or {})},
        )
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO jobs (id, title, source, owned, created, status, settings) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (job.id, job.title, job.source, int(owned), job.created, job.status, json.dumps(job.settings)),
            )
        return job

    def upload_dir(self) -> Path:
        """Каталог под загружаемый через окно файл: одна загрузка — один подкаталог."""
        path = self.uploads / uuid.uuid4().hex[:12]
        path.mkdir(parents=True)
        return path

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._row(self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())

    def list(self) -> list[Job]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, title, source, owned, created, status, error, duration, speakers, cache_key, "
                "settings, names, NULL AS result FROM jobs ORDER BY created DESC"
            ).fetchall()
        return [self._row(r) for r in rows]

    def update(self, job_id: str, **fields) -> None:
        if not fields:
            return
        values = [json.dumps(v, ensure_ascii=False) if k in _JSON_FIELDS else v for k, v in fields.items()]
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self._lock, self._db:
            self._db.execute(f"UPDATE jobs SET {sets} WHERE id = ?", (*values, job_id))

    def delete(self, job_id: str) -> Job | None:
        """Удаляет запись и загруженную копию файла. Кэш стадий чистит вызывающий: он общий с CLI."""
        job = self.get(job_id)
        if job is None:
            return None
        with self._lock, self._db:
            self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        if job.owned:
            src = Path(job.source)
            if src.parent.parent == self.uploads:
                shutil.rmtree(src.parent, ignore_errors=True)
        return job

    def uses_cache_key(self, key: str) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM jobs WHERE cache_key = ? LIMIT 1", (key,)).fetchone() is not None

    def mark_interrupted(self) -> int:
        """Задачи, оставшиеся в очереди после закрытия приложения."""
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE jobs SET status = 'error', error = ? WHERE status IN ('queued', 'running')",
                ("Обработка прервана: приложение было закрыто",),
            )
        return cur.rowcount
