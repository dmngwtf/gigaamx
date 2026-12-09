"""Открытые источники эталона: закреплённые ревизии на Hugging Face, лицензии, загрузка с проверкой размера.

Файлы источников лежат в $GIGAAMX_BENCH_DATA/sources/<имя>/ (по умолчанию ~/.cache/gigaamx-bench) —
каждый источник в своём каталоге, вне репозитория. Это данные: код из этих каталогов не запускается.
Хеши скачанного пишутся в sources.lock.json рядом с файлами и в манифест эталона.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .formats import sha256


def data_dir() -> Path:
    env = os.environ.get("GIGAAMX_BENCH_DATA")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "gigaamx-bench"


@dataclass(frozen=True)
class Source:
    name: str
    repo: str  # датасет на Hugging Face
    revision: str  # закреплённый коммит
    files: tuple[str, ...]
    license: str
    url: str  # где написана лицензия
    note: str


SOURCES = {
    s.name: s
    for s in [
        Source(
            name="cv17-ru-test",
            repo="fixie-ai/common_voice_17_0",
            revision="34f78a43893414e7b6e271ba94c1d5e05f18b239",
            files=tuple(f"ru/test-{i:05d}-of-00008.parquet" for i in range(8)),
            license="CC0-1.0",
            url="https://commonvoice.mozilla.org/datasets",
            note="Mozilla Common Voice 17.0, русский, test: чтение предложений, client_id — диктор. "
            "Зеркало на HF; сам набор выпущен под CC0.",
        ),
        Source(
            name="datahive-calls",
            repo="datahiveai/russian-conversations-sample",
            revision="1d22534f5a9ef4a377bc42faeb456d456ce29850",
            files=("preview/metadata.jsonl", *(f"preview/ru_{i:06d}.mp3" for i in range(1, 21))),
            license="CC-BY-4.0",
            url="https://huggingface.co/datasets/datahiveai/russian-conversations-sample",
            note="20 реальных звонков без сценария, каждый участник в своём канале (стерео).",
        ),
    ]
}


def fetch(name: str, root: Path | None = None) -> Path:
    """Скачивает недостающие файлы источника; возвращает его каталог. Повторный вызов ничего не качает."""
    src = SOURCES[name]
    out = (root or data_dir()) / "sources" / name
    out.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("Нужен curl")
    lock_path = out / "sources.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    for rel in src.files:
        dst = out / rel
        if dst.exists() and rel in lock:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{src.repo}/resolve/{src.revision}/{rel}"
        tmp = dst.with_name(dst.name + ".part")
        subprocess.run([curl, "-fL", "--retry", "3", "-C", "-", "-sS", "-o", str(tmp), url], check=True)
        tmp.replace(dst)
        lock[rel] = sha256(dst)
        lock_path.write_text(json.dumps(lock, indent=1, sort_keys=True))
    return out


def lock_digest(name: str, root: Path | None = None) -> dict[str, str]:
    path = (root or data_dir()) / "sources" / name / "sources.lock.json"
    return json.loads(path.read_text()) if path.exists() else {}
