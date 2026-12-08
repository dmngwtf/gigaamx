"""Кэш промежуточных стадий на диск: ~/.cache/gigaamx/<ключ записи>/<стадия>.

Ключ записи считается по содержимому файла, поэтому переименование кэш не сбрасывает,
а любая правка звука — сбрасывает. Ключ стадии — хэш параметров, от которых она зависит.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

_MB = 1 << 20


def source_key(path: Path, full_limit: int = 256 * _MB, blocks: int = 64, block: int = 64 * 1024) -> str:
    """Файлы до full_limit хэшируются целиком; большие (видео) — размер и 64 блока равномерно."""
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        if size <= full_limit:
            for chunk in iter(lambda: f.read(4 * _MB), b""):
                h.update(chunk)
        else:
            for i in range(blocks):
                f.seek(i * (size - block) // (blocks - 1))
                h.update(f.read(block))
    return h.hexdigest()[:20]


def params_key(**params) -> str:
    blob = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


class StageCache:
    """enabled=False: прочитанное из кэша игнорируется, но результаты всё равно сохраняются."""

    def __init__(self, root: Path, key: str, enabled: bool = True):
        self.dir = Path(root).expanduser() / key
        self.enabled = enabled

    def path(self, name: str) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        return self.dir / name

    def has(self, name: str) -> bool:
        return self.enabled and (self.dir / name).exists()

    def save_json(self, name: str, obj) -> Path:
        dst = self.path(name)
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        tmp.replace(dst)
        return dst

    def load_json(self, name: str):
        return json.loads((self.dir / name).read_text(encoding="utf-8"))
