"""Голосовые профили: средний отпечаток голоса (эмбеддинг WeSpeaker) → имя.

Голос — биометрические персональные данные, поэтому:
- профили работают только после явного включения (по умолчанию выключены);
- хранятся только на этом компьютере, в одном файле ~/.local/share/gigaamx/voices.json (права 600);
- удаляются по одному или все сразу, вместе с файлом.

Узнавание: центроид каждого итогового говорящего сравнивается с профилями по косинусу; имя
предлагается, если сходство не ниже порога и профиль не достался более похожему говорящему.
Порог подобран на dev-части эталона (bench/study.py → profiles).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import numpy as np

from .config import default_data_dir

# Порог узнавания (bench/results/study-profiles.json, 115 дикторов dev, профиль и запрос — разные клипы):
# правило «чужой голос не чаще 0,1% пар» даёт 0,61 (свои — 99,1%); берём 0,70 — чужие 0,02%, свои 98,3%:
# Common Voice — чистое чтение, на реальных записях разброс больше, ложное узнавание хуже пропуска.
MIN_COSINE = 0.70


def default_path() -> Path:
    return default_data_dir() / "voices.json"


class VoiceStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or default_path()).expanduser()

    def _load(self) -> dict:
        if not self.path.exists():
            return {"enabled": False, "profiles": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".part")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        tmp.replace(self.path)

    @property
    def enabled(self) -> bool:
        return bool(self._load().get("enabled"))

    def set_enabled(self, on: bool) -> None:
        data = self._load()
        data["enabled"] = bool(on)
        self._save(data)

    def list(self) -> list[dict]:
        return [{k: p[k] for k in ("id", "name", "created", "recordings")} for p in self._load()["profiles"]]

    def add(self, name: str, embedding) -> dict:
        """Новый профиль или уточнение существующего с тем же именем (среднее по записям)."""
        data = self._load()
        if not data.get("enabled"):
            raise PermissionError("Голосовые профили выключены")
        name = name.strip()[:60]
        if not name:
            raise ValueError("Нужно имя")
        v = _unit(embedding)
        if v is None:
            raise ValueError("Нет отпечатка голоса для этого говорящего")
        for p in data["profiles"]:
            if p["name"] == name:
                n = p["recordings"]
                p["embedding"] = (_unit(np.asarray(p["embedding"]) * n + v) * 1.0).tolist()
                p["recordings"] = n + 1
                self._save(data)
                return {k: p[k] for k in ("id", "name", "created", "recordings")}
        p = {
            "id": uuid.uuid4().hex[:10],
            "name": name,
            "embedding": v.tolist(),
            "created": time.time(),
            "recordings": 1,
        }
        data["profiles"].append(p)
        self._save(data)
        return {k: p[k] for k in ("id", "name", "created", "recordings")}

    def delete(self, profile_id: str) -> bool:
        data = self._load()
        kept = [p for p in data["profiles"] if p["id"] != profile_id]
        if len(kept) == len(data["profiles"]):
            return False
        data["profiles"] = kept
        self._save(data)
        return True

    def delete_all(self) -> None:
        """Все профили и сам файл. Включение тоже сбрасывается."""
        self.path.unlink(missing_ok=True)

    def match(self, centroids: dict[str, object], min_cosine: float = MIN_COSINE) -> dict[str, dict]:
        """Говорящий → {"name", "similarity"}; каждый профиль достаётся не больше чем одному говорящему."""
        data = self._load()
        if not data.get("enabled") or not data["profiles"]:
            return {}
        pairs = []
        for spk, c in centroids.items():
            u = _unit(c)
            if u is None:
                continue
            for p in data["profiles"]:
                pairs.append((float(u @ _unit(p["embedding"])), spk, p["name"]))
        out: dict[str, dict] = {}
        used = set()
        for sim, spk, name in sorted(pairs, reverse=True):
            if sim < min_cosine:
                break
            if spk in out or name in used:
                continue
            out[spk] = {"name": name, "similarity": round(sim, 3)}
            used.add(name)
        return out


def _unit(v) -> np.ndarray | None:
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if np.isfinite(v).all() and n > 0 else None
