"""Форматы эталона: RTTM (кто когда говорит), ref.json (текст по говорящим), манифест.

ref.json — список сегментов SegLST-подобного вида:
    {"speaker": "S1", "start": 1.20, "end": 3.85, "words": "текст как в источнике", "kind": "turn"}
kind: turn — обычная реплика, backchannel — короткая реакция слушателя («угу»).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Seg:
    speaker: str
    start: float
    end: float
    words: str = ""
    kind: str = "turn"


def write_rttm(path: Path, rec_id: str, turns: list[tuple[float, float, str]]) -> None:
    lines = [
        f"SPEAKER {rec_id} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>" for s, e, spk in sorted(turns) if e - s > 0
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_rttm(path: Path) -> list[tuple[float, float, str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            start, dur = float(parts[3]), float(parts[4])
            out.append((start, start + dur, parts[7]))
    return sorted(out)


def write_ref(path: Path, segs: list[Seg]) -> None:
    data = [asdict(s) for s in sorted(segs, key=lambda s: (s.start, s.end))]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")


def read_ref(path: Path) -> list[Seg]:
    return [Seg(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Recording:
    """Запись эталона. Файлы лежат в каталоге данных (вне репозитория): <id>.wav, <id>.rttm, <id>.ref.json."""

    id: str
    set: str  # live | synth | stereo
    split: str  # dev | test
    source: str  # откуда звук (корпус, ссылка)
    license: str
    labeling: str  # synthetic-exact | manual-scratch | manual-corrected
    duration: float = 0.0
    n_speakers: int = 0
    channels: int = 1
    sha256: dict[str, str] = field(default_factory=dict)  # wav/rttm/ref → хеш
    params: dict = field(default_factory=dict)  # как собрана (для синтетики)
    private: bool = False  # приватные записи: в отчёт попадают только сводные цифры


def load_manifest(path: Path) -> list[Recording]:
    return [Recording(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))["recordings"]]


def save_manifest(path: Path, recs: list[Recording], meta: dict | None = None) -> None:
    data = {**(meta or {}), "recordings": [asdict(r) for r in sorted(recs, key=lambda r: r.id)]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
