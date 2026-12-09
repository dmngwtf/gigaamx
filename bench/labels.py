"""Своя запись в приватный эталон из расшифровки, исправленной в окне gigaamx.

uv run python -m bench label расшифровка.json запись.m4a [--split test] [--id имя] [--checked]

Окно выгружает «Данные · JSON» вместе со списком правок и пометкой labeling. Команда кладёт
в $GIGAAMX_BENCH_PRIVATE копию звука <id>.<расширение>, <id>.rttm (реплики по словам),
<id>.ref.json (текст по говорящим, реакции слушателя — kind=backchannel) и <id>.meta.json.
Нетронутая расшифровка эталоном не считается: её ошибки совпали бы с ошибками системы.
Если вы проверили её и править было нечего, добавьте --checked.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from .formats import Seg, sha256, write_ref, write_rttm


def private_dir() -> Path:
    root = os.environ.get("GIGAAMX_BENCH_PRIVATE")
    if not root:
        raise SystemExit("Задайте GIGAAMX_BENCH_PRIVATE: папку для своих записей вне репозитория")
    path = Path(root).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _label(name: str) -> str:
    """В RTTM поля разделены пробелами: «Анна Петрова» → «Анна_Петрова»."""
    return "_".join(str(name).split()) or "?"


def turns_from_utterances(utterances: list[dict], max_gap: float = 0.5) -> list[tuple[float, float, str]]:
    """Реплики по словам в порядке расшифровки (как RTTM из окна) плюс реакции слушателя отдельными репликами."""
    turns: list[list] = []
    for u in utterances:
        spk = _label(u["speaker"])
        for w in u.get("words", []):
            if not any(ch.isalnum() for ch in w["text"]):
                continue
            a, b = float(w["start"]), float(w["end"])
            if turns and turns[-1][2] == spk and a - turns[-1][1] <= max_gap:
                turns[-1][1] = max(turns[-1][1], b)
            else:
                turns.append([a, b, spk])
    asides = [
        (float(x["start"]), float(x["end"]), _label(x["speaker"])) for u in utterances for x in u.get("asides", [])
    ]
    return sorted([(a, b, s) for a, b, s in turns] + asides)


def segments_from_utterances(utterances: list[dict]) -> list[Seg]:
    segs = [Seg(_label(u["speaker"]), float(u["start"]), float(u["end"]), u.get("text", "")) for u in utterances]
    segs += [
        Seg(_label(x["speaker"]), float(x["start"]), float(x["end"]), x.get("text", ""), kind="backchannel")
        for u in utterances
        for x in u.get("asides", [])
    ]
    return sorted(segs, key=lambda s: (s.start, s.end))


def add_recording(
    transcript: Path,
    audio: Path,
    split: str = "test",
    rec_id: str | None = None,
    checked: bool = False,
    out_dir: Path | None = None,
) -> Path:
    """Возвращает путь к RTTM новой записи."""
    data = json.loads(Path(transcript).read_text(encoding="utf-8"))
    utterances = data.get("utterances")
    if not utterances:
        raise SystemExit("В файле нет реплик: нужна выгрузка «Данные · JSON» из окна gigaamx")
    if data.get("labeling") != "manual-corrected" and not checked:
        raise SystemExit(
            "В расшифровке нет правок. Исправьте её в окне и выгрузите заново, "
            "а если проверили и править было нечего, добавьте --checked"
        )
    audio = Path(audio)
    out = out_dir or private_dir()
    # имя записи не берём из имени файла: в нём часто есть имена людей или названия встреч
    rec_id = rec_id or "private-" + hashlib.sha1(sha256(audio).encode()).hexdigest()[:10]
    dst = out / f"{rec_id}{audio.suffix.lower()}"
    if dst.resolve() != audio.resolve():
        shutil.copy2(audio, dst)
    write_rttm(out / f"{rec_id}.rttm", rec_id, turns_from_utterances(utterances))
    write_ref(out / f"{rec_id}.ref.json", segments_from_utterances(utterances))
    meta = {"split": split, "labeling": "manual-corrected", "edits": len(data.get("edits") or [])}
    (out / f"{rec_id}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return out / f"{rec_id}.rttm"
