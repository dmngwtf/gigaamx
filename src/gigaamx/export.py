"""Экспорт: txt и md для чтения, json для программ, srt для плееров."""

from __future__ import annotations

import json
from pathlib import Path

from .types import Utterance

FORMATS = ("txt", "md", "json", "srt")


def clock(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def srt_time(sec: float) -> str:
    ms = round(max(sec, 0.0) * 1000)
    return f"{ms // 3_600_000:02d}:{ms % 3_600_000 // 60_000:02d}:{ms % 60_000 // 1000:02d},{ms % 1000:03d}"


def to_txt(utts: list[Utterance]) -> str:
    return "\n\n".join(f"[{clock(u.start)}] {u.speaker}: {u.text}" for u in utts) + "\n"


def to_md(utts: list[Utterance], title: str) -> str:
    blocks = [f"# {title}"]
    blocks += [f"**{u.speaker}** · `{clock(u.start)}`  \n{u.text}" for u in utts]
    return "\n\n".join(blocks) + "\n"


def srt_cues(utts: list[Utterance], max_seconds: float = 7.0, max_chars: int = 84) -> list[tuple[float, float, str]]:
    """Длинные высказывания режутся на субтитры по границам слов."""
    cues = []
    for u in utts:
        tokens = sorted(
            [(w.start, w.end, w.text.strip()) for w in u.words if w.text.strip()]
            + [(a.start, a.end, f"({a.speaker}: {a.text})") for a in u.asides],
            key=lambda t: t[0],
        )
        cur: list[tuple[float, float, str]] = []
        for tok in tokens:
            text = " ".join(t[2] for t in [*cur, tok])
            if cur and (tok[1] - cur[0][0] > max_seconds or len(text) > max_chars):
                cues.append(
                    (cur[0][0], max(cur[-1][1], cur[0][0] + 0.3), f"{u.speaker}: " + " ".join(t[2] for t in cur))
                )
                cur = []
            cur.append(tok)
        if cur:
            cues.append((cur[0][0], max(cur[-1][1], cur[0][0] + 0.3), f"{u.speaker}: " + " ".join(t[2] for t in cur)))
    return cues


def to_srt(utts: list[Utterance]) -> str:
    return "".join(
        f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{text}\n\n" for i, (s, e, text) in enumerate(srt_cues(utts), 1)
    )


def to_json(result) -> dict:
    return {
        "source": str(result.source),
        "duration": round(result.duration, 3),
        "speakers": sorted(
            {u.speaker for u in result.utterances} | {a.speaker for u in result.utterances for a in u.asides}
        ),
        "utterances": [
            {
                "speaker": u.speaker,
                "start": round(u.start, 3),
                "end": round(u.end, 3),
                "text": u.text,
                **({"speaker_confidence": round(u.confidence, 3)} if u.confidence is not None else {}),
                "words": [
                    {
                        "text": w.text,
                        "start": w.start,
                        "end": w.end,
                        **({"overlap": True} if w.overlap else {}),
                        **({"speaker_confidence": w.confidence} if w.confidence is not None else {}),
                    }
                    for w in u.words
                ],
                **(
                    {
                        "asides": [
                            {"speaker": a.speaker, "text": a.text, "start": a.start, "end": a.end} for a in u.asides
                        ]
                    }
                    if u.asides
                    else {}
                ),
            }
            for u in result.utterances
        ],
        "report": result.report.to_dict(),
        "config": result.config.to_dict(),
    }


def write(result, base: Path, formats) -> list[Path]:
    """base — путь без расширения, например «запись.speakers»."""
    unknown = set(formats) - set(FORMATS)
    if unknown:
        raise ValueError(f"Неизвестные форматы: {', '.join(sorted(unknown))}")
    render = {
        "txt": lambda: to_txt(result.utterances),
        "md": lambda: to_md(result.utterances, result.source.stem),
        "json": lambda: json.dumps(to_json(result), ensure_ascii=False, indent=1),
        "srt": lambda: to_srt(result.utterances),
    }
    paths = []
    for fmt in FORMATS:
        if fmt in formats:
            path = base.with_name(f"{base.name}.{fmt}")
            path.write_text(render[fmt](), encoding="utf-8")
            paths.append(path)
    return paths
