"""Диагностический отчёт прогона."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from .hint import format_hint
from .summary import Summary, format_summary

BACKCHANNEL_MODES = {"compact": "свёрнуты во вставки", "drop": "убраны", "keep": "оставлены"}


def _num(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


@dataclass
class Phase:
    name: str
    seconds: float
    cached: bool = False


@dataclass
class Report:
    source: str = ""
    duration: float = 0.0
    mode: str = "диаризация"
    speakers_raw: int = 0
    speakers_final: int = 0
    merges: list[dict] = field(default_factory=list)  # source/target уже в отображаемых именах
    silent_speakers: int = 0
    micro_removed: int = 0
    flips_smoothed: int = 0
    words_reassigned: int = 0
    overlap_ratio: float = 0.0
    overlap_words: int = 0
    backchannels: int = 0
    backchannel_mode: str = "compact"
    asr_model: str = ""
    asr_chunks: int = 0
    asr_longest_chunk: float = 0.0
    asr_dropped: dict[str, int] = field(default_factory=dict)
    asr_collapsed: int = 0
    stereo_bleed_dropped: int = 0
    device: str = ""
    speaker_hint: dict | None = None  # {"likely": 3, "possible": 4, "plateaus": [...]}
    words_edited: int = 0
    voice_matches: list[dict] = field(default_factory=list)  # [{"speaker", "name", "similarity"}]
    summary: dict = field(default_factory=dict)  # gigaamx.summary.Summary
    name_suggestions: list[dict] = field(default_factory=list)  # [{"speaker", "name", "quote", "start", ...}]
    labels: dict = field(default_factory=dict)  # «Спикер N» → внутренняя метка (на неё ссылаются правки)
    phases: list[Phase] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def format(self) -> str:
        total = sum(p.seconds for p in self.phases)
        lines = [f"Готово: {_num(self.duration / 60)} мин записи за {_num(total)} с"]
        if self.mode == "стерео":
            lines.append(
                f"Говорящие: по каналам ({self.speakers_final}); "
                f"эхо соседнего канала убрано: {self.stereo_bleed_dropped} слов"
            )
        else:
            hint = format_hint(self.speaker_hint)
            lines.append(
                f"Спикеры: {self.speakers_raw} → {self.speakers_final}" + (f" (по голосам {hint})" if hint else "")
            )
            for m in self.merges:
                why = (
                    f"голос похож ({_num(m['similarity'], 2)})"
                    if m["method"] == "голос"
                    else "эмбеддинг ненадёжен, по контексту"
                )
                lines.append(
                    f"  • фантом → {m['target']}: {why}; {_num(m['duration'])} с речи ({_num(m['share'] * 100)}%)"
                )
            if self.silent_speakers:
                lines.append(f"  • без распознанных слов (шум): {self.silent_speakers}")
        details = [f"наложения речи {_num(self.overlap_ratio * 100)}%"]
        if self.backchannels:
            mode = BACKCHANNEL_MODES.get(self.backchannel_mode, self.backchannel_mode)
            details.append(f"реакции слушателей: {self.backchannels} ({mode})")
        if self.mode != "стерео":
            details.append(
                f"перескоков сглажено: {self.flips_smoothed + self.micro_removed}, "
                f"слов переназначено: {self.words_reassigned}"
            )
        lines.append(" · ".join(details))
        if self.words_edited:
            lines.append(f"Ручные правки: говорящий изменён у {self.words_edited} слов")
        for x in self.name_suggestions:
            lines.append(f"Похоже, {x['speaker']} — {x['name']}: «{x['quote']}»")
        for m in self.voice_matches:
            lines.append(f"Узнан по голосу: {m['speaker']} — {m['name']} ({_num(m['similarity'], 2)})")
        if self.summary:
            lines += format_summary(Summary(**self.summary))
        asr = f"ASR {self.asr_model}: {self.asr_chunks} кусков, самый длинный {_num(self.asr_longest_chunk)} с"
        dropped = sum(self.asr_dropped.values())
        if dropped or self.asr_collapsed:
            asr += f"; отброшено как мусор: {dropped}, свёрнуто повторов: {self.asr_collapsed}"
        lines.append(asr)
        lines.append(
            "Фазы: " + " · ".join(f"{p.name} {_num(p.seconds)} с" + (" (кэш)" if p.cached else "") for p in self.phases)
        )
        lines += [f"! {n}" for n in self.notes]
        return "\n".join(lines)
