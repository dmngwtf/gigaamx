"""Базовые структуры: реплика диаризации, слово, высказывание."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    """Отрезок речи одного говорящего по данным диаризации."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: str | None = None
    overlap: bool = False  # слово попало в участок, где говорят двое и больше
    confidence: float | None = None  # вероятность, что говорящий верен (gigaamx.confidence)

    @property
    def is_punct(self) -> bool:
        return not any(ch.isalnum() for ch in self.text)


@dataclass
class Aside:
    """Короткая реакция слушателя («угу»), показанная внутри чужой реплики."""

    speaker: str
    text: str
    start: float
    end: float


@dataclass
class Utterance:
    speaker: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    asides: list[Aside] = field(default_factory=list)

    @property
    def text(self) -> str:
        words = list(self.words)
        while words and words[-1].is_punct:  # висящее «—» в конце реплики
            words.pop()
        parts = [(w.start, w.text.strip()) for w in words]
        parts += [(a.start, f"({a.speaker}: {a.text})") for a in self.asides]
        parts.sort(key=lambda p: p[0])
        return " ".join(t for _, t in parts if t)

    @property
    def confidence(self) -> float | None:
        """Средняя по словам уверенность в говорящем (с весом длительности)."""
        ws = [(w.confidence, max(w.end - w.start, 0.05)) for w in self.words if w.confidence is not None]
        total = sum(d for _, d in ws)
        return sum(c * d for c, d in ws) / total if total else None

    @property
    def spoken_text(self) -> str:
        """Текст без вставок слушателей."""
        return " ".join(w.text.strip() for w in self.words if w.text.strip())
