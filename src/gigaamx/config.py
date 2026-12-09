"""Конфигурация пайплайна и пресеты.

Значения по умолчанию — штатные параметры pyannote speaker-diarization-3.1 плюс пороги очистки,
снятые с реальной записи (см. комментарии). Пресеты задают ожидания о числе говорящих и политику
бэкченнелов; гиперпараметры кластеризации в них не подкручены, потому что подбирать их не на чем.
С кэшем любой параметр ниже ASR перебирается за секунды.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path

PYANNOTE_31_THRESHOLD = 0.7045654963945799  # clustering.threshold из config.yaml 3.1


def default_models_dir() -> Path:
    """GIGAAMX_MODELS → models/ в корне клона (если есть) → ~/.local/share/gigaamx/models.
    Последний вариант общий для клона и `uv tool install`: туда же качает gigaamx-download."""
    env = os.environ.get("GIGAAMX_MODELS")
    if env:
        return Path(env).expanduser()
    project = Path(__file__).resolve().parents[2] / "models"  # src/gigaamx/config.py → корень клона
    if project.is_dir():
        return project
    return default_data_dir() / "models"


def default_data_dir() -> Path:
    """~/.local/share/gigaamx: модели (если не в клоне) и история окна приложения."""
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "gigaamx"


def default_cache_dir() -> Path:
    env = os.environ.get("GIGAAMX_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "gigaamx"


@dataclass
class DiarizationConfig:
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    threshold: float = PYANNOTE_31_THRESHOLD
    min_cluster_size: int = 12
    method: str = "centroid"
    min_duration_off: float = 0.0
    device: str = "mps"


@dataclass
class CleanupConfig:
    phantoms: bool = True
    phantom_voice: bool = True  # слияние по сходству голоса
    phantom_context: bool = True  # слияние по соседним репликам, когда эмбеддинг ненадёжен
    # Кандидат в фантомы: меньше этой доли речи или ни одной реплики длиннее phantom_short_turn.
    phantom_max_share: float = 0.10
    phantom_short_turn: float = 1.0
    phantom_short_turn_max_share: float = 0.25  # собеседник с ответами «да/нет» на четверть звонка — не фантом
    # Слияние по голосу. dev-часть эталона (bench/study.py → phantom): фантомы похожи на своего говорящего
    # на 0,55–0,72, живые тихие участники на ближайшего — на 0,20–0,44; перекрёстная проверка выбрала 0,50.
    # Взято 0,60: на dev почти та же ошибка, а живой тихий участник с 0,57 из записи, по которой
    # подбирались пороги 0.4, остаётся отдельным — слить живого дороже, чем оставить фантома.
    phantom_min_cosine: float = 0.60
    phantom_min_embeddings: int = 3  # меньше — эмбеддинг ненадёжен, решает контекст
    context_window: float = 3.0
    # Реплики короче 0,1 с не вмещают слова; перескок A–B–A с B ≤ 0,25 с — артефакт
    # (на эталоне половина таких B короче 0,25 с, а слова длиннее).
    min_turn: float = 0.10
    flip_max: float = 0.25
    merge_gap: float = 0.5


@dataclass
class AsrConfig:
    model: str = "v3_rnnt"
    max_chunk: float = 20.0  # штатная нарезка gigaam-mlx давала куски до 30 с
    min_chunk: float = 1.0  # короткие куски расширяются до 1 с за счёт тишины вокруг
    vad_pad: float = 0.2
    vad_merge_gap: float = 0.7
    batch_size: int = 4
    silence_db: float = -55.0
    max_chars_per_sec: float = 30.0  # на эталоне максимум 17 симв/с
    max_repeats: int = 6


@dataclass
class AlignConfig:
    collar: float = 0.1
    smooth_sentences: bool = True
    sentence_gap: float = 0.5  # пауза длиннее — граница предложения, даже без точки
    flip_words: int = 3
    flip_seconds: float = 1.5
    paragraph_gap: float = 4.0
    backchannels: str = "compact"  # compact | drop | keep
    backchannel_gap: float = 2.0  # реакция звучит сразу после чужой речи; позже — это уже ответ


@dataclass
class Config:
    preset: str = "auto"
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    cleanup: CleanupConfig = field(default_factory=CleanupConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    align: AlignConfig = field(default_factory=AlignConfig)
    stereo_split: bool = False
    stereo_bleed_db: float = 6.0
    names: list[str] = field(default_factory=list)
    edits: list[dict] = field(default_factory=list)  # ручные правки говорящих (gigaamx.edits)
    voices: bool = False  # узнавать говорящих по сохранённым голосовым профилям (gigaamx.voices)
    # подсказка числа говорящих (gigaamx.hint): на dev угадывала чаще выбора pyannote, на test реже —
    # поэтому выключена по умолчанию (docs/report.md)
    speaker_hint: bool = False
    models_dir: Path = field(default_factory=default_models_dir)
    cache_dir: Path = field(default_factory=default_cache_dir)
    use_cache: bool = True

    @classmethod
    def from_preset(cls, name: str = "auto", **overrides) -> Config:
        """Пресет плюс переопределения: поля верхнего уровня или вложенные (num_speakers, threshold…)."""
        if name not in PRESETS:
            raise ValueError(f"Нет пресета {name!r}. Есть: {', '.join(PRESETS)}")
        cfg = cls(preset=name)
        for section, values in PRESETS[name].items():
            _set_fields(getattr(cfg, section), values)
        cfg.apply(**overrides)
        return cfg

    def apply(self, **overrides) -> Config:
        sections = {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if dataclasses.is_dataclass(getattr(self, f.name))
        }
        for key, value in overrides.items():
            if value is None:
                continue
            if hasattr(self, key) and key not in sections:
                setattr(self, key, value)
                continue
            owners = [s for s in sections.values() if key in {f.name for f in dataclasses.fields(s)}]
            if len(owners) != 1:
                raise ValueError(f"Неизвестный параметр: {key}")
            setattr(owners[0], key, value)
        return self

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["models_dir"], d["cache_dir"] = str(self.models_dir), str(self.cache_dir)
        return d


def _set_fields(obj, values: dict) -> None:
    for key, value in values.items():
        setattr(obj, key, value)


PRESETS: dict[str, dict[str, dict]] = {
    # Число говорящих неизвестно: штатная 3.1 + очистка фантомов.
    "auto": {},
    # Звонок: двое (иногда один говорит почти всё время).
    "call": {"diarization": {"max_speakers": 2}},
    # Интервью: ведущий и один-два гостя.
    "interview": {"diarization": {"min_speakers": 2, "max_speakers": 3}},
    # Созвон/встреча: минимум двое, верхней границы нет; реакции слушателей сворачиваются.
    "meeting": {"diarization": {"min_speakers": 2}},
}
