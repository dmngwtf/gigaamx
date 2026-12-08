"""pyannote speaker-diarization-3.1 в двух частях.

1. Признаки (дорого, кэшируется): сегментация segmentation-3.0, мгновенное число говорящих,
   эмбеддинги WeSpeaker для каждой пары (окно, локальный говорящий).
2. Сборка (дёшево, на каждом запуске): агломеративная кластеризация, реконструкция обычной
   и эксклюзивной (без наложений) разметки.

Шаги повторяют SpeakerDiarization.apply из pyannote.audio 4.2 и вызывают его же функции, поэтому
результат совпадает со штатным конвейером, а смена числа спикеров или порогов не гоняет модели.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
import io
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .audio import AUDIO_VERSION, SR
from .config import DiarizationConfig
from .memory import free_torch
from .types import Turn

FEATURES_VERSION = 1


@dataclass
class DiarFeatures:
    seg: np.ndarray  # (окна, кадры, локальные говорящие)
    seg_window: tuple[float, float, float]  # start, duration, step
    count: np.ndarray  # (кадры, 1) — мгновенное число говорящих
    count_window: tuple[float, float, float]
    emb: np.ndarray  # (окна, локальные говорящие, размерность)
    metric: str
    device: str

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".part.npz")
        np.savez_compressed(
            tmp,
            seg=self.seg,
            seg_window=np.array(self.seg_window),
            count=self.count,
            count_window=np.array(self.count_window),
            emb=self.emb,
            metric=np.array(self.metric),
            device=np.array(self.device),
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> DiarFeatures:
        z = np.load(path, allow_pickle=False)
        return cls(
            seg=z["seg"],
            seg_window=tuple(z["seg_window"].tolist()),
            count=z["count"],
            count_window=tuple(z["count_window"].tolist()),
            emb=z["emb"],
            metric=str(z["metric"]),
            device=str(z["device"]),
        )


@dataclass
class Diarization:
    turns: list[Turn]  # с наложениями
    exclusive: list[Turn]  # в каждый момент не больше одного говорящего
    centroids: dict[str, np.ndarray]
    n_embeddings: dict[str, int]  # эмбеддинги, на которых pyannote обучал кластер
    notes: list[str] = dataclasses.field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "turns": [[t.start, t.end, t.speaker] for t in self.turns],
            "exclusive": [[t.start, t.end, t.speaker] for t in self.exclusive],
            "centroids": {k: v.tolist() for k, v in self.centroids.items()},
            "n_embeddings": self.n_embeddings,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, d: dict) -> Diarization:
        return cls(
            turns=[Turn(*t) for t in d["turns"]],
            exclusive=[Turn(*t) for t in d["exclusive"]],
            centroids={k: np.asarray(v) for k, v in d["centroids"].items()},
            n_embeddings=d["n_embeddings"],
            notes=d.get("notes", []),
        )


def speaker_bounds(cfg: DiarizationConfig) -> tuple[int | None, int, float]:
    """Те же правила, что set_num_speakers в pyannote: (num, min, max)."""
    num = cfg.num_speakers
    lo = num or cfg.min_speakers or 1
    hi = num or cfg.max_speakers or math.inf
    if lo > hi:
        raise ValueError(f"Минимум спикеров ({lo}) больше максимума ({hi})")
    return (lo if lo == hi else num), lo, hi


def variant_key(cfg: DiarizationConfig) -> str:
    num, lo, hi = speaker_bounds(cfg)
    return f"n{num}" if num else f"{lo}-{'' if math.isinf(hi) else hi}"


def clustering_key_params(cfg: DiarizationConfig) -> dict:
    return {
        "threshold": cfg.threshold,
        "min_cluster_size": cfg.min_cluster_size,
        "method": cfg.method,
        "min_duration_off": cfg.min_duration_off,
    }


def likely_variants(cfg: DiarizationConfig, n_auto: int) -> list[DiarizationConfig]:
    """Варианты, которые скорее всего попросят следующим запуском: авто, ±2 спикера от найденного
    числа и границы пресетов. Считаются заранее, пока pyannote уже загружен (~0,3 с каждый)."""
    from .config import PRESETS

    base = dataclasses.replace(cfg, num_speakers=None, min_speakers=None, max_speakers=None)
    out = [base] + [
        dataclasses.replace(base, num_speakers=n) for n in range(max(1, n_auto - 2), min(n_auto + 2, 10) + 1)
    ]
    out += [dataclasses.replace(base, **p["diarization"]) for p in PRESETS.values() if p.get("diarization")]
    return out


def model_files(models_dir: Path) -> dict[str, Path]:
    root = Path(models_dir) / "pyannote"
    files = {
        "config": root / "speaker-diarization-3.1" / "config.yaml",
        "segmentation": root / "segmentation-3.0" / "pytorch_model.bin",
        "embedding": root / "wespeaker-voxceleb-resnet34-LM" / "pytorch_model.bin",
    }
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Нет моделей pyannote в {models_dir}.\n"
            "Скачайте: gigaamx-download (нужен токен Hugging Face, см. README)\n  " + "\n  ".join(missing)
        )
    return files


def features_key_params(models_dir: Path) -> dict:
    files = model_files(models_dir)
    return {
        "v": FEATURES_VERSION,
        "audio": AUDIO_VERSION,
        "pyannote": importlib.metadata.version("pyannote.audio"),
        "models": {k: [p.name, p.stat().st_size] for k, p in files.items() if k != "config"},
    }


def _load_pipeline(models_dir: Path, device: str):
    import pyannote.audio.pipelines.speaker_diarization as sd
    import torch
    import yaml
    from pyannote.audio import Pipeline

    files = model_files(models_dir)
    config = yaml.safe_load(files["config"].read_text())
    params = config["pipeline"]["params"]
    if params.get("clustering") != "AgglomerativeClustering":
        raise RuntimeError("Ожидался конфиг speaker-diarization-3.1 с агломеративной кластеризацией")
    params["segmentation"] = str(files["segmentation"])
    params["embedding"] = str(files["embedding"])

    # pyannote.audio 4 всегда грузит PLDA из закрытого репо community-1, хотя нужен он только
    # кластеризации VBx. В 3.1 кластеризация агломеративная, поэтому загрузку PLDA отключаем на время сборки.
    original = sd.get_plda
    sd.get_plda = lambda *args, **kwargs: None
    try:
        pipeline = Pipeline.from_pretrained(config)
    finally:
        sd.get_plda = original
    pipeline.to(torch.device(device))
    return pipeline


def _progress_hook(progress):
    names = {"segmentation": "сегментация", "embeddings": "эмбеддинги"}

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        if progress is not None and total:
            progress.update(names.get(step_name, step_name), completed, total)

    return hook


def _compute(audio: np.ndarray, models_dir: Path, device: str, progress) -> DiarFeatures:
    import torch
    from pyannote.audio.utils.reproducibility import fix_reproducibility

    pipeline = _load_pipeline(models_dir, device)
    try:
        fix_reproducibility(torch.device(device))
        file = pipeline.prepare_one(
            {"waveform": torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0), "sample_rate": SR}
        )
        hook = pipeline.setup_hook(file, hook=_progress_hook(progress))
        model = pipeline._segmentation.model
        if not model.specifications.powerset:
            raise ValueError("Ожидалась powerset-сегментация (segmentation-3.0)")

        segmentations = pipeline.get_segmentations(file, hook=hook)
        count = pipeline.speaker_count(segmentations, model.receptive_field, warm_up=(0.0, 0.0))
        if np.nanmax(count.data) == 0:
            c, _, s = segmentations.data.shape
            emb = np.full((c, s, pipeline._embedding.dimension), np.nan, dtype=np.float32)
        else:
            emb = pipeline.get_embeddings(
                file, segmentations, exclude_overlap=pipeline.embedding_exclude_overlap, hook=hook
            )
        sw, cw = segmentations.sliding_window, count.sliding_window
        return DiarFeatures(
            seg=np.asarray(segmentations.data),
            seg_window=(sw.start, sw.duration, sw.step),
            count=np.asarray(count.data),
            count_window=(cw.start, cw.duration, cw.step),
            emb=np.asarray(emb),
            metric=pipeline._embedding.metric,
            device=device,
        )
    finally:
        del pipeline


def compute_features(audio: np.ndarray, models_dir: Path, device: str = "mps", progress=None) -> DiarFeatures:
    """Признаки диаризации; при сбое на MPS — повтор на CPU."""
    import torch

    devices = ["cpu"] if device == "cpu" or not torch.backends.mps.is_available() else ["mps", "cpu"]
    for i, dev in enumerate(devices):
        error = None
        try:
            return _compute(audio, models_dir, dev, progress)
        except (RuntimeError, NotImplementedError) as e:
            if i == len(devices) - 1:
                raise
            error = f"{type(e).__name__}: {str(e)[:160]}"
        finally:
            free_torch()  # здесь кадры _compute уже освобождены: модели и тензоры отдаются до повтора
        if progress is not None:
            progress.note(f"pyannote на {dev.upper()} не отработал ({error}). Повтор на CPU.")
    raise AssertionError("unreachable")


def cluster(features: DiarFeatures, cfg: DiarizationConfig) -> Diarization:
    """Кластеризация и реконструкция разметки из кэшированных признаков (без моделей)."""
    from pyannote.audio.pipelines.clustering import AgglomerativeClustering
    from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
    from pyannote.audio.pipelines.utils.diarization import SpeakerDiarizationMixin, set_num_speakers
    from pyannote.core import SlidingWindow, SlidingWindowFeature

    def window(t):
        return SlidingWindow(start=t[0], duration=t[1], step=t[2])

    seg = SlidingWindowFeature(features.seg, window(features.seg_window))
    count = SlidingWindowFeature(features.count.copy(), window(features.count_window))
    if features.count.size == 0 or np.nanmax(features.count) == 0:
        return Diarization([], [], {}, {})

    num, min_spk, max_spk = set_num_speakers(cfg.num_speakers, cfg.min_speakers, cfg.max_speakers)
    clustering = AgglomerativeClustering(metric=features.metric)
    clustering.instantiate({"method": cfg.method, "min_cluster_size": cfg.min_cluster_size, "threshold": cfg.threshold})
    printed = io.StringIO()  # pyannote пишет в stdout, если не набрал нужное число кластеров
    with contextlib.redirect_stdout(printed):
        hard, _, centroids = clustering(
            embeddings=features.emb.copy(),
            segmentations=seg,
            num_clusters=num,
            min_clusters=min_spk,
            max_clusters=max_spk,
        )

    count.data = np.minimum(count.data, max_spk).astype(np.int8)
    hard[np.sum(seg.data, axis=1) == 0] = -2  # неактивные локальные говорящие — в отбросный кластер

    # reconstruct() штатного конвейера использует только self.to_diarization (статический метод).
    shim = SimpleNamespace(to_diarization=SpeakerDiarizationMixin.to_diarization)
    regular = SpeakerDiarizationMixin.to_annotation(
        SpeakerDiarization.reconstruct(shim, seg, hard, count),
        min_duration_on=0.0,
        min_duration_off=cfg.min_duration_off,
    )
    count.data = np.minimum(count.data, 1).astype(np.int8)
    exclusive = SpeakerDiarizationMixin.to_annotation(
        SpeakerDiarization.reconstruct(shim, seg, hard, count),
        min_duration_on=0.0,
        min_duration_off=cfg.min_duration_off,
    )

    labels = regular.labels()
    names = {lab: f"SPEAKER_{i:02d}" for i, lab in enumerate(labels)}
    # Как filter_embeddings в pyannote: эмбеддинг годен, если говорящий один говорит ≥20% окна.
    single = np.sum(features.seg, axis=2, keepdims=True) == 1
    clean_frames = np.sum(features.seg * single, axis=1)
    valid = (clean_frames >= 0.2 * features.seg.shape[1]) & np.isfinite(features.emb).all(axis=-1) & (hard >= 0)

    def turns(ann):
        out = [
            Turn(float(s.start), float(s.end), names[lab])
            for s, _, lab in ann.itertracks(yield_label=True)
            if lab in names
        ]
        return sorted(out, key=lambda t: (t.start, t.end))

    return Diarization(
        turns=turns(regular),
        exclusive=turns(exclusive),
        centroids={names[k]: np.asarray(centroids[k]) for k in labels if centroids is not None and k < len(centroids)},
        n_embeddings={names[k]: int(np.sum(valid & (hard == k))) for k in labels},
        notes=[f"pyannote смог выделить только {len(labels)} говорящих из запрошенных"]
        if printed.getvalue().strip()
        else [],
    )
