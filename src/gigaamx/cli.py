"""transcribe-speakers: расшифровка записей по говорящим."""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

from . import __version__
from .asr import MODEL_DIRS
from .config import PRESETS, Config
from .export import FORMATS
from .pipeline import Progress, Transcriber

PRESET_HELP = "auto — число говорящих неизвестно; call — звонок, до 2; interview — 2–3; meeting — от 2"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Расшифровка по говорящим офлайн: GigaAM (MLX) + pyannote 3.1. Результат — рядом с записью.",
        epilog="Окно с историей и настройкой спикеров: gigaamx ui",
    )
    ap.add_argument("audio", nargs="*", help="аудио или видео в любом формате")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument(
        "--download-models", action="store_true", help="сначала докачать недостающие модели (нужен HF_TOKEN)"
    )
    ap.add_argument("-p", "--preset", choices=list(PRESETS), default="auto", help=PRESET_HELP)
    ap.add_argument("-n", "--num-speakers", type=int, help="точное число говорящих (отключает слияние фантомов)")
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--names", help="имена в порядке появления через запятую: «Анна,Борис»")
    ap.add_argument(
        "--backchannels",
        choices=["compact", "drop", "keep"],
        help="реакции «угу/да»: вставкой (по умолчанию), убрать, оставить",
    )
    ap.add_argument("--stereo-split", action="store_true", help="запись звонка: каждый канал — свой говорящий")
    ap.add_argument(
        "--speaker-hint", action="store_true", help="подсказать число говорящих по голосам (на test не точнее pyannote)"
    )
    ap.add_argument("-f", "--format", default="txt,json,srt", help="txt, md, json, srt через запятую или all")
    ap.add_argument("-o", "--out-dir")
    ap.add_argument("--model", choices=list(MODEL_DIRS), help="GigaAM: v3_rnnt (по умолчанию), v3_ctc, v4_rnnt, v4_ctc")
    ap.add_argument("--device", choices=["mps", "cpu"])
    ap.add_argument("--no-cache", action="store_true", help="пересчитать всё заново")
    ap.add_argument("-q", "--quiet", action="store_true")
    tune = ap.add_argument_group("тонкая настройка (пересчёт из кэша за секунды)")
    tune.add_argument(
        "--threshold", type=float, help="порог кластеризации pyannote, в 3.1 — 0.7046; выше — меньше спикеров"
    )
    tune.add_argument("--min-cluster-size", type=int)
    tune.add_argument("--min-duration-off", type=float)
    tune.add_argument("--phantom-cosine", type=float, help="сходство голоса для слияния фантома, по умолчанию 0.60")
    tune.add_argument(
        "--phantom-share", type=float, help="доля речи, ниже которой спикер — кандидат в фантомы, по умолчанию 0.10"
    )
    tune.add_argument("--no-phantoms", action="store_true", help="не сливать фантомов")
    return ap.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_preset(
        args.preset,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        backchannels=args.backchannels,
        model=args.model,
        device=args.device,
        threshold=args.threshold,
        min_cluster_size=args.min_cluster_size,
        min_duration_off=args.min_duration_off,
        phantom_min_cosine=args.phantom_cosine,
        phantom_max_share=args.phantom_share,
    )
    if args.names:
        cfg.names = [n.strip() for n in args.names.split(",")]
    cfg.stereo_split = args.stereo_split
    cfg.speaker_hint = args.speaker_hint
    cfg.use_cache = not args.no_cache
    if args.no_phantoms:
        cfg.cleanup.phantoms = False
    d = cfg.diarization
    for name, value in (("-n", d.num_speakers), ("--min-speakers", d.min_speakers), ("--max-speakers", d.max_speakers)):
        if value is not None and value < 1:
            raise ValueError(f"{name}: число говорящих должно быть не меньше 1")
    if d.num_speakers is None and d.min_speakers and d.max_speakers and d.min_speakers > d.max_speakers:
        raise ValueError(
            f"--min-speakers {d.min_speakers} больше максимума {d.max_speakers} "
            f"(пресет {cfg.preset} задаёт свои границы)"
        )
    return cfg


def parse_formats(value: str) -> list[str]:
    if value.strip() == "all":
        return list(FORMATS)
    formats = [f.strip() for f in value.split(",") if f.strip()]
    unknown = set(formats) - set(FORMATS)
    if unknown:
        raise SystemExit(f"Неизвестный формат: {', '.join(sorted(unknown))}. Есть: {', '.join(FORMATS)}, all")
    return formats


def _quiet_libraries() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    for name in ("lightning", "lightning.pytorch", "lightning_fabric", "pytorch_lightning", "speechbrain"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["ui"] and not Path("ui").exists():
        from .server import main as ui

        return ui(argv[1:])
    args = parse_args(argv)
    formats = parse_formats(args.format)
    try:
        cfg = build_config(args)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if args.download_models:
        from .download import run as download

        code = download(cfg.models_dir, [cfg.asr.model])
        if code or not args.audio:
            return code
    elif not args.audio:
        raise SystemExit("Укажите файл записи. Справка: --help")
    _quiet_libraries()
    progress = Progress(quiet=args.quiet)
    transcriber = Transcriber(cfg, progress)
    failed = 0
    for path in args.audio:
        if len(args.audio) > 1 and not args.quiet:
            print(f"\n{path}", file=sys.stderr)
        try:
            result = transcriber.run(path)
            paths = result.export(args.out_dir, formats)
        except Exception as e:  # один битый файл не останавливает пакет
            failed += 1
            print(f"Ошибка ({type(e).__name__}): {e}", file=sys.stderr)
            continue
        if not args.quiet:
            print(result.report.format(), file=sys.stderr)
        for p in paths:
            print(p)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
