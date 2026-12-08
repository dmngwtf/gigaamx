"""uv run python -m bench <команда>

build    собрать эталон (скачивает открытые источники, ~0,8 ГБ)
verify   сверить файлы эталона с хешами манифеста
run      прогнать системы: --split dev|test [--final] [--sets synth,stereo,live,private] [--systems a,b]
tables   пересобрать таблицы в README и docs/report.md из bench/results
label    своя запись в приватный эталон: label расшифровка.json запись.m4a [--split test]
all      build (если нет данных) → run dev → run test --final → tables
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m bench", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sets", default="synth,live")
    sub.add_parser("verify")
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["dev", "test"], default="dev")
    r.add_argument("--final", action="store_true", help="разрешить прогон test")
    r.add_argument("--sets", default="synth,stereo,live,private")
    r.add_argument("--systems")
    r.add_argument("--boot", type=int, default=2000)
    r.add_argument("--limit", type=int, help="первые N записей каждого набора (для отладки)")
    r.add_argument("--out", help="имя файла результатов вместо <split>.json")
    sub.add_parser("tables")
    lb = sub.add_parser("label", help="расшифровка, исправленная в окне → $GIGAAMX_BENCH_PRIVATE")
    lb.add_argument("transcript", help="выгрузка «Данные · JSON» из окна")
    lb.add_argument("audio")
    lb.add_argument("--split", choices=["dev", "test"], default="test")
    lb.add_argument("--id", help="имя записи (по умолчанию из хеша звука)")
    lb.add_argument("--checked", action="store_true", help="расшифровка проверена, править было нечего")
    sub.add_parser("all")
    args = ap.parse_args(argv)

    from gigaamx.cli import _quiet_libraries

    _quiet_libraries()
    if args.cmd == "build":
        from .build import build

        recs = build(tuple(args.sets.split(",")))
        print(f"Записей в манифесте: {len(recs)}")
    elif args.cmd == "verify":
        from .build import verify

        problems = verify()
        print("\n".join(problems) or "Все файлы совпадают с манифестом")
        return 1 if problems else 0
    elif args.cmd == "run":
        from .run import run

        systems = args.systems.split(",") if args.systems else None
        run(args.split, args.sets.split(","), systems, args.final, args.boot, args.limit, args.out)
    elif args.cmd == "label":
        from .labels import add_recording

        rttm = add_recording(args.transcript, args.audio, args.split, args.id, args.checked)
        print(f"Добавлено в приватный эталон ({args.split}): {rttm.stem}")
    elif args.cmd == "tables":
        from .tables import update

        update()
    elif args.cmd == "all":
        from .build import MANIFEST, build, verify
        from .run import run
        from .tables import update

        if not MANIFEST.exists() or verify():
            build()
        run("dev", ["synth", "stereo", "live", "private"], None)
        run("test", ["synth", "stereo", "live", "private"], None, final=True)
        update()
    return 0


if __name__ == "__main__":
    sys.exit(main())
