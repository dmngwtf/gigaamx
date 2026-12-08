"""Финальный прогон на test: один раз, на замороженных настройках, без подбора чего-либо.

uv run python -m bench.final --final [--cloud qwen/qwen3.8-flash]

1. Основная таблица и абляции: bench.run на test (results/test.json, запись в results/test_runs.jsonl).
2. Продуктовые функции на test с порогами из кода: подсказка числа говорящих (gigaamx.hint),
   калибровка уверенности (gigaamx.confidence.COEF и DOUBT без переобучения), сводка встречи,
   имена по правилам (и, если задан --cloud, облачная LLM для сравнения), узнавание голоса
   на дикторах test при gigaamx.voices.MIN_COSINE. Всё — в results/test-studies.json.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .build import files_of
from .metrics import bootstrap
from .run import RESULTS, run
from .study import cached, calibration_table, dev_recordings, word_features

SPLIT = "test"


def _share(rows: list[dict], key: str, n_boot: int) -> list[float]:
    return list(bootstrap(rows, lambda xs: float(np.mean([x[key] for x in xs])), n=n_boot))


def hint_eval(n_boot: int) -> dict:
    from gigaamx.hint import count_curve, speaker_hint

    rows = []
    for rec in dev_recordings(("synth", "live"), SPLIT):
        diar, load = cached(files_of(rec)["wav"])
        feat = load()
        h = speaker_hint(count_curve(feat.seg, feat.emb))
        n_auto = len({t.speaker for t in diar.turns})
        rows.append(
            {
                "rec": rec.id,
                "set": rec.set,
                "auto": int(n_auto == rec.n_speakers),
                "hint": int(h["likely"] == rec.n_speakers),
                "hint2": int(rec.n_speakers in (h["likely"], h["possible"])),
            }
        )
    return {
        "n": len(rows),
        "acc_auto": _share(rows, "auto", n_boot),
        "acc_hint": _share(rows, "hint", n_boot),
        "acc_hint_or_possible": _share(rows, "hint2", n_boot),
        "rows": rows,
    }


def confidence_eval() -> dict:
    from gigaamx.confidence import DOUBT, probability

    feats = [x for rec in dev_recordings(("synth", "live"), SPLIT) for x in word_features(rec)]
    p = np.array([probability(m, ov) for m, ov, _ in feats])
    y = np.array([float(c) for *_, c in feats])
    return {"n_words": len(y), "base_error": float(1 - y.mean()), **calibration_table(p, y, DOUBT)}


def profiles_eval() -> dict:
    from gigaamx.voices import MIN_COSINE

    from .product_study import study_profiles

    res = study_profiles(split=SPLIT)
    at = min(res["grid"], key=lambda r: abs(r["threshold"] - MIN_COSINE))
    return {**{k: v for k, v in res.items() if k != "chosen"}, "threshold": MIN_COSINE, "at_threshold": at}


def main(argv=None) -> int:
    from gigaamx.cli import _quiet_libraries

    ap = argparse.ArgumentParser(prog="python -m bench.final")
    ap.add_argument("--final", action="store_true", help="подтверждение: test прогоняется один раз")
    ap.add_argument("--cloud", help="облачная LLM для сравнения имён на test, например qwen/qwen3.8-flash")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)
    if not args.final:
        raise SystemExit("test прогоняется один раз на замороженных настройках: добавьте --final")
    _quiet_libraries()
    run(SPLIT, ["synth", "stereo", "live", "private"], None, final=True, n_boot=args.boot)

    from .llm_study import study_names
    from .product_study import study_summary

    out = {
        "hint": hint_eval(args.boot),
        "confidence": confidence_eval(),
        "summary": study_summary(n_boot=args.boot, split=SPLIT),
        "names": study_names(*([f"cloud:{args.cloud}"] if args.cloud else []), split=SPLIT),
        "profiles": profiles_eval(),
    }
    path = RESULTS / "test-studies.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"Записано: {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
