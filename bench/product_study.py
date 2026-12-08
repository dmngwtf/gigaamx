"""Проверка продуктовых функций по эталону: сводка встречи и узнавание голоса между записями.

uv run python -m bench.study summary    # доли речи, перебивания, самый длинный монолог против эталона
uv run python -m bench.study profiles   # порог узнавания голоса: одни и те же дикторы на разных клипах

Пишет bench/results/study-<имя>.json. Порог подбирается на дикторах dev; дикторы test трогает
только прогон с --final.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from gigaamx.summary import _aside_turns, interruption_events
from gigaamx.types import Turn

from .build import files_of
from .formats import read_ref, read_rttm
from .metrics import bootstrap, ratio
from .run import bench_cache

# ---------- сводка встречи ----------


def _merge(turns: list[Turn], gap: float = 4.0) -> list[Turn]:
    """Подряд идущие реплики одного говорящего с паузой меньше gap — одна реплика (как build_utterances)."""
    out: list[Turn] = []
    for t in sorted(turns, key=lambda t: t.start):
        if out and out[-1].speaker == t.speaker and t.start - out[-1].end < gap:
            out[-1] = Turn(out[-1].start, max(out[-1].end, t.end), t.speaker)
        else:
            out.append(t)
    return out


def match_events(hyp, ref, spk_to_ref: dict, tol: float = 1.0) -> int:
    """Число перебиваний системы, совпавших с эталонными: время ±tol, те же кто и кого."""
    used, hit = set(), 0
    for t, who, whom in hyp:
        for k, (rt, rwho, rwhom) in enumerate(ref):
            if k in used or abs(t - rt) > tol:
                continue
            if spk_to_ref.get(who) == rwho and spk_to_ref.get(whom) == rwhom:
                used.add(k)
                hit += 1
                break
    return hit


def summary_row(rec, res) -> dict:
    from .study import majority

    f = files_of(rec)
    rttm = read_rttm(f["rttm"])
    segs = read_ref(f["ref"])
    spk_to_ref = {k: v[0] for k, v in majority(res.turns, rttm).items()}

    # доли речи: эталон по RTTM, система — как в отчёте (разметка без наложений)
    ref_sec: dict[str, float] = defaultdict(float)
    for s, e, r in rttm:
        ref_sec[r] += e - s
    hyp_sec: dict[str, float] = defaultdict(float)
    for spk, sec in res.report.summary["seconds"].items():
        hyp_sec[spk_to_ref.get(spk) or f"?{spk}"] += sec
    rt, ht = sum(ref_sec.values()) or 1.0, sum(hyp_sec.values()) or 1.0
    keys = set(ref_sec) | set(hyp_sec)
    share_err = 0.5 * sum(abs(ref_sec.get(k, 0) / rt - hyp_sec.get(k, 0) / ht) for k in keys)

    # перебивания: эталон по репликам без реакций, система — как в отчёте и по сырой разметке pyannote
    ref_turns = sorted((Turn(s.start, s.end, s.speaker) for s in segs if s.kind == "turn"), key=lambda t: t.start)
    ref_ev = interruption_events(ref_turns)
    wturns = sorted(res.overlap_turns, key=lambda t: (t.start, t.end))
    hyp_ev = interruption_events(wturns, ignore=_aside_turns(wturns, res.utterances))
    raw_map = {k: v[0] for k, v in majority(res.raw_turns, rttm).items()}
    raw_ev = interruption_events(sorted(res.raw_turns, key=lambda t: (t.start, t.end)))

    # самый длинный монолог: тот же говорящий и пересечение по времени не меньше половины
    ref_long = max(_merge(ref_turns), key=lambda t: t.duration)
    lg = res.report.summary["longest"]
    a, b = lg["start"], lg["start"] + lg["seconds"]
    inter = max(0.0, min(b, ref_long.end) - max(a, ref_long.start))
    union = max(b, ref_long.end) - min(a, ref_long.start)
    longest_ok = spk_to_ref.get(lg["speaker"]) == ref_long.speaker and inter / union >= 0.5
    return {
        "rec": rec.id,
        "set": rec.set,
        "share_err": share_err,
        "ref_int": len(ref_ev),
        "hyp_int": len(hyp_ev),
        "hit_int": match_events(hyp_ev, ref_ev, spk_to_ref),
        "raw_int": len(raw_ev),
        "raw_hit_int": match_events(raw_ev, ref_ev, raw_map),
        "longest_ok": int(longest_ok),
        "one": 1,
    }


def study_summary(sets=("synth", "stereo", "live"), n_boot: int = 2000, split: str = "dev") -> dict:
    from .study import dev_recordings
    from .systems import run_gigaamx

    rows = []
    for rec in dev_recordings(sets, split):
        wav = files_of(rec)["wav"]
        rows.append(summary_row(rec, run_gigaamx(wav, bench_cache()).result))
        if rec.channels > 1:  # звонки по каналам: тот же замер в стерео-режиме
            row = summary_row(rec, run_gigaamx(wav, bench_cache(), stereo_split=True).result)
            rows.append({**row, "set": f"{rec.set}/stereo-split"})
    out = {"tolerance_s": 1.0, "sets": {}}
    for st in sorted({r["set"] for r in rows}):
        part = [r for r in rows if r["set"] == st]
        if not part:
            continue
        out["sets"][st] = {
            "n": len(part),
            "share_error_pp": [100 * x for x in bootstrap(part, ratio("share_err", "one"), n=n_boot)],
            "interruptions_ref": sum(r["ref_int"] for r in part),
            "interruptions_recall": list(bootstrap(part, ratio("hit_int", "ref_int"), n=n_boot)),
            "interruptions_precision": list(bootstrap(part, ratio("hit_int", "hyp_int"), n=n_boot)),
            "raw_recall": list(bootstrap(part, ratio("raw_hit_int", "ref_int"), n=n_boot)),
            "raw_precision": list(bootstrap(part, ratio("raw_hit_int", "raw_int"), n=n_boot)),
            "longest_correct": list(bootstrap(part, ratio("longest_ok", "one"), n=n_boot)),
        }
    out["rows"] = rows
    return out


# ---------- узнавание голоса между записями ----------


def _halves(clips, max_seconds: float = 60.0, pause: float = 0.3):
    """Две половины клипов диктора без общих клипов: чётные и нечётные по id, склейка через паузу."""
    from .audio import SR

    clips = sorted(clips, key=lambda c: c.id)
    out = []
    for part in (clips[0::2], clips[1::2]):
        pieces, total = [], 0.0
        for c in part:
            if total >= max_seconds:
                break
            pieces += [c.audio, np.zeros(int(pause * SR), dtype=np.float32)]
            total += len(c.audio) / SR + pause
        out.append(np.concatenate(pieces).astype(np.float32))
    return out


def centroid(audio: np.ndarray, models_dir) -> np.ndarray | None:
    """Голос диктора так, как его видит конвейер: признаки pyannote, кластеризация в одного говорящего,
    центроид кластера (то же, что сохраняется в профиль)."""
    from gigaamx import Config
    from gigaamx.diarize import cluster, compute_features

    cfg = Config().diarization
    cfg.num_speakers = 1
    diar = cluster(compute_features(audio, models_dir), cfg)
    if not diar.centroids:
        return None
    best = max(diar.centroids, key=lambda k: diar.n_embeddings.get(k, 0))
    v = np.asarray(diar.centroids[best], dtype=np.float64)
    return v / np.linalg.norm(v)


def study_profiles(split: str = "dev", max_speakers: int = 120) -> dict:
    from gigaamx import Config

    from .sources import fetch
    from .synth import load_cv, split_of

    pool = load_cv(fetch("cv17-ru-test"), min_clips=10)
    speakers = sorted(s for s in pool if split_of(s) == split)[:max_speakers]
    models_dir = Config().models_dir
    prof, query = {}, {}
    for i, spk in enumerate(speakers):
        a, b = _halves(pool[spk])
        ca, cb = centroid(a, models_dir), centroid(b, models_dir)
        if ca is not None and cb is not None:
            prof[spk], query[spk] = ca, cb
        if i % 10 == 0:
            print(f"{i}/{len(speakers)}", flush=True)
    names = sorted(prof)
    P = np.stack([prof[s] for s in names])
    Q = np.stack([query[s] for s in names])
    sim = P @ Q.T
    pos = np.diag(sim)
    neg = sim[~np.eye(len(names), dtype=bool)]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    grid = np.round(np.arange(0.30, 0.95, 0.01), 2)
    table = [{"threshold": float(t), "far": float((neg >= t).mean()), "tar": float((pos >= t).mean())} for t in grid]
    # порог: самый низкий, при котором чужой голос проходит не чаще 0,1% пар
    chosen = next((r for r in table if r["far"] <= 0.001), table[-1])
    # проверка правила сопоставления целиком: у каждого диктора лучший профиль — свой?
    top1 = float(np.mean(sim.argmax(axis=0) == np.arange(len(names))))
    return {
        "split": split,
        "speakers": len(names),
        "positive_pairs": int(pos.size),
        "negative_pairs": int(neg.size),
        "pos_cosine": [float(np.min(pos)), float(np.median(pos)), float(np.max(pos))],
        "neg_cosine_p999": float(np.quantile(neg, 0.999)),
        "neg_cosine_max": float(np.max(neg)),
        "auc": auc,
        "top1": top1,
        "chosen": chosen,
        "grid": table,
        "note": "дикторы Common Voice 17 ru; профиль и запрос — непересекающиеся половины клипов",
    }
