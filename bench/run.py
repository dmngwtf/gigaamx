"""Прогон эталона: системы × записи → метрики по записям, сводка с бутстреп-интервалами, JSON.

uv run python -m bench run --split dev            # пороги и решения подбираются только здесь
uv run python -m bench run --split test --final   # один раз, на замороженных настройках

Результаты: bench/results/<split>.json. Для приватных записей в JSON попадают только сводные цифры.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .build import MANIFEST, files_of, private_files, private_recordings
from .formats import Recording, load_manifest, read_ref, read_rttm
from .metrics import bootstrap, cpwer, der, jer, mean, plain_wer, ratio, tcpwer, word_speaker_correct
from .sources import data_dir
from .systems import Output, System, Unsupported, available

RESULTS = Path(__file__).parent / "results"
COLLARS = (0.25, 0.0)


def bench_cache() -> Path:
    return data_dir() / "cache"


def evaluate(rec: Recording, out: Output, ref_turns, ref_segs) -> dict:
    row: dict = {"rec": rec.id, "set": rec.set, "seconds": round(out.seconds, 3)}
    for c in COLLARS:
        tag = f"{int(c * 100):02d}"
        row[f"der{tag}"] = der(ref_turns, out.turns, rec.duration, collar=c)
        row[f"jer{tag}"] = jer(ref_turns, out.turns, rec.duration, collar=c)
    if "overlap_turns" in out.extra:
        row["der25_overlap_timeline"] = der(ref_turns, out.extra["overlap_turns"], rec.duration, collar=0.25)
    cp = cpwer(ref_segs, out.words)
    row["cp"] = {k: cp[k] for k in ("errors", "length", "ins", "del", "sub")}
    row["tcp"] = tcpwer(ref_segs, out.words, collar=5.0)
    row["wer"] = plain_wer(ref_segs, out.words)
    ok = [x for x in word_speaker_correct(ref_segs, out.words, cp["assignment"]) if x is not None]
    row["wsc"] = {"correct": sum(ok), "total": len(ok)}
    row["n_ref"], row["n_hyp"] = rec.n_speakers, out.n_speakers
    ref_bc = [s for s in ref_segs if s.kind == "backchannel"]
    if ref_bc:

        def near(a, b):
            return a[0] < b[1] + 0.3 and a[1] > b[0] - 0.3

        row["bc"] = {
            "ref": len(ref_bc),
            "found": sum(any(near((s.start, s.end), a) for a in out.asides) for s in ref_bc),
            "hyp": len(out.asides),
            "hyp_ok": sum(any(near((s.start, s.end), a) for s in ref_bc) for a in out.asides),
        }
    return row


def _flat(rows: list[dict]) -> list[dict]:
    """Числители и знаменатели метрик в плоском виде для бутстрепа."""
    out = []
    for r in rows:
        f = {}
        for tag in ("25", "00"):
            d = r[f"der{tag}"]
            f[f"der{tag}_err"] = d["miss"] + d["fa"] + d["conf"]
            f[f"der{tag}_tot"] = d["total"]
            f[f"jer{tag}"] = r[f"jer{tag}"]
            for k in ("miss", "fa", "conf"):
                f[f"der{tag}_{k}"] = d[k]
        if "der25_overlap_timeline" in r:
            d = r["der25_overlap_timeline"]
            f["dov_err"], f["dov_tot"] = d["miss"] + d["fa"] + d["conf"], d["total"]
        f["cp_err"], f["cp_len"] = r["cp"]["errors"], r["cp"]["length"]
        f["tcp_err"], f["tcp_len"] = r["tcp"]["errors"], r["tcp"]["length"]
        f["wer_err"], f["wer_len"] = r["wer"]["errors"], r["wer"]["length"]
        f["wse_err"], f["wse_tot"] = r["wsc"]["total"] - r["wsc"]["correct"], r["wsc"]["total"]
        f["spk_exact"] = float(r["n_hyp"] == r["n_ref"])
        f["spk_abs"] = abs(r["n_hyp"] - r["n_ref"])
        if "bc" in r:
            f["bc_ref"], f["bc_found"] = r["bc"]["ref"], r["bc"]["found"]
            f["bc_hyp"], f["bc_ok"] = r["bc"]["hyp"], r["bc"]["hyp_ok"]
        else:
            f["bc_ref"] = f["bc_found"] = f["bc_hyp"] = f["bc_ok"] = 0
        out.append(f)
    return out


STATS = {
    "der25": ratio("der25_err", "der25_tot"),
    "der00": ratio("der00_err", "der00_tot"),
    "der25_miss": ratio("der25_miss", "der25_tot"),
    "der25_fa": ratio("der25_fa", "der25_tot"),
    "der25_conf": ratio("der25_conf", "der25_tot"),
    "jer25": mean("jer25"),
    "jer00": mean("jer00"),
    "cpwer": ratio("cp_err", "cp_len"),
    "tcpwer": ratio("tcp_err", "tcp_len"),
    "wer": ratio("wer_err", "wer_len"),
    "wse": ratio("wse_err", "wse_tot"),
    "spk_exact": mean("spk_exact"),
    "spk_abs": mean("spk_abs"),
    "bc_recall": ratio("bc_found", "bc_ref"),
    "bc_precision": ratio("bc_ok", "bc_hyp"),
}
DELTA_STATS = ("der25", "der00", "cpwer", "tcpwer", "jer25")


def _clean(x):
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 5)
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    return x


def summarize(rows: list[dict], n_boot: int = 2000) -> dict:
    flat = _flat(rows)
    out = {"n": len(rows), "hours": None}
    for name, stat in STATS.items():
        out[name] = list(bootstrap(flat, stat, n=n_boot))
    if any("dov_err" in f for f in flat):
        out["der25_overlap_timeline"] = list(
            bootstrap([f for f in flat if "dov_err" in f], ratio("dov_err", "dov_tot"))
        )
    return out


def paired_deltas(rows: list[dict], base: list[dict], n_boot: int = 2000) -> dict:
    by_rec = {r["rec"]: r for r in base}
    pairs = [(a, by_rec[a["rec"]]) for a in rows if a["rec"] in by_rec]
    if not pairs:
        return {}
    fa, fb = _flat([p[0] for p in pairs]), _flat([p[1] for p in pairs])
    items = list(zip(fa, fb, strict=True))
    out = {}
    for name in DELTA_STATS:
        stat = STATS[name]
        out[name] = list(bootstrap(items, lambda xs, s=stat: s([x[0] for x in xs]) - s([x[1] for x in xs]), n=n_boot))
    return out


def meta(split: str) -> dict:
    def ver(pkg):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return None

    root = Path(__file__).parent.parent
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "src"], cwd=root, capture_output=True, text=True).stdout
    from gigaamx import Config

    cfg = Config().to_dict()
    for k in ("models_dir", "cache_dir"):
        cfg.pop(k)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    return {
        "split": split,
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "commit": commit.strip() + ("+dirty" if dirty.strip() else ""),
        "config": cfg,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12],
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:12] if MANIFEST.exists() else None,
        "versions": {
            p: ver(p)
            for p in ("gigaamx", "pyannote.audio", "pyannote.metrics", "gigaam-mlx", "mlx", "torch", "meeteval")
        },
        "machine": {
            "chip": chip,
            "memory_gb": round(int(mem or 0) / 2**30),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
        },
    }


def recordings(split: str, sets: list[str]) -> list[tuple[Recording, dict[str, Path]]]:
    recs = [r for r in load_manifest(MANIFEST) if r.split == split and r.set in sets]
    out = [(r, files_of(r)) for r in recs]
    if "private" in sets:
        out += [(r, private_files(r)) for r in private_recordings() if r.split == split]
    return out


def run(
    split: str,
    sets: list[str],
    system_names: list[str] | None,
    final: bool = False,
    n_boot: int = 2000,
    limit: int | None = None,
    out_name: str | None = None,
) -> dict:
    if split == "test" and not final:
        raise SystemExit("test прогоняется один раз на замороженных настройках: добавьте --final")
    systems: list[System] = available(system_names)
    recs = recordings(split, sets)
    if limit:
        recs = [x for s in sets for x in [r for r in recs if r[0].set == s][:limit]]
    if not recs:
        raise SystemExit("Нет записей: сначала uv run python -m bench build")
    cache = bench_cache()
    rows: dict[str, list[dict]] = defaultdict(list)
    skipped: list[dict] = []
    for i, (rec, files) in enumerate(recs, 1):
        ref_turns = read_rttm(files["rttm"])
        ref_segs = read_ref(files["ref"]) if files["ref"].exists() else []
        label = "приватная" if rec.private else rec.id
        print(f"[{i}/{len(recs)}] {label}", file=sys.stderr, flush=True)
        for sys_ in systems:
            if rec.set not in sys_.sets:
                continue
            try:
                out = sys_.run(files["wav"], cache)
            except Unsupported as e:
                skipped.append({"system": sys_.name, "set": rec.set, "rec": label, "reason": str(e)})
                print(f"  {sys_.name}: пропуск, {e}", file=sys.stderr, flush=True)
                continue
            row = evaluate(rec, out, ref_turns, ref_segs)
            row["system"] = sys_.name
            rows[sys_.name].append(row)
    result = {"meta": meta(split), "systems": {s.name: {"title": s.title, "group": s.group} for s in systems}}
    result["summary"], result["deltas"], result["skipped"] = {}, {}, skipped
    for set_name in sorted({r.set for r, _ in recs}):
        result["summary"][set_name], result["deltas"][set_name] = {}, {}
        base = [r for r in rows.get("gigaamx", []) if r["set"] == set_name]
        for name, rs in rows.items():
            sub = [r for r in rs if r["set"] == set_name]
            if not sub:
                continue
            s = summarize(sub, n_boot)
            s["hours"] = round(sum(r.duration for r, _ in recs if r.set == set_name) / 3600, 2)
            result["summary"][set_name][name] = s
            if name != "gigaamx" and base:
                result["deltas"][set_name][name] = paired_deltas(sub, base, n_boot)
    private_ids = {r.id for r, _ in recs if r.private}
    result["rows"] = [r for rs in rows.values() for r in rs if r["rec"] not in private_ids]
    result = _clean(result)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{out_name or split}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if split == "test" and not out_name:
        log = RESULTS / "test_runs.jsonl"
        with open(log, "a", encoding="utf-8") as f:
            entry = {k: result["meta"][k] for k in ("date", "commit", "config_hash", "manifest_sha256")}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"Записано: {path}", file=sys.stderr)
    return result
