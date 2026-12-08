"""Сборка эталона: синтетика, стерео-звонки, живые звонки, приватные записи → $GIGAAMX_BENCH_DATA/sets.

Манифест с хешами, источниками, лицензиями и делением на dev/test пишется в bench/manifest.json.
Аудио, разметка и тексты остаются в каталоге данных и в репозиторий не попадают.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .audio import SR, decode_file, write_wav
from .formats import Recording, Seg, load_manifest, read_rttm, save_manifest, sha256, write_ref, write_rttm
from .sources import SOURCES, data_dir, fetch, lock_digest
from .synth import (
    Params,
    backchannels,
    clip_words,
    conditions,
    load_cv,
    make_conversation,
    split_of,
    verify_backchannels,
)

MANIFEST = Path(__file__).parent / "manifest.json"
MANIFEST_VERSION = 1


def sets_dir() -> Path:
    return data_dir() / "sets"


def files_of(rec: Recording) -> dict[str, Path]:
    base = sets_dir() / rec.set / rec.id
    return {"wav": base.with_suffix(".wav"), "rttm": base.with_suffix(".rttm"), "ref": base.with_suffix(".ref.json")}


def _hashes(rec: Recording) -> dict[str, str]:
    return {k: sha256(p) for k, p in files_of(rec).items() if p.exists()}


def build_synth(n_per_split: int = 32, n_stereo_per_split: int = 12, seed: int = 2026) -> list[Recording]:
    src = fetch("cv17-ru-test")
    print("Common Voice: декодирование и обрезка клипов…", flush=True)
    pool = load_cv(src)
    clips = [c for cs in pool.values() for c in cs]
    print(f"  дикторов {len(pool)}, клипов {len(clips)}; таймкоды слов GigaAM для реакций…", flush=True)
    words = clip_words(clips, data_dir() / "prepared" / "cv17-words.json")
    bcs: dict[str, list] = {}
    for b in verify_backchannels(backchannels(clips, words), data_dir() / "prepared" / "cv17-bc-check.json"):
        bcs.setdefault(b.speaker, []).append(b)
    lic = SOURCES["cv17-ru-test"]
    recs: list[Recording] = []
    for split in ("dev", "test"):
        spk = sorted(s for s in pool if split_of(s) == split)
        usage: Counter = Counter()
        rng = np.random.default_rng([seed, 0 if split == "dev" else 1])
        jobs = [("synth", c) for c in conditions(n_per_split)] + [
            ("stereo", c) for c in conditions(n_stereo_per_split, stereo=True)
        ]
        counters: Counter = Counter()
        for set_name, cond in jobs:
            n = cond["n_speakers"]
            order = sorted(spk, key=lambda s: (usage[s], rng.random()))
            # хотя бы один участник умеет «поддакивать»: вырезок реакций мало, они есть не у всех дикторов
            with_bc = [s for s in order if bcs.get(s)][:1]
            chosen = (with_bc + [s for s in order if s not in with_bc])[:n]
            usage.update(chosen)
            counters[set_name] += 1
            rec_id = f"{set_name}-{split}-{counters[set_name]:02d}"
            p = Params(
                n_speakers=n,
                duration=float(rng.uniform(150, 210)),
                overlap=cond["overlap"],
                bc_per_min=cond["bc_per_min"],
                quiet=cond.get("quiet", False),
                seed=int(rng.integers(1 << 31)),
                stereo=set_name == "stereo",
            )
            conv = make_conversation(chosen, pool, bcs, p)
            rec = Recording(
                id=rec_id,
                set=set_name,
                split=split,
                source=f"{lic.repo}@{lic.revision[:10]} (Common Voice 17.0 ru, test)",
                license=lic.license,
                labeling="synthetic-exact",
                duration=round(len(conv.audio) / SR, 3),
                n_speakers=len({s.speaker for s in conv.segs}),
                channels=2 if p.stereo else 1,
                params={**cond, "duration": round(p.duration, 1), "seed": p.seed},
            )
            f = files_of(rec)
            f["wav"].parent.mkdir(parents=True, exist_ok=True)
            write_wav(f["wav"], conv.audio)
            write_rttm(f["rttm"], rec.id, conv.turns)
            write_ref(f["ref"], conv.segs)
            (f["wav"].parent / f"{rec.id}.recipe.json").write_text(json.dumps(conv.recipe, ensure_ascii=False))
            rec.sha256 = _hashes(rec)
            recs.append(rec)
            print(f"  {rec.id}: {rec.duration:.0f} с, говорящих {rec.n_speakers}", flush=True)
    return recs


def channel_turns(x: np.ndarray, vad=None) -> list[tuple[float, float]]:
    """Речь в канале одного участника звонка: VAD GigaAM (вероятность речи > 0,5, паузы короче 0,3 с
    склеиваются). Энергетический порог здесь не годится: в части каналов фоновый шум не вырезан
    и держится около −50 дБ. В диаризацию gigaamx этот VAD не входит."""
    from gigaam_mlx.vad import speech_timestamps

    probs = vad.speech_probs(np.ascontiguousarray(x, dtype=np.float32))
    segs = speech_timestamps(probs, vad.step_sec, len(x) / SR, min_silence_duration=0.3, min_speech_duration=0.1)
    return [(float(a), float(b)) for a, b in segs]


def build_live_calls() -> list[Recording]:
    """Реальные звонки DataHive (CC BY 4.0): каждый участник в своём канале.

    Эталон «кто когда» — VAD GigaAM по каналам (каналы записаны раздельно, эха собеседника нет).
    Эталонный текст — GigaAM по каналам без ручной правки: для cpWER это смещённая оценка
    (ошибки распознавания у эталона и системы совпадают), поэтому на этом наборе смотрим
    только разницу между вариантами системы, а абсолютный cpWER не приводим."""
    src = fetch("datahive-calls")
    lic = SOURCES["datahive-calls"]
    meta = [json.loads(line) for line in (src / "preview" / "metadata.jsonl").read_text().splitlines() if line]
    from gigaam_mlx import load_vad_model

    from gigaamx.asr import GigaAM, finalize
    from gigaamx.config import AsrConfig, default_models_dir

    engine = GigaAM(AsrConfig(), default_models_dir())
    vad = load_vad_model(repo_id=str(default_models_dir() / "gigaam-vad-mlx"))
    recs = []
    try:
        for i, m in enumerate(sorted(meta, key=lambda m: m["file_name"])):
            rec_id = f"live-{'dev' if i % 2 == 0 else 'test'}-{i // 2 + 1:02d}"
            stereo = decode_file(src / "preview" / m["file_name"], channels=2)
            rec = Recording(
                id=rec_id,
                set="live",
                split="dev" if i % 2 == 0 else "test",
                source=f"{lic.repo}@{lic.revision[:10]}/{m['file_name']}",
                license=lic.license,
                labeling="channel-vad+asr-uncorrected",
                duration=round(len(stereo) / SR, 3),
                n_speakers=2,
                channels=2,
                params={k: m.get(k) for k in ("turns_per_minute", "overlap_percent", "speech_balance_percent")},
            )
            f = files_of(rec)
            f["wav"].parent.mkdir(parents=True, exist_ok=True)
            write_wav(f["wav"], stereo)
            turns, segs = [], []
            for c, label in ((0, "S1"), (1, "S2")):
                ch = np.ascontiguousarray(stereo[:, c])
                turns += [(round(a, 3), round(b, 3), label) for a, b in channel_turns(ch, vad)]
                words, _ = finalize(engine.transcribe(ch)[0], AsrConfig())
                cur: list = []
                for w in words:
                    if cur and w.start - cur[-1].end > 1.0:
                        segs.append(Seg(label, cur[0].start, cur[-1].end, " ".join(x.text for x in cur)))
                        cur = []
                    cur.append(w)
                if cur:
                    segs.append(Seg(label, cur[0].start, cur[-1].end, " ".join(x.text for x in cur)))
            write_rttm(f["rttm"], rec.id, turns)
            write_ref(f["ref"], segs)
            rec.sha256 = _hashes(rec)
            recs.append(rec)
            print(f"  {rec.id}: {rec.duration:.0f} с", flush=True)
    finally:
        engine.close()
    return recs


def private_recordings() -> list[Recording]:
    """$GIGAAMX_BENCH_PRIVATE: <id>.<аудио> + <id>.rttm [+ <id>.ref.json] [+ <id>.meta.json].

    meta.json: {"split": "dev"|"test", "labeling": "manual-scratch"|"manual-corrected"}.
    В манифест репозитория эти записи не попадают; в результаты — только сводные цифры."""
    root = os.environ.get("GIGAAMX_BENCH_PRIVATE")
    if not root:
        return []
    out = []
    for rttm in sorted(Path(root).expanduser().glob("*.rttm")):
        audio = next(
            (p for p in rttm.parent.glob(rttm.stem + ".*") if p.suffix not in (".rttm", ".json")),
            None,
        )
        if audio is None:
            continue
        meta_path = rttm.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        turns = read_rttm(rttm)
        out.append(
            Recording(
                id=rttm.stem,
                set="private",
                split=meta.get("split", "test"),
                source="private",
                license="private",
                labeling=meta.get("labeling", "manual-scratch"),
                duration=max((e for _, e, _ in turns), default=0.0),
                n_speakers=len({s for _, _, s in turns}),
                params={"audio": str(audio)},
                private=True,
            )
        )
    return out


def private_files(rec: Recording) -> dict[str, Path]:
    audio = Path(rec.params["audio"])
    return {"wav": audio, "rttm": audio.with_suffix(".rttm"), "ref": audio.with_suffix(".ref.json")}


def build(sets: tuple[str, ...] = ("synth", "live")) -> list[Recording]:
    recs = load_manifest(MANIFEST) if MANIFEST.exists() else []
    if "synth" in sets:
        recs = [r for r in recs if r.set not in ("synth", "stereo")] + build_synth()
    if "live" in sets:
        recs = [r for r in recs if r.set != "live"] + build_live_calls()
    meta = {
        "version": MANIFEST_VERSION,
        "data_dir": "$GIGAAMX_BENCH_DATA (по умолчанию ~/.cache/gigaamx-bench)",
        "sources": {
            name: {
                "repo": s.repo,
                "revision": s.revision,
                "license": s.license,
                "url": s.url,
                "files": lock_digest(name),
            }
            for name, s in SOURCES.items()
            if lock_digest(name)
        },
    }
    save_manifest(MANIFEST, recs, meta)
    return recs


def verify() -> list[str]:
    """Расхождения файлов в каталоге данных с хешами манифеста."""
    problems = []
    for rec in load_manifest(MANIFEST):
        got = _hashes(rec)
        for k, h in rec.sha256.items():
            if got.get(k) != h:
                problems.append(f"{rec.id}.{k}: хеш не совпал" if k in got else f"{rec.id}.{k}: нет файла")
    return problems
