"""Правка говорящих языковой моделью (DiarizationLM) на dev: сырые трейсы и шлюзы принятия правок.

Один прогон модели сохраняет трейс: что ушло в модель, что она ответила и какого говорящего предложила
каждому слову. Шлюзы принятия правок проверяются потом по трейсу, без новых вызовов модели.

uv run python -m bench.relabel_lab trace cloud:qwen/qwen3.5-9b                 # модель общего назначения
uv run python -m bench.relabel_lab trace cloud:qwen/qwen3.5-9b --method ask    # только сомнительные места
uv run python -m bench.relabel_lab trace DiarizationLM-Gemma-4-E4B-v2-mlx-4bit --method dlm   # модель авторов
uv run python -m bench.relabel_lab gates <имя трейса>    # cpWER при каждом шлюзе, парный бутстреп
uv run python -m bench.relabel_lab errors <имя трейса>   # правки модели: исправила / сломала, по видам
uv run python -m bench.relabel_lab select                # выбор по правилу ниже, по всем relabel-gates-*.json
uv run python -m bench.relabel_lab oracle                # потолок: идеальная правка сомнительных / всех слов
uv run python -m bench.relabel_lab final                 # выбранное сочетание на test, один раз

Шлюзы заданы до первого прогона (не подбираются по dev):
  raw          — все правки модели (так было в 0.5);
  local5       — только участки до 5 слов подряд (LG-TPST авторов DiarizationLM);
  doubt        — только слова, где акустика сомневается (уверенность ниже gigaamx.confidence.DOUBT);
  local5+doubt — оба условия.
После разбора ошибок на dev добавлены local2-5 и local2-5+doubt: одиночные слова не трогать.

Правило выбора, записанное до прогона модели авторов (DiarizationLM-Gemma-4-E4B-v2): на dev берётся
сочетание «модель + способ + шлюз» с наименьшим средним Δ cpWER по live и synth, при Δ ≤ 0 на обоих.
Если такого нет — результат отрицательный, test не запускается. Сочетание, которое ничего не меняет
(Δ = 0 на обоих), победителем не считается. Выбранное сочетание прогоняется на test
один раз; в продукт по умолчанию — только если на test верхняя граница 95% интервала Δ ниже нуля.

Трейсы лежат в $GIGAAMX_BENCH_DATA/traces (в них текст записей); в bench/results — только сводные цифры.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter

from gigaamx.confidence import DOUBT

from .build import files_of
from .formats import read_ref
from .llm_study import _cost, _open_model, _open_only, _recs, _result
from .metrics import bootstrap, cpwer, ratio, word_speaker_correct
from .run import RESULTS
from .sources import data_dir

# (наибольший участок, порог уверенности, наименьший участок)
GATES = {
    "raw": (None, None, 1),
    "local5": (5, None, 1),
    "doubt": (None, DOUBT, 1),
    "local5+doubt": (5, DOUBT, 1),
    # добавлены после разбора ошибок на dev: одиночные слова модели чаще ломают, чем чинят
    "local2-5": (5, None, 2),
    "local2-5+doubt": (5, DOUBT, 2),
}


def traces_dir():
    path = data_dir() / "traces"
    path.mkdir(parents=True, exist_ok=True)
    return path


def trace(
    spec: str,
    method: str = "chat",
    sets=("live", "synth"),
    chunk_words: int = 80,
    name: str | None = None,
    split: str = "dev",
):
    from gigaamx.llm import content_words, propose_ask, propose_chat, propose_dlm

    recs = _recs(sets, split)
    cloud = spec.startswith("cloud:")
    balance_before = None
    if cloud:
        from .cloud_llm import balance

        _open_only(recs)
        balance_before = balance()
    llm = _open_model(spec)
    t0 = time.perf_counter()
    items = [(rec, _result(rec).words) for rec in recs]

    def one(item):
        rec, words = item
        content = content_words(words)
        t = time.perf_counter()
        if method == "dlm":
            chunks = propose_dlm(llm, content)
        elif method == "ask":
            chunks = propose_ask(llm, content, DOUBT)
        else:
            chunks = propose_chat(llm, content, chunk_words)
        print(f"  {rec.id}: {len(chunks)} кусков, {time.perf_counter() - t:.0f} с", file=sys.stderr, flush=True)
        return {
            "rec": rec.id,
            "set": rec.set,
            "seconds": round(time.perf_counter() - t, 1),
            "chunks": [c.__dict__ for c in chunks],
        }

    if cloud:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=12) as pool:
            rows = list(pool.map(one, items))
    else:
        rows = [one(x) for x in items]
    out = {
        "spec": spec,
        "method": method,
        "chunk_words": chunk_words if method == "chat" else None,
        "sets": list(sets),
        "split": split,
        **_cost(llm, spec, time.perf_counter() - t0),
        "rows": rows,
    }
    if cloud:
        from .cloud_llm import balance

        out["balance_before"], out["balance_after"] = balance_before, balance()
    name = name or f"{spec.split('/')[-1].removeprefix('cloud:')}-{method}"
    path = traces_dir() / f"{name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"Трейс: {path}", file=sys.stderr)
    return path


def _load(name: str) -> dict:
    return json.loads((traces_dir() / f"{name}.json").read_text(encoding="utf-8"))


def _cases(tr: dict):
    """(запись, эталон, слова до правки, куски трейса) для каждой записи трейса."""
    from gigaamx.llm import Chunk

    by_id = {r.id: r for r in _recs(tr["sets"], tr.get("split", "dev"))}
    for row in tr["rows"]:
        rec = by_id[row["rec"]]
        yield rec, read_ref(files_of(rec)["ref"]), _result(rec).words, [Chunk(**c) for c in row["chunks"]]


def _hyp(words):
    return [(w.start, w.end, w.speaker, w.text) for w in words]


def gates(name: str, n_boot: int = 2000, only: tuple[str, ...] | None = None, out: str | None = None) -> dict:
    from gigaamx.llm import apply_proposals, content_words

    tr = _load(name)
    use = {g: GATES[g] for g in (only or GATES)}
    rows = []
    for rec, ref, words, chunks in _cases(tr):
        before = cpwer(ref, _hyp(words))
        row = {"rec": rec.id, "set": rec.set, "len": before["length"], "err_before": before["errors"]}
        for gate, (span, conf, min_span) in use.items():
            ws = copy.deepcopy(words)
            changed = apply_proposals(content_words(ws), chunks, span, conf, min_span)
            row[f"err_{gate}"] = cpwer(ref, _hyp(ws))["errors"]
            row[f"changed_{gate}"] = changed
        rows.append(row)
    b = ratio("err_before", "len")
    res = {"trace": name, "spec": tr["spec"], "method": tr["method"], "split": tr.get("split", "dev"), "sets": {}}
    for st in tr["sets"]:
        part = [r for r in rows if r["set"] == st]
        res["sets"][st] = {"n": len(part), "cpwer_before": b(part), "gates": {}}
        for gate in use:
            a = ratio(f"err_{gate}", "len")
            res["sets"][st]["gates"][gate] = {
                "cpwer": a(part),
                "delta": list(bootstrap(part, lambda xs, a=a: a(xs) - b(xs), n=n_boot)),
                "changed": sum(r[f"changed_{gate}"] for r in part),
            }
    res["rows"] = rows
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{out or 'relabel-gates-' + name}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n"
    )
    return res


def errors(name: str) -> dict:
    """Каждое слово, которому модель предложила другого говорящего: исправила, сломала или ни то ни другое
    (по назначению говорящих cpWER до правки), по длине участка и по акустической уверенности."""
    from gigaamx.llm import content_words

    tr = _load(name)
    stats: Counter = Counter()
    for rec, ref, words, chunks in _cases(tr):
        content = content_words(words)
        assign = cpwer(ref, _hyp(words))["assignment"]
        ok_before = word_speaker_correct(ref, _hyp(content), assign)
        proposed = [w.speaker for w in content]
        for ch in chunks:
            for i, lab in zip(ch.idx, ch.proposed, strict=True):
                if lab is not None:
                    proposed[i] = lab
        moved = [(i, w) for i, w in enumerate(content) if proposed[i] != w.speaker]
        after_words = [(w.start, w.end, proposed[i], w.text) for i, w in enumerate(content)]
        ok_after = word_speaker_correct(ref, after_words, assign)
        # длина участка подряд изменённых слов
        span_of, i = {}, 0
        while i < len(content):
            if proposed[i] != content[i].speaker:
                j = i
                while j < len(content) and proposed[j] != content[j].speaker:
                    j += 1
                for k in range(i, j):
                    span_of[k] = j - i
                i = j
            else:
                i += 1
        for i, w in moved:
            span = span_of[i]
            span_b = "1" if span == 1 else "2-5" if span <= 5 else "6-20" if span <= 20 else ">20"
            conf_b = "doubt" if w.confidence is not None and w.confidence < DOUBT else "sure"
            b, a = ok_before[i], ok_after[i]
            outcome = "fix" if (b is False and a) else "break" if (b and a is False) else "other"
            stats[(rec.set, span_b, conf_b, outcome)] += 1
    table = [
        {"set": s, "span": sp, "acoustic": c, "outcome": o, "words": n} for (s, sp, c, o), n in sorted(stats.items())
    ]
    (RESULTS / f"relabel-errors-{name}.json").write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n")
    return {"rows": table}


def select() -> dict:
    """Правило выбора из описания модуля, по всем relabel-gates-*.json (только dev): наименьший средний
    Δ cpWER по live и synth при Δ ≤ 0 на обоих и среднем Δ < 0 (шлюз, который ничего не меняет, не победитель)."""
    cands = []
    for path in sorted(RESULTS.glob("relabel-gates-*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        for gate in GATES:
            d = {st: r["sets"][st]["gates"][gate]["delta"][0] for st in ("live", "synth")}
            mean = sum(d.values()) / len(d)
            if all(v <= 0 for v in d.values()) and mean < 0:
                cands.append(
                    {
                        "trace": r["trace"],
                        "spec": r["spec"],
                        "method": r["method"],
                        "gate": gate,
                        "mean_delta": mean,
                        "delta": d,
                    }
                )
    cands.sort(key=lambda c: c["mean_delta"])
    res = {"chosen": cands[0] if cands else None, "candidates": cands}
    (RESULTS / "relabel-select.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res


def oracle(sets=("live", "synth")) -> dict:
    """Потолок правки говорящих на dev: cpWER, если каждое слово с неверным говорящим получит верного
    (из говорящих гипотезы, по назначению cpWER) — только среди сомнительных слов и среди всех."""
    from gigaamx.llm import content_words, doubtful_spans

    tot: dict = {}
    for rec in _recs(sets):
        ref, words = read_ref(files_of(rec)["ref"]), _result(rec).words
        base = cpwer(ref, _hyp(words))
        assign = base["assignment"]
        ref2hyp = {r: h for r, h in assign if r is not None and h is not None}
        segs = sorted(ref, key=lambda s: s.start)

        def truth(w, segs=segs, ref2hyp=ref2hyp):
            mid = (w.start + w.end) / 2
            near = [g.speaker for g in segs if g.start - 0.5 <= mid <= g.end + 0.5]
            return ref2hyp.get(near[0]) if near else None

        res = {"before": base["errors"]}
        for mode in ("doubt", "all"):
            ws = copy.deepcopy(words)
            content = content_words(ws)
            ok = word_speaker_correct(ref, _hyp(content), assign)
            if mode == "all":
                idx = range(len(content))
            else:
                spans = doubtful_spans(content, DOUBT, max_words=10**6, bridge=0)
                idx = [i for a, b in spans for i in range(a, b)]
            for i in idx:
                if ok[i] is False and (t := truth(content[i])):
                    content[i].speaker = t
            res[mode] = cpwer(ref, _hyp(ws))["errors"]
        d = tot.setdefault(rec.set, {"length": 0, "before": 0, "doubt": 0, "all": 0})
        d["length"] += base["length"]
        for k in ("before", "doubt", "all"):
            d[k] += res[k]
    out = {st: {k: d[k] / d["length"] for k in ("before", "doubt", "all")} for st, d in tot.items()}
    (RESULTS / "relabel-oracle.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def final(n_boot: int = 2000) -> dict:
    """Сочетание, выбранное select() на dev, — на test, один раз: повторный запуск запрещён журналом."""
    from .run import meta

    log = RESULTS / "test_runs.jsonl"
    done = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    if any(x.get("study") == "relabel" for x in done):
        raise RuntimeError("Правка говорящих уже прогнана на test; повтор — только в новом цикле")
    ch = select()["chosen"]
    if ch is None:
        raise RuntimeError("На dev нет сочетания с Δ ≤ 0 на обоих наборах: результат отрицательный, test не нужен")
    dev = _load(ch["trace"])
    name = f"{ch['trace']}-test"
    trace(ch["spec"], ch["method"], tuple(dev["sets"]), dev.get("chunk_words") or 80, name, split="test")
    res = gates(name, n_boot, only=(ch["gate"],), out="relabel-test")
    m = meta("test")
    entry = {k: m[k] for k in ("date", "commit", "config_hash", "manifest_sha256")}
    entry |= {"study": "relabel", "trace": ch["trace"], "gate": ch["gate"]}
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return res


def _print_gates(res: dict) -> None:
    for st, x in res["sets"].items():
        print(f"{st} (n={x['n']}): cpWER до {x['cpwer_before'] * 100:.2f}")
        for gate, g in x["gates"].items():
            d = [v * 100 for v in g["delta"]]
            ci = f"({d[1]:+.2f}…{d[2]:+.2f})"
            print(f"  {gate:13s} {g['cpwer'] * 100:6.2f}  Δ {d[0]:+.2f} {ci}  слов изменено {g['changed']}")


def _print_errors(res: dict) -> None:
    agg: Counter = Counter()
    for r in res["rows"]:
        agg[(r["set"], r["span"], r["acoustic"], r["outcome"])] += r["words"]
    keys = sorted({k[:3] for k in agg})
    print(f"{'набор':6s} {'участок':6s} {'акустика':8s} {'исправила':>9s} {'сломала':>8s} {'прочее':>7s}")
    for k in keys:
        fix, brk, other = agg[(*k, "fix")], agg[(*k, "break")], agg[(*k, "other")]
        print(f"{k[0]:6s} {k[1]:6s} {k[2]:8s} {fix:9d} {brk:8d} {other:7d}")


def main(argv=None) -> int:
    from gigaamx.cli import _quiet_libraries

    ap = argparse.ArgumentParser(prog="python -m bench.relabel_lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("model")
    t.add_argument("--method", choices=["chat", "ask", "dlm"], default="chat")
    t.add_argument("--sets", default="live,synth")
    t.add_argument("--chunk", type=int, default=80)
    t.add_argument("--name")
    t.add_argument("--split", choices=["dev", "test"], default="dev")
    for cmd in ("gates", "errors"):
        sub.add_parser(cmd).add_argument("name")
    for cmd in ("select", "oracle", "final"):
        sub.add_parser(cmd)
    args = ap.parse_args(argv)
    _quiet_libraries()
    if args.cmd == "trace":
        trace(args.model, args.method, tuple(args.sets.split(",")), args.chunk, args.name, args.split)
    elif args.cmd == "gates":
        _print_gates(gates(args.name))
    elif args.cmd == "errors":
        _print_errors(errors(args.name))
    elif args.cmd == "select":
        for c in select()["candidates"]:
            d = "  ".join(f"{k} {v * 100:+.2f}" for k, v in c["delta"].items())
            print(f"{c['mean_delta'] * 100:+.3f}  {c['trace']:42s} {c['gate']:15s} {d}")
    elif args.cmd == "oracle":
        for st, x in oracle().items():
            print(
                f"{st}: cpWER {x['before'] * 100:.2f}, идеально в сомнительных {x['doubt'] * 100:.2f}, "
                f"идеально везде {x['all'] * 100:.2f}"
            )
    else:
        _print_gates(final())
    return 0


if __name__ == "__main__":
    sys.exit(main())
