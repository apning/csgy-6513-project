"""Report numbers for a set of run folders (the embedding-model comparison), as JSON/CSV for tables and plots:
  python scripts/report_models.py --out <dir> --ref <AutoFJ run> [--examples base:other ...] <run folder> ...
Writes, in <dir>:
  compare.json    one row per run: macro P/R/F1 of the selected pairs, F1 after best target per source, AP and best F1
                  from all scores, adjusted recall vs --ref (scored runs only), failures, cost (as `semjoin compare`)
  per_task.csv    run, task, P, R, F1, AP, best F1, n_gold
  recall_at_k.csv runs whose matches keep >= 100 candidates per source: share of gold source values whose correct target
                  is among the first k candidates (pooled over all tasks), k = 1, 2, 5, 10, 20, 50, 100
  examples.json   for each --examples base:other pair of runs: source values whose top-1 target is right in one run and
                  wrong in the other (both directions), with both picks and scores, a seeded sample per direction
Reads only; summarize() also (re)writes each run's summary.json, as `semjoin score` does."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import sys

from semjoin import runner
from semjoin.data import autofj_bench

KS = (1, 2, 5, 10, 20, 50, 100)


def has_scores(summ: dict) -> bool:
    return any(t.get("has_scores") for t in summ["per_task"].values() if not t.get("failed"))


def compare_row(d: str, ref: str | None) -> dict:
    s = runner.summarize(d)
    ag = s["aggregate"]
    row = {"run": os.path.basename(d.rstrip("/")), "dir": d, "n_tasks": ag.get("n_tasks"), "n_failed": s["n_failed"]}
    if ag:
        x, b, cv = ag["selected"], ag["selected_bps"], ag["curve_bps"]
        row.update(p=x["macro_p"], r=x["macro_r"], f1=x["macro_f1"], f1_bps=b["macro_f1"], ap=cv["macro_ap"],
                   best_f1=cv["macro_best_f1"], micro_p=x.get("micro_p"), micro_r=x.get("micro_r"),
                   micro_f1=x.get("micro_f1"), empty_tasks=x.get("empty_tasks"))
    if ref:
        if os.path.realpath(d) == os.path.realpath(ref):
            row["ar_ref"] = ag["selected"]["macro_r"]
        elif has_scores(s):
            a = runner.adjusted_recall(d, ref)
            row.update(ar=a["macro_ar"], ar_n=a["n_tasks"], ar_above=len(a["above_reference"]))
        else:
            row["ar_na"] = True
    c = s.get("cost") or {}
    es = c.get("estimates") or {}
    row["cost"] = {k: c.get(k) for k in ("encode_gpu_seconds", "encode_flops_no_embed", "model_load_seconds",
                                          "model_load_concurrent", "from_store", "n_tasks_with_cost")}
    row["cost"].update({k: es.get(k) for k in ("usd_encode", "gpu_hours_standalone", "usd_compute", "usd_api")})
    row["cost"]["wall_s"] = (c.get("sessions") or {}).get("wall_s")
    per = []
    for t, v in sorted(s["per_task"].items()):
        sel = v["selected"]
        cvt = v.get("curve_bps") or {}
        per.append({"run": row["run"], "task": t, "p": sel["p"], "r": sel["r"], "f1": sel["f1"],
                    "ap": cvt.get("ap"), "best_f1": cvt.get("best_f1"), "n_gold": sel.get("n_gold"),
                    "failed": bool(v.get("failed"))})
    return row, per


def ranked(ms) -> dict[str, list]:
    """Candidates per source in rank order (evidence rank, else score)."""
    by = collections.defaultdict(list)
    for m in ms:
        by[m.source].append(m)
    for s in by:
        by[s].sort(key=lambda m: ((m.evidence or {}).get("rank", 10**9), -m.score))
    return by


def recall_at_k(d: str) -> dict | None:
    hits = collections.Counter()
    n_gold_src = 0
    maxk = 0
    for t in sorted(os.listdir(d)):
        mp = os.path.join(d, t, "matches.jsonl")
        if not os.path.isfile(mp):
            continue
        gold = autofj_bench.load_task(t).gold
        right = collections.defaultdict(set)
        for s, tg in gold:
            right[s].add(tg)
        by = ranked(runner.read_matches(mp))
        maxk = max(maxk, max((len(v) for v in by.values()), default=0))
        for s, tgs in sorted(right.items()):
            n_gold_src += 1
            cands = by.get(s, [])
            first = next((i + 1 for i, m in enumerate(cands) if m.target in tgs), None)
            for k in KS:
                if first is not None and first <= k:
                    hits[k] += 1
    if maxk < 100:
        return None
    return {"run": os.path.basename(d.rstrip("/")), "n_gold_sources": n_gold_src,
            **{f"k{k}": hits[k] / n_gold_src for k in KS}}


def examples(base: str, other: str, n: int = 25, seed: int = 0) -> dict:
    fixed, broken = [], []
    for t in sorted(os.listdir(base)):
        pa, pb = os.path.join(base, t, "matches.jsonl"), os.path.join(other, t, "matches.jsonl")
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            continue
        gold = autofj_bench.load_task(t).gold
        right = collections.defaultdict(set)
        for s, tg in gold:
            right[s].add(tg)
        a, b = ranked(runner.read_matches(pa)), ranked(runner.read_matches(pb))
        for s, tgs in sorted(right.items()):
            if not a.get(s) or not b.get(s):
                continue
            ma, mb = a[s][0], b[s][0]
            ok_a, ok_b = ma.target in tgs, mb.target in tgs
            if ok_a == ok_b:
                continue
            rec = {"task": t, "source": s, "correct": sorted(tgs), "base_pick": ma.target, "base_score": ma.score,
                   "other_pick": mb.target, "other_score": mb.score}
            (fixed if ok_b else broken).append(rec)
    rnd = random.Random(seed)
    return {"base": os.path.basename(base.rstrip("/")), "other": os.path.basename(other.rstrip("/")),
            "n_fixed": len(fixed), "n_broken": len(broken),
            "fixed_sample": rnd.sample(fixed, min(n, len(fixed))), "broken_sample": rnd.sample(broken, min(n, len(broken)))}


def one_run(d: str, ref: str | None, k100: bool):
    r, p = compare_row(d, ref)
    return r, p, (recall_at_k(d) if k100 else None)


def main(argv=None) -> int:
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help="reference run for adjusted recall (AutoFJ)")
    ap.add_argument("--examples", nargs="*", default=[], help="base_dir:other_dir pairs")
    ap.add_argument("--k100", nargs="*", default=[], help="more runs keeping 100 candidates (besides *_k100)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for d in a.runs:
        if os.path.isfile(os.path.join(d, "config.json")):
            runs.append(d)
        else:
            print(f"skip (no config.json): {d}", file=sys.stderr)
    extra = {os.path.realpath(x) for x in a.k100}
    rows, per, rk = [], [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one_run, d, a.ref, d.rstrip("/").endswith("_k100") or os.path.realpath(d) in extra)
                for d in runs]
        for fut in futs:  # in the order given
            r, p, x = fut.result()
            rows.append(r)
            per += p
            if x:
                rk.append(x)
            print(f"{r['run']:28s} F1 {r.get('f1', 0):.3f} AP {r.get('ap', 0):.3f} "
                  f"AR {r.get('ar', r.get('ar_ref', float('nan'))):.3f}", file=sys.stderr, flush=True)
        exs = list(ex.map(examples, *zip(*[pair.split(":", 1) for pair in a.examples]))) if a.examples else []
    json.dump(rows, open(os.path.join(a.out, "compare.json"), "w"), indent=1)
    with open(os.path.join(a.out, "per_task.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    if rk:
        with open(os.path.join(a.out, "recall_at_k.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rk[0]))
            w.writeheader()
            w.writerows(rk)
    json.dump(exs, open(os.path.join(a.out, "examples.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
