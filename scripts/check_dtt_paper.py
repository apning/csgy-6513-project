"""Sanity check of our DTT wrapper + converted checkpoint against the DTT paper (Table 1: WT F 0.950, SS F 0.953).

Uses the authors' FF_AJ tables (from data.tar.gz in github.com/arashdn/dtt; not redistributed here): AJ-* = web
tables (WT), FF-* = spreadsheets (SS). Paper protocol (Sec. 5.3): each table's ground-truth rows are split 50/50
(seeded) into example rows and test rows; each test source value is transformed with 2 examples per prompt, 5 prompts,
majority vote, then joined to the nearest value of the WHOLE target key column; a prediction is correct if that value
is the row's true target. P = R = F here because DTT predicts for every test row.

Three scores per table, from the same predictions:
  f          our join (nearest value of the whole target column, paper Eq. 5);
  f_tester   the authors' tester.py protocol, which is very likely how the paper's numbers were produced: each test
             row is joined to the nearest of the gold targets of the test rows seen so far (its own included),
             case-insensitively. Compare THIS one with the paper's 0.950 / 0.953;
  exact      the transformation itself is right (prediction equals a gold target, ignoring case), with no join.
n_gold_unreachable counts test rows whose gold target is not in the target column (e.g. "North Carolina" vs
"NorthCarolina"); our join can't get those right.

    python scripts/check_dtt_paper.py /path/to/data/Datasets/FF_AJ --out dtt_paper_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import pandas as pd
from rapidfuzz.distance import Levenshtein

from semjoin.methods.dtt import DTTMatcher


def key_columns(table_dir: str, gt: pd.DataFrame) -> tuple[str, str, bool]:
    """(source key column, target key column, reversed). rows.txt line 1 = "src_col:tgt_col"; line 2 = direction.
    "target" means the authors transform the TARGET column into the SOURCE column (their table_breaker.py and
    tester.py swap the sides); 16 of the 31 AJ tables are reversed."""
    s = t = None
    direction = "source"
    rows = os.path.join(table_dir, "rows.txt")
    if os.path.isfile(rows):
        lines = [ln.strip() for ln in open(rows).read().splitlines()]
        if lines and ":" in lines[0]:
            a, b = lines[0].split(":", 1)
            if f"source-{a}" in gt.columns and f"target-{b}" in gt.columns:
                s, t = a, b
        if len(lines) > 1 and lines[1]:
            direction = lines[1].lower()
    if s is None:
        s = next(c for c in gt.columns if c.startswith("source-"))[len("source-"):]
        t = next(c for c in gt.columns if c.startswith("target-"))[len("target-"):]
    return s, t, direction == "target"


def run_table(table_dir: str, seed: int, matcher: DTTMatcher) -> dict:
    kw = dict(dtype=str, keep_default_na=False)
    gt = pd.read_csv(os.path.join(table_dir, "ground truth.csv"), **kw)
    target = pd.read_csv(os.path.join(table_dir, "target.csv"), **kw)
    source = pd.read_csv(os.path.join(table_dir, "source.csv"), **kw)
    s_col, t_col, rev = key_columns(table_dir, gt)
    a, b = gt[f"source-{s_col}"].str.strip(), gt[f"target-{t_col}"].str.strip()
    pairs = list(dict.fromkeys(zip(b, a) if rev else zip(a, b)))
    join_col = source[s_col] if rev else target[t_col]  # the column the transformed values are joined against
    rng = random.Random(f"{seed}:{os.path.basename(table_dir)}")
    rng.shuffle(pairs)
    half = len(pairs) // 2
    examples, test = pairs[:half], pairs[half:]
    valid: dict[str, set[str]] = {}
    for s_, t_ in pairs:  # a source can have several valid targets (e.g. a governor with two terms)
        valid.setdefault(s_, set()).add(t_)
    gold = {s_: valid[s_] for s_, _ in test}
    targets = list(dict.fromkeys(v.strip() for v in join_col if v.strip()))
    res = matcher.match(list(gold), targets, examples=examples)
    pred = {m.source: m.target for m in res.matches if m.selected}
    raw = {m.source: m.evidence.get("prediction") for m in res.matches if m.selected}
    # scored case-insensitively, as the authors' JoinEval does (the join itself is case-sensitive, as theirs)
    correct = sum((pred.get(s) or "").lower() in {t.lower() for t in ts} for s, ts in gold.items())
    p = correct / len(pred) if pred else 0.0
    r = correct / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    # the authors' tester.py: each test row is joined to the nearest of the targets of the test rows seen so far
    # (its own included), by case-SENSITIVE edit distance; only the final scoring ignores case
    seen: list[str] = []
    tester_ok = 0
    for s_, t_ in test:
        if t_ not in seen:
            seen.append(t_)
        pr = raw.get(s_) or ""
        best = min(range(len(seen)), key=lambda i: (Levenshtein.distance(pr, seen[i]), i))
        tester_ok += seen[best].lower() in {t.lower() for t in gold[s_]}
    f_tester = tester_ok / len(test) if test else 0.0
    exact = sum((raw.get(s) or "").lower() in {t.lower() for t in ts} for s, ts in gold.items()) / max(len(gold), 1)
    tset = {t.lower() for t in targets}
    unreachable = sum(not any(t.lower() in tset for t in ts) for ts in gold.values())
    out = {"table": os.path.basename(table_dir), "reversed": rev, "n_examples": len(examples), "n_test": len(gold),
           "n_pred": len(pred), "correct": correct, "p": p, "r": r, "f": f, "f_tester": f_tester, "exact": exact,
           "n_gold_unreachable": unreachable, "warnings": res.meta.get("warnings")}
    if f < 0.8:  # keep raw outputs of weak tables for inspection
        sel = [m for m in res.matches if m.selected][:8]
        out["samples"] = [{"source": m.source, "gold": sorted(gold.get(m.source, [])), "pred": m.target,
                           "outputs": m.evidence.get("outputs")} for m in sel]
        out["examples_head"] = examples[:4]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ff_aj_dir")
    ap.add_argument("--out", default="dtt_paper_check.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N tables per group (0 = all)")
    a = ap.parse_args()
    matcher = DTTMatcher(DTTMatcher.Config(examples_source="given"))
    tables = sorted(d for d in os.listdir(a.ff_aj_dir) if os.path.isdir(os.path.join(a.ff_aj_dir, d)))
    groups = {"WT": [t for t in tables if t.startswith("AJ-")], "SS": [t for t in tables if t.startswith("FF-")]}
    paper = {"WT": 0.950, "SS": 0.953}
    out: dict = {"seed": a.seed, "groups": {}}
    t0 = time.time()
    for g, names in groups.items():
        rows = [run_table(os.path.join(a.ff_aj_dir, n), a.seed, matcher) for n in (names[: a.limit] or names)]
        f = sum(r["f"] for r in rows) / len(rows)
        ft = sum(r["f_tester"] for r in rows) / len(rows)
        ex = sum(r["exact"] for r in rows) / len(rows)
        out["groups"][g] = {"n_tables": len(rows), "macro_f": f, "macro_f_tester": ft, "macro_exact": ex,
                            "paper_f": paper[g], "tables": rows}
        print(f"[dtt-check] {g}: {len(rows)} tables, macro F tester protocol {ft:.3f} (paper {paper[g]:.3f}); "
              f"our join {f:.3f}; exact transformation {ex:.3f}", flush=True)
    out["seconds"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
