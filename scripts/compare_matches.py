"""Compare the matches of two run folders of the same method, task by task (a regression check):
  python scripts/compare_matches.py <reference run folder> <run folder> [--tol 0]
Same candidate pairs, the largest per-pair score difference, the same top-1 target per source, the same selections.
Exit 0 when every common task has the same pairs, top-1 picks and selections and every score is within --tol."""
from __future__ import annotations

import argparse
import json
import os
import sys

from semjoin import runner


def compare(ref: str, new: str, tol: float = 0.0) -> dict:
    tasks = sorted(t for t in os.listdir(ref) if os.path.isfile(os.path.join(ref, t, "matches.jsonl"))
                   and os.path.isfile(os.path.join(new, t, "matches.jsonl")))
    out = {"reference": ref, "run": new, "tol": tol, "tasks": {}, "ok": bool(tasks)}
    for t in tasks:
        a = runner.read_matches(os.path.join(ref, t, "matches.jsonl"))
        b = runner.read_matches(os.path.join(new, t, "matches.jsonl"))
        pa = {(m.source, m.target): m for m in a}
        pb = {(m.source, m.target): m for m in b}
        common = pa.keys() & pb.keys()
        diff = max((abs(pa[k].score - pb[k].score) for k in common), default=0.0)
        top = lambda ms: {m.source: m.target for m in ms if (m.evidence or {}).get("rank") == 0}  # noqa: E731
        sel = lambda ms: {(m.source, m.target) for m in ms if m.selected}  # noqa: E731
        r = {"pairs_only_in_reference": len(pa.keys() - pb.keys()), "pairs_only_in_run": len(pb.keys() - pa.keys()),
             "max_score_diff": diff, "same_top1": top(a) == top(b), "same_selected": sel(a) == sel(b)}
        r["ok"] = (not r["pairs_only_in_reference"] and not r["pairs_only_in_run"] and diff <= tol
                   and r["same_top1"] and r["same_selected"])
        out["tasks"][t] = r
        out["ok"] &= r["ok"]
    out["n_tasks"] = len(tasks)
    out["max_score_diff"] = max((r["max_score_diff"] for r in out["tasks"].values()), default=None)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("run")
    ap.add_argument("--tol", type=float, default=0.0)
    a = ap.parse_args()
    res = compare(a.reference, a.run, a.tol)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["ok"] else 1)
