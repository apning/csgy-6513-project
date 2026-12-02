"""Scoring against ground truth. The unit is distinct (source value, target value) pairs.

Per task we report:
  - ``selected``: P/R/F1 of the method's own output (pairs with selected=True), i.e. at its default settings.
  - ``selected_bps``: the same after a "best target per source" filter (ties kept). AutoFJ's data is many-to-one,
    so many-to-many methods are also shown under this filter. Methods whose scores are all equal (the LLM join,
    exact_norm) keep every pair under this filter: it changes nothing for them.
  - ``selected_records`` / ``selected_bps_records``: the AutoFJ paper's own definition (Li et al., SIGMOD 2021,
    Eq. 3-4), per source value ("record"): a source value is correct only if its SET of predicted targets equals its
    gold set; precision is over source values with any prediction, recall over source values with a gold target.
    Identical to the pair scores when every source gets at most one target (each source has at most one gold target
    in this benchmark). For sources with several targets, recall is lower or equal, while precision can be higher
    (each source counts once instead of each pair). Use these when comparing with the paper.
  - ``curve`` / ``curve_bps``: from ALL scored candidates: average precision, best F1 over thresholds (an upper
    bound: the threshold is chosen on these labels) and the threshold that gives it.
Conventions: precision of an empty output is 0 (and the task is flagged ``empty``; the aggregates also give macro
precision over tasks with output); recall is over all gold pairs.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Sequence

from .types import Match


def prf(pred: set[tuple[str, str]], gold: set[tuple[str, str]]) -> dict[str, Any]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"p": p, "r": r, "f1": f1, "tp": tp, "n_pred": len(pred), "n_gold": len(gold), "empty": not pred}


def prf_records(pred: set[tuple[str, str]], gold: set[tuple[str, str]]) -> dict[str, Any]:
    """The AutoFJ paper's record-level P/R (Eq. 3-4): per source value, correct iff predicted target set == gold set."""
    gold_by: dict[str, set[str]] = defaultdict(set)
    pred_by: dict[str, set[str]] = defaultdict(set)
    for s, t in gold:
        gold_by[s].add(t)
    for s, t in pred:
        pred_by[s].add(t)
    tp = sum(1 for s, ts in pred_by.items() if gold_by.get(s) == ts)
    p = tp / len(pred_by) if pred_by else 0.0
    r = tp / len(gold_by) if gold_by else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"p": p, "r": r, "f1": f1, "tp": tp, "n_pred": len(pred_by), "n_gold": len(gold_by), "empty": not pred_by,
            "n_multi_target_sources": sum(len(ts) > 1 for ts in pred_by.values())}


def best_per_source(matches: Iterable[Match]) -> list[Match]:
    """Keep, for each source value, the highest-scoring candidate(s) (ties kept)."""
    best: dict[str, list[Match]] = {}
    for m in matches:
        cur = best.get(m.source)
        if cur is None or m.score > cur[0].score:
            best[m.source] = [m]
        elif m.score == cur[0].score:
            cur.append(m)
    return [m for ms in best.values() for m in ms]


def _dedupe(matches: Iterable[Match]) -> list[Match]:
    """One entry per (source, target): keep the max score; selected if any copy is selected."""
    d: dict[tuple[str, str], Match] = {}
    for m in matches:
        k = (m.source, m.target)
        o = d.get(k)
        if o is None:
            d[k] = m
        else:
            d[k] = Match(m.source, m.target, max(o.score, m.score), o.selected or m.selected, o.evidence)
    return list(d.values())


def pr_curve(matches: Sequence[Match], gold: set[tuple[str, str]]) -> list[dict[str, float]]:
    """Precision/recall at every distinct score threshold (pairs with score >= threshold), highest first."""
    ms = sorted(_dedupe(matches), key=lambda m: -m.score)
    pts, tp, n, i = [], 0, 0, 0
    while i < len(ms):
        s = ms[i].score
        while i < len(ms) and ms[i].score == s:
            n += 1
            tp += (ms[i].source, ms[i].target) in gold
            i += 1
        p = tp / n
        r = tp / len(gold) if gold else 0.0
        pts.append({"threshold": s, "p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0})
    return pts


def curve_summary(curve: list[dict[str, float]]) -> dict[str, Any]:
    if not curve:
        return {"ap": 0.0, "best_f1": 0.0, "best_threshold": None, "best_p": 0.0, "best_r": 0.0, "n_points": 0}
    ap, prev_r = 0.0, 0.0
    for pt in curve:  # step-wise AP (same convention as sklearn's average_precision_score)
        ap += (pt["r"] - prev_r) * pt["p"]
        prev_r = pt["r"]
    best = max(curve, key=lambda pt: (pt["f1"], pt["r"]))
    return {"ap": ap, "best_f1": best["f1"], "best_threshold": best["threshold"], "best_p": best["p"],
            "best_r": best["r"], "n_points": len(curve)}


def adjusted_recall(curve: list[dict[str, float]], p_ref: float, *, with_info: bool = False):
    """Adjusted recall against a reference precision ``p_ref`` (AutoFJ's own precision on the task).

    The AutoFJ paper's rule ("paper AR"): recall at the threshold whose precision is closest to, but not above,
    p_ref; 0 if no threshold qualifies. That rule penalizes precision above p_ref (a method more precise than AutoFJ
    everywhere gets 0, and a single low-recall point just under p_ref hides better points above it). The reported AR
    is therefore max(paper AR, highest recall at any threshold whose precision is at least p_ref): the recall the
    method reaches without being less precise than the reference. with_info=True also returns
    {"paper_ar", "meets_ref_recall", "used_meets_ref", "precision_at"}."""
    eps = 1e-12
    below = [pt for pt in curve if pt["p"] <= p_ref + eps]
    if below:
        top_p = max(pt["p"] for pt in below)
        paper_pt = max((pt for pt in below if pt["p"] == top_p), key=lambda pt: pt["r"])
        paper_ar = paper_pt["r"]
    else:
        paper_pt, paper_ar = None, 0.0
    meets = [pt for pt in curve if pt["p"] >= p_ref - eps]
    meets_pt = max(meets, key=lambda pt: (pt["r"], pt["p"])) if meets else None
    meets_r = meets_pt["r"] if meets_pt else 0.0
    used = meets_r > paper_ar
    ar = max(paper_ar, meets_r)
    if not with_info:
        return ar
    at = (meets_pt if used else paper_pt) or {}
    return ar, {"paper_ar": paper_ar, "meets_ref_recall": meets_r, "used_meets_ref": used,
                "precision_at": at.get("p")}


def score_task(matches: Sequence[Match], gold: set[tuple[str, str]]) -> dict[str, Any]:
    ms = _dedupe(matches)
    # the selected set is built from selected copies only, so an unselected duplicate's score can't change it
    sel = _dedupe([m for m in matches if m.selected])
    sel_pairs = {(m.source, m.target) for m in sel}
    bps_pairs = {(m.source, m.target) for m in best_per_source(sel)}
    out = {
        "selected": prf(sel_pairs, gold),
        "selected_bps": prf(bps_pairs, gold),
        "selected_records": prf_records(sel_pairs, gold),
        "selected_bps_records": prf_records(bps_pairs, gold),
        "n_candidates": len(ms),
        "has_scores": len({m.score for m in ms}) > 1,
    }
    out["curve"] = curve_summary(pr_curve(ms, gold))
    out["curve_bps"] = curve_summary(pr_curve(best_per_source(ms), gold))
    return out


def aggregate(per_task: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Macro (mean over tasks) and micro (pooled counts) summaries of ``score_task`` outputs."""
    if not per_task:
        return {}
    out: dict[str, Any] = {"n_tasks": len(per_task), "n_failed_tasks": sum(bool(t.get("failed")) for t in per_task.values())}
    for key in ("selected", "selected_bps", "selected_records", "selected_bps_records"):
        if not all(key in t for t in per_task.values()):
            continue
        rows = [t[key] for t in per_task.values()]
        ok_rows = [t[key] for t in per_task.values() if not t.get("failed")]
        tp = sum(r["tp"] for r in rows)
        npred = sum(r["n_pred"] for r in rows)
        ngold = sum(r["n_gold"] for r in rows)
        p = tp / npred if npred else 0.0
        r = tp / ngold if ngold else 0.0
        out[key] = {
            "macro_p": _mean(r_["p"] for r_ in rows), "macro_r": _mean(r_["r"] for r_ in rows),
            "macro_f1": _mean(r_["f1"] for r_ in rows),
            "micro_p": p, "micro_r": r, "micro_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "macro_p_nonempty": _mean(r_["p"] for r_ in ok_rows if not r_["empty"]),
            "n_empty_tasks": sum(r_["empty"] for r_ in ok_rows),  # finished with no output (failed tasks not counted)
        }
    for key in ("curve", "curve_bps"):
        rows = [t[key] for t in per_task.values()]
        out[key] = {"macro_ap": _mean(r_["ap"] for r_ in rows), "macro_best_f1": _mean(r_["best_f1"] for r_ in rows)}
    return out


def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else math.nan


def group_by_source(matches: Iterable[Match]) -> dict[str, list[Match]]:
    g: dict[str, list[Match]] = defaultdict(list)
    for m in matches:
        g[m.source].append(m)
    return g
