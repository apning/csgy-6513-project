"""AutoFJ (Li et al., SIGMOD 2021) behind the ValueMatcher interface, with a score for every output pair.

Uses ``autofj==0.0.6`` (MIT). What this wrapper does on top of the library (docs/baselines-plan.md, section 1):

* **Isolation.** AutoFJ caches distance tables in ``./autofj_temp`` relative to the current directory and silently
  reuses a stale cache left by a crashed run; it also starts process pools. Changing directory is process-global (the
  runner may use threads), so every call runs AutoFJ in a fresh subprocess (``python -m semjoin.methods.autofj``)
  whose working directory is a fresh temporary directory, deleted afterwards. A fresh blocker/optimizer is built per
  call (a reused ``AutoFJ`` object keeps the previous call's blocking setting).
* **Direction.** AutoFJ's ``left`` (reference table) = our ``target``; its ``right`` = our ``source``.
* **Known crashes** (no source value shares a 3-gram/word with the target side; target values share none with each
  other, e.g. a single target value; negative rules remove every candidate) are detected after blocking and returned
  as an empty result with a warning in ``meta`` instead of an exception.
* **Scores.** The library outputs pairs only. We run the same pipeline as ``AutoFJ.join()`` (single column, weight 1),
  then run its greedy search once with precision target 0 while recording every round. The configuration added in
  each round does not depend on the target; the target only decides where the search stops. Replaying the library's
  stopping rule (``avg_prec > tau`` keeps the round, ``avg_prec < tau - patience`` stops) for any tau gives exactly
  what ``join()`` would return at that tau.

  - ``selected`` = the replay at ``precision_target`` (identical to ``AutoFJ.join()``; ``check_against_join=True``
    re-runs ``join()`` and records the comparison in meta).
  - ``score`` = the highest tau on a grid (step ``tau_step``, plus ``precision_target`` itself) at which that pair is
    output.
  - One target per source value. A source value's match can change along the greedy path; we keep the target it gets
    at ``precision_target`` if it is selected there, otherwise the target it has at the highest tau at which it is
    output at all. Hence ``score >= precision_target`` <=> ``selected``.
* **Limit**: at most one target per source value (AutoFJ is many-to-one by design).
"""
from __future__ import annotations

import bisect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from .. import procs
from ..types import Match, MatchResult, ValueMatcher

# Library constants (AutoFJ() defaults), kept fixed.
_N_DISTANCE_THRESHOLDS = 50  # AutoFJ(distance_threshold_space=50)
_PATIENCE = 0.05  # AutoFJGreedyAlgorithm(patience=0.05)
_SRC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # .../src


class AutoFJMatcher(ValueMatcher):
    name = "autofj"
    fingerprint_env = ()  # see ValueMatcher.fingerprint_env

    @dataclass
    class Config:
        precision_target: float = 0.9  # code default
        space: str = "autofj_sm"  # code default (14 join functions); "autofj_lg" = 136, closer to the paper
        num_candidates: int | None = None  # blocker candidates per source value; None = min(sqrt(|target|), 50)
        n_jobs: int = -1  # process-pool size inside AutoFJ; -1 = the CPUs this process may use (Slurm allocation)
        tau_step: float = 0.01  # grid used to compute "highest tau at which the pair is output"
        timeout_s: float | None = None  # wall-clock limit for the AutoFJ subprocess
        check_against_join: bool = False  # also run AutoFJ.join() and record whether the replay matches (slower)

    def __init__(self, config: "AutoFJMatcher.Config | None" = None):
        super().__init__(config or self.Config())
        c = self.config
        if not 0.0 <= c.precision_target <= 1.0:
            raise ValueError(f"precision_target must be in [0, 1], got {c.precision_target}")
        if not 0.0 < c.tau_step <= 1.0:
            raise ValueError(f"tau_step must be in (0, 1], got {c.tau_step}")
        if c.space not in ("autofj_sm", "autofj_md", "autofj_lg"):
            raise ValueError(f"space must be autofj_sm, autofj_md or autofj_lg, got {c.space!r}")

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        t0 = time.time()
        src, tgt = _dedupe(source), _dedupe(target)
        meta: dict[str, Any] = {"config": asdict(self.config), "direction": "target=AutoFJ left, source=AutoFJ right",
                                "n_source": len(src), "n_target": len(tgt), "warnings": []}
        if not src or not tgt:
            meta["warnings"].append("empty source or target: AutoFJ not run")
            meta["wall_time_s"] = time.time() - t0
            return MatchResult([], meta)

        out = _run_subprocess({"source": src, "target": tgt, "config": asdict(self.config)}, self.config.timeout_s)
        meta.update(out["meta"])
        meta["warnings"] = meta.get("warnings", []) + out.get("warnings", [])
        ms = [Match(src[r], tgt[l], float(score), bool(sel), ev) for r, l, score, sel, ev in out["pairs"]]
        meta["n_selected"] = sum(m.selected for m in ms)
        meta["wall_time_s"] = time.time() - t0
        return MatchResult(ms, meta)


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for v in values:
        v = str(v)
        if v.strip() and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _run_subprocess(payload: dict[str, Any], timeout_s: float | None) -> dict[str, Any]:
    work = tempfile.mkdtemp(prefix="semjoin_autofj_")
    try:
        inp, outp = os.path.join(work, "in.json"), os.path.join(work, "out.json")
        with open(inp, "w") as f:
            json.dump(payload, f)
        env = dict(os.environ)
        env["PYTHONPATH"] = _SRC_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        # own process group, so a timeout also kills AutoFJ's pool workers (subprocess.run's timeout only kills
        # the direct child and leaves the workers running)
        # (registered, so stopping the run also kills it: semjoin.procs)
        p = procs.start([sys.executable, "-m", "semjoin.methods.autofj", inp, outp], cwd=work, env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            _, err = procs.communicate(p, timeout=timeout_s)
        except subprocess.TimeoutExpired as e:
            procs.kill(p)
            p.communicate()
            procs.finish(p)
            raise TimeoutError(f"AutoFJ subprocess exceeded timeout_s={timeout_s}") from e
        if p.returncode != 0 or not os.path.exists(outp):
            raise RuntimeError(f"AutoFJ subprocess failed (exit {p.returncode}):\n{(err or '')[-3000:]}")
        with open(outp) as f:
            return json.load(f)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------
# Everything below runs inside the subprocess.

def tau_grid(step: float, extra: float) -> list[float]:
    n = int(round(1.0 / step))
    # the target itself unrounded, so selected <=> score >= precision_target holds for any target
    return sorted({round(i * step, 10) for i in range(n + 1)} | {float(extra)})


def stop_index(precs: Sequence[float], tau: float, patience: float = _PATIENCE) -> int:
    """Index of the greedy round whose joins AutoFJ returns at precision target ``tau`` (-1 = nothing). Replays
    AutoFJGreedyAlgorithm.run()/update_selection(): a round is kept if its precision > tau; the search stops after
    the first round whose precision < tau - patience."""
    k = -1
    for i, p in enumerate(precs):
        if p > tau:
            k = i
        if p < tau - patience:
            break
    return k


def score_from_trace(precs: Sequence[float], diffs: Sequence[dict[int, int]], precision_target: float,
                     tau_step: float) -> list[tuple[int, int, float, bool, dict[str, Any]]]:
    """From a greedy trace (per round: estimated precision, and which source ids changed target) compute one
    (source id, target id, score, selected, evidence) per source value that is output at some tau on the grid."""
    hist: dict[int, tuple[list[int], list[int]]] = {}  # r -> (round indices, target at that round)
    for i, d in enumerate(diffs):
        for r, l in d.items():
            h = hist.setdefault(r, ([], []))
            h[0].append(i)
            h[1].append(l)

    def target_at(r: int, k: int) -> int | None:
        idx, ls = hist[r]
        j = bisect.bisect_right(idx, k) - 1
        return ls[j] if j >= 0 else None

    grid = tau_grid(tau_step, precision_target)
    ks = [(tau, stop_index(precs, tau)) for tau in sorted(grid, reverse=True)]
    k_sel = stop_index(precs, precision_target)
    out = []
    for r in sorted(hist):
        sel_l = target_at(r, k_sel) if k_sel >= 0 else None
        keep, score = sel_l, None
        for tau, k in ks:  # highest tau first
            if k < 0:
                continue
            l = target_at(r, k)
            if l is None:
                continue
            if keep is None:
                keep = l
            if l == keep:
                score = tau
                break
        if keep is None or score is None:
            continue
        out.append((r, keep, score, sel_l is not None,
                    {"tau_max": score, "n_path_targets": len(set(hist[r][1]))}))
    return out


def _empty(meta: dict[str, Any], warning: str) -> dict[str, Any]:
    return {"pairs": [], "meta": meta, "warnings": [warning]}


def run_autofj(source: list[str], target: list[str], cfg: dict[str, Any]) -> dict[str, Any]:
    """The AutoFJ.join() pipeline for one column, with a traced greedy search. Returns {"pairs", "meta", "warnings"}."""
    import numpy as np
    import pandas as pd
    from autofj.blocker.autofj_blocker import AutoFJBlocker
    from autofj.join_function_space.autofj_join_function_space import AutoFJJoinFunctionSpace
    from autofj.negative_rule import NegativeRule
    from autofj.optimizer.autofj_multi_column_greedy_algorithm import AutoFJMulticolGreedyAlgorithm
    from autofj.optimizer.autofj_single_column_greedy_algorithm import AutoFJGreedyAlgorithm

    class TracingGreedy(AutoFJGreedyAlgorithm):
        def run(self):
            self.trace_precs, self.trace_diffs, self.trace_configs = [], [], []
            return super().run()

        def update_selection(self, config, avg_prec):
            rs = list(self.precision_cache[config].keys())
            before = {r: self.running_LR_joins.get(r) for r in rs}
            super().update_selection(config, avg_prec)
            self.trace_precs.append(float(avg_prec))
            self.trace_diffs.append({int(r): int(self.running_LR_joins[r]) for r in rs
                                     if self.running_LR_joins.get(r) != before[r]})
            self.trace_configs.append([str(config[0]), float(config[1])])

    import autofj

    n_jobs = cfg["n_jobs"]
    if n_jobs is None or n_jobs < 1:  # AutoFJ's -1 means os.cpu_count(): the whole node, not the Slurm allocation
        n_jobs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    meta: dict[str, Any] = {"autofj_version": getattr(autofj, "__version__", "0.0.6"), "patience": _PATIENCE,
                            "n_distance_thresholds": _N_DISTANCE_THRESHOLDS}
    # same frames as AutoFJ.join(): internal ids 0..n-1, columns sorted ["autofj_id", <column>]
    L = pd.DataFrame({"autofj_id": range(len(target)), "value": target})
    R = pd.DataFrame({"autofj_id": range(len(source)), "value": source})
    blocker = AutoFJBlocker(num_candidates=cfg["num_candidates"], n_jobs=n_jobs)
    LL = blocker.block(L, L, "autofj_id")
    LR = blocker.block(L, R, "autofj_id")
    LL = LL[LL["autofj_id_l"] != LL["autofj_id_r"]]
    meta.update(num_candidates_used=int(blocker.num_candidates), n_LR_blocked=int(len(LR)),
                n_LL_blocked=int(len(LL)))
    if len(LR) == 0:
        return _empty(meta, "no source value shares a 3-gram or word with any target value (AutoFJ would crash): "
                            "empty result")
    if len(LL) == 0:
        return _empty(meta, "the target values share no 3-gram or word with each other (e.g. a single target value), "
                            "so AutoFJ cannot estimate precision (it would crash): empty result")
    nr = NegativeRule(L, R, "autofj_id")
    nr.learn(LL)
    LR = nr.apply(LR)
    meta["n_LR_after_negative_rules"] = int(len(LR))
    if len(LR) == 0:
        return _empty(meta, "AutoFJ's negative rules removed every candidate pair: empty result")

    jfs = AutoFJJoinFunctionSpace(cfg["space"], n_jobs=n_jobs)
    LL_d, LR_d = jfs.compute_distance(L, R, LL, LR)
    meta["n_join_functions"] = len(jfs.join_functions)
    # single column, weight 1: exactly what AutoFJMulticolGreedyAlgorithm.run_one_weight builds
    LL_w = AutoFJMulticolGreedyAlgorithm.get_weighted_distance(None, LL_d, {"value": 1})
    LR_w = AutoFJMulticolGreedyAlgorithm.get_weighted_distance(None, LR_d, {"value": 1})
    opt = TracingGreedy(LL_w, LR_w, 0.0, list(np.linspace(0, 1, _N_DISTANCE_THRESHOLDS)), n_jobs=n_jobs)
    opt.run()

    tau0 = cfg["precision_target"]
    pairs = score_from_trace(opt.trace_precs, opt.trace_diffs, tau0, cfg["tau_step"])
    k_sel = stop_index(opt.trace_precs, tau0)
    meta.update(n_greedy_rounds=len(opt.trace_precs),
                estimated_precision_at_target=(opt.trace_precs[k_sel] if k_sel >= 0 else None),
                selected_join_configs=opt.trace_configs[:k_sel + 1])
    warnings = []
    if k_sel < 0:
        warnings.append(f"precision target {tau0} cannot be achieved: no selected pairs (AutoFJ.join() would "
                        "return nothing)")

    if cfg.get("check_against_join"):
        from autofj import AutoFJ

        fj = AutoFJ(precision_target=tau0, join_function_space=cfg["space"], n_jobs=n_jobs,
                    blocker=AutoFJBlocker(num_candidates=cfg["num_candidates"], n_jobs=n_jobs))
        res = fj.join(pd.DataFrame({"id": range(len(target)), "value": target}),
                      pd.DataFrame({"id": range(len(source)), "value": source}), "id")
        ref = {(int(r), int(l)) for l, r in zip(res["id_l"], res["id_r"])} if len(res) else set()
        mine = {(r, l) for r, l, _, sel, _ in pairs if sel}
        meta["check_against_join"] = {"identical": ref == mine, "n_join": len(ref), "n_replay": len(mine)}
    return {"pairs": [list(p) for p in pairs], "meta": meta, "warnings": warnings}


def _worker_main(argv: list[str]) -> int:
    inp, outp = argv
    with open(inp) as f:
        payload = json.load(f)
    out = run_autofj(payload["source"], payload["target"], payload["config"])
    tmp = outp + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, outp)
    return 0


if __name__ == "__main__":
    import warnings as _w

    _w.filterwarnings("ignore")  # numpy/pandas deprecation noise from autofj
    sys.exit(_worker_main(sys.argv[1:]))
