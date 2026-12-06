"""Command line: ``semjoin run|embed|score|compare|cost|methods|tasks``.

Examples:
  semjoin run --method fuzzy_nn --tasks small --out results
  semjoin run --method aujoin --tasks all --out results --workers 4 --executor process
  semjoin run --method mypkg.mymod:MyMatcher --tasks all --out results --run-name mine-v1
  semjoin compare results/*
  semjoin embed --runs @runs.txt --tasks all --store $SCRATCH/semjoin/embstore --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import registry, runner
from .data import autofj_bench


def _kv(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {it!r}")
        out[k.strip()] = v
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="semjoin")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a method over benchmark tasks")
    r.add_argument("--method", required=True, action="append",
                   help="registered name or module:Class; repeat to run several methods one after another in this "
                        "process (the embedding methods then reuse each other's embeddings)")
    r.add_argument("--tasks", default="all", help="all | small | comma-separated task names")
    r.add_argument("--out", default="results")
    r.add_argument("--run-name", default=None, help="results subfolder (default: method name)")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config setting")
    r.add_argument("--config", default=None, help="JSON file of settings (applied before --set)")
    r.add_argument("--workers", type=int, default=1, help="tasks run in parallel")
    r.add_argument("--executor", choices=["thread", "process"], default="thread")
    r.add_argument("--no-resume", action="store_true", help="re-run tasks that already finished")

    e = sub.add_parser("embed", help="encode the texts of embedding runs into an embedding store (GPU job), or "
                                     "check / prepare one (semjoin.embed_job)")
    e.add_argument("--runs", required=True, action="append",
                   help="run names, comma-separated, or @file (one per line); repeatable; models are encoded in this "
                        "order (smallest first; the last loads first)")
    e.add_argument("--tasks", default="all", help="all | small | comma-separated task names")
    e.add_argument("--store", default=None, help="embedding store directory")
    e.add_argument("--device", default="cuda")
    e.add_argument("--dtype", default="bfloat16", help="the runs' dtype (part of every key); float32 for --checks-dir")
    e.add_argument("--allow-cpu", action="store_true", help="encode on a non-GPU device (tests only)")
    e.add_argument("--no-checks", action="store_true", help="skip the model checks before each model's first entry")
    e.add_argument("--validate-existing", action="store_true",
                   help="read existing entries fully (values, norms) and re-encode broken ones (default: shape only)")
    e.add_argument("--log", default=None, help="progress JSONL (default <store>/_progress/<job id>.jsonl)")
    e.add_argument("--report", default=None, help="write the summary JSON here")
    e.add_argument("--check-only", action="store_true", help="only report which entries are complete")
    e.add_argument("--no-validate", action="store_true", help="with --check-only: look for completion records only")
    e.add_argument("--wait", type=float, default=0, help="with --check-only: keep checking for this many seconds")
    e.add_argument("--poll", type=float, default=60, help="with --wait: seconds between checks")
    e.add_argument("--tokenize-report", default=None, metavar="JSON",
                   help="tokenize every text (one model at a time, on --device) and write lengths and totals here")
    e.add_argument("--checks-dir", default=None, help="run each model's checks on --device at --dtype, save them here")
    e.add_argument("--compare-checks", nargs=2, default=None, metavar=("A_DIR", "B_DIR"),
                   help="compare saved check vectors (e.g. CPU float32 vs <store>/_checks)")

    s = sub.add_parser("score", help="re-score a run folder and print its summary")
    s.add_argument("run_dir")

    c = sub.add_parser("compare", help="one table across run folders")
    c.add_argument("run_dirs", nargs="+")
    c.add_argument("--ref", default=None, help="reference run (normally AutoFJ) for adjusted recall")
    c.add_argument("--cost", action="store_true", help="also print the cost table (time, CPU, memory, GPU, tokens)")

    k = sub.add_parser("cost", help="per-task cost table of one run (time, CPU, memory, tokens, FLOPs, GPU-h, $)")
    k.add_argument("run_dir")

    sub.add_parser("methods", help="list registered methods")
    sub.add_parser("tasks", help="list benchmark tasks")

    a = ap.parse_args(argv)
    try:
        return _dispatch(a)
    except (KeyError, ValueError, OverflowError, ModuleNotFoundError, FileNotFoundError) as e:  # bad input: one line
        msg = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f"semjoin: error: {msg}", file=sys.stderr)
        return 2


def _dispatch(a) -> int:
    if a.cmd == "run":
        overrides = json.load(open(a.config)) if a.config else {}
        overrides.update(_kv(a.set))
        if len(a.method) > 1 and a.run_name:
            raise ValueError("--run-name needs a single --method")
        for m in a.method:  # a typo in the last method must not surface after the others have run
            runner.fingerprint(m, overrides)
        failed = False
        for m in a.method:
            summ = runner.run(m, a.tasks, a.out, overrides, run_name=a.run_name, workers=a.workers,
                              executor=a.executor, resume=not a.no_resume)
            _print_summary(summ)
            failed |= bool(summ["n_failed"])
        return 1 if failed else 0
    elif a.cmd == "embed":
        from . import embed_job

        needs_store = not (a.tokenize_report or a.checks_dir or a.compare_checks)
        if needs_store and not a.store:
            raise ValueError("--store is required")
        return embed_job.main_embed(a)
    elif a.cmd == "score":
        summ = runner.summarize(a.run_dir)
        _print_summary(summ)
        return 1 if summ["n_failed"] else 0
    elif a.cmd == "compare":
        rows = []
        for d in a.run_dirs:
            if os.path.isfile(os.path.join(d, "config.json")):
                s_ = runner.summarize(d)
                if a.ref:
                    if os.path.realpath(d) == os.path.realpath(a.ref):  # the reference: its own recall, not AR
                        s_["ar_ref"] = s_["aggregate"]["selected"]["macro_r"]
                    elif not _has_scores(s_):  # one score for every pair: AR would just be its recall
                        s_["ar_na"] = True
                    else:
                        arr = runner.adjusted_recall(d, a.ref)
                        s_["ar"], s_["ar_n"] = arr["macro_ar"], arr["n_tasks"]
                        s_["ar_above"] = len(arr["above_reference"])
                rows.append((os.path.basename(d.rstrip("/")), s_))
        _print_compare(rows)
        if a.cost:
            print()
            _print_cost(rows)
            _print_encoding_cost(rows)
    elif a.cmd == "cost":
        _print_task_costs(runner.summarize(a.run_dir))
    elif a.cmd == "methods":
        w = max(len(k) for k in registry.METHODS)
        for k, (path, presets) in sorted(registry.METHODS.items()):
            print(f"{k:{w}s}  {path if isinstance(path, str) else path.__module__ + ':' + path.__name__} "
                  f"{presets or ''}")
    elif a.cmd == "tasks":
        for n in autofj_bench.list_tasks():
            print(n)
    return 0


def _print_summary(summ: dict) -> None:
    ag = summ["aggregate"]
    if not ag:
        print("no finished tasks", summ.get("errors"))
        return
    se = (summ.get("cost") or {}).get("sessions") or {}
    run_time = f"run time {se['wall_s']:.0f}s" if se.get("wall_s") is not None else "run time unknown"
    print(f"{summ['run_dir']}: {ag['n_tasks']} tasks, {summ['n_failed']} failed (counted as 0), {run_time}")
    for k in ("selected", "selected_bps"):
        x = ag[k]
        print(f"  {k:13s} macro P/R/F1 {x['macro_p']:.3f}/{x['macro_r']:.3f}/{x['macro_f1']:.3f}   "
              f"micro {x['micro_p']:.3f}/{x['micro_r']:.3f}/{x['micro_f1']:.3f}   empty tasks {x['n_empty_tasks']}")
    for k in ("curve", "curve_bps"):
        x = ag[k]
        print(f"  {k:13s} macro AP {x['macro_ap']:.3f}   macro best-F1 (upper bound) {x['macro_best_f1']:.3f}")
    cs = summ.get("cost") or {}
    if cs.get("n_tasks_with_cost"):
        print("  cost          " + _cost_line(cs))
    if summ["errors"] or summ["missing"] or summ.get("stale"):
        print("  errors:", json.dumps(summ["errors"], indent=1)[:2000], " missing:", summ["missing"],
              " stale (finished under other settings, counted as 0):", summ.get("stale"))


def _has_scores(summ: dict) -> bool:
    """True if any finished task's candidates have more than one distinct score (a PR curve with several points)."""
    return any(t.get("has_scores") for t in summ["per_task"].values() if not t.get("failed"))


def _print_compare(rows: list[tuple[str, dict]]) -> None:
    print("Macro averages over tasks. P/R/F1: pairs the method selected; F1bps: after best target per source; "
          "F1rec: the AutoFJ paper's per-source-value score; AP, bestF1: from all scores (best-target filter); "
          "AR: adjusted recall vs --ref (+n: tasks where the highest recall at the reference's precision or better "
          "beat the paper's rule; [k] when it covers fewer tasks; the reference row shows its own R, marked 'ref'; "
          "n/a: every pair has the same score, so AR would equal plain recall whatever the precision)")
    hdr = (f"{'run':24s} {'tasks':>5s} {'P':>6s} {'R':>6s} {'F1':>6s} {'F1bps':>6s} {'F1rec':>6s} {'AP':>6s} "
           f"{'bestF1':>6s} {'AR':>9s} {'fail':>4s}")
    print(hdr)
    for name, s in rows:
        ag = s["aggregate"]
        if not ag:
            print(f"{name:24s} {'0':>5s}")
            continue
        x, b, cv = ag["selected"], ag["selected_bps"], ag["curve_bps"]
        if "ar_ref" in s:
            ar = f"{s['ar_ref']:.3f}ref"
        elif s.get("ar_na"):
            ar = "n/a"
        elif "ar" in s:
            ar = f"{s['ar']:.3f}" + (f"+{s['ar_above']}" if s.get("ar_above") else "")
            if s.get("ar_n") is not None and s["ar_n"] != ag["n_tasks"]:
                ar += f"[{s['ar_n']}]"
        else:
            ar = ""
        rec = (ag.get("selected_records") or {}).get("macro_f1")
        recs = f"{rec:6.3f}" if rec is not None else f"{'-':>6s}"
        print(f"{name:24s} {ag['n_tasks']:5d} {x['macro_p']:6.3f} {x['macro_r']:6.3f} {x['macro_f1']:6.3f} "
              f"{b['macro_f1']:6.3f} {recs} {cv['macro_ap']:6.3f} {cv['macro_best_f1']:6.3f} {ar:>9s} {s['n_failed']:4d}")



def _fmt(x, nd=1, scale=1.0):
    return "-" if x is None else f"{x / scale:.{nd}f}"


def _cpu_s(c: dict) -> float | None:
    """Tasks' summed CPU time when each ran in its own process, else the whole run's CPU time (threads)."""
    if c.get("task_cpu_s") is not None:
        return c["task_cpu_s"]
    return (c.get("sessions") or {}).get("cpu_s")


def _cost_line(c: dict) -> str:
    se = c.get("sessions") or {}
    llm = c.get("llm") or {}
    parts = [f"run time {_fmt(se.get('wall_s'), 1, 60)} min (workers {se.get('workers')})",
             f"CPU {_fmt(_cpu_s(c), 1, 60)} min", f"peak RAM {_fmt(c.get('max_task_peak_rss_mb'), 0)} MB",
             f"GPU {_fmt(se.get('gpu_hours_allocated'), 2)} h",
             f"tasks with cost {c.get('n_tasks_with_cost')}/{c.get('n_tasks')}"]
    if llm:
        parts.append(f"LLM calls {llm['calls']}, tokens in/out {llm['prompt_tokens']}/{llm['completion_tokens']}")
    if not c.get("all_cold", True):
        parts.append("SOME WORK REUSED (LLM answers from the cache, or embeddings from an earlier run): times are "
                     "not compute times")
    es = c.get("estimates") or {}
    if es.get("gpu_hours_standalone"):
        parts.append(f"standalone GPU {_fmt(es['gpu_hours_standalone'], 2)} h (with the reused GPU work)")
    if se.get("co_running"):
        parts.append("OTHER METHODS RAN AT THE SAME TIME")
    return ", ".join(parts)


def _print_encoding_cost(rows: list[tuple[str, dict]]) -> None:
    """The embedding methods' main cost, comparable across runs however the embeddings were made (semjoin.cost
    encoding_totals): enc_gpu_s = GPU-seconds of encoding, $enc = those at the GPU price, PFLOP_ne = FLOPs without the
    input embedding table / 1e15, load_s = the model load (marked ~ when measured while other models loaded)."""
    em = [(n, s) for n, s in rows if (s.get("cost") or {}).get("encode_gpu_seconds") is not None
          or (s.get("cost") or {}).get("encode_other_seconds") is not None]
    if not em:
        return
    print(f"\n{'run (embedding)':24s} {'enc_gpu_s':>9s} {'$enc':>7s} {'PFLOP_ne':>9s} {'load_s':>7s}  source")
    for name, s in em:
        c = s["cost"]
        es = c.get("estimates") or {}
        fl = c.get("encode_flops_no_embed")
        ld = c.get("model_load_seconds")
        print(f"{name:24s} {_fmt(c.get('encode_gpu_seconds'), 1):>9s} {_fmt(es.get('usd_encode'), 2):>7s} "
              f"{_fmt(fl / 1e15 if fl else None, 1):>9s} "
              f"{(_fmt(ld, 0) + ('~' if c.get('model_load_concurrent') else '')) if ld is not None else '-':>7s}  "
              f"{'store' if c.get('from_store') else 'in process'}")


def _print_cost(rows: list[tuple[str, dict]]) -> None:
    """One row per method. run_m: the method's own elapsed time (all sessions with its current settings);
    cpu_m: summed CPU time of its tasks (tasks as processes) or of the whole run (tasks as threads); peakMB: largest task's peak RAM;
    gpu_h: GPU-hours allocated while it ran; LLM calls/tokens include cache replays (= cost from scratch);
    cold: no answer came from the cache (times are real); cost: tasks with a cost record / tasks.
    Estimates (semjoin.cost.estimates): PFLOP = model FLOPs / 1e15 (2 x active parameters per token, attention over
    the context excluded); $comp = GPU-hours x GPU price + CPU time x CPU price; $api = the LLM tokens at the model's
    hosted-API price. gpu_h and $comp marked * are standalone: they include GPU work the run reused from an earlier
    run (the embedding methods' rules share embeddings), so they say what the method costs on its own."""
    print(f"{'run':24s} {'run_m':>7s} {'wrk':>4s} {'cpu_m':>7s} {'peakMB':>7s} {'gpu_h':>6s} {'util%':>5s} "
          f"{'calls':>8s} {'tok_in(M)':>9s} {'tok_out(M)':>10s} {'PFLOP':>8s} {'$comp':>7s} {'$api':>7s} "
          f"{'cold':>4s} {'cost':>6s}  hardware")
    for name, s in rows:
        c = s.get("cost") or {}
        if not c.get("n_tasks_with_cost"):
            why = ("no finished task" if not (s.get("aggregate") or {}).get("n_tasks") or s.get("n_failed", 0) >= c.get("n_tasks", 0)
                   else "run before cost recording existed")
            print(f"{name:24s} (no cost records: {why})")
            continue
        se, llm = c.get("sessions") or {}, c.get("llm") or {}
        es = c.get("estimates") or {}
        hw = "; ".join(se.get("gpu_models") or []) or "; ".join(se.get("cpu_models") or [])
        if se.get("co_running"):
            hw += " [shared with other methods]"
        wrk = ",".join(str(w) for w in se.get("workers") or []) or "-"
        alone = es.get("gpu_hours_standalone") is not None
        gh = _fmt(es["gpu_hours_standalone"], 2) + "*" if alone else _fmt(se.get('gpu_hours_allocated'), 2)
        usd = (_fmt(es.get("usd_compute_standalone"), 2) + "*" if alone and es.get("usd_compute_standalone") is not None
               else _fmt(es.get('usd_compute'), 2))
        print(f"{name:24s} {_fmt(se.get('wall_s'), 1, 60):>7s} {wrk:>4s} {_fmt(_cpu_s(c), 1, 60):>7s} "
              f"{_fmt(c.get('max_task_peak_rss_mb'), 0):>7s} {gh:>6s} "
              f"{_fmt(se.get('gpu_mean_util_pct'), 0):>5s} {llm.get('calls', '-')!s:>8s} "
              f"{_fmt(llm.get('prompt_tokens'), 2, 1e6):>9s} {_fmt(llm.get('completion_tokens'), 2, 1e6):>10s} "
              f"{_fmt(es.get('flops'), 2, 1e15):>8s} {usd:>7s} {_fmt(es.get('usd_api'), 2):>7s} "
              f"{'yes' if c.get('all_cold', True) else 'NO':>4s} {str(c.get('n_tasks_with_cost')) + '/' + str(c.get('n_tasks')):>6s}  {hw}")


def _print_task_costs(summ: dict) -> None:
    """One row per task: wall time (overlapping when tasks run in parallel), CPU time and peak RAM (tasks as
    processes only), LLM calls and tokens, estimated FLOPs, GPU-hours (share of the method's allocated GPU-hours by
    FLOPs) and dollars."""
    rows = summ.get("per_task_cost") or {}
    ag = summ.get("cost") or {}
    print(f"{summ['run_dir']}: {len(rows)}/{ag.get('n_tasks')} tasks with cost records")
    print(f"{'task':28s} {'pairs':>9s} {'wall_s':>8s} {'cpu_s':>8s} {'peakMB':>7s} {'calls':>7s} {'tok_in':>10s} "
          f"{'tok_out':>9s} {'TFLOP':>9s} {'gpu_h':>7s} {'$comp':>7s} {'$api':>7s}")
    for n, c in sorted(rows.items(), key=lambda kv: -((kv[1].get("problem") or {}).get("n_pairs_possible") or 0)):
        e, llm, pr = c.get("estimates") or {}, c.get("llm") or {}, c.get("problem") or {}
        print(f"{n:28s} {pr.get('n_pairs_possible', '-')!s:>9s} {_fmt(c.get('wall_s'), 1):>8s} "
              f"{_fmt(c.get('cpu_s'), 1):>8s} {_fmt(c.get('peak_rss_mb'), 0):>7s} {llm.get('calls', '-')!s:>7s} "
              f"{llm.get('prompt_tokens', '-')!s:>10s} {llm.get('completion_tokens', '-')!s:>9s} "
              f"{_fmt(e.get('flops'), 1, 1e12):>9s} {_fmt(e.get('gpu_hours_est'), 3):>7s} "
              f"{_fmt(e.get('usd_compute'), 3):>7s} {_fmt(e.get('usd_api'), 3):>7s}")
    es = ag.get("estimates") or {}
    if es:
        print(f"total: {_fmt(es.get('flops'), 2, 1e15)} PFLOP, {_fmt(es.get('gpu_hours'), 2)} GPU-h "
              f"(${_fmt(es.get('gpu_price_usd_per_hour'), 2)}/h), compute ${_fmt(es.get('usd_compute'), 2)}, "
              f"API ${_fmt(es.get('usd_api'), 2)}; prices checked {es.get('prices_checked')}")


if __name__ == "__main__":
    sys.exit(main())
