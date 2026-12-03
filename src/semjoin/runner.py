"""Run a method over benchmark tasks, write results, score them.

Layout: <out>/<run_name>/
          config.json            method, settings, tasks, code version
          <Task>/matches.jsonl   every scored candidate (one JSON object per line)
          <Task>/run.json        status, meta (method's own diagnostics), metrics, cost (semjoin.cost)
          resources.jsonl        one line per `semjoin run` invocation: machine, allocation, totals (semjoin.cost)
          summary.json           macro/micro metrics and cost totals over the tasks
A task whose run.json says status "ok" is skipped on re-run (resume), unless resume=False.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import signal
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable

from . import cost as costmod
from . import procs
from . import metrics, registry
from .data import autofj_bench
from .types import Match

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _src_hash() -> str:
    root = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for dp, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            if f.endswith((".py", ".cs")):
                h.update(os.path.relpath(os.path.join(dp, f), root).encode())
                h.update(open(os.path.join(dp, f), "rb").read())
    return h.hexdigest()[:12]


def code_version() -> str:
    """git commit (+dirty) when available, always followed by a hash of the package source (the cluster copy has no
    git history, so the hash is what ties a result to its exact code)."""
    rev = "nogit"
    try:
        r = subprocess.run(["git", "-C", _REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            dirty = subprocess.run(["git", "-C", _REPO, "status", "--porcelain", "--", "src"], capture_output=True,
                                   text=True, timeout=10).stdout.strip()
            rev = r.stdout.strip() + ("+dirty" if dirty else "")
    except Exception:
        pass
    return f"{rev} src:{_src_hash()}"


def _atomic_write(path: str, text: str) -> None:
    """Write via a unique temporary file in the same folder, then rename (concurrent writers never collide)."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_matches(path: str, matches: list[Match]) -> None:
    _atomic_write(path, "".join(json.dumps(m.to_json(), ensure_ascii=False) + "\n" for m in matches))


def read_matches(path: str) -> list[Match]:
    with open(path) as f:
        return [Match.from_json(json.loads(line)) for line in f if line.strip()]


def fingerprint(method: str, overrides: dict[str, Any]) -> str:
    """What makes two runs of a task the same: method, resolved settings, and the environment variables the method
    declares (``ValueMatcher.fingerprint_env``: the LLM model, chat settings and tokenizer for LLM methods, the DTT
    checkpoint, ...). A finished task is reused on resume, and scored as part of the run, only if its fingerprint
    matches (code changes alone do not force a re-run)."""
    m = registry.build(method, overrides)
    env = {k: os.environ.get(k) for k in getattr(m, "fingerprint_env", ())}
    blob = {"method": method, "config": registry.config_dict(m), "env": env}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _task_cost(used, clients, task, valid, res, isolated, context) -> dict[str, Any]:
    llm = costmod.llm_totals(clients)
    if llm and llm.get("models"):  # the parameter count used for FLOPs, fixed with the result
        mp = costmod.model_params(llm["models"][0])
        llm["active_params"] = mp.get("active_params") if mp else None
    mcost = (res.meta or {}).get("cost")
    return {
        "schema": costmod.SCHEMA, "wall_s": used["wall_s"],
        "cpu_s": used["cpu_s"] if isolated else None,
        "peak_rss_mb": used["peak_rss_mb"] if isolated else None,
        "children_peak_rss_mb": used["children_peak_rss_mb"] if isolated else None,
        # cold: wall_s is real compute time (no LLM answer from the cache, no embeddings reused from an earlier run)
        "llm": llm, "cold": not (llm and llm["cached_calls"]) and not (isinstance(mcost, dict)
                                                                     and mcost.get("embeddings_reused")),
        "problem": {"n_source": len(task.source), "n_target": len(task.target),
                    "n_pairs_possible": len(task.source) * len(task.target),
                    "n_candidates_scored": len(valid), "n_selected": sum(m.selected for m in valid)},
        "method": mcost if isinstance(mcost, dict) else None,
        "context": context,
    }


def run_task(method: str, overrides: dict[str, Any], task_name: str, task_dir: str,
             context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one (method, task). Never raises: errors are recorded in run.json with status 'error'.
    context: {"executor", "workers"}; with executor "process" the task owns its process, so CPU time and peak
    memory are recorded per task."""
    os.makedirs(task_dir, exist_ok=True)
    context = dict(context or {"executor": "thread", "workers": 1})
    isolated = context.get("executor") == "process"
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    rec: dict[str, Any] = {"task": task_name, "method": method, "started": started, "host": socket.gethostname()}
    if context.get("nonce"):
        rec["nonce"] = context.pop("nonce")  # lets the parent of a process-executor task recognize this record
    # an earlier run.json must not survive next to new matches if this attempt dies before writing its own
    try:
        os.unlink(os.path.join(task_dir, "run.json"))
    except FileNotFoundError:
        pass
    clients: list = []
    tok = costmod.ACTIVE_CLIENTS.set(clients)
    meter = None
    try:
        rec["fingerprint"] = fingerprint(method, overrides)
        rec["llm_model"] = os.environ.get("SEMJOIN_LLM_MODEL")
        rec["code_version"] = code_version()
        task = autofj_bench.load_task(task_name)
        meter = costmod.Meter()  # method cost: building the matcher + match(); loading and scoring excluded
        matcher = registry.build(method, overrides)  # fresh object per task
        rec["config"] = registry.config_dict(matcher)
        res = matcher.match(task.source, task.target, examples=None, context=dict(task.context))
        used = meter.read()
        bad = [m for m in res.matches if not math.isfinite(m.score)]
        if bad:
            raise ValueError(f"method returned {len(bad)} non-finite scores, e.g. {bad[0].to_json()}")
        src, tgt = set(task.source), set(task.target)
        valid = [m for m in res.matches if m.source in src and m.target in tgt]
        n_invalid = len(res.matches) - len(valid)
        write_matches(os.path.join(task_dir, "matches.jsonl"), valid)
        rec.update(status="ok", meta=res.meta, n_matches=len(valid), n_invalid_dropped=n_invalid,
                   metrics=metrics.score_task(valid, task.gold))
        try:
            rec["cost"] = _task_cost(used, clients, task, valid, res, isolated, context)
        except Exception as e:  # never let cost recording fail a finished task
            rec["cost"] = {"schema": costmod.SCHEMA, "error": f"{type(e).__name__}: {e}"}

        ex = (res.meta or {}).get("examples")
        if isinstance(ex, list) and ex:  # example pairs a method chose itself (e.g. DTT's LLM-chosen ones)
            pairs = [tuple(p) for p in ex if isinstance(p, (list, tuple)) and len(p) == 2]
            rec["examples_check"] = {"n": len(pairs), "n_correct": sum(p in task.gold for p in pairs),
                                     "note": "reporting only; examples are not removed from scoring"}
    except Exception as e:  # recorded, not raised, so one bad task doesn't stop a 50-task run
        rec.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        if meter is not None:  # what the failed attempt cost
            try:
                u = meter.read()
                if not isolated:  # tasks running as threads share a process: no per-task CPU or memory
                    u.update(cpu_s=None, peak_rss_mb=None, children_peak_rss_mb=None)
                rec["cost"] = {"schema": costmod.SCHEMA, **u, "llm": costmod.llm_totals(clients),
                               "context": context, "failed": True}
            except Exception:
                pass
    finally:
        costmod.ACTIVE_CLIENTS.reset(tok)
    rec["wall_time_s"] = time.monotonic() - t0
    _atomic_write(os.path.join(task_dir, "run.json"), json.dumps(rec, indent=1, default=str))
    return rec


_CHILDREN: set = set()          # running task processes (process executor), stopped together with the run
_CHILDREN_LOCK = threading.RLock()  # re-entrant: the stop handler may run while the main thread holds it
_STOPPING = threading.Event()
_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


def _stop_children(grace_s: float = 3.0) -> None:
    _STOPPING.set()
    with _CHILDREN_LOCK:
        procs = list(_CHILDREN)
    for p in procs:  # each child leads its own session: signal its whole group (AutoFJ workers, Java, Mono)
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    end = time.monotonic() + grace_s
    for p in procs:
        try:
            p.wait(timeout=max(0.0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def _run_task_subprocess(method: str, overrides: dict[str, Any], task_name: str, task_dir: str,
                         context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one task in its own Python process, so a crash (OOM kill, segfault) only fails that task."""
    os.makedirs(task_dir, exist_ok=True)
    rj = os.path.join(task_dir, "run.json")
    t0 = time.time()
    if _STOPPING.is_set():  # the run is being stopped: start nothing new
        return {"task": task_name, "method": method, "status": "error", "wall_time_s": 0.0,
                "error": "not started: the run was stopped"}
    nonce = uuid.uuid4().hex
    arg = json.dumps({"method": method, "overrides": overrides, "task": task_name, "task_dir": task_dir,
                      "context": {**(context or {}), "nonce": nonce}})
    # a pipe whose write end only this process holds: the worker stops itself when it reads EOF, i.e. when this
    # process is gone for any reason (SIGKILL, closed terminal), so a task never outlives its run
    r_fd, w_fd = os.pipe()
    try:
        p = subprocess.Popen([sys.executable, "-m", "semjoin.runner", arg], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, start_new_session=True, pass_fds=(r_fd,),
                             env={**os.environ, "SEMJOIN_PARENT_FD": str(r_fd)})
    finally:
        os.close(r_fd)
    with _CHILDREN_LOCK:
        _CHILDREN.add(p)
    if _STOPPING.is_set():  # the stop handler took its snapshot before this child was registered
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        _, err = p.communicate()
    finally:
        os.close(w_fd)
        with _CHILDREN_LOCK:
            _CHILDREN.discard(p)
    try:
        rec = json.load(open(rj))
        if rec.get("nonce") == nonce:  # written by this attempt's child (no clock comparison across filesystems)
            return rec
    except Exception:
        pass
    rec = {"task": task_name, "method": method, "status": "error", "wall_time_s": time.time() - t0,
           "error": f"worker process died (exit code {p.returncode})", "stderr_tail": (err or "")[-3000:]}
    _atomic_write(rj, json.dumps(rec, indent=1))
    return rec


def run(method: str, tasks: str | list[str], out: str, overrides: dict[str, Any] | None = None, *,
        run_name: str | None = None, workers: int = 1, executor: str = "thread", resume: bool = True,
        log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """executor: "thread" (tasks share one process; right for LLM methods) or "process" (one subprocess per task;
    crash-isolated, right for CPU-heavy methods). Methods registered at runtime are only visible to threads."""
    log = log or _print_flush  # flushed, so a log file redirected from a batch job shows progress as it happens
    overrides = dict(overrides or {})
    names = autofj_bench.resolve_tasks(tasks)
    run_name = run_name or method.replace(":", ".")  # module:Class -> a folder name that works everywhere
    run_dir = os.path.join(out, run_name)
    os.makedirs(run_dir, exist_ok=True)
    fp = fingerprint(method, overrides)  # also validates the settings before anything runs
    names_all = names
    try:  # re-running a subset with the same settings must not shrink the run to that subset
        prev = json.load(open(os.path.join(run_dir, "config.json")))
        if prev.get("fingerprint") == fp:
            names_all = list(prev.get("tasks", [])) + [n for n in names if n not in prev.get("tasks", [])]
            if names_all != names:
                log(f"[{run_name}] the run keeps its {len(names_all)} planned tasks; this call runs {len(names)}")
    except Exception:
        pass
    cfg = {"method": method, "overrides": overrides, "tasks": names_all, "fingerprint": fp,
           "code_version": code_version(), "python": platform.python_version(), "host": socket.gethostname(),
           "created": datetime.now(timezone.utc).isoformat(),
           "llm_env": {k: v for k, v in os.environ.items() if k.startswith("SEMJOIN_LLM_") and "KEY" not in k}}
    _atomic_write(os.path.join(run_dir, "config.json"), json.dumps(cfg, indent=1))

    todo, changed, no_cost = [], 0, 0
    for n in names:
        rj = os.path.join(run_dir, n, "run.json")
        if not resume:  # redo everything: drop old records first, so a stop part-way never leaves them to be reused
            try:
                os.unlink(rj)
            except FileNotFoundError:
                pass
        elif os.path.exists(rj):
            try:
                old = json.load(open(rj))
                # reuse only finished tasks with the same settings, their matches, AND a cost record
                if (old.get("status") == "ok" and old.get("fingerprint") == fp
                        and os.path.isfile(os.path.join(run_dir, n, "matches.jsonl"))):
                    if costmod.has_cost(old.get("cost")):
                        continue
                    no_cost += 1
                else:
                    changed += old.get("status") == "ok"
            except Exception:
                pass
        todo.append(n)
    log(f"[{run_name}] {len(names) - len(todo)} tasks already done, {len(todo)} to run "
        f"({changed} re-run because settings or model changed, {no_cost} because they have no cost record; "
        f"workers={workers}, executor={executor})")

    # largest tasks first, so a big task never starts last and leaves the workers (and a GPU server) idle at the end
    def size(n: str) -> int:
        t = autofj_bench.load_task(n)
        return len(t.source) * len(t.target)

    todo.sort(key=size, reverse=True)
    one = _run_task_subprocess if executor == "process" else run_task
    session = uuid.uuid4().hex[:12]
    ctx = {"executor": executor, "workers": workers, "session": session}
    recorder = costmod.RunRecorder(run_dir, {**ctx, "method": method, "fingerprint": fp, "resume": resume,
                                             "code_version": cfg["code_version"], "n_tasks_todo": len(todo),
                                             "co_running": os.environ.get("SEMJOIN_CO_RUNNING")})
    n_done = [0]
    finishing = threading.Event()
    old_handler = None
    _STOPPING.clear()
    if threading.current_thread() is threading.main_thread():
        def _on_term(signum, frame):  # time limit / scancel / watchdog / Ctrl-C / closed terminal: stop, record, exit
            # Slurm signals every process and the job script forwards TERM too: ignore the repeats, which would
            # otherwise re-enter this handler and exit before the record is written
            for sg in _STOP_SIGNALS:
                signal.signal(sg, signal.SIG_IGN)
            if finishing.is_set():  # the normal end-of-run record is being written: let it finish
                return
            _stop_children()
            procs.stop()  # no new helpers from here on
            recorder.finish(n_done[0], interrupted=True, quick=True)
            procs.kill_all()  # helper programs of tasks running as threads (AutoFJ workers, Java, Mono)
            os._exit(143 if signum == signal.SIGTERM else 128 + signum)
        old_handler = {sg: signal.signal(sg, _on_term) for sg in _STOP_SIGNALS}
    try:
        if workers <= 1:
            for n in todo:
                log(_line(one(method, overrides, n, os.path.join(run_dir, n), ctx)))
                n_done[0] += 1
        else:  # threads either run the task or babysit its subprocess
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(one, method, overrides, n, os.path.join(run_dir, n), ctx) for n in todo]
                for f in as_completed(futs):
                    log(_line(f.result()))
                    n_done[0] += 1
    finally:
        finishing.set()
        recorder.finish(n_done[0], interrupted=n_done[0] < len(todo))
        if old_handler is not None:
            for sg, h in old_handler.items():
                signal.signal(sg, h)
    return summarize(run_dir)


def _print_flush(msg: str) -> None:
    print(msg, flush=True)


def _line(rec: dict[str, Any]) -> str:
    if rec["status"] != "ok":
        return f"  {rec['task']}: ERROR {rec['error']} ({rec['wall_time_s']:.1f}s)"
    s = rec["metrics"]["selected"]
    return f"  {rec['task']}: P={s['p']:.3f} R={s['r']:.3f} F1={s['f1']:.3f} ({rec['wall_time_s']:.1f}s)"


def summarize(run_dir: str) -> dict[str, Any]:
    """Re-score every task listed in config.json from its matches.jsonl (so metric changes need no re-run) and
    write summary.json. Tasks that errored or never finished count as failures: P = R = F1 = 0 with their gold
    pairs still counted in the micro numbers, so methods are always compared over the same task set."""
    fp = None
    try:
        _cfg = json.load(open(os.path.join(run_dir, "config.json")))
        names, fp = _cfg["tasks"], _cfg.get("fingerprint")
    except Exception:
        names = sorted(d for d in os.listdir(run_dir) if os.path.isfile(os.path.join(run_dir, d, "run.json")))
    per_task, errors, missing, times, costs, stale = {}, {}, [], {}, {}, []
    for n in names:
        rj = os.path.join(run_dir, n, "run.json")
        task = autofj_bench.load_task(n)
        try:
            rec = json.load(open(rj)) if os.path.isfile(rj) else None
        except (OSError, ValueError) as e:  # unreadable record: an error that names the file, not a crash
            errors[n] = f"unreadable {rj}: {e}"
            per_task[n] = {**metrics.score_task([], task.gold), "failed": True}
            continue
        if rec is None:
            missing.append(n)
        elif fp and rec.get("status") == "ok" and rec.get("fingerprint") != fp:
            stale.append(n)  # finished under other settings; run() re-runs it, until then it counts as missing
        elif rec.get("status") != "ok":
            errors[n] = rec.get("error")
        else:
            mp = os.path.join(run_dir, n, "matches.jsonl")
            try:
                ms = read_matches(mp)
            except (OSError, ValueError, KeyError) as e:
                errors[n] = f"unreadable {mp}: {e}"
                per_task[n] = {**metrics.score_task([], task.gold), "failed": True}
                continue
            per_task[n] = metrics.score_task(ms, task.gold)
            per_task[n]["n_invalid_dropped"] = rec.get("n_invalid_dropped", 0)  # pairs naming unknown values
            times[n] = rec.get("wall_time_s")
            if costmod.has_cost(rec.get("cost")):
                costs[n] = rec["cost"]
            continue
        per_task[n] = {**metrics.score_task([], task.gold), "failed": True}
    cost_agg = costmod.aggregate(costs, costmod.read_resources(run_dir), n_tasks=len(names), fingerprint=fp)
    try:  # derived numbers: recomputed on every summarize, so new prices need no re-run
        est_per, est_tot = costmod.estimates(costs, cost_agg)
        cost_agg["estimates"] = est_tot
        costs = {n: {**c, "estimates": est_per.get(n)} for n, c in costs.items()}
    except Exception as e:
        cost_agg["estimates"] = {"error": f"{type(e).__name__}: {e}"}
    summ = {"run_dir": run_dir, "aggregate": metrics.aggregate(per_task), "n_tasks_planned": len(names),
            "n_failed": len(errors) + len(missing) + len(stale), "errors": errors, "missing": missing,
            "stale": stale,
            "total_wall_time_s": sum(t or 0 for t in times.values()),
            "cost": cost_agg, "per_task": per_task,
            "per_task_cost": costs}
    _atomic_write(os.path.join(run_dir, "summary.json"), json.dumps(summ, indent=1))
    return summ


def adjusted_recall(run_dir: str, ref_dir: str, *, bps: bool = True) -> dict[str, Any]:
    """Adjusted recall of a scored method against a reference run (normally AutoFJ), per task (metrics.adjusted_recall:
    the paper's rule, or the highest recall at precision >= the reference's when that is higher). Uses the
    best-target-per-source curve by default (the benchmark is many-to-one). Failed tasks of this run count as 0.
    Tasks without a usable reference precision (reference failed, output nothing, precision 0, or task missing from
    the reference run) are left out and listed; ``n_tasks`` says how many tasks the average covers, and
    ``ref_macro_r`` is the reference's own recall over the same tasks (the number to compare AR with)."""
    ref = summarize(ref_dir)["per_task"]
    own_cfg = json.load(open(os.path.join(run_dir, "config.json")))
    own, own_fp = own_cfg["tasks"], own_cfg.get("fingerprint")
    per, skipped, above, paper, prec = {}, [], [], {}, {}
    for n in own:
        if n not in ref or ref[n].get("failed") or ref[n]["selected"]["empty"] or ref[n]["selected"]["p"] <= 0:
            skipped.append(n)
            continue
        mp = os.path.join(run_dir, n, "matches.jsonl")
        rj = os.path.join(run_dir, n, "run.json")
        rec = json.load(open(rj)) if os.path.isfile(rj) else {}
        ok = rec.get("status") == "ok" and (not own_fp or rec.get("fingerprint") == own_fp)
        ms = read_matches(mp) if ok else []
        if bps:
            ms = metrics.best_per_source(ms)
        curve = metrics.pr_curve(ms, autofj_bench.load_task(n).gold)
        per[n], info = metrics.adjusted_recall(curve, ref[n]["selected"]["p"], with_info=True)
        paper[n], prec[n] = info["paper_ar"], info["precision_at"]
        if info["used_meets_ref"]:
            above.append(n)

    def mean(d):
        vals = [v for v in d.values() if v is not None]
        return sum(vals) / len(vals) if vals else math.nan
    return {"macro_ar": mean(per), "macro_paper_ar": mean(paper), "mean_precision_at_ar": mean(prec),
            "n_tasks": len(per), "ref_macro_r": mean({n: ref[n]["selected"]["r"] for n in per}),
            "per_task": per, "per_task_paper_ar": paper, "ref": ref_dir,
            "skipped_reference_failed_or_empty": skipped, "above_reference": above}


def _worker_term(signum, frame):
    # stop signal in a task worker: become an exception, so a method waiting on a helper program kills it
    # (semjoin.procs.communicate) instead of leaving it behind; then make sure nothing is left
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    procs.kill_all()
    raise SystemExit(143)


def _watch_parent(fd: int) -> None:
    try:
        while os.read(fd, 1):
            pass
    except OSError:
        pass
    procs.kill_all()  # the parent is gone: stop helpers and exit
    os._exit(143)


if __name__ == "__main__":  # worker entry for executor="process"
    signal.signal(signal.SIGTERM, _worker_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides; it stops workers itself
    if os.environ.get("SEMJOIN_PARENT_FD"):
        threading.Thread(target=_watch_parent, args=(int(os.environ.pop("SEMJOIN_PARENT_FD")),), daemon=True).start()
    _a = json.loads(sys.argv[1])
    run_task(_a["method"], _a["overrides"], _a["task"], _a["task_dir"], _a.get("context"))
