"""Cost recording: the standard cost metrics saved with every result (docs/baselines-plan.md, section 2.6).

Per task (``<Task>/run.json["cost"]``), written by the runner for every method:
  wall_s            seconds spent building the matcher and running ``match`` (scoring excluded)
  cpu_s             CPU seconds (user + system) of the task's process and the helper programs it ran (Java, Mono,
                    AutoFJ's workers). Only measured when the task has its own process (executor "process");
                    None otherwise, because tasks running as threads share one process
  peak_rss_mb       peak memory of the task's process (same condition); children_peak_rss_mb: a lower bound for
                    its largest helper program, or None when no helper went above earlier children
  llm               totals over every ``LLMClient`` the method created: calls, prompt/completion tokens, the part of
                    them replayed from the cache, request seconds, truncated answers, model name(s)
  cold              True when no LLM answer came from the cache, i.e. wall_s is real compute time
  problem           n_source, n_target, n_pairs_possible, n_candidates_scored, n_selected
  method            extra numbers the method reports itself in ``meta["cost"]`` (e.g. DTT's local model:
                    prompts, input/output tokens, generate seconds, peak GPU memory). A method that reused work an
                    earlier run in the same process computed (the embedding methods share embeddings between their
                    rules) sets ``embeddings_reused`` and ``reused_encode_seconds`` (seconds of the original work):
                    the task then counts as not cold. ``model_first_load_seconds`` (with ``local_model_load_seconds``
                    0 in every task of the run) means an earlier run loaded the model. The standalone cost
                    (see reused_seconds) adds both back, so each run's standalone cost includes one model load
  context           executor and number of tasks run in parallel (wall times depend on it)

The method's time is its run's own wall time (sessions below), not the sum of task times: tasks overlap.

Per run (``<run>/resources.jsonl``, one line per ``semjoin run`` invocation, written also when the run is stopped by
SIGTERM, so a resumed run keeps every session; each line carries the run's settings fingerprint): the machine (CPU model, CPUs available, RAM, GPU model/count/memory), the Slurm allocation, software
versions, wall/CPU/peak memory of the whole invocation, GPU-seconds allocated (GPUs x wall), GPU utilization over the
invocation (from the job's utilization log), the LLM server's settings and its token counters (vLLM /metrics, the
difference between start and end).
"""
from __future__ import annotations

import contextvars
import csv
import json
import os
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from typing import Any

SCHEMA = 1

# LLM clients created while a task runs register here, so the runner can total their usage for any method.
ACTIVE_CLIENTS: contextvars.ContextVar[list | None] = contextvars.ContextVar("semjoin_llm_clients", default=None)


def _rss_mb(maxrss: int) -> float:
    return maxrss / (1024 * 1024) if sys.platform == "darwin" else maxrss / 1024  # bytes on macOS, KiB on Linux


class Meter:
    """Wall time, CPU time and peak memory of this process plus its finished child processes."""

    def __init__(self) -> None:
        self.t0 = time.time()        # wall clock: for the GPU-utilization log window
        self.m0 = time.monotonic()   # durations
        self.s0 = resource.getrusage(resource.RUSAGE_SELF)
        self.c0 = resource.getrusage(resource.RUSAGE_CHILDREN)

    def read(self) -> dict[str, Any]:
        s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (s.ru_utime - self.s0.ru_utime + s.ru_stime - self.s0.ru_stime
               + c.ru_utime - self.c0.ru_utime + c.ru_stime - self.c0.ru_stime)
        # RUSAGE_CHILDREN maxrss is a lifetime maximum over single finished children (not a sum), and on Linux a child
        # starts out charged with its parent's memory at spawn time. So report it only if a helper program started
        # during the measurement went above every earlier child, and read it as a lower bound for that helper.
        child = _rss_mb(c.ru_maxrss) if c.ru_maxrss > self.c0.ru_maxrss else None
        return {"wall_s": time.monotonic() - self.m0, "cpu_s": cpu, "peak_rss_mb": _rss_mb(s.ru_maxrss),
                "children_peak_rss_mb": child}


def llm_totals(clients: list) -> dict[str, Any] | None:
    seen, out = set(), None
    for cl in clients:
        if id(cl) in seen:
            continue
        seen.add(id(cl))
        s = cl.stats
        if out is None:
            out = {"calls": 0, "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                   "cached_prompt_tokens": 0, "cached_completion_tokens": 0, "truncated": 0,
                   "request_seconds": 0.0, "models": []}
        out["calls"] += s.calls
        out["cached_calls"] += s.cached_calls
        out["prompt_tokens"] += s.prompt_tokens
        out["completion_tokens"] += s.completion_tokens
        out["cached_prompt_tokens"] += s.cached_prompt_tokens
        out["cached_completion_tokens"] += s.cached_completion_tokens
        out["truncated"] += s.truncated
        out["request_seconds"] += s.seconds
        if cl.model and cl.model not in out["models"]:
            out["models"].append(cl.model)
    if out:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


# ---- machine and software -------------------------------------------------------------------------------------
def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def _cpu_model() -> str | None:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        s = _run(["sysctl", "-n", "hw.memsize"])
        return int(s) / 1e9 if s.isdigit() else None


def gpus() -> list[dict[str, Any]]:
    """GPUs visible to this process (nvidia-smi honours CUDA_VISIBLE_DEVICES only partly, Slurm cgroups fully)."""
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    res = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 4:
            res.append({"index": p[0], "name": p[1], "memory_mib": float(p[2]) if p[2].replace(".", "").isdigit()
                        else p[2], "driver": p[3]})
    return res


def _versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for pkg in ("semjoin", "numpy", "pandas", "rapidfuzz", "autofj", "torch", "transformers", "openai", "vllm"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def machine() -> dict[str, Any]:
    try:
        n_avail = len(os.sched_getaffinity(0))
    except AttributeError:
        n_avail = os.cpu_count()
    slurm_keys = ("SLURM_JOB_ID", "SLURM_CLUSTER_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS",
                  "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_GPUS_ON_NODE", "SLURM_JOB_GPUS",
                  "SLURM_JOB_NODELIST")
    return {"host": socket.gethostname(), "os": platform.platform(), "cpu_model": _cpu_model(),
            "cpus_available": n_avail, "cpus_on_machine": os.cpu_count(), "ram_gb": _ram_gb(), "gpus": gpus(),
            "slurm": {k[6:].lower(): os.environ[k] for k in slurm_keys if k in os.environ},
            "software": _versions()}


# ---- LLM server -------------------------------------------------------------------------------------------------
_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)")


def server_counters(base_url: str | None = None) -> dict[str, float] | None:
    """vLLM's cumulative counters (summed over labels), or None when no server answers."""
    base_url = base_url or os.environ.get("SEMJOIN_LLM_BASE_URL")
    if not base_url:
        return None
    url = re.sub(r"/v1/?$", "", base_url.rstrip("/")) + "/metrics"
    try:
        text = urllib.request.urlopen(url, timeout=10).read().decode()
    except Exception:
        return None
    out: dict[str, float] = {}
    for line in text.splitlines():  # every vllm:*_total counter (names change between vLLM versions)
        m = _LINE.match(line)
        if m and m.group(1).startswith("vllm:") and m.group(1).endswith("_total"):
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def server_info() -> dict[str, Any] | None:
    """Settings of the LLM server, as the job script describes them in $SEMJOIN_SERVER_INFO (a JSON file or text)."""
    v = os.environ.get("SEMJOIN_SERVER_INFO")
    if not v:
        return None
    try:
        return json.load(open(v)) if os.path.isfile(v) else json.loads(v)
    except Exception as e:
        return {"unreadable": f"{type(e).__name__}: {e}"}


# ---- GPU utilization log ----------------------------------------------------------------------------------------
def gpu_util_summary(path: str | None, t0: float, t1: float) -> dict[str, Any] | None:
    """Mean utilization and memory per GPU between t0 and t1 (epoch seconds) from an nvidia-smi CSV log
    ("timestamp, index, utilization.gpu [%], memory.used [MiB]"; nvidia-smi writes local time)."""
    if not path or not os.path.isfile(path):
        return None
    per: dict[str, list[tuple[float, float]]] = {}
    with open(path, errors="replace") as f:  # nvidia-smi errors go into the same file
        for row in csv.reader(f):
            if len(row) < 4 or row[0].startswith("timestamp"):
                continue
            try:
                ts = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                util = float(row[2].strip().rstrip("%").strip())
                mem = float(row[3].strip().split()[0])
            except (ValueError, IndexError):
                continue
            if t0 <= ts <= t1:
                per.setdefault(row[1].strip(), []).append((util, mem))
    if not per:
        return {"log": path, "n_readings": 0}
    gp = {i: {"mean_util_pct": sum(u for u, _ in v) / len(v), "share_below_10pct": sum(u < 10 for u, _ in v) / len(v),
              "max_mem_used_mib": max(m for _, m in v), "n_readings": len(v)} for i, v in sorted(per.items())}
    allu = [u for v in per.values() for u, _ in v]
    return {"log": path, "n_readings": len(allu), "mean_util_pct": sum(allu) / len(allu), "per_gpu": gp}


# ---- per-run record ---------------------------------------------------------------------------------------------
def _cgroup_memory_peak_mb() -> float | None:
    """Peak memory of the whole Slurm job (cgroup v2 memory.peak; Linux only): every process of the job, summed."""
    try:
        cg = open("/proc/self/cgroup").read().strip().split("::")[-1]
        return int(open(f"/sys/fs/cgroup{cg}/memory.peak").read()) / 2**20
    except Exception:
        return None


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # cost recording must never fail a run
        return {"error": f"{type(e).__name__}: {e}"}


class RunRecorder:
    """Measures one ``semjoin run`` invocation and appends it to <run_dir>/resources.jsonl. ``finish`` is also called
    from the runner's SIGTERM handler, so a session stopped by the time limit is still recorded."""

    def __init__(self, run_dir: str, context: dict[str, Any]):
        self.run_dir, self.context = run_dir, context
        self.meter = Meter()
        self.started = datetime.now().astimezone().isoformat()
        # slow probes (nvidia-smi, the server) happen here, so a stop signal later can be recorded quickly
        self.machine = _safe(machine)
        self.server_info = _safe(server_info)
        self.counters0 = _safe(server_counters)
        self.cgroup_peak0 = _cgroup_memory_peak_mb()
        self.done = False

    def finish(self, n_tasks_run: int, interrupted: bool = False, quick: bool = False) -> dict[str, Any] | None:
        """quick: no network or nvidia-smi calls (used from the stop handler, which has seconds to live)."""
        if self.done:
            return None
        self.done = True
        m = _safe(self.meter.read)
        mach = self.machine
        n_gpu = len(mach.get("gpus") or []) if isinstance(mach, dict) else 0
        c1 = None if quick else _safe(server_counters)
        c0 = self.counters0
        delta = None
        if isinstance(c1, dict) and isinstance(c0, dict) and c1 and c0 and "error" not in c1 and "error" not in c0:
            delta = {k: c1.get(k, 0.0) - c0.get(k, 0.0) for k in c1}
        wall = m.get("wall_s", 0.0) if isinstance(m, dict) else 0.0
        rec = {"schema": SCHEMA, "started": self.started, "ended": datetime.now().astimezone().isoformat(),
               "interrupted": interrupted, **(m if isinstance(m, dict) else {}), "n_tasks_run": n_tasks_run,
               "job_cgroup_memory_peak_mb": self._cgroup_peak(), "context": self.context, "machine": mach,
               "gpu_seconds_allocated": n_gpu * wall,
               "gpu_util": _safe(gpu_util_summary, os.environ.get("SEMJOIN_GPU_UTIL_LOG"), self.meter.t0, time.time()),
               "llm_server": self.server_info, "llm_server_counters_delta": delta}
        try:
            with open(os.path.join(self.run_dir, "resources.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            pass
        return rec


    def _cgroup_peak(self) -> float | None:
        """The job's peak memory (all its processes) if it rose during this session; None when the peak was set
        earlier (e.g. by a previous method in the same job, or the LLM server) and so says nothing about this one."""
        p1 = _cgroup_memory_peak_mb()
        if p1 is None or (self.cgroup_peak0 is not None and p1 <= self.cgroup_peak0):
            return None
        return p1


def has_cost(c: Any) -> bool:
    """A usable task cost record (cost recording can fail and leave only an error)."""
    return isinstance(c, dict) and "error" not in c and "wall_s" in c


def read_resources(run_dir: str) -> list[dict[str, Any]]:
    p = os.path.join(run_dir, "resources.jsonl")
    if not os.path.isfile(p):
        return []
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def reused_seconds(task_costs: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    """Work a run reused from earlier runs in the same process: the summed reused encode seconds of its tasks, plus the
    model's load when no task of this run loaded it (counted once per run). Split by where it ran: GPU (device cuda)
    and other (CPU, Apple MPS). None when nothing was reused."""
    out = {"reused_gpu_seconds": 0.0, "reused_other_seconds": 0.0}
    ms = [c.get("method") or {} for c in task_costs.values()]
    def where(m):
        return "reused_gpu_seconds" if str(m.get("device") or "").startswith("cuda") else "reused_other_seconds"
    for m in ms:
        if isinstance(m.get("reused_encode_seconds"), (int, float)):
            out[where(m)] += m["reused_encode_seconds"]
    loads = [m for m in ms if isinstance(m.get("model_first_load_seconds"), (int, float))]
    if loads and not any((m.get("local_model_load_seconds") or 0) > 0 for m in ms):
        m = max(loads, key=lambda m: m["model_first_load_seconds"])
        out[where(m)] += m["model_first_load_seconds"]
    return {k: (v or None) for k, v in out.items()}


# Input embedding tables of the Qwen3-Embedding models (vocab x hidden, from their config.json, 2026-12-06), for the
# FLOPs-without-embeddings of runs recorded before the encoders reported it themselves.
EMBEDDING_PARAMS: dict[str, int] = {
    "Qwen/Qwen3-Embedding-0.6B": 151669 * 1024,
    "Qwen/Qwen3-Embedding-4B": 151665 * 2560,
    "Qwen/Qwen3-Embedding-8B": 151665 * 4096,
}


def encoding_totals(task_costs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The embedding methods' main cost, the same for every run however its embeddings were made (in this process,
    reused from an earlier run in the process, or read from the embedding store): GPU-seconds of encoding (each task's
    ``local_model_seconds``, which already holds a reused encoding's time and the AutoFJ rule's reference-form
    encoding), FLOPs without the input embedding table, and the model load, reported apart (loads in a store job
    ran while other models loaded, so they are not comparable with loads measured one at a time)."""
    ms = [c.get("method") or {} for c in task_costs.values()]
    enc = [m for m in ms if m.get("local_model") and isinstance(m.get("local_model_seconds"), (int, float))]
    if not enc:
        return {}
    gpu = [m for m in enc if str(m.get("device") or "").startswith("cuda")]
    fl = []
    for m in enc:
        if isinstance(m.get("local_model_flops_no_embed"), (int, float)):
            fl.append(m["local_model_flops_no_embed"])
        elif m.get("local_model") in EMBEDDING_PARAMS and m.get("local_model_params") and \
                m.get("local_model_input_tokens"):
            fl.append(2 * (m["local_model_params"] - EMBEDDING_PARAMS[m["local_model"]]) * m["local_model_input_tokens"])
        else:
            fl.append(None)
    loads = [m.get("store_model_load_seconds") or m.get("model_first_load_seconds") for m in enc]
    loads = [x for x in loads if isinstance(x, (int, float))]
    names = sorted({m.get("gpu_name") for m in gpu} - {None})
    return {"encode_gpu_seconds": sum(m["local_model_seconds"] for m in gpu) if gpu else None,
            "encode_other_seconds": sum(m["local_model_seconds"] for m in enc if m not in gpu) or None,
            "encode_flops_no_embed": sum(fl) if fl and all(x is not None for x in fl) else None,
            "model_load_seconds": max(loads) if loads else None,
            "model_load_concurrent": any(m.get("store_model_load_concurrent") for m in enc),
            "encode_gpu_names": names, "from_store": any(m.get("from_store") for m in enc)}


def aggregate(task_costs: dict[str, dict[str, Any]], sessions: list[dict[str, Any]], *, n_tasks: int | None = None,
              fingerprint: str | None = None) -> dict[str, Any]:
    """Totals for summary.json. The method's time is the run's own wall time (sessions), not the sum of task times:
    tasks overlap when several run at once. Only sessions with the run's current settings (fingerprint) count;
    others (e.g. an earlier canary with old settings in the same folder) are listed as discarded."""
    def tot(key, sub=None):
        vals = [(c.get(sub) or {}).get(key) if sub else c.get(key) for c in task_costs.values()]
        vals = [v for v in vals if isinstance(v, (int, float))]
        return sum(vals) if vals else None

    def mx(key):
        vals = [c.get(key) for c in task_costs.values() if isinstance(c.get(key), (int, float))]
        return max(vals) if vals else None

    llm_tasks = [c for c in task_costs.values() if c.get("llm")]
    out = {"n_tasks": n_tasks, "n_tasks_with_cost": len(task_costs),
           "sum_task_wall_s": tot("wall_s"), "task_cpu_s": tot("cpu_s"),
           "max_task_peak_rss_mb": mx("peak_rss_mb"), "max_task_children_peak_rss_mb": mx("children_peak_rss_mb"),
           "all_cold": all(c.get("cold", True) and not (c.get("method") or {}).get("embeddings_reused")
                           for c in task_costs.values()),
           **reused_seconds(task_costs), **encoding_totals(task_costs),
           "n_pairs_possible": tot("n_pairs_possible", "problem"),
           "n_candidates_scored": tot("n_candidates_scored", "problem")}
    if llm_tasks:
        out["llm"] = {k: sum((c["llm"].get(k) or 0) for c in llm_tasks)
                      for k in ("calls", "cached_calls", "prompt_tokens", "completion_tokens", "total_tokens",
                                "cached_prompt_tokens", "cached_completion_tokens", "truncated", "request_seconds")}
    # the sessions that matter: from the first one that produced a current result (task records carry their
    # session id) to the last, with the run's current settings; earlier ones (results since redone, other settings,
    # --no-resume) are listed as discarded
    keep_ids = {(c.get("context") or {}).get("session") for c in task_costs.values()} - {None}
    ids = [s.get("context", {}).get("session") for s in sessions]
    first = min((i for i, x in enumerate(ids) if x in keep_ids), default=None)
    if first is None:  # records from before session ids: fall back to the --no-resume rule
        first = max((i for i, s in enumerate(sessions) if s.get("context", {}).get("resume") is False), default=0)
    discarded = sessions[:first] + [s for s in sessions[first:] if fingerprint and
                                    s.get("context", {}).get("fingerprint") not in (None, fingerprint)]
    sessions = [s for s in sessions[first:] if s not in discarded]
    out["n_discarded_sessions"] = len(discarded)
    if sessions:
        def mach(s):
            return s.get("machine") if isinstance(s.get("machine"), dict) else {}
        gpus_ = [mach(s).get("gpus") or [] for s in sessions]
        utils = [s["gpu_util"] for s in sessions if isinstance(s.get("gpu_util"), dict) and s["gpu_util"].get("n_readings")]
        nr = sum(u["n_readings"] for u in utils)
        out["sessions"] = {
            "n": len(sessions), "n_interrupted": sum(bool(s.get("interrupted")) for s in sessions),
            "wall_s": sum(s.get("wall_s", 0) for s in sessions),
            "workers": sorted({s.get("context", {}).get("workers") for s in sessions} - {None}),
            "co_running": sorted({s.get("context", {}).get("co_running") for s in sessions} - {None}),
            "gpu_mean_util_pct": sum(u["mean_util_pct"] * u["n_readings"] for u in utils) / nr if nr else None,
            "job_cgroup_memory_peak_mb": max([s["job_cgroup_memory_peak_mb"] for s in sessions
                                              if s.get("job_cgroup_memory_peak_mb")] or [None], key=lambda x: x or 0),
            "cpu_s": sum(s.get("cpu_s", 0) for s in sessions),
            "peak_rss_mb": max(s.get("peak_rss_mb") or 0 for s in sessions),
            "gpu_seconds_allocated": sum(s.get("gpu_seconds_allocated", 0) for s in sessions),
            "gpu_hours_allocated": sum(s.get("gpu_seconds_allocated", 0) for s in sessions) / 3600,
            "gpu_models": sorted({g.get("name") for gl in gpus_ for g in gl if g.get("name")}),
            "cpu_models": sorted({mach(s).get("cpu_model") or "?" for s in sessions}),
            "hosts": sorted({mach(s).get("host") or "?" for s in sessions}),
        }
    return out


# ---- estimates: FLOPs, GPU-hours per task, dollars --------------------------------------------------------------
# Parameters per token used for FLOP estimates (forward pass ~ 2 x active parameters per token). Attention over the
# context is not included, so these are lower bounds; prefix caching on the server is not credited either (every
# prompt token counts, as if computed from scratch).
MODEL_PARAMS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3.8-Flash-Next-FP8": {
        "active_params": 6e9, "total_params": 125e9,
        "source": "model card (README.md of the downloaded weights): '125B with 6B activated, plus 51B n-gram "
                  "embedding and 4B MTP'; n-gram embeddings are table lookups and MTP is unused, so 6B per token"},
    "Qwen/Qwen3.8-Flash-Next": {"same_as": "Qwen/Qwen3.8-Flash-Next-FP8"},
}

# Reference prices (USD), checked 2026-12-02. Override with $SEMJOIN_PRICES (a JSON file with the same keys).
PRICES: dict[str, Any] = {
    "checked": "2026-12-02",
    "gpu_hour": {
        "B200": {"usd": 6.70, "source": "median on-demand B200 price across cloud providers, amcompute.com GPU cloud "
                                        "price tracker (Nov/Dec 2026); listings range about $3.69-$16 per GPU-hour"},
    },
    "cpu_hour": {"usd": 0.0446, "source": "AWS EC2 c7i on-demand, us-east-1: c7i.large $0.0892/h for 2 vCPUs "
                                          "(price per vCPU-hour of CPU time used)"},
    "llm_api_per_million_tokens": {
        "Qwen/Qwen3.8-Flash-Next-FP8": {"input": 0.15, "output": 0.47,
                                        "source": "Alibaba API price as listed by Artificial Analysis (Dec 2026)"},
    },
}


def load_prices() -> dict[str, Any]:
    """PRICES, with $SEMJOIN_PRICES (a JSON file) merged over it section by section. ``source`` says which was used."""
    p = os.environ.get("SEMJOIN_PRICES")
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PRICES.items()}
    out["source"] = "semjoin.cost.PRICES"
    if p:
        try:
            for k, v in json.load(open(p)).items():
                if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "cpu_hour":
                    out[k].update(v)
                else:
                    out[k] = v
            out["source"] = f"semjoin.cost.PRICES + {p}"
        except Exception as e:
            out["source"] = f"semjoin.cost.PRICES (override {p} unreadable: {type(e).__name__}: {e})"
    return out


def model_params(model: str | None) -> dict[str, Any] | None:
    v = os.environ.get("SEMJOIN_LLM_ACTIVE_PARAMS")
    if v:
        try:  # a number (e.g. 6e9); anything else is ignored, never an error in a cost record
            return {"active_params": float(v), "source": "SEMJOIN_LLM_ACTIVE_PARAMS"}
        except ValueError:
            pass
    info = MODEL_PARAMS.get(model or "")
    if info and "same_as" in info:
        info = MODEL_PARAMS.get(info["same_as"])
    return info


def task_flops(c: dict[str, Any]) -> dict[str, Any]:
    """FLOP estimate of one task from its cost record: LLM tokens x 2 x active parameters, plus the method's local
    model (``method.local_model_flops`` if it reports one, else 2 x its parameters x its tokens)."""
    llm = c.get("llm") or {}
    out: dict[str, Any] = {"llm_flops": 0.0 if c.get("llm") is not None and not llm.get("calls") else None,
                           "local_model_flops": None}
    if llm.get("calls"):
        models = llm.get("models") or []
        ap = llm.get("active_params")  # recorded with the result; else looked up now
        if ap is None:
            mp = model_params(models[0] if models else None)
            ap = mp["active_params"] if mp else None
        if ap and len(models) <= 1:
            out["llm_flops"] = 2 * ap * (llm.get("prompt_tokens", 0) + llm.get("completion_tokens", 0))
    m = c.get("method") or {}
    if isinstance(m.get("local_model_flops"), (int, float)):
        out["local_model_flops"] = m["local_model_flops"]
    elif m.get("local_model_params") and (m.get("local_model_input_tokens") or m.get("local_model_output_tokens")):
        out["local_model_flops"] = 2 * m["local_model_params"] * ((m.get("local_model_input_tokens") or 0)
                                                                 + (m.get("local_model_output_tokens") or 0))
    parts = [v for v in (out["llm_flops"], out["local_model_flops"]) if v is not None]
    out["flops"] = sum(parts) if parts else None
    return out


def _gpu_price(gpu_models: list[str], prices: dict[str, Any]) -> float | None:
    """Price of the first GPU model that matches a price key as a whole word ("B200" matches "NVIDIA B200" but not
    "NVIDIA GB200")."""
    for name in gpu_models:
        for key, v in (prices.get("gpu_hour") or {}).items():
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", name, re.IGNORECASE):
                return v["usd"]
    return None


def estimates(task_costs: dict[str, dict[str, Any]], agg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-task and total estimates:
      flops           model FLOPs (see task_flops)
      gpu_hours_est   the method's allocated GPU-hours (while its own run lasted; the LLM server's startup before it
                      is reported separately as llm_server.startup_seconds) shared out over its tasks in proportion
                      to their FLOPs. None when some task has no FLOP estimate (the shares would be wrong)
      usd_compute     gpu_hours_est x GPU price + CPU time x CPU price (CPU only where measured per task)
      usd_api         LLM tokens at the model's hosted-API price (what the same calls would cost through an API)
    Returns (per_task, totals)."""
    prices = load_prices()
    se = agg.get("sessions") or {}
    gpu_h = se.get("gpu_hours_allocated") or 0.0
    gpu_price = _gpu_price(se.get("gpu_models") or [], prices)
    # a run that reads stored embeddings ran on CPUs: the encoding's GPU (in the task records) prices its GPU work
    enc_price = _gpu_price(agg.get("encode_gpu_names") or [], prices)
    if gpu_price is None and not se.get("gpu_models"):
        gpu_price = enc_price
    cpu_price = (prices.get("cpu_hour") or {}).get("usd")
    fl = {n: task_flops(c) for n, c in task_costs.items()}
    total_fl = sum(f["flops"] or 0 for f in fl.values())
    notes = []
    shares_ok = not gpu_h or (total_fl > 0 and all(f["flops"] is not None for f in fl.values()))
    if not shares_ok:
        notes.append("GPU-hours not split per task: some tasks have no FLOP estimate")
    if gpu_h and gpu_price is None:
        notes.append(f"no price for GPU {se.get('gpu_models')}: dollar estimates left out")
    per: dict[str, Any] = {}
    for n, c in task_costs.items():
        f = fl[n]
        gh: float | None = 0.0
        if gpu_h:
            gh = gpu_h * (f["flops"] or 0) / total_fl if shares_ok else None
        usd = None
        if gh and gpu_price is not None:
            usd = gh * gpu_price
        if c.get("cpu_s") is not None and cpu_price is not None:
            usd = (usd or 0.0) + c["cpu_s"] / 3600 * cpu_price
        if gpu_h and (gpu_price is None or gh is None):
            usd = None  # never report a CPU-only number for work that used GPUs
        api = None
        llm = c.get("llm") or {}
        if llm.get("calls"):
            ap = (prices.get("llm_api_per_million_tokens") or {}).get((llm.get("models") or [None])[0])
            if ap:
                api = (llm.get("prompt_tokens", 0) * ap["input"] + llm.get("completion_tokens", 0) * ap["output"]) / 1e6
        per[n] = {**f, "gpu_hours_est": gh, "usd_compute": usd, "usd_api": api}
    def s(key):
        vals = [p[key] for p in per.values() if isinstance(p[key], (int, float))]
        return sum(vals) if vals else None
    usd_total = s("usd_compute")
    se_cpu = se.get("cpu_s")
    task_cpu_known = any(c.get("cpu_s") is not None for c in task_costs.values())
    if not gpu_h and usd_total is None and se_cpu is not None and cpu_price is not None:
        usd_total = se_cpu / 3600 * cpu_price  # tasks as threads: the run's CPU time
    if gpu_h:
        usd_total = gpu_h * gpu_price if gpu_price is not None else None
        cpu_known = [c["cpu_s"] for c in task_costs.values() if c.get("cpu_s") is not None]
        if usd_total is not None and cpu_price is not None:
            if cpu_known:
                usd_total += sum(cpu_known) / 3600 * cpu_price
            elif se_cpu is not None and not task_cpu_known:
                usd_total += se_cpu / 3600 * cpu_price
    # standalone: what the run would have cost without reusing work from an earlier run (its GPU seconds added back)
    reused_h = (agg.get("reused_gpu_seconds") or 0.0) / 3600
    gpu_h_alone = gpu_h + reused_h if reused_h else None
    usd_alone = (usd_total + reused_h * gpu_price if reused_h and usd_total is not None and gpu_price is not None
                 else None)
    if reused_h:
        notes.append(f"reused GPU work of an earlier run ({reused_h:.3f} GPU-h): standalone cost "
                     f"{gpu_h_alone:.3f} GPU-h" + (f", ${usd_alone:.2f}" if usd_alone is not None else ""))
    if agg.get("reused_other_seconds"):
        notes.append(f"reused CPU/MPS work of an earlier run ({agg['reused_other_seconds']:.0f} s): not in any "
                     "GPU-hours or dollar figure")
    enc_s = agg.get("encode_gpu_seconds")
    usd_encode = enc_s / 3600 * enc_price if enc_s and enc_price is not None else None
    totals = {"flops": s("flops"), "gpu_hours": gpu_h,
              "encode_gpu_seconds": enc_s, "usd_encode": usd_encode, "encode_gpu_price_usd_per_hour": enc_price, "gpu_hours_standalone": gpu_h_alone,
              "usd_compute_standalone": usd_alone, "gpu_price_usd_per_hour": gpu_price,
              "cpu_price_usd_per_hour": cpu_price, "usd_compute": usd_total, "usd_api": s("usd_api"),
              "warnings": notes,
              "prices_checked": prices.get("checked"), "prices_source": prices.get("source"),
              "note": "estimates: FLOPs exclude attention over the context; GPU-hours per task are shares of the "
                      "allocated total by FLOPs; dollars use the reference prices in semjoin.cost.PRICES; tokens of "
                      "failed or superseded attempts are not counted, their GPU time is"}
    return per, totals
