"""``semjoin embed``: encode, once, every text a set of embedding runs needs on a set of tasks, and write the vectors
to an embedding store (semjoin.embstore). The runs themselves (rules, scoring, result files) then run on CPUs with
``--set store=<dir> --set dtype=bfloat16`` and never encode.

The texts come from ``EmbedNNMatcher.plan_texts`` and the keys from ``EmbedNNMatcher.encoder_spec`` (the functions the
matcher itself uses to look entries up), so the job and the runs cannot build different texts. Runs that share texts
(the three rules and k = 100 of one model and variant) share one entry.

The encode job (``run_embed``) keeps the GPU busy:
  * imports happen in the main thread first (transformers' lazy imports are not thread-safe), then every model starts
    loading at once in its own thread, the last in the run order first (the job lists models smallest first, so the
    largest loads first);
  * the main thread only runs batches: a model's work starts as soon as its load finishes, canary tasks first. Any
    loaded model's canary entries come before other entries, so a model that finishes loading late gets its canary
    tasks done next;
  * each model's checks (semjoin.embed_checks) run on the GPU just before its first entry; their report and vectors
    are saved under ``<store>/_checks/``. A failed check is reported and the job goes on (the canary job decides);
  * one thread per model rebuilds and tokenizes its next entries (fast tokenizers cannot be shared between threads)
    and one thread writes the store;
  * a model is dropped from memory once its entries are done.
Resuming skips every complete entry (completion record and array shape; ``validate_existing`` also checks values and
norms, and re-encodes broken entries); an entry that fails (e.g. a text over the length limit) is
reported, and the job goes on with the next.

Two more modes for the CPU preparation job: ``tokenize_report`` (every text tokenized through the production path:
longest text per model and variant against its limit, token totals) and ``checks`` with float32 on the CPU (the
reference vectors the GPU's bf16 check vectors are compared with). And ``check_store``: which entries are complete.
"""
from __future__ import annotations

import json
import os
import queue
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Sequence

from . import embstore, registry
from . import encoders as ENC
from .data import autofj_bench

CANARY_TASKS = ("Galaxy", "TennisTournament", "RugbyLeague", "TelevisionStation")
ROLES = ("source", "target", "source_ref")


# ---- what to encode ----------------------------------------------------------------------------------------------
@dataclass
class Item:
    """One store entry: the texts of one role (source / target / source_ref) of one task for one encoder."""
    spec: ENC.EncoderSpec
    enc_version: str
    key: str
    task: str
    role: str
    n_texts: int
    runs: list[str]
    canary: bool
    variant: str  # none | ent | ctx (for reports)


def build_matcher(run: str, dtype: str):
    from .methods.embed import EmbedNNMatcher

    if not isinstance(registry.build(run, {}), EmbedNNMatcher):
        raise ValueError(f"{run} is not an embedding run (semjoin.methods.embed)")
    return registry.build(run, {"dtype": dtype})


@lru_cache(maxsize=8)
def _task(name: str):
    return autofj_bench.load_task(name)


def _variant(m) -> str:
    return "ctx" if m.config.context else ("ent" if m.config.entity_type_only else "none")


def texts_of(run: str, dtype: str, task: str, role: str) -> list[str]:
    t = _task(task)
    return build_matcher(run, dtype).plan_texts(t.source, t.target, dict(t.context))[role]


def plan(runs: Sequence[str], tasks: Sequence[str], *, dtype: str = "bfloat16",
         canary_tasks: Sequence[str] = CANARY_TASKS) -> tuple[list[ENC.EncoderSpec], list[Item]]:
    """(encoders in run order, entries): canary tasks first (in ``canary_tasks`` order), then the others in task
    order. Entries shared by several runs appear once."""
    if not runs:
        raise ValueError("no runs given")
    matchers = {r: build_matcher(r, dtype) for r in runs}
    specs: list[ENC.EncoderSpec] = []
    versions = ENC.library_versions()
    ev: dict[ENC.EncoderSpec, str] = {}
    for r in runs:
        s = matchers[r].encoder_spec()
        if s not in ev:
            specs.append(s)
            ev[s] = ENC.encoder_version(s, versions=versions)
    canary = [t for t in canary_tasks if t in tasks]
    order = canary + [t for t in tasks if t not in canary]
    items: dict[tuple, Item] = {}
    for task in order:
        t = _task(task)
        if not t.source or not t.target:  # the matcher returns an empty result without encoding
            continue
        for r in runs:
            m = matchers[r]
            p = m.plan_texts(t.source, t.target, dict(t.context))
            s = m.encoder_spec()
            for role in ROLES:
                if role not in p:
                    continue
                k = embstore.key(s, ev[s], p[role])
                it = items.get((s, k))
                if it is None:
                    items[(s, k)] = Item(s, ev[s], k, task, role, len(p[role]), [r], task in canary, _variant(m))
                elif r not in it.runs:
                    it.runs.append(r)
    return specs, list(items.values())


def item_texts(it: Item, dtype: str) -> list[str]:
    """The texts of an entry, rebuilt (plans keep only keys, to stay small) and checked against the key."""
    texts = texts_of(it.runs[0], dtype, it.task, it.role)
    if embstore.key(it.spec, it.enc_version, texts) != it.key:
        raise RuntimeError(f"texts of {it.task}/{it.role} for {it.runs[0]} changed since planning")
    return texts


def entry_state(store: str, it: Item, *, quick: bool = False) -> str:
    """complete | missing | broken: <problem>. ``quick``: the completion record and the array's header only (shape;
    no norm check), so a resumed encode job does not read the whole store before its GPU starts."""
    if quick:
        import numpy as np

        npy, js = embstore.paths(store, it.spec, it.key)
        if not os.path.isfile(js):
            return "missing"
        try:
            shape = np.load(npy, mmap_mode="r", allow_pickle=False).shape
            rec_shape = json.load(open(js)).get("shape")
        except Exception as e:
            return f"broken: {type(e).__name__}: {e}"
        return "complete" if list(shape) == list(rec_shape or []) and shape[0] == it.n_texts else \
            f"broken: shape {list(shape)}, record {rec_shape}, {it.n_texts} texts"
    try:
        got = embstore.get(store, it.spec, it.key, it.n_texts)
    except Exception as e:
        return f"broken: {type(e).__name__}: {e}"
    return "missing" if got is None else "complete"


def check_store(store: str, runs: Sequence[str], tasks: Sequence[str], *, dtype: str = "bfloat16",
                validate: bool = True) -> dict[str, Any]:
    """Which entries the runs need on the tasks are complete. ``validate`` loads each entry (shape, finite values,
    norm 1); otherwise only the completion record is looked for. Also: out-of-memory batch splits per model, from the
    entries' records (the exact Qwen3 regression assumes none)."""
    _, items = plan(runs, tasks, dtype=dtype)
    per_run: dict[str, dict[str, int]] = {r: {"complete": 0, "missing": 0, "broken": 0} for r in runs}
    bad: list[dict[str, Any]] = []
    oom: dict[str, int] = {}
    for it in items:
        st = entry_state(store, it) if validate else (
            "complete" if embstore.exists(store, it.spec, it.key) else "missing")
        kind = st.split(":")[0]
        for r in it.runs:
            per_run[r][kind] += 1
        if kind != "complete":
            bad.append({"model": it.spec.model, "task": it.task, "role": it.role, "key": it.key, "state": st,
                        "runs": it.runs})
        elif validate:
            rec = json.load(open(embstore.paths(store, it.spec, it.key)[1]))
            oom[it.spec.model] = oom.get(it.spec.model, 0) + int((rec.get("stats") or {}).get("oom_splits") or 0)
    return {"n_entries": len(items), "n_complete": len(items) - len(bad), "complete": not bad, "per_run": per_run,
            "oom_splits_per_model": oom, "incomplete": bad}


# ---- the encode job ----------------------------------------------------------------------------------------------
class _Log:
    def __init__(self, path: str | None, echo: Callable[[str], None] | None = None):
        self.path, self.echo, self.lock = path, echo, threading.Lock()
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, event: str, **kw) -> None:
        rec = {"t": time.time(), "event": event, **kw}
        with self.lock:
            if self.path:
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            if self.echo:
                short = {k: v for k, v in kw.items() if k not in ("traceback", "report")}
                self.echo(f"[{time.strftime('%H:%M:%S')}] {event} {json.dumps(short, default=str)}")


def _gpu_name(device: str) -> str | None:
    if not str(device).startswith("cuda"):
        return None
    import torch

    return torch.cuda.get_device_name(device)


def _save_checks(store: str, ld: ENC.Loaded, enc_version: str, report: dict, vectors: dict) -> str:
    import numpy as np

    d = os.path.join(store, "_checks", embstore._slug(ld.spec.model))
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, f"{enc_version}_{str(ld.device).split(':')[0]}_{ld.spec.dtype}")
    with open(base + ".json.tmp", "w") as f:
        json.dump(report, f, indent=1, default=str)
    os.replace(base + ".json.tmp", base + ".json")
    np.savez(base + ".tmp.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()})
    os.replace(base + ".tmp.npz", base + ".npz")
    return base


@dataclass
class _Model:
    spec: ENC.EncoderSpec
    items: list[Item]
    load: Future | None
    loaded: ENC.Loaded | None = None
    tok_pool: ThreadPoolExecutor | None = None
    prepared: list = field(default_factory=list)  # [(item, Future of (texts, ids))]
    next_i: int = 0
    released: bool = False


def run_specs(runs: Sequence[str], dtype: str) -> list[ENC.EncoderSpec]:
    """The encoders of the runs, in run order (no task is read: cheap)."""
    out: list[ENC.EncoderSpec] = []
    for r in runs:
        s = build_matcher(r, dtype).encoder_spec()
        if s not in out:
            out.append(s)
    return out


def run_embed(runs: Sequence[str], tasks: Sequence[str], store: str, *, device: str = "cuda",
              dtype: str = "bfloat16", loader: Callable[[ENC.EncoderSpec, str], ENC.Loaded] | None = None,
              checks: bool = True, prefetch: int = 2, log_path: str | None = None, max_write_failures: int = 3,
              validate_existing: bool = False,
              echo: Callable[[str], None] | None = print) -> dict[str, Any]:
    """Encode every missing entry; see the module docstring. Existing entries are checked quickly (completion record
    and array shape); ``validate_existing`` reads them fully (finite values, norms) and re-encodes broken ones, for a
    resubmission after a CPU job reported a broken entry. Returns a summary (entries written / failed / skipped,
    check results, load seconds)."""
    t_start = time.time()
    loader = loader or ENC.load
    log = _Log(log_path, echo)
    if str(device).startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda, but no GPU is visible (there is no CPU fallback)")
    ENC.import_all()  # in this thread, before any loader thread starts
    specs = run_specs(runs, dtype)
    for s in specs:  # resolve the tokenizer/processor/config classes here too (lazy imports are not thread-safe)
        ENC.warm_up(s)
    concurrent = len(specs) > 1
    versions = ENC.library_versions()

    def do_load(spec):
        t0 = time.time()
        for attempt in (1, 2):  # one retry: a load that fails once (e.g. a race in lazy imports) is tried again
            try:
                ld = loader(spec, device)
                break
            except Exception as e:
                if attempt == 2:
                    raise
                log("load_retry", model=spec.model, error=f"{type(e).__name__}: {e}")
                import gc

                gc.collect()
        ld.info["model_load_seconds"] = time.time() - t0
        return ld

    # Loads start now, before the plan is built, one at a time in run order (smallest model first): a load holds
    # ENC.MODEL_LOCK (it changes torch's process-wide default dtype), so loads never overlap each other or a forward
    # pass. A second thread reads the weight files ahead of the loader, so each load (and the GPU's wait) is short.
    pre_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch")
    for s in specs:
        pre_pool.submit(ENC.prefetch, s.model, s.revision)
    load_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="load")
    futs: dict[ENC.EncoderSpec, Future] = {s: load_pool.submit(do_load, s) for s in specs}
    log("loading", models=[s.model for s in specs], seconds_since_start=round(time.time() - t_start, 1))
    pspecs, items = plan(runs, tasks, dtype=dtype)
    assert pspecs == specs, "plan and run_specs disagree on the encoders"
    todo: dict[ENC.EncoderSpec, list[Item]] = {s: [] for s in specs}
    skipped = 0
    for it in items:
        if entry_state(store, it, quick=not validate_existing) == "complete":
            skipped += 1
        else:
            todo[it.spec].append(it)
    log("plan", runs=len(runs), tasks=len(tasks), entries=len(items), already_complete=skipped,
        to_encode=sum(len(v) for v in todo.values()), seconds_since_start=round(time.time() - t_start, 1))
    summary: dict[str, Any] = {"entries": len(items), "skipped_complete": skipped, "encoded": 0, "done": 0,
                               "failed": [], "checks": {}, "loads": {}}
    gpu_name = _gpu_name(device)
    host, job = socket.gethostname(), os.environ.get("SLURM_JOB_ID")
    from .runner import code_version

    code = code_version()
    models = [_Model(s, todo[s], futs[s]) for s in specs]
    writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="write")
    writes: list[Future] = []
    wstate = {"consecutive_failures": 0}
    wlock = threading.Lock()

    def on_written(it: Item, fut: Future):
        e = fut.exception()
        with wlock:
            if e is None:
                summary["done"] += 1
                wstate["consecutive_failures"] = 0
            else:
                wstate["consecutive_failures"] += 1
                summary["failed"].append({"model": it.spec.model, "task": it.task, "role": it.role,
                                          "error": f"write failed: {type(e).__name__}: {e}"})
        if e is not None:
            log("write_failed", model=it.spec.model, task=it.task, role=it.role, error=f"{type(e).__name__}: {e}")

    def tokenize(m: _Model, it: Item):
        texts = item_texts(it, dtype)
        return texts, m.loaded.tokenize(texts)

    def fill(m: _Model):
        while len(m.prepared) < prefetch and m.next_i < len(m.items):
            it = m.items[m.next_i]
            m.next_i += 1
            m.prepared.append((it, m.tok_pool.submit(tokenize, m, it)))

    def release(m: _Model):
        """Drop the model (and every reference to it: its load future too), so its GPU memory is freed."""
        if m.released:
            return
        m.released = True
        if m.tok_pool is not None:
            m.tok_pool.shutdown(wait=True)
        if m.load is not None and not m.load.done():
            m.load.cancel()  # not started yet; a running load finishes and is dropped below
        m.loaded, m.load = None, None
        futs.pop(m.spec, None)
        m.items, m.prepared = [], []
        import gc

        gc.collect()
        if str(device).startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
        log("released", model=m.spec.model)

    def ready(m: _Model) -> bool:
        if m.loaded is not None:
            return True
        if m.load is None or not m.load.done():
            return False
        try:
            m.loaded = m.load.result()
        except Exception as e:
            log("load_failed", model=m.spec.model, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            summary["failed"] += [{"model": m.spec.model, "task": it.task, "role": it.role, "error": "load failed"}
                                  for it in m.items]
            release(m)
            return False
        info = m.loaded.info
        summary["loads"][m.spec.model] = info["model_load_seconds"]
        log("loaded", model=m.spec.model, seconds=round(info["model_load_seconds"], 1), limit=m.loaded.limit,
            commit=info.get("commit"), n_params=info.get("n_params"))
        if checks:  # before any tokenizer thread uses this model's tokenizer
            try:
                with ENC.MODEL_LOCK:  # the reference code calls the model outside the encoders' lock
                    rep, vec = _run_checks(m.loaded)
                base = _save_checks(store, m.loaded, ENC.encoder_version(m.spec, versions=versions), rep, vec)
                summary["checks"][m.spec.model] = rep["ok"]
                log("checks", model=m.spec.model, ok=rep["ok"], saved=base,
                    failed=[c["name"] for c in rep["checks"] if not c["ok"]], report=rep)
            except Exception as e:
                summary["checks"][m.spec.model] = False
                log("checks_error", model=m.spec.model, error=f"{type(e).__name__}: {e}",
                    traceback=traceback.format_exc())
        m.tok_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tok")
        fill(m)
        return True

    def has_work(m: _Model) -> bool:
        return not m.released and bool(m.prepared or m.next_i < len(m.items))

    def pick() -> _Model | None:
        """A loaded model with work left. Canary entries before others, and among those, one whose texts are already
        tokenized (so the GPU does not wait for a tokenizer while another model's entry is ready); run order breaks
        ties."""
        live = [m for m in models if has_work(m) and ready(m) and m.prepared]
        for want_canary in (True, False):
            group = [m for m in live if m.prepared[0][0].canary] if want_canary else live
            for m in group:
                if m.prepared[0][1].done():
                    return m
            if group:
                return group[0]
        return None

    for m in models:  # nothing to encode for this model (a resumed job): drop it as soon as possible
        if not m.items:
            release(m)
    try:
        while True:
            if wstate["consecutive_failures"] >= max_write_failures:
                raise RuntimeError(f"{wstate['consecutive_failures']} store writes in a row failed: stopping (is "
                                   f"{store} writable, with space left?)")
            pending = [m for m in models if has_work(m)]
            if not pending:
                break
            m = pick()
            if m is None:  # nothing loaded yet: wait for the next load to finish
                waiting = [x.load for x in pending if x.loaded is None and x.load is not None and not x.load.done()]
                if waiting:
                    wait(waiting, return_when=FIRST_COMPLETED)
                continue
            it, fut = m.prepared.pop(0)
            fill(m)
            try:
                texts, ids = fut.result()
                arr, stats = m.loaded.encode(texts, ids=ids)
                peak = None
                if str(device).startswith("cuda"):
                    import torch

                    peak = torch.cuda.max_memory_allocated(device) / 2**20
                info = m.loaded.info
                rec = {"spec": it.spec.settings(), "encoder_version": it.enc_version, "versions": versions,
                       "task": it.task, "role": it.role, "variant": it.variant, "runs": it.runs,
                       "n_texts": len(texts), "example_text": texts[0], "stats": stats, "device": str(device),
                       "gpu_name": gpu_name, "gpu_peak_allocated_mib": peak,
                       "gpu_peak_note": "process-wide: includes every model loaded at the time",
                       "n_params": info.get("n_params"),
                       "n_params_no_embed": info.get("n_params_no_embed"), "commit": info.get("commit"),
                       "limit": m.loaded.limit, "model_load_seconds": info.get("model_load_seconds"),
                       "model_load_concurrent": concurrent, "job": job, "host": host, "code_version": code,
                       "created": time.time()}
                w = writer.submit(embstore.put, store, it.spec, it.key, arr, rec)
                w.add_done_callback(lambda f, it=it: on_written(it, f))
                writes.append(w)
                summary["encoded"] += 1
                log("encoded", model=it.spec.model, task=it.task, role=it.role, variant=it.variant, n=len(texts),
                    tokens=stats["input_tokens"], seconds=round(stats["encode_seconds"], 2),
                    oom_splits=stats["oom_splits"])
            except Exception as e:
                summary["failed"].append({"model": it.spec.model, "task": it.task, "role": it.role,
                                          "error": f"{type(e).__name__}: {e}"})
                log("entry_failed", model=it.spec.model, task=it.task, role=it.role, variant=it.variant,
                    error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            if not m.prepared and m.next_i >= len(m.items):
                release(m)
    finally:
        for w in writes:
            try:
                w.result()
            except Exception:
                pass  # recorded by on_written
        writer.shutdown(wait=True)
        load_pool.shutdown(wait=False, cancel_futures=True)
        pre_pool.shutdown(wait=False, cancel_futures=True)
    summary["wall_seconds"] = time.time() - t_start
    log("finished", written=summary["done"], encoded=summary["encoded"], failed=len(summary["failed"]),
        checks=summary["checks"], wall_seconds=round(summary["wall_seconds"], 1))
    return summary


def _run_checks(ld: ENC.Loaded):
    from .embed_checks import run_checks

    return run_checks(ld)


# ---- the CPU preparation job -------------------------------------------------------------------------------------
def tokenize_report(runs: Sequence[str], tasks: Sequence[str], *, dtype: str = "bfloat16", device: str = "cpu",
                    loader: Callable[[ENC.EncoderSpec, str], ENC.Loaded] | None = None,
                    echo: Callable[[str], None] | None = print) -> dict[str, Any]:
    """Every text of every entry tokenized through the production path (one model loaded at a time): per model and
    variant the longest text against the limit actually applied, and token totals; the texts over the limit (which
    would fail their task), and each model's load time."""
    loader = loader or ENC.load
    ENC.import_all()
    specs, items = plan(runs, tasks, dtype=dtype)
    out: dict[str, Any] = {"models": {}, "over_limit": []}
    for s in specs:
        t0 = time.time()
        ld = loader(s, device)
        load_s = time.time() - t0
        per: dict[str, dict[str, Any]] = {}
        for it in (x for x in items if x.spec == s):
            texts = item_texts(it, dtype)
            lens = [len(x) for x in ld.tokenize(texts)]
            v = per.setdefault(it.variant, {"max_tokens": 0, "longest_task": None, "tokens": 0, "texts": 0,
                                            "tokens_by_role": {}})
            if max(lens) > v["max_tokens"]:
                v["max_tokens"], v["longest_task"] = max(lens), f"{it.task}/{it.role}"
            v["tokens"] += sum(lens)
            v["texts"] += len(lens)
            v["tokens_by_role"][it.role] = v["tokens_by_role"].get(it.role, 0) + sum(lens)
            over = [i for i, n in enumerate(lens) if n > ld.limit]
            if over:
                out["over_limit"].append({"model": s.model, "task": it.task, "role": it.role, "variant": it.variant,
                                          "n": len(over), "longest": max(lens), "limit": ld.limit})
        out["models"][s.model] = {"limit": ld.limit, "load_seconds": load_s, "commit": ld.info.get("commit"),
                                  "n_params": ld.info.get("n_params"),
                                  "n_params_no_embed": ld.info.get("n_params_no_embed"),
                                  "st_max_seq_length": ld.info.get("st_max_seq_length"),
                                  "padding_side": ld.info.get("padding_side"), "modules": ld.info.get("modules"),
                                  "variants": per, "tokens": sum(v["tokens"] for v in per.values())}
        if echo:
            echo(f"{s.model}: limit {ld.limit}, load {load_s:.0f}s, longest "
                 f"{ {k: v['max_tokens'] for k, v in per.items()} }, tokens {out['models'][s.model]['tokens']:,}")
        del ld
        import gc

        gc.collect()
    return out


def checks_report(runs: Sequence[str], out_dir: str, *, device: str = "cpu", dtype: str = "float32",
                  loader: Callable[[ENC.EncoderSpec, str], ENC.Loaded] | None = None, parallel_load: bool = True,
                  echo: Callable[[str], None] | None = print) -> dict[str, Any]:
    """Each model's checks at ``dtype`` on ``device`` (the CPU job: float32 references), report and vectors saved to
    ``out_dir`` the way the encode job saves them. Models load in parallel threads (after the imports in this thread),
    as in the encode job: a smoke test of that. Plus, for Qwen3-Embedding-0.6B, the cross-check of the
    sentence-transformers backend against the Qwen3 encoder."""
    import dataclasses

    import numpy as np

    loader = loader or ENC.load
    ENC.import_all()
    specs: list[ENC.EncoderSpec] = []
    for r in runs:
        s = dataclasses.replace(build_matcher(r, dtype).encoder_spec(), dtype=dtype)
        if s not in specs:
            specs.append(s)
    versions = ENC.library_versions()
    results: dict[str, Any] = {}
    pool = ThreadPoolExecutor(max_workers=len(specs) if parallel_load else 1, thread_name_prefix="load")
    futs = {s: pool.submit(loader, s, device) for s in specs}
    for s in specs:
        ld = None
        try:
            ld = futs[s].result()
            with ENC.MODEL_LOCK:
                rep, vec = _run_checks(ld)
            base = _save_checks(out_dir, ld, ENC.encoder_version(s, versions=versions), rep, vec)
            results[s.model] = {"ok": rep["ok"], "saved": base,
                                "failed": [c["name"] for c in rep["checks"] if not c["ok"]],
                                "n_params": ld.info.get("n_params"), "n_params_no_embed": ld.info.get("n_params_no_embed"),
                                "commit": ld.info.get("commit"), "limit": ld.limit}
            if s.backend == "qwen3" and s.model == "Qwen/Qwen3-Embedding-0.6B":
                st = loader(dataclasses.replace(s, backend="st"), device)
                a, b = vec["card_q"], st.encode([f"Instruct: Given a web search query, retrieve relevant passages "
                                                  f"that answer the query\nQuery:{x}" for x in
                                                  ("What is the capital of China?", "Explain gravity")])[0]
                cos = float(((a * b).sum(axis=1)).min())
                results["qwen3_st_vs_qwen3_encoder"] = {"ok": cos >= 0.999, "min_cosine": cos,
                                                        "max_abs_diff": float(np.abs(a - b).max())}
                del st
        except Exception as e:
            results[s.model] = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        futs[s] = None
        del ld
        import gc

        gc.collect()
        if echo:
            echo(f"{s.model}: {json.dumps({k: v for k, v in results[s.model].items() if k != 'traceback'})}")
    pool.shutdown(wait=True)
    if echo and "qwen3_st_vs_qwen3_encoder" in results:
        echo(f"Qwen3-0.6B, sentence-transformers backend vs Qwen3 encoder: {results['qwen3_st_vs_qwen3_encoder']}")
    return results


def compare_checks(a_dir: str, b_dir: str, *, tol: float = 0.01) -> dict[str, Any]:
    """Compare every model's saved check vectors in ``a_dir`` (e.g. the CPU job's float32) and ``b_dir`` (e.g. the
    store's ``_checks``, GPU bf16). Files are matched by model folder; each side should hold one vector file per
    model."""
    import glob

    import numpy as np

    from .embed_checks import compare_vectors

    out: dict[str, Any] = {}
    for d in sorted(glob.glob(os.path.join(a_dir, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        fa = sorted(glob.glob(os.path.join(d, "*.npz")), key=os.path.getmtime)
        fb = sorted(glob.glob(os.path.join(b_dir, name, "*.npz")), key=os.path.getmtime)
        if not fa or not fb:
            out[name] = {"ok": False, "error": f"{len(fa)} vector files in {d}, {len(fb)} in {b_dir}/{name}"}
            continue
        A, B = dict(np.load(fa[-1])), dict(np.load(fb[-1]))  # the newest on each side (a store may hold older ones)
        out[name] = {**compare_vectors(A, B, tol=tol), "a": fa[-1], "b": fb[-1],
                     "older_files_ignored": len(fa) + len(fb) - 2}
    return out


def main_embed(a) -> int:
    """``semjoin embed`` (cli.py)."""
    runs = read_runs(a.runs)
    tasks = autofj_bench.resolve_tasks(a.tasks)
    if a.check_only:
        deadline = time.time() + (a.wait or 0)
        while True:
            rep = check_store(a.store, runs, tasks, dtype=a.dtype, validate=not a.no_validate)
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {rep['n_complete']}/{rep['n_entries']} entries complete",
                  flush=True)
            if rep["complete"] or time.time() >= deadline:
                break
            time.sleep(a.poll)
        if a.report:
            _write_json(a.report, rep)
        if rep.get("oom_splits_per_model"):
            print("  out-of-memory batch splits per model:", rep["oom_splits_per_model"])
        for x in rep["incomplete"][:20]:
            print("  incomplete:", x["model"], x["task"], x["role"], x["state"][:200])
        return 0 if rep["complete"] else 1
    if a.tokenize_report:
        rep = tokenize_report(runs, tasks, dtype=a.dtype, device=a.device)
        _write_json(a.tokenize_report, rep)
        for x in rep["over_limit"]:
            print("  OVER LIMIT:", x)
        return 1 if rep["over_limit"] else 0
    if a.checks_dir:
        rep = checks_report(runs, a.checks_dir, device=a.device, dtype=a.dtype)
        _write_json(os.path.join(a.checks_dir, "checks_summary.json"), rep)
        return 0 if all(v.get("ok") for v in rep.values()) else 1
    if a.compare_checks:
        rep = compare_checks(a.compare_checks[0], a.compare_checks[1])
        print(json.dumps(rep, indent=1, default=str))
        return 0 if all(v.get("ok") for v in rep.values()) else 1
    if not str(a.device).startswith("cuda") and not a.allow_cpu:
        raise ValueError("semjoin embed encodes on a GPU (--device cuda); --allow-cpu only for tests")
    log_path = a.log or os.path.join(a.store, "_progress", f"{os.environ.get('SLURM_JOB_ID') or os.getpid()}.jsonl")
    summ = run_embed(runs, tasks, a.store, device=a.device, dtype=a.dtype, checks=not a.no_checks,
                     log_path=log_path, validate_existing=a.validate_existing, echo=lambda s: print(s, flush=True))
    if a.report:
        _write_json(a.report, summ)
    bad_checks = [k for k, v in summ["checks"].items() if not v]
    print(f"written {summ['done']}, already complete {summ['skipped_complete']}, failed {len(summ['failed'])}, "
          f"checks failed {bad_checks or 'none'}", flush=True)
    return 1 if summ["failed"] or bad_checks else 0


def read_runs(spec: Sequence[str]) -> list[str]:
    """Run names, separated by commas or whitespace; an argument starting with @ is a file of them (# comments; the
    job scripts put one model group per line)."""
    out: list[str] = []
    for s in spec:
        if s.startswith("@"):
            for line in open(s[1:]):
                out += line.split("#", 1)[0].replace(",", " ").split()
        else:
            out += s.replace(",", " ").split()
    seen: set[str] = set()
    return [r for r in out if not (r in seen or seen.add(r))]


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use: semjoin embed ...")
