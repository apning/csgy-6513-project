"""Embedding nearest neighbour (our first method): embed every source and target value with a Qwen3-Embedding model,
rank the targets of each source value by cosine similarity, and output the nearest one.

Text sent to the model (Qwen3-Embedding model card: queries get ``Instruct: {task}\\nQuery:{text}``, documents get
no instruction):
  * source value (the query):  ``Instruct: {instruction}\\nQuery:{body}``
  * target value (the document): ``{body}``
The instruction is the same in both variants; only ``body`` differs:
  * ``context=False``: body is the value itself;
  * ``entity_type_only=True`` (and ``context=False``): ``Entity type: {entity_type}\nValue: {value}`` on both
    sides (the context layout without the column samples; added 2026-12-03);
  * ``context=True``: body is the value with everything known about it, on BOTH sides::

        Entity type: {entity_type}
        Other values in this column: {v1}; {v2}; ...
        Values in the column it is matched with: {w1}; {w2}; ...
        Value: {value}

    The samples are drawn at random with a fixed seed, once per column, so every value of a column shares them; a
    value never appears among its own column's samples (the next sampled value takes its place). No labels are used.

Which matches are output (``rule``; all label-free, all decided before any results were seen):
  * ``top1`` (default): the nearest target of every source value, no cutoff. Every source keeps its ``k`` nearest
    targets, scored by cosine similarity.
  * ``ratio``: the ratio test: keep the nearest target only if its cosine distance (1 - cosine) is at most
    ``ratio_max`` (0.8, the ratio test's usual default, from image-feature matching; Lowe 2004) times that of the
    second nearest. Only the nearest target is kept, scored 1 - d1/d2, so the PR curve ranks by this ratio.
  * ``autofj``: AutoFJ's label-free threshold choice (autofj 0.0.6, single-column greedy algorithm) with our cosine
    distance as its only distance function: candidate thresholds are ``autofj_n_thresholds`` (50) evenly spaced
    between the smallest and largest nearest-target distance; a match at distance d <= threshold th gets the estimated
    precision 1 / (1 + other targets within 2*th of its target) (the reference column has no duplicates, so at most
    one of them is right); thresholds are added greedily by estimated TP/FP; the output is the last state whose
    average estimated precision is above ``autofj_precision_target`` (0.9), stopping once it falls below the target
    minus 0.05. Candidates and scores as in ``top1``; the nearest target is the same as in ``top1``.
    Distances: AutoFJ compares a match's distance with distances between reference values, which needs both measured
    the same way. Query-side texts carry the instruction and reference values do not, which makes every
    source-to-target distance 3-4x larger than target-to-target distances (canary, 2026-12-03: even
    '2011 Aegon Championships' -> '2011 AEGON Championships' is 0.32 apart, while that target's nearest other target is
    0.02 away), so no match ever reaches the target precision. So for this rule each source value is embedded a second
    time exactly as a reference value would be (no instruction; with context, the reference column's context block),
    and both the match distances and the target-target distances are between reference-form embeddings.
With a single target the ratio test does not apply: the match is not selected (ratio recorded as None, score 0).
The AutoFJ estimate counts every target within 2*th exactly (all target-target distances of the matched targets),
as AutoFJ does. The evidence of each nearest candidate records ``margin`` (cosine of the nearest minus the second
nearest), ``ratio`` (d1/d2), and ``nbr_dists`` (distances from the nearest target to its ``n_nbr`` closest other
targets; for reading only).

The encoder follows the model card: left padding, the hidden state of the last token (the tokenizer appends
``<|endoftext|>``; checked), L2-normalized. Inputs are never cut: a text longer than ``max_length`` tokens fails the
task. Batches hold up to ``max_batch_tokens`` padded tokens (texts sorted by length); a batch that runs out of GPU
memory is split in half and retried (counted in the stats), which does not change the results.

Reuse: embeddings depend only on the model, its precision and the exact texts, so the three rules of one model and
variant share them. Within one process (``semjoin run --method a --method b ...``), the embeddings of a task are kept
after a run computes them, and a later run with the same model, precision and texts reuses them instead of encoding
again. Its cost record then says so (``method.embeddings_reused``) and carries the seconds of the original encoding
(``method.reused_encode_seconds``). Likewise a run whose model an earlier run in the process loaded records that
load (``method.model_first_load_seconds``, with ``local_model_load_seconds`` 0 in all its tasks). semjoin.cost adds
both back for the standalone cost, so every run's standalone cost includes one model load and its full encoding; its
own times are not compute times. The cache holds at most ``SEMJOIN_EMBED_CACHE_GB`` (default 24) GB, oldest dropped
first.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ..types import Match, MatchResult, ValueMatcher

INSTRUCTION = "Given a value from a table column, retrieve the value from another column that refers to the same entity"


def query_text(instruction: str, body: str) -> str:
    """The model card's query format (newline between the parts, no space after ``Query:``)."""
    return f"Instruct: {instruction}\nQuery:{body}"


def column_samples(values: Sequence[str], n: int, seed: int, key: str) -> list[str]:
    """``n + 1`` values drawn at random (seeded by ``seed`` and ``key``), in drawn order; callers take the first ``n``
    that are not the value being embedded. Fewer when the column is smaller."""
    if n <= 0 or not values:
        return []
    rng = random.Random(f"{seed}:{key}")
    return [values[i] for i in rng.sample(range(len(values)), min(len(values), n + 1))]


def context_body(value: str, entity_type: str | None, own: Sequence[str], other: Sequence[str], n_own: int,
                 n_other: int) -> str:
    own_s = [v for v in own if v != value][:n_own]
    lines = []
    if entity_type:
        lines.append(f"Entity type: {entity_type}")
    if own_s:
        lines.append("Other values in this column: " + "; ".join(own_s))
    if other and n_other > 0:
        lines.append("Values in the column it is matched with: " + "; ".join(list(other)[:n_other]))
    lines.append(f"Value: {value}")
    return "\n".join(lines)


def source_as_reference_texts(source: Sequence[str], *, context: bool, entity_type: str | None,
                              samples: dict[str, Any], n_own: int, n_other: int) -> list[str]:
    """Each source value written exactly as a reference (target) value is written: no instruction; with context, the
    reference column's context block (its own samples first, then the source column's)."""
    if not context:
        return list(source)
    t_samp, s_samp = samples["target_samples"], samples["source_samples"]
    return [context_body(s, entity_type, t_samp, s_samp, n_own, n_other) for s in source]


def build_texts(source: Sequence[str], target: Sequence[str], *, context: bool, instruction: str,
                entity_type: str | None, n_own: int, n_other: int, seed: int,
                task_key: str) -> tuple[list[str], list[str], dict[str, Any]]:
    """(source texts, target texts, the samples used)."""
    if not context:
        return [query_text(instruction, s) for s in source], list(target), {}
    s_samp = column_samples(source, max(n_own, n_other), seed, f"{task_key}:source")
    t_samp = column_samples(target, max(n_own, n_other), seed, f"{task_key}:target")
    src = [query_text(instruction, context_body(s, entity_type, s_samp, t_samp, n_own, n_other)) for s in source]
    tgt = [context_body(t, entity_type, t_samp, s_samp, n_own, n_other) for t in target]
    return src, tgt, {"source_samples": s_samp, "target_samples": t_samp}


# ---- encoder -------------------------------------------------------------------------------------------------
_MODELS: dict[tuple[str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()
_ENC_LOCKS: dict[str, threading.Lock] = {}  # one encoding at a time per device (tasks may run in threads)


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model: str, device: str, dtype: str):
    """(tokenizer, model, n_params, load_seconds, first_load_seconds); loaded once per process: load_seconds is 0
    after the first call, first_load_seconds is always what that first load took."""
    key = (model, device, dtype)
    with _MODEL_LOCK:  # imports inside the lock: transformers' lazy imports are not thread-safe
        import torch
        from transformers import AutoModel, AutoTokenizer

        if key in _MODELS:
            tok, mdl, n, first = _MODELS[key]
            return tok, mdl, n, 0.0, first
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        import transformers

        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dkw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # renamed in transformers 4.56
        mdl = AutoModel.from_pretrained(model, **{dkw: getattr(torch, dtype)}).to(device).eval()
        n = sum(p.numel() for p in mdl.parameters())
        first = time.time() - t0
        _MODELS[key] = (tok, mdl, n, first)
        _ENC_LOCKS.setdefault(device, threading.Lock())
        return tok, mdl, n, first, first


def run_batches(ids: list[list[int]], *, pad_id: int, device: str, forward: Callable[[Any, Any], Any],
                max_batch_tokens: int, max_batch_size: int):
    """Run ``forward(input_ids, attention_mask) -> (batch, d) tensor`` over token-id lists in left-padded batches
    (longest first, up to ``max_batch_tokens`` padded tokens), under the device's lock. A batch that runs out of GPU
    memory is split in half and retried, which does not change the results. Returns (float32 numpy array in the
    input order, stats). Shared by the embedding encoder and the Qwen3 reranker."""
    import numpy as np
    import torch

    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = None
    n_batches = padded = n_oom = 0
    lock = _ENC_LOCKS.setdefault(device, threading.Lock())
    tw = time.time()
    with lock, torch.inference_mode():
        t0 = time.time()
        b = 0
        cap = max_batch_size  # lowered for the rest of the call after an out-of-memory split
        while b < len(order):
            L = len(ids[order[b]])  # longest first, so the first item sets the padded length
            n = max(1, min(cap, max_batch_tokens // max(L, 1), len(order) - b))
            idx = order[b:b + n]
            inp = torch.full((len(idx), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                x = ids[i]
                inp[r, L - len(x):] = torch.tensor(x)
                att[r, L - len(x):] = 1
            try:
                h = forward(inp.to(device), att.to(device))
            except getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError):
                if n == 1:
                    raise
                n_oom += 1
                cap = max(1, n // 2)
                del inp, att
                torch.cuda.empty_cache()
                continue
            e = h.float().cpu().numpy()
            if out is None:
                out = np.zeros((len(ids), e.shape[1]), dtype=np.float32)
            out[idx] = e
            padded += L * len(idx)
            n_batches += 1
            b += n
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        secs = time.time() - t0
    stats = {"n_texts": len(ids), "input_tokens": sum(len(x) for x in ids), "padded_tokens": padded,
             "max_input_tokens": max((len(x) for x in ids), default=0), "n_batches": n_batches,
             "encode_seconds": secs, "lock_wait_seconds": t0 - tw, "oom_splits": n_oom}
    return out, stats


def encode(tok, mdl, texts: Sequence[str], *, device: str, max_length: int, max_batch_tokens: int,
           max_batch_size: int):
    """L2-normalized last-token embeddings (float32 numpy, one row per text) and stats."""
    import torch

    if not texts:
        raise ValueError("nothing to encode")
    end_id = tok.convert_tokens_to_ids("<|endoftext|>")
    ids = tok(list(texts), add_special_tokens=True)["input_ids"]
    for i, x in enumerate(ids):
        if not x or x[-1] != end_id:  # the card's tokenizer appends it; add it if a tokenizer version does not
            ids[i] = list(x) + [end_id]
    too_long = [i for i, x in enumerate(ids) if len(x) > max_length]
    if too_long:
        raise ValueError(f"{len(too_long)} texts longer than max_length={max_length} tokens (e.g. "
                         f"{len(ids[too_long[0]])} tokens); inputs are never cut: raise max_length")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id

    def forward(inp, att):
        h = mdl(input_ids=inp, attention_mask=att).last_hidden_state[:, -1]
        return torch.nn.functional.normalize(h.float(), p=2, dim=1)

    return run_batches(ids, pad_id=pad_id, device=device, forward=forward, max_batch_tokens=max_batch_tokens,
                       max_batch_size=max_batch_size)


# ---- reuse of embeddings within a process --------------------------------------------------------------------
_CACHE: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _texts_key(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def cache_get(key: tuple) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        return _CACHE.get(key)


def cache_put(key: tuple, entry: dict[str, Any]) -> None:
    limit = float(os.environ.get("SEMJOIN_EMBED_CACHE_GB", "24")) * 1e9
    size = entry["S"].nbytes + entry["T"].nbytes
    if size > limit:
        return
    with _CACHE_LOCK:
        _CACHE[key] = entry
        total = sum(e["S"].nbytes + e["T"].nbytes for e in _CACHE.values())
        while total > limit and len(_CACHE) > 1:
            _, old = _CACHE.popitem(last=False)
            total -= old["S"].nbytes + old["T"].nbytes


def cache_clear() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


# ---- matching ------------------------------------------------------------------------------------------------
def nearest(S, T, k: int, n_nbr: int):
    """For each source row: its ``k`` nearest targets [(index, cosine)], best first; the distances from its nearest
    target to that target's ``n_nbr`` closest other targets (sorted list, for the evidence); and the distances to ALL
    other targets (sorted numpy array, shared by sources with the same nearest target; for AutoFJ's exact counts).
    S, T: L2-normalized float32 numpy arrays."""
    import numpy as np

    sims = S @ T.T  # (n_s, n_t)
    k_ = min(k, T.shape[0])
    part = np.argpartition(-sims, k_ - 1, axis=1)[:, :k_] if k_ < T.shape[0] else np.tile(np.arange(T.shape[0]),
                                                                                      (S.shape[0], 1))
    tops: list[list[tuple[int, float]]] = []
    for r in range(S.shape[0]):
        cand = sorted(((int(j), float(sims[r, j])) for j in part[r]), key=lambda x: (-x[1], x[0]))
        tops.append(cand[:k_])
    best = sorted({t[0][0] for t in tops})
    full: dict[int, Any] = {}
    if best and T.shape[0] > 1:
        tt = T[best] @ T.T  # (n_best, n_t)
        for row, j in enumerate(best):
            d = 1.0 - tt[row].astype(np.float64)
            full[j] = np.sort(np.delete(d, j))  # the target itself is not its own neighbour
    empty = np.zeros(0)
    fulls = [full.get(t[0][0], empty) for t in tops]
    return tops, [[float(x) for x in f[:max(n_nbr, 0)]] for f in fulls], fulls


def est_precision(dist: float, nbr_dists: Sequence[float]) -> float:
    """AutoFJ's label-free precision estimate of a match at distance ``dist``: 1 / (1 + other targets within 2*dist of
    the matched target). ``nbr_dists``: the matched target's distances to the other targets, sorted (all of them, or
    at least all within 2*dist)."""
    import numpy as np

    return 1.0 / (1 + int(np.searchsorted(np.asarray(nbr_dists, dtype=float), 2 * dist, side="right")))


def autofj_select(dists: Sequence[float], nbrs: Sequence[Sequence[float]], *, target: float = 0.9,
                  patience: float = 0.05, n_thresholds: int = 50) -> tuple[set[int], dict[str, Any]]:
    """AutoFJ's greedy threshold choice (autofj 0.0.6 ``AutoFJGreedyAlgorithm``, one join function) on the nearest-target
    distances ``dists`` (one per source) and each nearest target's distances to the other targets ``nbrs`` (sorted; all
of them, or at least all within 2 x the largest distance, so counts are exact). Returns the selected
    source indices and what was chosen. Mirrors the original: candidate thresholds scaled to [min, max] of the
    distances; per threshold, each source with d <= th gets precision 1 / (1 + neighbours within 2*th); each round adds
    the threshold with the best estimated TP/FP (one that joins new sources); the joins are kept whenever the average
    estimated precision is above the target; the search stops once it falls below target - patience."""
    import numpy as np

    if not len(dists):
        return set(), {"threshold": None, "est_precision": None, "rounds": 0}
    lo, hi = float(min(dists)), float(max(dists))
    ths = sorted(set((np.linspace(0, 1, n_thresholds) * (hi - lo) + lo).tolist()))
    arrs: dict[int, Any] = {}  # one array per distinct neighbour list (sources sharing a target share it)
    nb = [arrs.setdefault(id(x), np.asarray(x, dtype=float)) for x in nbrs]
    prec = {th: {r: 1.0 / (1 + int(np.searchsorted(nb[r], 2 * th, side="right"))) for r, d in enumerate(dists)
                 if d <= th} for th in ths}
    local: dict[int, float] = {}  # source -> best precision so far (its target never changes: one join function)
    tp, n_joins = 0.0, 0
    chosen: list[float] = []
    selected: set[int] | None = None
    best_th = best_prec = None
    rounds = 0
    while True:
        best = None
        for th in ths:
            t_, n_ = tp, n_joins
            for r, p in prec[th].items():
                if r in local:
                    t_ += max(local[r], p) - local[r]
                else:
                    t_ += p
                    n_ += 1
            if n_ == n_joins:
                continue  # profit -inf: joins nothing new
            profit = t_ / ((n_ - t_) + 1e-9)
            if best is None or profit > best[0]:
                best = (profit, th, t_ / (n_ + 1e-9))
        if best is None:
            break
        _, th, avg = best
        rounds += 1
        chosen.append(th)
        for r, p in prec[th].items():
            if r in local:
                if p > local[r]:
                    tp += p - local[r]
                    local[r] = p
            else:
                local[r] = p
                tp += p
                n_joins += 1
        if avg > target:
            selected, best_th, best_prec = set(local), max(chosen), avg
        if avg < target - patience:
            break
    return selected or set(), {"threshold": best_th, "est_precision": best_prec, "rounds": rounds,
                               "n_selected": len(selected or ())}


class EmbedNNMatcher(ValueMatcher):
    """Qwen3-Embedding nearest neighbour; see the module docstring."""

    name = "embed_nn"
    fingerprint_env = ()  # see ValueMatcher.fingerprint_env (no LLM calls; the model is a setting)

    @dataclass
    class Config:
        model: str = "Qwen/Qwen3-Embedding-0.6B"
        context: bool = False             # True: entity type + column samples on both sides
        entity_type_only: bool = False    # entity type, no column samples, on both sides (when context is False)
        instruction: str = INSTRUCTION    # the same in both variants
        n_own_samples: int = 10           # samples from the value's own column (context only)
        n_other_samples: int = 10         # samples from the other column (context only)
        seed: int = 0
        rule: str = "top1"                # which matches are output: top1 | ratio | autofj (module docstring)
        ratio_max: float = 0.8            # ratio rule: keep if d1 <= ratio_max * d2
        autofj_precision_target: float = 0.9
        autofj_patience: float = 0.05
        autofj_n_thresholds: int = 50
        k: int = 5                        # candidates kept per source value (top1, autofj)
        n_nbr: int = 10                   # neighbour distances shown in the evidence (counts use all targets)
        device: str = "auto"              # auto = cuda > mps > cpu
        dtype: str = "auto"               # auto = bfloat16 on cuda, float32 elsewhere
        max_length: int = 8192            # longer inputs fail the task (never cut)
        max_batch_tokens: int = 131072    # padded tokens per batch (the real limit; OOM splits the batch)
        max_batch_size: int = 16384       # texts per batch: only binds for very short texts

    def __init__(self, config: "EmbedNNMatcher.Config | None" = None, *,
                 encoder: Callable[[list[str]], Any] | None = None):
        super().__init__(config or self.Config())
        if self.config.rule not in ("top1", "ratio", "autofj"):
            raise ValueError(f"rule must be top1, ratio or autofj, got {self.config.rule!r}")
        self._encoder = encoder  # tests: texts -> L2-normalized float32 array; bypasses the model

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        c = self.config
        t0 = time.time()
        ctx = context or {}
        if not source or not target:  # nothing to match: an empty result, as the other methods return
            return MatchResult([], {"model": c.model, "context": c.context, "rule": c.rule, "n_sources": len(source),
                                    "n_targets": len(target), "warnings": ["empty source or target column"]})
        # entity type only = the context layout with no column samples ("Entity type: ...\nValue: ..."), both sides
        use_ctx = c.context or c.entity_type_only
        n_own, n_other = (c.n_own_samples, c.n_other_samples) if c.context else (0, 0)
        src_t, tgt_t, samples = build_texts(source, target, context=use_ctx, instruction=c.instruction,
                                            entity_type=ctx.get("entity_type"), n_own=n_own, n_other=n_other,
                                            seed=c.seed, task_key=str(ctx.get("task") or ""))
        meta: dict[str, Any] = {"model": c.model, "context": c.context, "entity_type_only": c.entity_type_only,
                                "instruction": c.instruction,
                                "example_source_text": src_t[0] if src_t else None,
                                "example_target_text": tgt_t[0] if tgt_t else None, **samples}
        if self._encoder is not None:
            S, T = self._encoder(src_t), self._encoder(tgt_t)
        else:
            import torch

            device = pick_device(c.device)
            dtype = c.dtype if c.dtype != "auto" else ("bfloat16" if device.startswith("cuda") else "float32")
            kw = dict(device=device, max_length=c.max_length, max_batch_tokens=c.max_batch_tokens,
                      max_batch_size=c.max_batch_size)
            key = (c.model, dtype, _texts_key(src_t), _texts_key(tgt_t))
            hit = cache_get(key)
            if hit is not None:  # the same model, precision and texts were encoded by an earlier run in this process
                S, T = hit["S"], hit["T"]
                meta.update(device=device, dtype=dtype, load_seconds=0.0, encode_source=hit["ss"],
                            encode_target=hit["ts"], embeddings_reused_from=hit["origin"])
                meta["cost"] = {**hit["cost"], "embeddings_reused": True, "reused_from": hit["origin"],
                                "reused_encode_seconds": hit["cost"]["local_model_seconds"],
                                "local_model_load_seconds": 0.0,
                                "note": "embeddings computed by an earlier run in this process (reused_from); the "
                                        "local_model_* numbers are that computation's, this run's own times are "
                                        "not compute times"}
            else:
                tok, mdl, n_params, load_s, first_load = load_model(c.model, device, dtype)
                S, ss = encode(tok, mdl, src_t, **kw)
                T, ts = encode(tok, mdl, tgt_t, **kw)
                tokens = ss["input_tokens"] + ts["input_tokens"]
                gpu_peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.startswith("cuda") else None
                meta.update(device=device, dtype=dtype, load_seconds=load_s, encode_source=ss, encode_target=ts)
                meta["cost"] = {"local_model": c.model, "local_model_params": n_params,
                                "local_model_flops": 2 * n_params * tokens,  # forward pass only, padding excluded
                                "local_model_input_tokens": tokens,
                                "local_model_padded_tokens": ss["padded_tokens"] + ts["padded_tokens"],
                                "local_model_seconds": ss["encode_seconds"] + ts["encode_seconds"],
                                "local_model_load_seconds": load_s, "model_first_load_seconds": first_load,
                                "device": device, "dtype": dtype,
                                "gpu_peak_allocated_mib_device_process": gpu_peak,
                                "note": "local_model_load_seconds is paid by the first task in each process only; "
                                        "model_first_load_seconds is that load, recorded by every task"}
                origin = {"rule": c.rule, "task": ctx.get("task"), "model": c.model, "context": c.context}
                cache_put(key, {"S": S, "T": T, "ss": ss, "ts": ts, "cost": dict(meta["cost"]), "origin": origin})
        S_ref = None
        if c.rule == "autofj":  # the source values once more, written as reference values (module docstring)
            ref_t = source_as_reference_texts(source, context=use_ctx, entity_type=ctx.get("entity_type"),
                                              samples=samples, n_own=n_own, n_other=n_other)
            meta["example_source_as_reference_text"] = ref_t[0]
            if self._encoder is not None:
                S_ref = self._encoder(ref_t)
            else:
                tok, mdl, n_params, _, _ = load_model(c.model, device, dtype)
                S_ref, rs = encode(tok, mdl, ref_t, **kw)
                meta["encode_source_as_reference"] = rs
                co = meta["cost"]
                co["local_model_flops"] += 2 * n_params * rs["input_tokens"]
                co["local_model_input_tokens"] += rs["input_tokens"]
                co["local_model_padded_tokens"] += rs["padded_tokens"]
                co["local_model_seconds"] += rs["encode_seconds"]
                co["autofj_source_as_reference_seconds"] = rs["encode_seconds"]
                co["autofj_source_as_reference_tokens"] = rs["input_tokens"]
        tm = time.time()
        tops, nbrs, nbrs_all = nearest(S, T, max(c.k, 2), c.n_nbr)  # the second nearest is needed for the ratio
        d1 = [1.0 - cand[0][1] for cand in tops]
        # d1/d2; None when there is no second target (the test does not apply); 1.0 when d2 is 0 (not distinct)
        ratio = [(d1[i] / (1.0 - cand[1][1]) if 1.0 - cand[1][1] > 0 else 1.0) if len(cand) > 1 else None
                 for i, cand in enumerate(tops)]
        d_ref = None
        if c.rule == "autofj":
            import numpy as np

            best_j = [cand[0][0] for cand in tops]
            d_ref = (1.0 - (S_ref * T[best_j]).sum(axis=1).astype(np.float64)).tolist()
            keep, info = autofj_select(d_ref, nbrs_all, target=c.autofj_precision_target, patience=c.autofj_patience,
                                       n_thresholds=c.autofj_n_thresholds)
            meta["autofj"] = {**info, "distance": "source value embedded as a reference value (no instruction; "
                                                  "reference-column context) to its nearest target"}
        elif c.rule == "ratio":
            keep = {i for i, x in enumerate(ratio) if x is not None and x <= c.ratio_max}
        else:
            keep = set(range(len(tops)))
        ms: list[Match] = []
        for i, (s, cand, nb) in enumerate(zip(source, tops, nbrs)):
            for rank, (j, sim) in enumerate(cand[:1] if c.rule == "ratio" else cand[:c.k]):
                ev: dict[str, Any] = {"rank": rank}
                if rank == 0:
                    ev.update(cosine=sim, margin=sim - cand[1][1] if len(cand) > 1 else None, ratio=ratio[i],
                              nbr_dists=[round(x, 5) for x in nb])
                    if d_ref is not None:
                        ev["ref_form_distance"] = round(d_ref[i], 5)
                score = (1.0 - ratio[i] if ratio[i] is not None else 0.0) if c.rule == "ratio" else sim
                ms.append(Match(s, target[j], score, rank == 0 and i in keep, ev))
        meta.update(n_sources=len(source), n_targets=len(target), rule=c.rule, n_selected=len(keep), k=c.k,
                    match_seconds=time.time() - tm, wall_time_s=time.time() - t0)
        if any(math.isnan(m.score) for m in ms):
            raise ValueError("NaN similarity: the embeddings are broken")
        return MatchResult(ms, meta)
