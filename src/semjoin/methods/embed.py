"""Embedding nearest neighbour (our first method): embed every source and target value with an embedding model,
rank the targets of each source value by cosine similarity, and output the nearest one.

Text sent to the model: the source value is the query, the target value the document, each written with the model
family's own format (``query_format`` / ``doc_format``, set per family in the registry; ``{instruction}`` and
``{body}`` are filled in):
  * Qwen3-Embedding (default): query ``Instruct: {instruction}\nQuery:{body}``, document ``{body}`` (model card);
  * Harrier-OSS-v1: query ``Instruct: {instruction}\nQuery: {body}`` (a space after ``Query:``), document ``{body}``;
  * EmbeddingGemma 2: query ``task: search result | query: {body}``, document ``title: none | text: {body}``; or the
    symmetric ``task: sentence similarity | query: {body}`` on both sides;
  * Nomic / LightOn ModernBERT embedders: ``search_query: {body}`` / ``search_document: {body}``;
  * gte-modernbert-base: ``{body}`` on both sides.
The instruction is the same in every variant; only ``body`` differs:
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

The encoders (backend ``qwen3`` or ``st`` = sentence-transformers) live in semjoin.encoders. Embeddings come from the
model in this process, or, with ``store_only``, from an embedding store written earlier by ``semjoin embed`` on a GPU
(semjoin.embstore; the run then never encodes, and its cost record carries the stored encoding's GPU time).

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
    the same way. Query-side texts carry the instruction (or query prefix) and reference values do not, which makes every
    source-to-target distance 3-4x larger than target-to-target distances (canary, 2026-12-03: even
    '2011 Aegon Championships' -> '2011 AEGON Championships' is 0.32 apart, while that target's nearest other target is
    0.02 away), so no match ever reaches the target precision. So for this rule each source value is embedded a second
    time exactly as a reference value would be (the document format; with context, the reference column's context block),
    and both the match distances and the target-target distances are between reference-form embeddings.
With a single target the ratio test does not apply: the match is not selected (ratio recorded as None, score 0).
The AutoFJ estimate counts every target within 2*th exactly (all target-target distances of the matched targets),
as AutoFJ does. The evidence of each nearest candidate records ``margin`` (cosine of the nearest minus the second
nearest), ``ratio`` (d1/d2), and ``nbr_dists`` (distances from the nearest target to its ``n_nbr`` closest other
targets; for reading only).

The Qwen3 encoder follows the model card: left padding, the hidden state of the last token (the tokenizer appends
``<|endoftext|>``; checked), L2-normalized; the sentence-transformers encoder runs the card's own pipeline and
normalizes again (semjoin.encoders). Inputs are never cut: a text longer than ``max_length`` tokens fails the task.
Batches hold up to ``max_batch_tokens`` padded tokens (texts sorted by length); a batch that runs out of GPU memory is
split in half and retried (counted in the stats), which does not change the results.

Reuse: embeddings depend only on the encoder (backend, model, revision, precision) and the exact texts, so the three rules of one model and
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

from .. import embstore
from .. import encoders as ENC
from ..types import Match, MatchResult, ValueMatcher

INSTRUCTION = "Given a value from a table column, retrieve the value from another column that refers to the same entity"


QWEN3_QUERY_FORMAT = "Instruct: {instruction}\nQuery:{body}"


def format_text(fmt: str, instruction: str, body: str) -> str:
    """``fmt`` with ``{instruction}`` and then ``{body}`` filled in (plain replacement: values may contain braces)."""
    f = fmt.replace("{instruction}", instruction)
    if f.count("{body}") != 1:
        raise ValueError(f"a text format needs exactly one {{body}}: {fmt!r}")
    head, tail = f.split("{body}")
    return head + body + tail


def query_text(instruction: str, body: str) -> str:
    """The Qwen3-Embedding model card's query format (newline between the parts, no space after ``Query:``)."""
    return format_text(QWEN3_QUERY_FORMAT, instruction, body)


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
                              samples: dict[str, Any], n_own: int, n_other: int, doc_format: str = "{body}",
                              instruction: str = "") -> list[str]:
    """Each source value written exactly as a reference (target) value is written: the document format; with
    context, the reference column's context block (its own samples first, then the source column's)."""
    if not context:
        return [format_text(doc_format, instruction, s) for s in source]
    t_samp, s_samp = samples["target_samples"], samples["source_samples"]
    return [format_text(doc_format, instruction, context_body(s, entity_type, t_samp, s_samp, n_own, n_other))
            for s in source]


def build_texts(source: Sequence[str], target: Sequence[str], *, context: bool, instruction: str,
                entity_type: str | None, n_own: int, n_other: int, seed: int, task_key: str,
                query_format: str = QWEN3_QUERY_FORMAT,
                doc_format: str = "{body}") -> tuple[list[str], list[str], dict[str, Any]]:
    """(source texts, target texts, the samples used)."""
    q = lambda body: format_text(query_format, instruction, body)  # noqa: E731
    d = lambda body: format_text(doc_format, instruction, body)  # noqa: E731
    if not context:
        return [q(s) for s in source], [d(t) for t in target], {}
    s_samp = column_samples(source, max(n_own, n_other), seed, f"{task_key}:source")
    t_samp = column_samples(target, max(n_own, n_other), seed, f"{task_key}:target")
    src = [q(context_body(s, entity_type, s_samp, t_samp, n_own, n_other)) for s in source]
    tgt = [d(context_body(t, entity_type, t_samp, s_samp, n_own, n_other)) for t in target]
    return src, tgt, {"source_samples": s_samp, "target_samples": t_samp}


# ---- encoder (semjoin.encoders; these wrappers keep one model per process and are what tests replace) ----------
_MODELS: dict[tuple, Any] = {}
_MODEL_LOCK = threading.Lock()
_ENC_LOCKS = ENC._ENC_LOCKS
pick_device = ENC.pick_device
run_batches = ENC.run_batches  # also used by the Qwen3 reranker


def load_model(model: str, device: str, dtype: str, revision: str | None = None):
    """Qwen3 backend: (tokenizer, model, n_params, load_seconds, first_load_seconds); loaded once per process:
    load_seconds is 0 after the first call, first_load_seconds is always what that first load took."""
    key = ("qwen3", model, revision, device, dtype)
    with _MODEL_LOCK:  # loads inside the lock: transformers' lazy imports are not thread-safe
        if key in _MODELS:
            tok, mdl, info = _MODELS[key]
            return tok, mdl, info["n_params"], 0.0, info["load_seconds"]
        tok, mdl, info = ENC.qwen3_load(model, device, dtype, revision)
        _MODELS[key] = (tok, mdl, info)
        _ENC_LOCKS.setdefault(device, threading.Lock())
        return tok, mdl, info["n_params"], info["load_seconds"], info["load_seconds"]


def model_info(model: str, device: str, dtype: str, revision: str | None = None, backend: str = "qwen3") -> dict:
    """The load info of a model this process loaded (n_params_no_embed, commit, ...); {} if unknown."""
    v = _MODELS.get((backend, model, revision, device, dtype))
    return dict(v[-1]) if v else {}


def load_st(spec: "ENC.EncoderSpec", device: str):
    """sentence-transformers backend: (Loaded, load_seconds, first_load_seconds), once per process."""
    key = ("st", spec.model, spec.revision, device, spec.dtype, spec.config_kwargs)
    with _MODEL_LOCK:
        if key in _MODELS:
            ld = _MODELS[key][0]
            return ld, 0.0, ld.info["load_seconds"]
        ld = ENC.load(spec, device)
        _MODELS[key] = (ld, ld.info)
        _MODELS[("st", spec.model, spec.revision, device, spec.dtype)] = (ld, ld.info)
        _ENC_LOCKS.setdefault(device, threading.Lock())
        return ld, ld.info["load_seconds"], ld.info["load_seconds"]


def encode(tok, mdl, texts: Sequence[str], *, device: str, max_length: int, max_batch_tokens: int,
           max_batch_size: int):
    """Qwen3 backend: L2-normalized last-token embeddings (float32 numpy, one row per text) and stats."""
    return ENC.qwen3_encode(tok, mdl, texts, device=device, max_length=max_length, max_batch_tokens=max_batch_tokens,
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
    """Embedding nearest neighbour (Qwen3-Embedding and other families); see the module docstring."""

    name = "embed_nn"
    fingerprint_env = ()  # see ValueMatcher.fingerprint_env (no LLM calls; the model is a setting)

    @dataclass
    class Config:
        model: str = "Qwen/Qwen3-Embedding-0.6B"
        backend: str = "qwen3"            # qwen3 | st (sentence-transformers: the model card's own pipeline)
        revision: str | None = None       # Hugging Face commit (pinned in the registry for the newer families)
        query_format: str = QWEN3_QUERY_FORMAT  # source values; {instruction} and {body} filled in
        doc_format: str = "{body}"        # target values, and the AutoFJ rule's reference-form source values
        st_config_kwargs: dict | None = None  # st: model config overrides (EmbeddingGemma 2: text encoder only)
        context: bool = False             # True: entity type + column samples on both sides
        entity_type_only: bool = False    # entity type, no column samples, on both sides (when context is False)
        instruction: str = INSTRUCTION    # the same in every variant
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
        dtype: str = "auto"               # auto = bfloat16 on cuda, float32 elsewhere; explicit with a store
        max_length: int = 8192            # longer inputs fail the task (never cut); st: also <= the model's own
        max_batch_tokens: int = 131072    # padded tokens per batch (the real limit; OOM splits the batch)
        max_batch_size: int = 16384       # texts per batch: only binds for very short texts
        store: str | None = None          # embedding store (semjoin.embstore): read every embedding from it, never encode

    def __init__(self, config: "EmbedNNMatcher.Config | None" = None, *,
                 encoder: Callable[[list[str]], Any] | None = None):
        super().__init__(config or self.Config())
        c = self.config
        if c.rule not in ("top1", "ratio", "autofj"):
            raise ValueError(f"rule must be top1, ratio or autofj, got {c.rule!r}")
        if c.backend not in ("qwen3", "st"):
            raise ValueError(f"backend must be qwen3 or st, got {c.backend!r}")
        format_text(c.query_format, "", "")  # one {body} each, or fail now
        format_text(c.doc_format, "", "")
        if c.store and c.dtype == "auto":
            raise ValueError("with a store, set dtype explicitly (e.g. bfloat16): 'auto' depends on the machine, and "
                             "a CPU job would look up float32 entries")
        self._encoder = encoder  # tests: texts -> L2-normalized float32 array; bypasses the model

    # ---- what gets encoded (shared with `semjoin embed`, so the two can never build different texts) -----------
    def encoder_spec(self, dtype: str | None = None) -> ENC.EncoderSpec:
        c = self.config
        return ENC.EncoderSpec(backend=c.backend, model=c.model, revision=c.revision, dtype=dtype or c.dtype,
                               max_length=c.max_length,
                               config_kwargs=tuple(sorted((c.st_config_kwargs or {}).items())),
                               max_batch_tokens=c.max_batch_tokens, max_batch_size=c.max_batch_size)

    def plan_texts(self, source: Sequence[str], target: Sequence[str], context: dict | None) -> dict[str, Any]:
        """The texts this run embeds: source (queries), target (documents) and, for the AutoFJ rule, the source values
        written as reference values (source_ref); plus the column samples used."""
        c = self.config
        ctx = context or {}
        # entity type only = the context layout with no column samples ("Entity type: ...\nValue: ..."), both sides
        use_ctx = c.context or c.entity_type_only
        n_own, n_other = (c.n_own_samples, c.n_other_samples) if c.context else (0, 0)
        src_t, tgt_t, samples = build_texts(source, target, context=use_ctx, instruction=c.instruction,
                                            entity_type=ctx.get("entity_type"), n_own=n_own, n_other=n_other,
                                            seed=c.seed, task_key=str(ctx.get("task") or ""),
                                            query_format=c.query_format, doc_format=c.doc_format)
        out = {"source": src_t, "target": tgt_t, "samples": samples}
        if c.rule == "autofj":  # the source values once more, written as reference values (module docstring)
            out["source_ref"] = source_as_reference_texts(source, context=use_ctx, entity_type=ctx.get("entity_type"),
                                                          samples=samples, n_own=n_own, n_other=n_other,
                                                          doc_format=c.doc_format, instruction=c.instruction)
        return out

    # ---- embeddings in this process ---------------------------------------------------------------------------
    def _loader(self, device: str, dtype: str):
        """(encode function texts -> (array, stats), n_params, load_seconds, first_load_seconds, load info)."""
        c = self.config
        if c.backend == "qwen3":
            kw = dict(device=device, max_length=c.max_length, max_batch_tokens=c.max_batch_tokens,
                      max_batch_size=c.max_batch_size)
            args = (c.model, device, dtype) if c.revision is None else (c.model, device, dtype, c.revision)
            tok, mdl, n_params, load_s, first = load_model(*args)
            return (lambda texts: encode(tok, mdl, texts, **kw)), n_params, load_s, first, \
                model_info(c.model, device, dtype, c.revision)
        ld, load_s, first = load_st(self.encoder_spec(dtype), device)
        return ld.encode, ld.info["n_params"], load_s, first, ld.info

    # ---- embeddings from the store ----------------------------------------------------------------------------
    def _from_store(self, plan: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """({role: array}, cost record) for every text set of ``plan``, read from the store; fails if any is missing
        or broken. The cost record carries the stored encoding's GPU time as reused work (standalone cost)."""
        c = self.config
        spec = self.encoder_spec()
        ev = ENC.encoder_version(spec)
        arrs, recs, keys = {}, {}, {}
        for role in ("source", "target", "source_ref"):
            if role not in plan:
                continue
            texts = plan[role]
            k = embstore.key(spec, ev, texts)
            got = embstore.get(c.store, spec, k, len(texts))
            if got is None:
                raise ValueError(f"embedding not in the store {c.store}: {role}, {len(texts)} texts, model {c.model}, "
                                 f"key {k} (encoder version {ev}; entries made by other encoding code or libraries "
                                 f"are never used): run `semjoin embed` for this run first")
            arrs[role], recs[role], keys[role] = got[0], got[1], k
        r0 = recs["source"]
        st = [recs[r]["stats"] for r in recs]
        tokens = sum(x["input_tokens"] for x in st)
        enc_s = sum(x["encode_seconds"] for x in st)
        n, n0 = r0.get("n_params"), r0.get("n_params_no_embed")
        cost = {"local_model": c.model, "local_model_params": n, "local_model_params_no_embed": n0,
                "local_model_flops": 2 * n * tokens if n else None,
                "local_model_flops_no_embed": 2 * n0 * tokens if n0 else None,
                "local_model_input_tokens": tokens,
                "local_model_padded_tokens": sum(x["padded_tokens"] for x in st),
                "local_model_seconds": enc_s, "local_model_load_seconds": 0.0,
                "store_model_load_seconds": r0.get("model_load_seconds"),
                "store_model_load_concurrent": r0.get("model_load_concurrent"),
                "device": r0.get("device"), "gpu_name": r0.get("gpu_name"), "dtype": c.dtype,
                "gpu_peak_allocated_mib_device_process": r0.get("gpu_peak_allocated_mib"),
                "embeddings_reused": True, "from_store": True, "reused_encode_seconds": enc_s, "_commit": r0.get("commit"),
                "reused_from": {"store": c.store, "keys": keys, "job": r0.get("job"), "host": r0.get("host")},
                "note": "embeddings read from the embedding store (semjoin embed): local_model_* are the stored "
                        "encoding's numbers, this run's own times are not compute times; the model load is in "
                        "store_model_load_seconds, measured while other models loaded"}
        if "source_ref" in recs:
            cost["autofj_source_as_reference_seconds"] = recs["source_ref"]["stats"]["encode_seconds"]
            cost["autofj_source_as_reference_tokens"] = recs["source_ref"]["stats"]["input_tokens"]
        return arrs, cost

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        c = self.config
        t0 = time.time()
        ctx = context or {}
        if not source or not target:  # nothing to match: an empty result, as the other methods return
            return MatchResult([], {"model": c.model, "context": c.context, "rule": c.rule, "n_sources": len(source),
                                    "n_targets": len(target), "warnings": ["empty source or target column"]})
        plan = self.plan_texts(source, target, ctx)
        src_t, tgt_t, samples = plan["source"], plan["target"], plan["samples"]
        meta: dict[str, Any] = {"model": c.model, "backend": c.backend, "revision": c.revision,
                                "context": c.context, "entity_type_only": c.entity_type_only,
                                "instruction": c.instruction, "query_format": c.query_format,
                                "doc_format": c.doc_format,
                                "example_source_text": src_t[0] if src_t else None,
                                "example_target_text": tgt_t[0] if tgt_t else None, **samples}
        S_ref = None
        if self._encoder is not None:
            S, T = self._encoder(src_t), self._encoder(tgt_t)
            if "source_ref" in plan:
                S_ref = self._encoder(plan["source_ref"])
        elif c.store:
            arrs, meta["cost"] = self._from_store(plan)
            S, T, S_ref = arrs["source"], arrs["target"], arrs.get("source_ref")
            meta.update(device=meta["cost"]["device"], dtype=c.dtype, load_seconds=0.0, from_store=c.store,
                        store_keys=meta["cost"]["reused_from"]["keys"], model_commit=meta["cost"].pop("_commit"))
        else:
            import torch

            device = pick_device(c.device)
            dtype = c.dtype if c.dtype != "auto" else ("bfloat16" if device.startswith("cuda") else "float32")
            key = (c.backend, c.model, c.revision, dtype, _texts_key(src_t), _texts_key(tgt_t))
            hit = cache_get(key)
            if hit is not None:  # the same encoder and texts were encoded by an earlier run in this process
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
                enc, n_params, load_s, first_load, info = self._loader(device, dtype)
                S, ss = enc(src_t)
                T, ts = enc(tgt_t)
                tokens = ss["input_tokens"] + ts["input_tokens"]
                n0 = info.get("n_params_no_embed")
                gpu_peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.startswith("cuda") else None
                meta.update(device=device, dtype=dtype, load_seconds=load_s, encode_source=ss, encode_target=ts,
                            model_commit=info.get("commit"))
                meta["cost"] = {"local_model": c.model, "local_model_params": n_params,
                                "local_model_params_no_embed": n0,
                                "local_model_flops": 2 * n_params * tokens,  # forward pass only, padding excluded
                                "local_model_flops_no_embed": 2 * n0 * tokens if n0 else None,
                                "local_model_input_tokens": tokens,
                                "local_model_padded_tokens": ss["padded_tokens"] + ts["padded_tokens"],
                                "local_model_seconds": ss["encode_seconds"] + ts["encode_seconds"],
                                "local_model_load_seconds": load_s, "model_first_load_seconds": first_load,
                                "device": device, "dtype": dtype,
                                "gpu_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                                "gpu_peak_allocated_mib_device_process": gpu_peak,
                                "note": "local_model_load_seconds is paid by the first task in each process only; "
                                        "model_first_load_seconds is that load, recorded by every task"}
                origin = {"rule": c.rule, "task": ctx.get("task"), "model": c.model, "context": c.context}
                cache_put(key, {"S": S, "T": T, "ss": ss, "ts": ts, "cost": dict(meta["cost"]), "origin": origin})
            if "source_ref" in plan:
                enc, n_params, _, _, info = self._loader(device, dtype)
                S_ref, rs = enc(plan["source_ref"])
                meta["encode_source_as_reference"] = rs
                co = meta["cost"]
                co["local_model_flops"] += 2 * n_params * rs["input_tokens"]
                if co.get("local_model_flops_no_embed") is not None:
                    co["local_model_flops_no_embed"] += 2 * co["local_model_params_no_embed"] * rs["input_tokens"]
                co["local_model_input_tokens"] += rs["input_tokens"]
                co["local_model_padded_tokens"] += rs["padded_tokens"]
                co["local_model_seconds"] += rs["encode_seconds"]
                co["autofj_source_as_reference_seconds"] = rs["encode_seconds"]
                co["autofj_source_as_reference_tokens"] = rs["input_tokens"]
        if "source_ref" in plan:
            meta["example_source_as_reference_text"] = plan["source_ref"][0]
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
            meta["autofj"] = {**info, "distance": "source value embedded as a reference value (document format; "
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
