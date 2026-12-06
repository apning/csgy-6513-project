"""Text encoders for the embedding methods: everything that turns texts into vectors, and nothing else.

Two backends:
  * ``qwen3``: Qwen3-Embedding as its model card's Transformers example does it: left padding, the hidden state of the
    last token (``<|endoftext|>``, appended when a tokenizer version does not), L2-normalized.
  * ``st``: any model through sentence-transformers, which loads the model card's own pipeline (pooling, projection,
    normalization) from the repo's sentence-transformers config. We tokenize and batch ourselves (so inputs are never
    cut and batches are budgeted by tokens), pad on the tokenizer's own side (CLS pooling reads position 0, so left
    padding would embed a pad token), call the model's forward, and L2-normalize in float32 (some pipelines, e.g.
    gte-modernbert-base, have no Normalize step).
A text longer than the length limit fails (inputs are never cut). The limit of an ``st`` model is the smaller of the
configured one (its card's) and sentence-transformers' own ``max_seq_length``.

``encoder_version`` hashes this file's source, the encoding settings and the library versions: an embedding store
entry made by other encoding code or libraries is never read as current (semjoin.embstore). Keep this module about
encoding only, so changes to the matcher or its rules do not change the hash.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

_ENC_LOCKS: dict[str, threading.Lock] = {}  # one encoding at a time per device (tasks may run in threads)
# Model loads and forward passes never overlap, in any thread: transformers' from_pretrained sets torch's default
# dtype for the whole process while it builds a model and restores it afterwards. Two loads at once left some layers
# in float32 inside a bf16 model (job 25852099: "expected mat1 and mat2 to have the same dtype") and the process
# default stuck at bf16; a forward pass during a load would make its new tensors in the load's dtype.
MODEL_LOCK = threading.RLock()


def check_default_dtype() -> None:
    import torch

    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError(f"torch's default dtype is {torch.get_default_dtype()}, not float32 (a model load in "
                           "another thread?): stopping rather than encoding with it")


def check_param_dtypes(module, dtype: str) -> None:
    """Every floating-point parameter of ``module`` has ``dtype`` (what a load on its own gives for every model here).
    Raises otherwise: a mixed model either fails or silently computes some layers in another precision."""
    import collections

    import torch

    want = getattr(torch, dtype)
    c = collections.Counter(p.dtype for p in module.parameters() if p.is_floating_point())
    if set(c) - {want}:
        raise RuntimeError(f"parameters not all {dtype} after loading: {dict((str(k), v) for k, v in c.items())}")


def weight_files(model: str, revision: str | None = None) -> list[str]:
    """The cached weight files of ``model`` (largest first), for prefetch."""
    try:
        from huggingface_hub import snapshot_download

        d = snapshot_download(model, revision=revision, local_files_only=True)
    except Exception:
        return []
    fs = [os.path.join(r, f) for r, _, names in os.walk(d) for f in names if f.endswith((".safetensors", ".bin"))]
    return sorted(fs, key=lambda f: -os.path.getsize(f))


def prefetch(model: str, revision: str | None = None, chunk: int = 64 << 20) -> float:
    """Read ``model``'s weight files once (into the page cache) so a later load holding MODEL_LOCK is short. Only
    reads files; needs no lock. Returns gigabytes read."""
    n = 0
    for f in weight_files(model, revision):
        try:
            with open(f, "rb", buffering=0) as fh:
                while True:
                    b = fh.read(chunk)
                    if not b:
                        break
                    n += len(b)
        except OSError:
            pass
    return n / 1e9


@dataclass(frozen=True)
class EncoderSpec:
    """What determines the vectors (besides the texts). Part of every embedding-store key."""
    backend: str                    # qwen3 | st
    model: str
    revision: str | None = None     # Hugging Face commit; None = whatever is cached
    dtype: str = "bfloat16"
    max_length: int = 8192          # the card's limit; longer texts fail
    config_kwargs: tuple = ()       # st: sorted (key, value) pairs passed to the model config (EmbeddingGemma 2 text-only)
    max_batch_tokens: int = 131072  # batching never changes the result beyond bf16 kernel noise; recorded anyway
    max_batch_size: int = 16384

    def settings(self) -> dict[str, Any]:
        return {**asdict(self), "config_kwargs": [list(x) for x in self.config_kwargs]}


def library_versions() -> dict[str, str | None]:
    from importlib import metadata

    out = {}
    for p in ("torch", "transformers", "sentence-transformers", "tokenizers"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def source_hash(text: str | None = None) -> str:
    """sha256 of this module's source (or of ``text``, for tests)."""
    if text is None:
        text = open(os.path.abspath(__file__), encoding="utf-8").read()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encoder_version(spec: EncoderSpec, *, src: str | None = None, versions: dict | None = None) -> str:
    blob = {"source": source_hash(src), "settings": spec.settings(),
            "versions": versions if versions is not None else library_versions()}
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:20]


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def import_all() -> None:
    """Import everything loading may need, in the calling thread: transformers' lazy imports are not thread-safe, so
    a process that loads several models in threads calls this first, in the main thread."""
    import importlib

    import torch  # noqa: F401
    import transformers  # noqa: F401
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: F401

    for mod in ("transformers.models.qwen3.modeling_qwen3", "transformers.models.gemma3.modeling_gemma3",
                "transformers.models.modernbert.modeling_modernbert",
                "transformers.models.embedding_gemma2.modeling_embedding_gemma2"):
        try:
            importlib.import_module(mod)
        except ImportError:
            pass
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        pass


def warm_up(spec: "EncoderSpec") -> None:
    """Load ``spec``'s config and tokenizer (or processor) in the calling thread: resolves the classes a load will
    need, which transformers imports lazily and not thread-safely. Call in the main thread before loading models in
    threads. Errors are left for the real load to report."""
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    rkw = {"revision": spec.revision} if spec.revision else {}
    for f in (lambda: AutoConfig.from_pretrained(spec.model, **rkw, **dict(spec.config_kwargs)),
              lambda: AutoTokenizer.from_pretrained(spec.model, **rkw),
              lambda: AutoProcessor.from_pretrained(st_source(spec.model, spec.revision)[0],
                                                    **(rkw if st_source(spec.model, spec.revision)[1] is None else {}))
              if spec.backend == "st" else None):
        try:
            f()
        except Exception:
            pass


def _dtype_kw(dtype: str) -> dict[str, Any]:
    import torch
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {("dtype" if (major, minor) >= (4, 56) else "torch_dtype"): getattr(torch, dtype)}


def _embedding_params(mdl) -> int:
    try:
        return int(mdl.get_input_embeddings().weight.numel())
    except Exception:
        return 0


def resolve_commit(model: str, revision: str | None = None) -> str | None:
    """The Hugging Face commit the cached files of ``model`` (at ``revision``) belong to: its snapshot folder name."""
    try:
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache(model, "config.json", revision=revision)
        if isinstance(p, str):
            return os.path.basename(os.path.dirname(p))
    except Exception:
        pass
    return None


# ---- batching ----------------------------------------------------------------------------------------------------
def _batches(ids: list[list[int]], order: list[int], start: int, cap: int, max_batch_tokens: int):
    """(indices, padded length) of the batch starting at ``order[start]``: longest first, so its first text sets the
    padded length; as many texts as fit ``max_batch_tokens`` padded tokens, at most ``cap``."""
    L = len(ids[order[start]])
    n = max(1, min(cap, max_batch_tokens // max(L, 1), len(order) - start))
    return order[start:start + n], L


def pad_batch(ids: list[list[int]], idx: list[int], L: int, pad_id: int, padding_side: str):
    """(input_ids, attention_mask) int64 numpy arrays of shape (len(idx), L), padded on ``padding_side``."""
    import numpy as np

    inp = np.full((len(idx), L), pad_id, dtype=np.int64)
    att = np.zeros((len(idx), L), dtype=np.int64)
    for r, i in enumerate(idx):
        x = ids[i]
        if padding_side == "left":
            inp[r, L - len(x):] = x
            att[r, L - len(x):] = 1
        else:
            inp[r, :len(x)] = x
            att[r, :len(x)] = 1
    return inp, att


def run_batches(ids: list[list[int]], *, pad_id: int, device: str, forward: Callable[[Any, Any], Any],
                max_batch_tokens: int, max_batch_size: int, padding_side: str = "left"):
    """Run ``forward(input_ids, attention_mask) -> (batch, d) tensor`` over token-id lists in padded batches (longest
    first, up to ``max_batch_tokens`` padded tokens), padded on ``padding_side``, under the device's lock. A batch that
    runs out of GPU memory is split in half and retried, which does not change the results. Order of work per batch:
    launch its forward (asynchronous on a GPU), build and copy the next batch on the CPU while the GPU computes, then
    copy the previous batch's result back (which waits for the GPU), so the GPU is not idle while batches are padded.
    Returns (float32 numpy array in the input order, stats). Shared by the embedding encoders and the Qwen3 reranker."""
    import numpy as np
    import torch

    if padding_side not in ("left", "right"):
        raise ValueError(f"padding_side must be left or right, got {padding_side!r}")
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = None
    n_batches = padded = n_oom = 0
    cuda = str(device).startswith("cuda")
    lock = _ENC_LOCKS.setdefault(device, threading.Lock())
    tw = time.time()

    def build(idx, L):
        inp, att = pad_batch(ids, idx, L, pad_id, padding_side)
        inp, att = torch.from_numpy(inp), torch.from_numpy(att)
        if cuda:
            return inp.pin_memory().to(device, non_blocking=True), att.pin_memory().to(device, non_blocking=True)
        return inp.to(device), att.to(device)

    with MODEL_LOCK, lock, torch.inference_mode():  # always MODEL_LOCK first (checks hold it around encodes)
        check_default_dtype()
        t0 = time.time()
        pending = None  # (output tensor, its indices, its padded length): copied back after the next batch starts

        def finish(p):
            nonlocal out, padded, n_batches
            h, idx, L = p
            e = h.float().cpu().numpy()
            if out is None:
                out = np.zeros((len(ids), e.shape[1]), dtype=np.float32)
            out[idx] = e
            padded += L * len(idx)
            n_batches += 1

        b = 0
        cap = max_batch_size  # lowered for the rest of the call after an out-of-memory split
        nxt = None            # (indices, padded length, input tensors) built while the GPU ran the previous batch
        while b < len(order):
            if nxt is not None and len(nxt[0]) <= cap:
                idx, L, (inp, att) = nxt
            else:
                idx, L = _batches(ids, order, b, cap, max_batch_tokens)
                inp, att = build(idx, L)
            nxt = None
            try:
                h = forward(inp, att)
            except getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError):
                if len(idx) == 1:
                    raise
                n_oom += 1
                cap = max(1, len(idx) // 2)
                del inp, att
                if pending is not None:
                    finish(pending)
                    pending = None
                torch.cuda.empty_cache()
                continue
            b += len(idx)
            if b < len(order):  # the next batch, on the CPU, while the GPU computes this one
                nidx, nL = _batches(ids, order, b, cap, max_batch_tokens)
                nxt = (nidx, nL, build(nidx, nL))
            if pending is not None:
                finish(pending)
            pending = (h, idx, L)
        if pending is not None:
            finish(pending)
        if cuda:
            torch.cuda.synchronize(device)
        secs = time.time() - t0
    stats = {"n_texts": len(ids), "input_tokens": sum(len(x) for x in ids), "padded_tokens": padded,
             "max_input_tokens": max((len(x) for x in ids), default=0), "n_batches": n_batches,
             "encode_seconds": secs, "lock_wait_seconds": t0 - tw, "oom_splits": n_oom}
    return out, stats


def check_lengths(ids: list[list[int]], max_length: int) -> None:
    too_long = [i for i, x in enumerate(ids) if len(x) > max_length]
    if too_long:
        raise ValueError(f"{len(too_long)} texts longer than max_length={max_length} tokens (e.g. "
                         f"{len(ids[too_long[0]])} tokens); inputs are never cut: raise max_length")


# ---- qwen3 backend -----------------------------------------------------------------------------------------------
def qwen3_load(model: str, device: str, dtype: str, revision: str | None = None):
    """(tokenizer, model, info); info: n_params, n_params_no_embed, commit, load_seconds."""
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    rkw = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(model, padding_side="left", **rkw)
    with MODEL_LOCK:
        check_default_dtype()
        mdl = AutoModel.from_pretrained(model, **_dtype_kw(dtype), **rkw).to(device).eval()
        check_default_dtype()
    check_param_dtypes(mdl, dtype)
    n = sum(p.numel() for p in mdl.parameters())
    end_id = tok.convert_tokens_to_ids("<|endoftext|>")
    return tok, mdl, {"n_params": n, "n_params_no_embed": n - _embedding_params(mdl),
                      "commit": resolve_commit(model, revision), "load_seconds": time.time() - t0,
                      "pad_id": tok.pad_token_id if tok.pad_token_id is not None else end_id, "end_id": end_id,
                      "padding_side": "left"}


def qwen3_tokenize(tok, texts: Sequence[str], end_id: int | None = None) -> list[list[int]]:
    if end_id is None:
        end_id = tok.convert_tokens_to_ids("<|endoftext|>")
    ids = tok(list(texts), add_special_tokens=True)["input_ids"]
    for i, x in enumerate(ids):
        if not x or x[-1] != end_id:  # the card's tokenizer appends it; add it if a tokenizer version does not
            ids[i] = list(x) + [end_id]
    return ids


def qwen3_encode(tok, mdl, texts: Sequence[str], *, device: str, max_length: int, max_batch_tokens: int,
                 max_batch_size: int, ids: list[list[int]] | None = None, pad_id: int | None = None):
    """L2-normalized last-token embeddings (float32 numpy, one row per text) and stats. With ``ids`` and ``pad_id``
    given the tokenizer is not touched (another thread may be using it: fast tokenizers cannot be shared)."""
    import torch

    if not texts:
        raise ValueError("nothing to encode")
    if ids is None:
        ids = qwen3_tokenize(tok, texts)
    check_lengths(ids, max_length)
    if pad_id is None:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    def forward(inp, att):
        h = mdl(input_ids=inp, attention_mask=att).last_hidden_state[:, -1]
        return torch.nn.functional.normalize(h.float(), p=2, dim=1)

    return run_batches(ids, pad_id=pad_id, device=device, forward=forward, max_batch_tokens=max_batch_tokens,
                       max_batch_size=max_batch_size, padding_side="left")


# ---- st backend --------------------------------------------------------------------------------------------------
def st_tokenizer(m):
    t = m[0]
    tok = getattr(t, "tokenizer", None)
    if tok is None:
        tok = getattr(getattr(t, "processor", None), "tokenizer", None)
    if tok is None:
        raise ValueError("cannot find the tokenizer of this sentence-transformers model")
    return tok


def st_hf_model(m):
    t = m[0]
    for name in ("auto_model", "model"):
        if getattr(t, name, None) is not None:
            return getattr(t, name)
    raise ValueError("cannot find the Hugging Face model inside this sentence-transformers model")


def st_source(model: str, revision: str | None = None, overlay_root: str | None = None) -> tuple[str, str | None]:
    """(what sentence-transformers should load, a note or None). Normally the repo id. sentence-transformers loads
    every model through ``AutoProcessor``, which follows ``processor_class`` in tokenizer_config.json; a text-only repo
    that names a multimodal processor there but ships no processor files cannot load (Harrier-OSS-v1 27b:
    ``Gemma3Processor``, no image-processor config; checked 2026-12-06). For such a model: a folder of links to the
    cached snapshot, the same files, with only that key removed from tokenizer_config.json, so ``AutoProcessor``
    returns the tokenizer itself (as for Harrier 270m). Weights, tokenizer.json and the pipeline are unchanged."""
    try:
        from huggingface_hub import try_to_load_from_cache

        tc = try_to_load_from_cache(model, "tokenizer_config.json", revision=revision)
    except Exception:
        return model, None
    if not isinstance(tc, str):
        return model, None
    snap = os.path.dirname(tc)
    tcfg = json.load(open(tc))
    if "processor_class" not in tcfg or any(os.path.exists(os.path.join(snap, f)) for f in
                                            ("preprocessor_config.json", "processor_config.json")):
        return model, None
    root = overlay_root or os.path.join(os.environ.get("TMPDIR") or "/tmp", "semjoin-st-overlay")
    d = os.path.join(root, model.replace("/", "__"), os.path.basename(snap))
    os.makedirs(d, exist_ok=True)
    for name in os.listdir(snap):
        if name == "tokenizer_config.json":
            continue
        link = os.path.join(d, name)
        if os.path.lexists(link):
            os.unlink(link)
        os.symlink(os.path.join(snap, name), link)
    tmp = os.path.join(d, f"tokenizer_config.json.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump({k: v for k, v in tcfg.items() if k != "processor_class"}, f, indent=1)
    os.replace(tmp, os.path.join(d, "tokenizer_config.json"))
    return d, (f"loaded from {d}: the cached snapshot {os.path.basename(snap)} with processor_class "
               f"{tcfg['processor_class']!r} removed from tokenizer_config.json (the repo has no processor files)")


def st_load(model: str, device: str, dtype: str, revision: str | None = None, config_kwargs: tuple = ()):
    """(SentenceTransformer, info); info: n_params, n_params_no_embed, commit, load_seconds, st_max_seq_length,
    padding_side, pooling."""
    import torch  # noqa: F401
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    kw: dict[str, Any] = {"model_kwargs": _dtype_kw(dtype)}
    src, src_note = st_source(model, revision)
    if revision and src == model:
        kw["revision"] = revision
    if config_kwargs:
        kw["config_kwargs"] = {k: v for k, v in config_kwargs}
    with MODEL_LOCK:
        check_default_dtype()
        m = SentenceTransformer(src, device=device, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")), **kw)
        check_default_dtype()
    m.eval()
    check_param_dtypes(m, dtype)
    hf = st_hf_model(m)
    tok = st_tokenizer(m)
    n = sum(p.numel() for p in m.parameters())
    pool = [type(x).__name__ + ":" + str(getattr(x, "pooling_mode", "")) for x in list(m)[1:]]
    msl = getattr(m, "max_seq_length", None)
    return m, {"n_params": n, "n_params_no_embed": n - _embedding_params(hf), "commit": resolve_commit(model, revision),
               "load_seconds": time.time() - t0, "st_max_seq_length": msl if isinstance(msl, int) else None,
               "padding_side": tok.padding_side or "right", "modules": pool,
               "pad_id": tok.pad_token_id if tok.pad_token_id is not None else 0, "source_note": src_note}


def st_limit(spec_max_length: int, st_max_seq_length: int | None) -> int:
    """The smaller of the card's limit and sentence-transformers' own (which can be absurd, e.g. 1e30, when the repo
    sets none)."""
    if isinstance(st_max_seq_length, int) and 0 < st_max_seq_length < spec_max_length:
        return st_max_seq_length
    return spec_max_length


def st_tokenize(m, texts: Sequence[str]) -> list[list[int]]:
    """Token ids as sentence-transformers' own preprocessing makes them, never truncated."""
    return [list(x) for x in st_tokenizer(m)(list(texts), add_special_tokens=True, truncation=False)["input_ids"]]


def st_encode(m, texts: Sequence[str], *, device: str, max_length: int, max_batch_tokens: int, max_batch_size: int,
              ids: list[list[int]] | None = None, pad_id: int | None = None, padding_side: str | None = None):
    """L2-normalized embeddings of the model card's pipeline (float32 numpy, one row per text) and stats. With
    ``ids``, ``pad_id`` and ``padding_side`` given the tokenizer is not touched (see qwen3_encode)."""
    import torch

    if not texts:
        raise ValueError("nothing to encode")
    if ids is None:
        ids = st_tokenize(m, texts)
    check_lengths(ids, max_length)
    if pad_id is None or padding_side is None:
        tok = st_tokenizer(m)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        padding_side = tok.padding_side or "right"

    def forward(inp, att):
        h = m.forward({"input_ids": inp, "attention_mask": att})["sentence_embedding"]
        return torch.nn.functional.normalize(h.float(), p=2, dim=1)

    return run_batches(ids, pad_id=pad_id, device=device, forward=forward, max_batch_tokens=max_batch_tokens,
                       max_batch_size=max_batch_size, padding_side=padding_side)


# ---- one interface over both backends ----------------------------------------------------------------------------
@dataclass
class Loaded:
    """A loaded encoder: ``tokenize(texts) -> ids`` (CPU) and ``encode(texts, ids=None) -> (array, stats)``."""
    spec: EncoderSpec
    device: str
    obj: Any
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def limit(self) -> int:
        if self.spec.backend == "st":
            return st_limit(self.spec.max_length, self.info.get("st_max_seq_length"))
        return self.spec.max_length

    def tokenize(self, texts: Sequence[str]) -> list[list[int]]:
        """Token ids. Not thread-safe per model: one thread at a time may use a model's tokenizer."""
        if self.spec.backend == "qwen3":
            return qwen3_tokenize(self.obj[0], texts, self.info.get("end_id"))
        return st_tokenize(self.obj, texts)

    def encode(self, texts: Sequence[str], ids: list[list[int]] | None = None):
        """(array, stats). With ``ids`` (from ``tokenize``) the tokenizer is not touched, so another thread may be
        tokenizing the next texts meanwhile."""
        kw = dict(device=self.device, max_length=self.limit, max_batch_tokens=self.spec.max_batch_tokens,
                  max_batch_size=self.spec.max_batch_size, ids=ids, pad_id=self.info.get("pad_id"))
        if self.spec.backend == "qwen3":
            return qwen3_encode(self.obj[0], self.obj[1], texts, **kw)
        return st_encode(self.obj, texts, padding_side=self.info.get("padding_side"), **kw)


def load(spec: EncoderSpec, device: str) -> Loaded:
    if spec.backend == "qwen3":
        tok, mdl, info = qwen3_load(spec.model, device, spec.dtype, spec.revision)
        return Loaded(spec, device, (tok, mdl), info)
    if spec.backend == "st":
        m, info = st_load(spec.model, device, spec.dtype, spec.revision, spec.config_kwargs)
        return Loaded(spec, device, m, info)
    raise ValueError(f"backend must be qwen3 or st, got {spec.backend!r}")
