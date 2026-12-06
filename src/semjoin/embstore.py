"""Embedding store: embeddings computed once (``semjoin embed``, on a GPU) and read by the matcher later (on CPUs).

Content-addressed: the key is the encoder spec (backend, model, revision, dtype, length limit, config, batching), the
encoder version (semjoin.encoders.encoder_version: encoding code + library versions) and a hash of the exact texts.
So two prompt styles, two context variants or a code fix never share an entry, and an entry is never stale; the
matcher looks entries up by rebuilding its texts, never by run name.

Layout: <store>/<model slug>/<key>.npy (float32, one row per text) and <key>.json (the record). Both are written to a
temporary name and renamed, the .npy first; the JSON is the completion record (an entry without it does not exist).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from typing import Any, Sequence

from .encoders import EncoderSpec


def texts_hash(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def key(spec: EncoderSpec, enc_version: str, texts: Sequence[str]) -> str:
    blob = {"spec": spec.settings(), "encoder_version": enc_version, "texts": texts_hash(texts), "n": len(texts)}
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:32]


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model)


def paths(store: str, spec: EncoderSpec, k: str) -> tuple[str, str]:
    d = os.path.join(store, _slug(spec.model))
    return os.path.join(d, k + ".npy"), os.path.join(d, k + ".json")


def _atomic(path: str, write) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def exists(store: str, spec: EncoderSpec, k: str) -> bool:
    return os.path.isfile(paths(store, spec, k)[1])


def put(store: str, spec: EncoderSpec, k: str, arr, record: dict[str, Any]) -> None:
    import numpy as np

    npy, js = paths(store, spec, k)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    _atomic(npy, lambda f: np.save(f, arr, allow_pickle=False))
    rec = {**record, "key": k, "shape": list(arr.shape), "dtype_stored": "float32"}
    _atomic(js, lambda f: f.write(json.dumps(rec, default=str, sort_keys=True).encode()))


def validate(arr, record: dict[str, Any], n_texts: int | None = None, norm_tol: float = 1e-3) -> list[str]:
    """Problems with an entry (empty = fine): shape as recorded and as expected, finite values, unit norms."""
    import numpy as np

    probs = []
    if list(arr.shape) != list(record.get("shape") or []):
        probs.append(f"shape {list(arr.shape)} != recorded {record.get('shape')}")
    if n_texts is not None and arr.shape[0] != n_texts:
        probs.append(f"{arr.shape[0]} rows for {n_texts} texts")
    if not np.isfinite(arr).all():
        probs.append("non-finite values")
    elif arr.size:
        norms = np.linalg.norm(arr, axis=1)
        worst = float(np.max(np.abs(norms - 1.0)))
        if not math.isfinite(worst) or worst > norm_tol:
            probs.append(f"norms off by up to {worst:.2e}")
    return probs


def get(store: str, spec: EncoderSpec, k: str, n_texts: int | None = None):
    """(array, record) of a complete, valid entry; None if absent. Raises ValueError if present but broken."""
    import numpy as np

    npy, js = paths(store, spec, k)
    if not os.path.isfile(js):
        return None
    rec = json.load(open(js))
    arr = np.load(npy, allow_pickle=False)
    probs = validate(arr, rec, n_texts)
    if probs:
        raise ValueError(f"embedding store entry {js} is broken: {'; '.join(probs)}")
    return arr, rec
