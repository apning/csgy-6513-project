"""Check our Qwen3-Embedding encoder (semjoin.methods.embed) against the example on the models' Hugging Face cards:
the same two queries and two documents must give the card's scores (Transformers example), within --tol.
  python scripts/check_embed_card.py Qwen/Qwen3-Embedding-0.6B [Qwen/Qwen3-Embedding-4B ...]
Exits 1 if any model is off by more than --tol (default 0.01; we run bf16 on GPU, the card's numbers may be fp32)."""
from __future__ import annotations

import argparse
import json
import sys

from semjoin.methods.embed import encode, load_model, pick_device, query_text

TASK = "Given a web search query, retrieve relevant passages that answer the query"
QUERIES = ["What is the capital of China?", "Explain gravity"]
DOCS = ["The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is "
        "responsible for the movement of planets around the sun."]
EXPECTED = {  # print(scores.tolist()) in each card's Transformers example
    "Qwen/Qwen3-Embedding-0.6B": [[0.7645568251609802, 0.14142508804798126], [0.13549736142158508, 0.5999549627304077]],
    "Qwen/Qwen3-Embedding-4B": [[0.7534257769584656, 0.1146894246339798], [0.03198453038930893, 0.6258305311203003]],
    "Qwen/Qwen3-Embedding-8B": [[0.7493016123771667, 0.0750647559762001], [0.08795969933271408, 0.6318399906158447]],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = pick_device(a.device)
    dtype = "bfloat16" if device.startswith("cuda") else "float32"
    ok = True
    for m in a.models:
        tok, mdl, _, _, _ = load_model(m, device, dtype)
        kw = dict(device=device, max_length=8192, max_batch_tokens=65536, max_batch_size=64)
        q, _ = encode(tok, mdl, [query_text(TASK, x) for x in QUERIES], **kw)
        d, _ = encode(tok, mdl, DOCS, **kw)
        got = (q @ d.T).tolist()
        exp = EXPECTED.get(m)
        diff = max(abs(g - e) for gr, er in zip(got, exp) for g, e in zip(gr, er)) if exp else None
        good = diff is not None and diff <= a.tol
        ok &= good
        print(json.dumps({"model": m, "device": device, "dtype": dtype, "scores": got, "expected": exp,
                          "max_abs_diff": diff, "ok": good}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
