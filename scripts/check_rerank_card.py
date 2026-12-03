"""Check our Qwen3-Reranker scoring (semjoin.methods.rerank) against the example on the models' Hugging Face cards.
The cards print the sentence-transformers CrossEncoder output for the query "What is the capital of China?" and two
documents: raw logit differences, logit("yes") - logit("no"). Ours: log(P(yes) / P(no)) from the same two logits.
  python scripts/check_rerank_card.py Qwen/Qwen3-Reranker-0.6B [...]
Exits 1 if a model is off by more than --tol (default 0.5 in logit units; we run bf16) or ranks the documents
differently. The cards' Transformers example prints no numbers, so this is the only published reference."""
from __future__ import annotations

import argparse
import json
import math
import sys

from semjoin.methods.embed import pick_device
from semjoin.methods.rerank import load_reranker, p_yes, rerank_content, rerank_ids

TASK = "Given a web search query, retrieve relevant passages that answer the query"
QUERY = "What is the capital of China?"
DOCS = ["The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is "
        "responsible for the movement of planets around the sun."]
EXPECTED = {"Qwen/Qwen3-Reranker-0.6B": [7.625, -11.375], "Qwen/Qwen3-Reranker-4B": [6.4375, -14.375],
            "Qwen/Qwen3-Reranker-8B": [5.0625, -14.25]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--tol", type=float, default=0.5)
    a = ap.parse_args()
    device = pick_device("auto")
    dtype = "bfloat16" if device.startswith("cuda") else "float32"
    ok = True
    for m in a.models:
        tok, mdl, _, _, _ = load_reranker(m, device, dtype)
        ids = rerank_ids(tok, [rerank_content(TASK, QUERY, d) for d in DOCS], 8192)
        p, _ = p_yes(tok, mdl, ids, device=device, max_batch_tokens=65536, max_batch_size=64)
        got = [math.log(x / (1 - x)) if 0 < x < 1 else (math.inf if x >= 1 else -math.inf) for x in p.tolist()]
        exp = EXPECTED.get(m)
        diff = max(abs(g - e) for g, e in zip(got, exp)) if exp else None
        good = diff is not None and diff <= a.tol and got[0] > got[1]
        ok &= good
        print(json.dumps({"model": m, "device": device, "dtype": dtype, "logit_diff": got, "p_yes": p.tolist(),
                          "expected_logit_diff": exp, "max_abs_diff": diff, "ok": good}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
