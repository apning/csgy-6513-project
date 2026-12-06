"""Checks that an encoder reproduces its model card, run through the production path (semjoin.encoders.Loaded.encode,
the same batching, padding and normalization as the runs):

  card       the card's example scores (Qwen3-Embedding, Nomic/LightOn ModernBERT, gte-modernbert-base), or an
             independent reference on the same weights where the card prints none: Harrier against the card's own
             Transformers code (hand-written last-token pooling), EmbeddingGemma 2 against sentence-transformers' own
             ``encode(prompt_name=...)`` with the card's prompt names
  batch      every check text embedded alone equals it embedded inside one mixed-length batch (cosine >= 0.999;
             bf16 kernels change with batch shape)
  last_token the last token id is the one the tokenizer's post-processor appends for this family
  norms      every vector has norm 1

``run_checks`` returns a JSON-able report and the check vectors; ``compare_vectors`` compares two such vector sets
(e.g. GPU bf16 from the GPU job against float32 from the CPU job).
"""
from __future__ import annotations

from typing import Any

from .encoders import Loaded

WEB_TASK = "Given a web search query, retrieve relevant passages that answer the query"

QWEN3_EXPECTED = {  # print(scores.tolist()) in each card's Transformers example
    "Qwen/Qwen3-Embedding-0.6B": [[0.7645568251609802, 0.14142508804798126], [0.13549736142158508, 0.5999549627304077]],
    "Qwen/Qwen3-Embedding-4B": [[0.7534257769584656, 0.1146894246339798], [0.03198453038930893, 0.6258305311203003]],
    "Qwen/Qwen3-Embedding-8B": [[0.7493016123771667, 0.0750647559762001], [0.08795969933271408, 0.6318399906158447]],
}
QWEN3_Q = ["What is the capital of China?", "Explain gravity"]
QWEN3_D = ["The capital of China is Beijing.",
           "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is "
           "responsible for the movement of planets around the sun."]
HARRIER_Q = ["how much protein should a female eat", "summit define"]
HARRIER_D = [
    "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams per day. But, "
    "as you can see from this chart, you'll need to increase that if you're expecting or training for a marathon. Check "
    "out the chart below to see how much protein you should be eating each day.",
    "Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a mountain. "
    ": 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or more governments."]
NOMIC_Q = ["What is TSNE?", "Who is Laurens van der Maaten?"]
NOMIC_D = ["TSNE is a dimensionality reduction algorithm created by Laurens van Der Maaten"]
NOMIC_EXPECTED = {"nomic-ai/modernbert-embed-base": [[0.7214], [0.3260]],
                  "lightonai/modernbert-embed-large": [[0.6518], [0.4237]]}
GTE_TEXTS = ["what is the capital of China?", "how to implement quick sort in python?", "Beijing", "sorting algorithms"]
GTE_EXPECTED = [[0.4289073944091797, 0.7130911254882812, 0.33664554595947266]]
EGEMMA_Q = ["What causes the northern lights?"]
EGEMMA_D = ["The northern lights are caused by charged particles from the sun."]
EGEMMA_PROMPTS = {"SearchQuery": "task: search result | query: ", "Document": "title: none | text: ",
                  "SentenceSimilarity": "task: sentence similarity | query: "}

# the token each family's tokenizer appends last (its tokenizer.json post-processor; checked 2026-12-06)
LAST_TOKEN = {"Qwen/Qwen3-Embedding": "<|endoftext|>", "microsoft/harrier-oss-v1-0.6b": "<|endoftext|>",
              "microsoft/harrier-oss-v1-270m": "<eos>", "microsoft/harrier-oss-v1-27b": "<eos>",
              "google/embeddinggemma-2": "<eos>", "nomic-ai/modernbert": "[SEP]", "lightonai/modernbert": "[SEP]",
              "Alibaba-NLP/gte-modernbert": "[SEP]"}

BATCH_EXTRA = ["x", "Palmate Newt", "Entity type: Amphibian\nValue: Palmate Newt",
               "a considerably longer text that makes the batch padded by a lot more tokens than the short ones above "
               "it, to see that padding never leaks into the pooled vectors of the short texts"]


def family(model: str) -> str:
    if model.startswith("Qwen/Qwen3-Embedding"):
        return "qwen3"
    if model.startswith("microsoft/harrier-oss-v1"):
        return "harrier"
    if model.startswith("google/embeddinggemma-2"):
        return "egemma2"
    if model in NOMIC_EXPECTED:
        return "nomic"
    if model.startswith("Alibaba-NLP/gte-modernbert"):
        return "gte"
    raise ValueError(f"no model check defined for {model}")


def _tok(ld: Loaded):
    from .encoders import st_tokenizer

    return ld.obj[0] if ld.spec.backend == "qwen3" else st_tokenizer(ld.obj)


def _harrier_reference(ld: Loaded, texts: list[str]):
    """The Harrier card's Transformers code on the same weights: right padding, last non-padding token, normalize."""
    import torch
    import torch.nn.functional as F

    from .encoders import st_hf_model

    tok, hf = _tok(ld), st_hf_model(ld.obj)
    with torch.inference_mode():
        b = tok(texts, max_length=ld.limit, padding=True, truncation=True, return_tensors="pt")
        b = {k: v.to(ld.device) for k, v in b.items()}
        h = hf(**b).last_hidden_state
        m = b["attention_mask"]
        if bool((m[:, -1].sum() == m.shape[0]).item()):
            e = h[:, -1]
        else:
            e = h[torch.arange(h.shape[0], device=h.device), m.sum(dim=1) - 1]
        return F.normalize(e.float(), p=2, dim=1).cpu().numpy()


def run_checks(ld: Loaded, *, tol: float = 0.01, batch_cos: float = 0.999) -> tuple[dict[str, Any], dict[str, Any]]:
    """(report, vectors). report: {"model", "ok", "checks": [{name, ok, ...}]}; vectors: name -> float32 array."""
    import numpy as np

    model = ld.spec.model
    fam = family(model)
    checks: list[dict[str, Any]] = []
    vec: dict[str, Any] = {}

    def enc(texts):
        return ld.encode(list(texts))[0]

    def scores_check(name, q, d, expected):
        Q, D = enc(q), enc(d)
        vec[name + "_q"], vec[name + "_d"] = Q, D
        got = (Q @ D.T).tolist()
        diff = max(abs(g - e) for gr, er in zip(got, expected) for g, e in zip(gr, er))
        checks.append({"name": name, "ok": diff <= tol, "scores": got, "expected": expected, "max_abs_diff": diff,
                       "tol": tol})

    def same_vectors(name, ours, ref):
        cos = (ours * ref).sum(axis=1) / (np.linalg.norm(ours, axis=1) * np.linalg.norm(ref, axis=1))
        checks.append({"name": name, "ok": bool(cos.min() >= 1 - tol / 10), "min_cosine": float(cos.min()),
                       "max_abs_diff": float(np.abs(ours - ref).max())})

    if fam == "qwen3":
        if model in QWEN3_EXPECTED:
            scores_check("card", [f"Instruct: {WEB_TASK}\nQuery:{x}" for x in QWEN3_Q], QWEN3_D, QWEN3_EXPECTED[model])
        else:
            checks.append({"name": "card", "ok": False, "error": f"no card scores for {model}"})
    elif fam == "harrier":
        q = [f"Instruct: {WEB_TASK}\nQuery: {x}" for x in HARRIER_Q]
        ours = enc(q + HARRIER_D)
        ref = _harrier_reference(ld, q + HARRIER_D)
        vec["card_q"], vec["card_d"] = ours[:2], ours[2:]
        same_vectors("card_reference_code", ours, ref)
        s_ours, s_ref = ours[:2] @ ours[2:].T, ref[:2] @ ref[2:].T
        checks.append({"name": "card_scores_vs_reference", "ok": float(np.abs(s_ours - s_ref).max()) <= tol,
                       "scores": s_ours.tolist(), "reference": s_ref.tolist(), "relevant_first":
                       bool(s_ours[0, 0] > s_ours[0, 1] and s_ours[1, 1] > s_ours[1, 0])})
    elif fam == "egemma2":
        m = ld.obj
        for pn, prefix in EGEMMA_PROMPTS.items():
            texts = EGEMMA_D if pn == "Document" else EGEMMA_Q
            ours = enc([prefix + t for t in texts])
            ref = m.encode(texts, prompt_name=pn, convert_to_numpy=True, normalize_embeddings=True)
            vec[f"card_{pn}"] = ours
            same_vectors(f"prompt_{pn}_vs_st_encode", ours, np.asarray(ref, dtype=np.float32))
        s = float((vec["card_SearchQuery"] @ vec["card_Document"].T)[0, 0])
        checks.append({"name": "card_query_document_similarity", "ok": s > 0.3, "score": s,
                       "note": "the card prints no score; a related pair must be clearly similar"})
    elif fam == "nomic":
        scores_check("card", [f"search_query: {x}" for x in NOMIC_Q], [f"search_document: {x}" for x in NOMIC_D],
                     NOMIC_EXPECTED[model])
    elif fam == "gte":
        E = enc(GTE_TEXTS)
        vec["card"] = E
        got = (E[:1] @ E[1:].T).tolist()
        diff = max(abs(g - e) for g, e in zip(got[0], GTE_EXPECTED[0]))
        checks.append({"name": "card", "ok": diff <= tol, "scores": got, "expected": GTE_EXPECTED,
                       "max_abs_diff": diff, "tol": tol})
    # a text alone vs inside one mixed-length batch
    texts = BATCH_EXTRA + QWEN3_D[:1] + HARRIER_D[:1]
    together = enc(texts)
    alone = np.vstack([enc([t]) for t in texts])
    cos = (together * alone).sum(axis=1)
    vec["batch_texts"] = together
    checks.append({"name": "alone_vs_mixed_batch", "ok": bool(cos.min() >= batch_cos), "min_cosine": float(cos.min()),
                   "threshold": batch_cos})
    # last token id
    tok = _tok(ld)
    want = next((v for k, v in LAST_TOKEN.items() if model.startswith(k)), None)
    ids = ld.tokenize(["hello world"])[0]
    want_id = tok.convert_tokens_to_ids(want) if want else None
    checks.append({"name": "last_token", "ok": want_id is not None and ids[-1] == want_id, "last_id": ids[-1],
                   "expected_token": want, "expected_id": want_id, "ids": ids})
    # norms
    allv = np.vstack([v for v in vec.values()])
    worst = float(np.abs(np.linalg.norm(allv, axis=1) - 1).max())
    checks.append({"name": "norms", "ok": worst <= 1e-3, "max_norm_error": worst})
    report = {"model": model, "backend": ld.spec.backend, "revision": ld.spec.revision, "device": ld.device,
              "dtype": ld.spec.dtype, "limit": ld.limit, "commit": ld.info.get("commit"),
              "ok": all(c["ok"] for c in checks), "checks": checks}
    return report, vec


def compare_vectors(a: dict[str, Any], b: dict[str, Any], *, tol: float = 0.01) -> dict[str, Any]:
    """Two check-vector sets of one model (e.g. GPU bf16 vs CPU float32): the largest score difference over every
    pair of vectors within each named set, and the smallest cosine between matching vectors."""
    import numpy as np

    out = {"ok": True, "per_set": {}}
    for k in sorted(set(a) & set(b)):
        A, B = np.asarray(a[k]), np.asarray(b[k])
        if A.shape != B.shape:
            out["per_set"][k] = {"ok": False, "error": f"shapes {A.shape} vs {B.shape}"}
            out["ok"] = False
            continue
        cos = float(((A * B).sum(axis=1)).min())
        sd = float(np.abs(A @ A.T - B @ B.T).max())
        ok = sd <= tol
        out["per_set"][k] = {"ok": ok, "min_cosine": cos, "max_score_diff": sd}
        out["ok"] &= ok
    out["missing"] = sorted(set(a) ^ set(b))
    return out
