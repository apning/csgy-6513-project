"""Re-ranking (our second stage): an embedding run (semjoin.methods.embed) supplies each source value's ``k`` nearest
targets; a stronger model then decides which of them, if any, refers to the same entity. Two re-rankers:

``Qwen3RerankMatcher`` (Qwen3-Reranker 0.6B / 4B / 8B, one GPU, no server): scores every (source, candidate) pair
separately with the model card's exact format::

    <|im_start|>system
    Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the
    answer can only be "yes" or "no".<|im_end|>
    <|im_start|>user
    <Instruct>: {instruction}
    <Query>: {query}
    <Document>: {document}<|im_end|>
    <|im_start|>assistant
    <think>

    </think>

(system line wrapped here for width; it is one line.) The score is P(yes) = softmax over the logits of the tokens
"no" and "yes" at the last position. Each source keeps its ``k`` candidates scored by P(yes); the highest is selected
when P(yes) >= ``threshold`` (0.5: the model's own yes/no decision).

``LLMRerankMatcher`` (the shared LLM through ``semjoin.llm.LLMClient``): one multiple-choice prompt per source value,
the ``k`` candidates labelled with letters A, B, ... in the embedding's order (closest first), and one more letter for
"none of the candidates" (k <= 25). Greedy (temperature 0), thinking off, no cap on the answer length. Each label is a
single token, so the first answer token decides the answer and its probabilities (the server's top logprobs, k + 1 of
them) score every option: each candidate is scored by its letter's probability, and the greedy letter is selected
(none for the "none" letter or an answer that is not one letter). Numbers were not used as labels: the Qwen tokenizer
writes 10 and up as several tokens, so a first token "1" would also stand for 10-19 and greedy could miss the most
likely complete answer. Every answer is kept in the meta. The prompt says that the match may be an older or newer
name, an abbreviation or an alternative form (added after the canary of 2026-12-03, where the model answered "none" for
renames such as call-sign changes 'WBGT-CA' -> 'WBGT-CD' in 247 of 388 "none" answers whose correct target was listed).

Context (``context=True``), the same information as the embedding methods' context: the entity type and the column
samples (10 source and 10 target values, the same seeded draw as semjoin.methods.embed). Both re-rankers see the
source value and a candidate together, so the context is given once: in the reranker's query (the source value's
context block, which names both columns' samples), and at the top of the LLM's prompt. ``entity_type=True`` (with
``context=False``): the entity type only, no column samples (reranker query "Entity type: {type}\nValue: {value}";
the LLM prompt names the type). The canaries of 2026-12-03 showed the column samples attracting false matches in the
re-rankers. Without either: the plain values and a generic wording ("the same entity").

Candidates: ``candidates`` names the embedding run folder (absolute, or relative to ``$SEMJOIN_RESULTS``, else
``./results``); the first ``k`` candidates by that run's rank are used. That run must have kept at least ``k``
(``--set k=100`` on the embedding run). The candidate run's settings fingerprint is recorded in the meta.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

from ..types import Match, MatchResult, ValueMatcher
from . import embed as E

RERANK_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                 'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_CANDIDATES = "embed-k100/qwen3emb_8b_ctx"


def rerank_content(instruction: str, query: str, document: str) -> str:
    """The model card's ``format_instruction`` (single newlines, a space after each colon)."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


# ---- candidates ----------------------------------------------------------------------------------------------
def candidates_dir(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(os.environ.get("SEMJOIN_RESULTS") or "results", path)


def load_candidates(run_dir: str, task: str, source: Sequence[str], k: int) -> tuple[dict[str, list[str]], dict]:
    """Each source value's first ``k`` candidates (closest first) from an embedding run's ``<task>/matches.jsonl``,
    and facts about that run. Fails when the run is missing, kept fewer than ``k`` where more targets exist, or lacks
    a source value."""
    p = os.path.join(run_dir, task, "matches.jsonl")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no candidates for {task}: {p} does not exist (run the embedding method first)")
    by: dict[str, list[tuple[int, str]]] = {}
    with open(p) as f:
        for line in f:
            m = json.loads(line)
            by.setdefault(m["source"], []).append((int((m.get("evidence") or {}).get("rank", 0)), m["target"]))
    info: dict[str, Any] = {"run_dir": run_dir}
    try:
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        info.update(fingerprint=cfg.get("fingerprint"), method=cfg.get("method"))
    except (OSError, ValueError):
        info["fingerprint"] = None
    out: dict[str, list[str]] = {}
    for s in source:
        if s not in by:
            raise ValueError(f"candidate run {run_dir} has no candidates for source value {s!r} of {task}")
        c = [t for _, t in sorted(by[s])]
        out[s] = c[:k]
    info["k_available"] = max(len(v) for v in by.values())  # what the embedding run kept per source
    return out, info


def _check_k(info: dict, k: int, n_targets: int) -> None:
    if info["k_available"] < min(k, n_targets):
        raise ValueError(f"candidate run {info['run_dir']} kept {info['k_available']} candidates per source, fewer "
                         f"than k={k}: re-run the embedding method with --set k={k} or more")


def _samples(source, target, context: dict, seed: int, n: int) -> tuple[list[str], list[str]]:
    task = str(context.get("task") or "")
    return (E.column_samples(source, n, seed, f"{task}:source"), E.column_samples(target, n, seed, f"{task}:target"))


# ---- Qwen3-Reranker ------------------------------------------------------------------------------------------
_RMODELS: dict[tuple[str, str, str], Any] = {}
_RLOCK = threading.Lock()


def load_reranker(model: str, device: str, dtype: str):
    """(tokenizer, model, n_params, load_seconds, first_load_seconds); once per process."""
    key = (model, device, dtype)
    with _RLOCK:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if key in _RMODELS:
            tok, mdl, n, first = _RMODELS[key]
            return tok, mdl, n, 0.0, first
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dkw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
        mdl = AutoModelForCausalLM.from_pretrained(model, **{dkw: getattr(torch, dtype)}).to(device).eval()
        n = sum(p.numel() for p in mdl.parameters())
        first = time.time() - t0
        _RMODELS[key] = (tok, mdl, n, first)
        return tok, mdl, n, first, first


def rerank_ids(tok, contents: Sequence[str], max_length: int) -> list[list[int]]:
    """prefix + content + suffix token ids, as the model card builds them. Never cut: too long fails."""
    pre = tok.encode(RERANK_PREFIX, add_special_tokens=False)
    suf = tok.encode(RERANK_SUFFIX, add_special_tokens=False)
    body = tok(list(contents), add_special_tokens=False)["input_ids"]
    ids = [pre + list(b) + suf for b in body]
    too_long = [x for x in ids if len(x) > max_length]
    if too_long:
        raise ValueError(f"{len(too_long)} reranker inputs longer than max_length={max_length} tokens; inputs are "
                         "never cut: raise max_length")
    return ids


def p_yes(tok, mdl, ids: list[list[int]], *, device: str, max_batch_tokens: int, max_batch_size: int):
    """P(yes) for every input (numpy float array) and stats. Only the last position's logits for "no" and "yes" are
    computed (the language-model head on the final hidden state), the same numbers as the card's full-logits code."""
    import torch

    no_id, yes_id = tok.convert_tokens_to_ids("no"), tok.convert_tokens_to_ids("yes")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    def forward(inp, att):
        h = mdl.model(input_ids=inp, attention_mask=att).last_hidden_state[:, -1]
        two = mdl.lm_head(h)[:, [no_id, yes_id]].float()
        return torch.log_softmax(two, dim=1)[:, 1:].exp()

    out, st = E.run_batches(ids, pad_id=pad_id, device=device, forward=forward, max_batch_tokens=max_batch_tokens,
                            max_batch_size=max_batch_size)
    return out[:, 0], st


class Qwen3RerankMatcher(ValueMatcher):
    """Qwen3-Reranker over an embedding run's candidates; see the module docstring."""

    name = "qwen3_rerank"
    fingerprint_env = ()

    @dataclass
    class Config:
        model: str = "Qwen/Qwen3-Reranker-0.6B"
        candidates: str = DEFAULT_CANDIDATES  # embedding run folder (module docstring)
        k: int = 20                       # candidates re-ranked per source value
        context: bool = False             # entity type + column samples
        entity_type: bool = False         # entity type only (no column samples); used when context is False
        instruction: str = E.INSTRUCTION  # the same task sentence as the embedding methods
        threshold: float = 0.5            # select the best candidate when P(yes) >= threshold
        n_samples: int = 10               # column samples per column (context only), as the embedding runs
        seed: int = 0
        device: str = "auto"
        dtype: str = "auto"
        max_length: int = 8192
        max_batch_tokens: int = 131072
        max_batch_size: int = 16384

    def __init__(self, config: "Qwen3RerankMatcher.Config | None" = None, *, scorer=None):
        super().__init__(config or self.Config())
        self._scorer = scorer  # tests: list of contents -> list of P(yes); bypasses the model

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        c = self.config
        t0 = time.time()
        ctx = context or {}
        if not source or not target:
            return MatchResult([], {"warnings": ["empty source or target column"]})
        cands, cinfo = load_candidates(candidates_dir(c.candidates), str(ctx.get("task") or ""), source, c.k)
        _check_k(cinfo, c.k, len(target))
        ss, ts = _samples(source, target, ctx, c.seed, c.n_samples) if c.context else ([], [])
        pairs: list[tuple[str, str, int]] = []
        contents: list[str] = []
        for s in source:
            if c.context:
                q = E.context_body(s, ctx.get("entity_type"), ss, ts, c.n_samples, c.n_samples)
            elif c.entity_type:
                q = E.context_body(s, ctx.get("entity_type"), [], [], 0, 0)  # "Entity type: ...\nValue: ..."
            else:
                q = s
            for r, t in enumerate(cands[s]):
                pairs.append((s, t, r))
                contents.append(rerank_content(c.instruction, q, t))
        meta: dict[str, Any] = {"model": c.model, "k": c.k, "context": c.context, "entity_type": c.entity_type,
                                "candidates": cinfo,
                                "example_content": contents[0] if contents else None}
        if self._scorer is not None:
            scores = list(self._scorer(contents))
        else:
            import torch

            device = E.pick_device(c.device)
            dtype = c.dtype if c.dtype != "auto" else ("bfloat16" if device.startswith("cuda") else "float32")
            tok, mdl, n_params, load_s, first = load_reranker(c.model, device, dtype)
            ids = rerank_ids(tok, contents, c.max_length)
            arr, st = p_yes(tok, mdl, ids, device=device, max_batch_tokens=c.max_batch_tokens,
                            max_batch_size=c.max_batch_size)
            scores = [float(x) for x in arr]
            gpu_peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.startswith("cuda") else None
            meta.update(device=device, dtype=dtype, load_seconds=load_s, scoring=st)
            meta["cost"] = {"local_model": c.model, "local_model_params": n_params,
                            "local_model_flops": 2 * n_params * st["input_tokens"],
                            "local_model_input_tokens": st["input_tokens"],
                            "local_model_padded_tokens": st["padded_tokens"],
                            "local_model_seconds": st["encode_seconds"], "local_model_load_seconds": load_s,
                            "model_first_load_seconds": first, "device": device, "dtype": dtype,
                            "gpu_peak_allocated_mib_device_process": gpu_peak}
        if any(math.isnan(x) for x in scores):
            raise ValueError("NaN reranker score")
        best: dict[str, int] = {}
        for i, (s, _, _) in enumerate(pairs):
            if s not in best or scores[i] > scores[best[s]]:
                best[s] = i
        ms = [Match(s, t, scores[i], best[s] == i and scores[i] >= c.threshold, {"stage1_rank": r})
              for i, (s, t, r) in enumerate(pairs)]
        meta.update(n_pairs=len(pairs), n_selected=sum(m.selected for m in ms), wall_time_s=time.time() - t0)
        return MatchResult(ms, meta)


# ---- the shared LLM, multiple choice -------------------------------------------------------------------------
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_K_LLM = len(LETTERS) - 1  # one letter is "none of them"


def labels(k: int) -> tuple[list[str], str]:
    """(the candidates' letters, the letter of "none of them"). Each label is a single token, so the first answer
    token decides the answer and its probabilities score every option."""
    if not 1 <= k <= MAX_K_LLM:
        raise ValueError(f"the LLM re-ranker labels candidates with single letters: k must be 1..{MAX_K_LLM}, got {k}")
    return list(LETTERS[:k]), LETTERS[k]


def llm_prompt(source_value: str, candidates: Sequence[str], *, entity_type: str | None = None,
               source_samples: Sequence[str] = (), target_samples: Sequence[str] = ()) -> str:
    """The multiple-choice prompt. entity_type and the samples are given only with context."""
    thing = entity_type or "entity"
    labs, none = labels(len(candidates))
    lines = ["Below is a value from a table column and a list of candidate values from another column.",
             "The matching candidate may be written differently from the value: it may be an older or newer name, an "
             "abbreviation, or an alternative form of the same entity's name."]
    if entity_type:
        lines.append(f"The values are names of {entity_type} entities.")
    if source_samples:
        lines.append("Other values in the value's column: " + "; ".join(source_samples))
    if target_samples:
        lines.append("Other values in the candidates' column: " + "; ".join(target_samples))
    lines += ["", f"Value: {source_value}", "", "Options:"]
    lines += [f"{a}. {t}" for a, t in zip(labs, candidates)]
    lines.append(f"{none}. None of the candidates")
    lines += ["", f"Which option refers to the same {thing} as the value? Answer with the option's letter only."]
    return "\n".join(lines)


_LET = re.compile(r"^\s*([A-Z])\s*[.)]?\s*$")


def parse_answer(text: str, k: int) -> str | None:
    """The chosen letter (one of the k candidates' or the "none" letter), or None when the answer is not one letter."""
    m = _LET.match(text or "")
    if not m:
        return None
    labs, none = labels(k)
    return m.group(1) if m.group(1) in labs or m.group(1) == none else None


def label_probabilities(logprobs: list[dict[str, Any]] | None, letters: Sequence[str]) -> dict[str, float] | None:
    """P(each letter) at the first answer token, from the server's top logprobs (a letter written with a leading
    space counts as the same letter). A letter outside the returned top list gets 0. None without logprobs."""
    if not logprobs:
        return None
    top = logprobs[0].get("top") or {}
    first = logprobs[0]
    top = {**top, first.get("token"): first.get("logprob")} if first.get("token") is not None else top
    out = {a: 0.0 for a in letters}
    for tok, lp in top.items():
        if tok is not None and lp is not None and tok.strip() in out:
            out[tok.strip()] += math.exp(lp)
    return out


class LLMRerankMatcher(ValueMatcher):
    """The shared LLM picks among an embedding run's candidates by letter; see the module docstring."""

    name = "llm_rerank"

    @dataclass
    class Config:
        candidates: str = DEFAULT_CANDIDATES
        k: int = 20                       # at most 25 (single-letter labels)
        context: bool = False             # entity type + column samples
        entity_type: bool = False         # entity type only (no column samples); used when context is False
        n_samples: int = 10
        seed: int = 0
        model: str | None = None          # default: $SEMJOIN_LLM_MODEL
        max_tokens: int | None = None     # None: no cap (the server allows the model's full remaining context)
        top_logprobs: int = 32            # first-token probabilities requested (>= k + 1; vLLM needs --max-logprobs >= this)
        letters_only: bool = False        # the server may only answer one option letter (vLLM structured outputs,
                                          # "choice"); vLLM applies it before reporting logprobs, so the option
                                          # probabilities are renormalized over the letters
        prefill: str | None = None        # text that starts the model's reply (e.g. Inkling 2's answer-message
                                          # header, which skips its thinking message): the prompt goes to the
                                          # completions endpoint as the server's rendered chat prompt + this text

    def __init__(self, config: "LLMRerankMatcher.Config | None" = None, *, client=None):
        super().__init__(config or self.Config())
        labels(self.config.k)  # validates k
        if self.config.top_logprobs < self.config.k + 1:
            raise ValueError(f"top_logprobs must be at least k + 1 = {self.config.k + 1}")
        self._client = client

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        from ..llm.client import LLMClient

        c = self.config
        t0 = time.time()
        ctx = context or {}
        if not source or not target:
            return MatchResult([], {"warnings": ["empty source or target column"]})
        cands, cinfo = load_candidates(candidates_dir(c.candidates), str(ctx.get("task") or ""), source, c.k)
        _check_k(cinfo, c.k, len(target))
        ss, ts = _samples(source, target, ctx, c.seed, c.n_samples) if c.context else ([], [])
        prompts = [llm_prompt(s, cands[s], entity_type=ctx.get("entity_type") if (c.context or c.entity_type) else None,
                              source_samples=[v for v in ss if v != s][:c.n_samples],
                              target_samples=ts[:c.n_samples]) for s in source]
        cl = self._client or LLMClient(model=c.model)
        # every option's probability at the first answer token: k candidates + "none" (more requested, so that rare
        # letters are not pushed out of the top list by non-letter tokens)
        reqs = [{"messages": [{"role": "user", "content": p}], "max_tokens": c.max_tokens, "temperature": 0.0,
                 "logprobs": c.top_logprobs, "seed": c.seed} for p in prompts]
        if c.prefill:  # rendered by the server itself (its template), then the reply's start appended
            from concurrent.futures import ThreadPoolExecutor

            pre = cl.tokenize_text(c.prefill)
            with ThreadPoolExecutor(max_workers=min(cl.concurrency, len(prompts))) as ex:
                ids = list(ex.map(lambda p: cl.tokenize_chat([{"role": "user", "content": p}]), prompts))
            ctx_len = cl.max_model_len() if c.max_tokens is None else None
            # the completions endpoint reads max_tokens None as 16: no cap = the rest of the context
            reqs = [{"prompt": x + pre, "max_tokens": c.max_tokens if c.max_tokens is not None else ctx_len - len(x + pre),
                     "temperature": 0.0, "logprobs": c.top_logprobs, "seed": c.seed} for x in ids]
        if c.letters_only:  # added only when set, so the requests (and cache keys) of other runs are unchanged
            for r, s in zip(reqs, source):
                labs, none = labels(len(cands[s]))
                r["extra"] = {"structured_outputs": {"choice": labs + [none]}}
        resps = cl.complete_many(reqs) if c.prefill else cl.chat_many(reqs)
        ms: list[Match] = []
        n_none = n_bad = n_no_lp = n_missing = 0
        answers = []
        for s, r in zip(source, resps):
            labs, none = labels(len(cands[s]))
            a = None if r.truncated else parse_answer(r.text, len(cands[s]))
            probs = label_probabilities(r.logprobs, labs + [none])
            answers.append({"source": s, "answer": r.text, "letter": a, "finish_reason": r.finish_reason,
                            "p_none": probs.get(none) if probs else None})
            if a is None:
                n_bad += 1
            elif a == none:
                n_none += 1
            if probs is None:
                n_no_lp += 1
            elif any(probs[x] == 0.0 for x in labs):
                n_missing += 1
            for i, (lab, t) in enumerate(zip(labs, cands[s])):
                ms.append(Match(s, t, probs[lab] if probs else 0.0, a == lab,
                                {"letter": lab, "stage1_rank": i, "answer": r.text} if a == lab else
                                {"letter": lab, "stage1_rank": i}))
        warnings = []
        if n_bad:
            warnings.append(f"{n_bad} answers were not one option letter (no match selected for them)")
        if n_no_lp:
            warnings.append(f"{n_no_lp} answers had no logprobs (their candidates scored 0)")
        if n_missing:
            warnings.append(f"{n_missing} answers: some option letters were outside the returned top logprobs "
                            "(scored 0; raise the server's --max-logprobs if k + 1 exceeds it)")
        meta = {"k": c.k, "context": c.context, "entity_type": c.entity_type, "candidates": cinfo,
                "example_prompt": prompts[0],
                "n_sources": len(source), "n_chosen": sum(m.selected for m in ms), "n_none": n_none,
                "n_unreadable": n_bad, "answers": answers, "llm": cl.stats_dict(), "warnings": warnings,
                "wall_time_s": time.time() - t0}
        return MatchResult(ms, meta)
