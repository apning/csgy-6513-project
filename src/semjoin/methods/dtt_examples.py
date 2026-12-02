"""Example pairs for DTT, chosen by the shared LLM (docs/baselines-plan.md, section 1 "DTT"; decided 2026-12-01).

DTT needs a few (source, target) example pairs per column pair. We do not take them from the ground truth. Instead:

1. take a seeded random sample of ``sample_size`` source values (sampled from the sorted distinct values, so the
   sample does not depend on input order);
2. for each, list its ``n_choices`` nearest target values by rapidfuzz similarity (``scorer``, default ``WRatio``
   with rapidfuzz's default normalization);
3. ask the LLM to pick the matching candidate, or "none", as a lettered multiple-choice question (temperature 0,
   the client's default extra body, which turns thinking off). All questions go out concurrently via
   ``client.chat_many``;
4. confidence = the probability of the chosen letter, from the first answer token's top logprobs (the probabilities
   of every top token that spells that letter, e.g. "A" and " A", are summed);
5. keep the ``n_examples`` most confident picks that are not "none" (ties: sample order).

The picks are NOT ground truth and nothing is removed from scoring. The whole procedure (picks, confidences, raw
answers, LLM call/token counts) goes into ``meta``; its LLM cost counts toward DTT.

Exact prompt (one user message; ``{entity}`` is ``context["entity_type"]``, or "entity" without context; the
options are lettered A, B, ... and the last letter is always "none of these"):

    Which option is the same {entity} as the value below, possibly written differently? If none is, answer {none}.
    Value: {source}
    A. {candidate 1}
    B. {candidate 2}
    ...
    {none}. none of these
    Answer with the letter only.
"""
from __future__ import annotations

import math
import random
import re
import string
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

PROMPT = ("Which option is the same {entity} as the value below, possibly written differently? "
          "If none is, answer {none}.\nValue: {source}\n{options}\n{none}. none of these\n"
          "Answer with the letter only.")
MAX_TOKENS = None    # no cap: the server allows the model's full remaining context, so an answer is never cut off
                     # (it normally stops after one letter); an answer that still ends at the limit is not used
TOP_LOGPROBS = 20    # vLLM's default cap


@dataclass
class Question:
    source: str
    candidates: list[str]
    prompt: str
    answer: str = ""
    letter: str | None = None       # parsed letter, None if unparseable
    target: str | None = None       # chosen candidate, None for "none"/unparseable
    confidence: float | None = None  # P(chosen letter) from logprobs
    finish_reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def letters(n_choices: int) -> list[str]:
    if n_choices + 1 > 26:
        raise ValueError("at most 25 choices (letters A-Y plus the 'none' letter)")
    return list(string.ascii_uppercase[: n_choices + 1])


def build_prompt(source: str, candidates: Sequence[str], entity: str = "entity") -> str:
    ls = letters(len(candidates))
    opts = "\n".join(f"{l}. {c}" for l, c in zip(ls, candidates))
    return PROMPT.format(entity=entity, none=ls[len(candidates)], source=source, options=opts)


def sample_sources(source: Sequence[str], sample_size: int, seed: int) -> list[str]:
    vals = sorted(set(source))
    return random.Random(seed).sample(vals, min(sample_size, len(vals)))


def nearest_candidates(value: str, target: Sequence[str], n: int, scorer: str = "WRatio") -> list[str]:
    from rapidfuzz import fuzz, process, utils

    hits = process.extract(value, target, scorer=getattr(fuzz, scorer), processor=utils.default_process, limit=n)
    return [t for t, _, _ in hits]




def parse_letter(text: str, valid: Sequence[str]) -> str | None:
    """The chosen letter: the whole answer when it is just a letter (with punctuation), else the first standalone
    capital letter that is a valid option. Text before a closing </think> (thinking mode) is ignored."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    t = re.sub(r"^\s*(the\s+)?answer\s*(is)?\s*[:\-]?\s*", "", text, flags=re.IGNORECASE).strip()
    if t[:1].upper() in valid and not any(ch.isalnum() for ch in t[1:]):
        return t[:1].upper()
    m = re.search(r"\b([A-Z])\W*$", t)  # a letter that ends the answer ("... so the match is C.")
    if m and m.group(1) in valid:
        return m.group(1)
    return None


def _clean_tok(tok: str) -> str:
    return tok.strip().strip("().:*").upper()


def letter_probability(logprobs: list[dict[str, Any]] | None, letter: str) -> float | None:
    """P(letter) at the first answer token that spells the letter (summing variants like "A" / " A")."""
    if not logprobs:
        return None
    ends = [i for i, pos in enumerate(logprobs) if "</think>" in (pos.get("token") or "")]
    if ends:  # thinking mode: the answer starts after the reasoning
        logprobs = logprobs[ends[-1] + 1:]
    for pos in logprobs:
        if _clean_tok(pos.get("token", "")) != letter:
            continue
        top = pos.get("top") or {}
        p = sum(math.exp(lp) for tok, lp in top.items() if _clean_tok(tok) == letter and lp is not None)
        if p == 0.0 and pos.get("logprob") is not None:
            p = math.exp(pos["logprob"])
        return min(1.0, p)
    return None


def choose_examples(source: Sequence[str], target: Sequence[str], client, *, n_examples: int = 5,
                    sample_size: int = 30, n_choices: int = 5, scorer: str = "WRatio", seed: int = 0,
                    context: dict[str, Any] | None = None) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Return (example pairs, info for meta). ``client`` is a ``semjoin.llm.client.LLMClient`` (or FakeLLM)."""
    target = list(target)
    entity = str((context or {}).get("entity_type") or "entity")
    qs: list[Question] = []
    for s in sample_sources(source, sample_size, seed):
        cands = nearest_candidates(s, target, n_choices, scorer) if target else []
        if cands:
            qs.append(Question(s, cands, build_prompt(s, cands, entity)))
    reqs = [{"messages": [{"role": "user", "content": q.prompt}], "max_tokens": MAX_TOKENS, "temperature": 0.0,
             "logprobs": TOP_LOGPROBS, "seed": seed} for q in qs]
    resps = client.chat_many(reqs)
    for q, r in zip(qs, resps):
        valid = letters(len(q.candidates))
        q.answer, q.finish_reason = r.text, r.finish_reason
        # an answer cut off at the length limit is incomplete: never read a letter out of it
        q.letter = None if r.finish_reason == "length" else parse_letter(r.text, valid)
        if q.letter is not None:
            q.confidence = letter_probability(r.logprobs, q.letter)
            idx = valid.index(q.letter)
            q.target = q.candidates[idx] if idx < len(q.candidates) else None
    picks = [(i, q) for i, q in enumerate(qs) if q.target is not None]
    picks.sort(key=lambda iq: (-(iq[1].confidence if iq[1].confidence is not None else -1.0), iq[0]))
    chosen = picks[:n_examples]
    examples = [(q.source, q.target) for _, q in chosen]
    warnings = []
    if len(examples) < n_examples:
        warnings.append(f"LLM found only {len(examples)} of {n_examples} example pairs")
    n_no_lp = sum(1 for _, q in picks if q.confidence is None)
    if n_no_lp:
        warnings.append(f"{n_no_lp} picks had no logprobs for the chosen letter (ranked last)")
    info = {
        "procedure": "llm_multiple_choice",
        "prompt_template": PROMPT,
        "settings": {"n_examples": n_examples, "sample_size": sample_size, "n_choices": n_choices, "scorer": scorer,
                     "seed": seed, "max_tokens": MAX_TOKENS, "top_logprobs": TOP_LOGPROBS, "entity": entity},
        "n_asked": len(qs),
        "n_none": sum(1 for q in qs if q.letter is not None and q.target is None),
        "n_unparsed": sum(1 for q in qs if q.letter is None),
        "n_length_stopped": sum(1 for q in qs if q.finish_reason == "length"),
        "chosen": [{"source": q.source, "target": q.target, "confidence": q.confidence, "letter": q.letter}
                   for _, q in chosen],
        "questions": [{k: v for k, v in asdict(q).items() if k not in ("prompt", "extra")} for q in qs],
        "llm": client.stats_dict(),
        "warnings": warnings,
    }
    return examples, info
