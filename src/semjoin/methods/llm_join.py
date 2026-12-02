"""LLM joins of Trummer, "Implementing Semantic Join Operators Efficiently" (arXiv 2510.08489).

Port of the upstream code (github.com/itrummer/llmjoins, MIT License, Copyright (c) 2024 Immanuel; full notice in
THIRD_PARTY_NOTICES.md; ``llmjoin/real/{tuple,block,adaptive}_join.py`` and
``llmjoin/common/tuning.py``) onto the shared LLM client. Three variants:

* ``tuple``    Algorithm 1: one Yes/No call per (source, target) pair. Quality reference for tiny tasks only.
* ``block``    Algorithm 2: one call per pair of value batches, batch sizes from Lemmas 5.4-5.5 at a fixed
               selectivity estimate (default 1.0, as in the code). An overflow is an error.
* ``adaptive`` Algorithm 3 (default): block join starting from an optimistic selectivity estimate (0.001, the
               code's default); after an overflow the estimate is multiplied by alpha (4) and the WHOLE join is
               restarted with new batch sizes; results of the overflowed pass are discarded. ``restart="pair"``
               (not in the paper) instead re-splits only the batch pairs that overflowed.

Collection 1 is ``source`` (the messy side), collection 2 is ``target`` (the reference side).

Prompts (kept verbatim from the code; ``{predicate}`` is the join condition, ``{i}`` 1-based indexes, values
escaped as described below):

Block prompt (lines joined by "\\n")::

    Find indexes x,y where x is the number of an entry in collection 1 and y the number of an entry in collection 2 such that {predicate} (make sure to catch all pairs!)!
    Separate index pairs by semicolons.
    Write each pair as x,y using only the entry numbers (for example: 3,7; 12,5). Do not repeat the entries, explain, or write anything other than the pairs. If no entries match, write only "Finished".   <- ADDED
    Write "Finished" after the last pair!
    Text Collection 1:
    1: {source value}
    ...
    Text Collection 2:
    1: {target value}
    ...
    Index pairs:

sent as one user message with ``stop=["Finished"]``, temperature 0, and ``max_tokens = t - prompt tokens``.

Tuple prompt::

    Is the following true ("Yes"/"No"): {predicate}?
    Text 1: {source value}
    Text 2: {target value}
    Reply with only "Yes" or "No".   <- ADDED
    Answer:

sent with ``max_tokens=8`` (the code used 1). A pair is selected when the first standalone Yes/No is "Yes".

DEVIATIONS from the paper's prompts (decided 2026-12-02, after a test run with Qwen3-32B): the
ADDED format lines (``Config.format_hint=False`` restores the exact wording; ``format_hint_version=1`` the
first, one-line block hint used in the canaries; the stronger wording and the tuple line are from the same day, at
the team's request: output format only, nothing about which pairs to choose), and the tuple join's 8-token answer
(``tuple_max_tokens=1`` restores it). With the paper's exact prompts Qwen3-32B wrote "x:y" pairs, sometimes wrote
the values out instead of indexes (overflows), and began ~48% of tuple answers with "Answer" instead of Yes/No.

Also not in the paper (2026-12-02, after code review and test runs):
* RUNAWAY answers: a truncated answer that is not a plain index-pair list, that repeats a pair or names an index
  outside the batch (a decoding loop such as "3,7; 3,7; ..."), or that overflows although the output room covers
  every possible pair (estimate >= 1, or a 1x1 batch pair), is not treated as a selectivity signal. Its batch pair alone is
  split in half and re-asked (recursively; a 1x1 pair that still runs away is dropped and counted). Real overflows
  (clean index lists filling the room) still trigger the paper's full restart. Without this, one looping answer on a
  large task forces ever-larger passes (TelevisionStation: ~25k calls per pass at estimate 1).
* The estimate grows by alpha without a cap, as in Algorithm 3 (an earlier version capped it at 1).
* Token sizes (s1, s2, s3) use the index width of the batches, not of the whole lists (one token per digit in
  Qwen-style tokenizers; the widest index inflated call counts by 12-58%).
* Predicate: "the two values refer to the same <entity type>" (e.g. "the same galaxy"); "(entity type: Galaxy)" was
  read as "both are galaxies" by Qwen3-32B in the tuple join.

Predicate (neutral, from ``context["entity_type"]``; the code's experiments pass a predicate string per task)::

    the two values refer to the same {entity type, ordinary words lower-cased}

or, without an entity type, ``the two values refer to the same real-world entity``. ``Config.predicate`` overrides.

Fixes relative to the upstream code (none changes the algorithm; see docs/baselines-plan.md section 1):
 1. Token sizes use the served model's tokenizer (via the client), not gpt-4o's. s1/s2 are measured on the
    formatted prompt lines ("\\n{index}: {value}", widest index), p on the chat-formatted static prompt plus the
    "Finished" terminator, s3 (output tokens per index pair) on "x,y; " strings instead of assuming 4.
 2. Parser: regex ``(\\d+)\\s*,\\s*(\\d+)`` on the text before "Finished", duplicates removed, out-of-range indexes
    dropped (and counted). Digits in a preamble no longer merge into the first index.
 3. An overflow (finish_reason "length") never contributes pairs: the pass is discarded (full restart) or the batch
    pair re-split (pair mode). Overflows are counted in ``meta``.
 4. Batch sizes that reach 0 raise ``LLMJoinError`` with a clear message instead of an opaque crash; looping
    answers are handled as runaways (below) instead of an endless restart loop.
 5. Inputs are cleaned strings (``semjoin.clean``); line breaks inside a value are escaped ("\\n" -> "\\\\n") so
    the numbered list stays intact.
 6. t, alpha, the starting estimate, the per-pair output size are settings; t is checked against the server's
    context length.
 7. No retry loop / ``BaseException`` (the client retries).
 8. Batch sizes are capped at the list sizes; when one side is capped, the other is re-solved from the same token
    budget equation (Lemma 5.4) so the freed budget is used.
 Plus: all calls of one pass (independent batch pairs, or all tuple pairs) go out concurrently via
 ``client.chat_many`` so a GPU server stays busy. Unlike the sequential code, a full-restart pass therefore issues
 all its calls before the overflow is seen; ``meta["discarded_calls"]`` counts them.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from ..llm.client import LLMClient, LLMResponse
from ..types import Match, MatchResult, ValueMatcher

STOP = "Finished"
# "x,y" as the prompt asks; also "x:y", which Qwen3 writes (it copies the "1: value" list numbering). Observed in
# a test run (2026-12-01). The separator actually used is counted in parse stats.
# A colon only counts without spaces ("12:13"), so echoed list lines like "3: 2nd Avenue" are not read as pairs.
PAIR_RE = re.compile(r"(?<![\w.])(\d+)([ \t]*,[ \t]*|:)(\d+)(?!\w|\.\w)")
_LINEBREAKS = {"\n": "\\n", "\r": "\\r", "\v": "\\v", "\f": "\\f", "\x1c": "\\x1c", "\x1d": "\\x1d",
               "\x1e": "\\x1e", "\x85": "\\x85", " ": "\\u2028", " ": "\\u2029"}
_LB_RE = re.compile("[" + "".join(_LINEBREAKS) + "\\\\]")


class LLMJoinError(RuntimeError):
    """The join cannot complete under the given settings (budget too small, overflow at estimate 1, ...)."""


# ---- prompts (verbatim from the upstream code) -------------------------------------------------------------------
def escape_value(v: str) -> str:
    """Make a value safe for one numbered prompt line: backslashes doubled, line breaks written as escapes."""
    return _LB_RE.sub(lambda m: "\\\\" if m.group(0) == "\\" else _LINEBREAKS[m.group(0)], v)


# Added after the paper's format line unless Config.format_hint=False (2026-12-02). Reason: Qwen3-32B often
# ignored the paper's answer format (test run: 'x:y' pairs, values written out instead of indexes, which
# caused overflows). Strengthened the same day (output format only; nothing about which pairs to
# pick). Paper wording otherwise unchanged.
FORMAT_HINT = ('Write each pair as x,y using only the entry numbers (for example: 3,7; 12,5). Do not repeat the '
               'entries, explain, or write anything other than the pairs. If no entries match, write only "Finished".')
TUPLE_FORMAT_HINT = 'Reply with only "Yes" or "No".'
_HINT_EXAMPLE_PAIRS = {(2, 6), (11, 4)}  # FORMAT_HINT's example "3,7; 12,5", 0-based: an answer of only these is a copy
# version 1 = the first, one-line hint used in the first test runs (block prompt only)
FORMAT_HINT_V1 = 'Write each pair as x,y using only the entry numbers (for example: 3,7; 12,5), with no other text.'


def block_prompt(block_1: Sequence[str], block_2: Sequence[str], predicate: str, format_hint: bool = True,
                 hint_version: int = 2) -> str:
    parts = [('Find indexes x,y where x is the number of an entry in collection 1 '
              f'and y the number of an entry in collection 2 such that {predicate} '
              '(make sure to catch all pairs!)!'),
             'Separate index pairs by semicolons.']
    if format_hint:
        parts.append(FORMAT_HINT if hint_version >= 2 else FORMAT_HINT_V1)
    parts += ['Write "Finished" after the last pair!',
             'Text Collection 1:']
    parts += [f'{i}: {v}' for i, v in enumerate(block_1, 1)]
    parts += ['Text Collection 2:']
    parts += [f'{i}: {v}' for i, v in enumerate(block_2, 1)]
    parts += ['Index pairs:']
    return '\n'.join(parts)


def tuple_prompt(value_1: str, value_2: str, predicate: str, format_hint: bool = True, hint_version: int = 2) -> str:
    lines = [f'Is the following true ("Yes"/"No"): {predicate}?', f'Text 1: {value_1}', f'Text 2: {value_2}']
    if format_hint and hint_version >= 2:
        lines.append(TUPLE_FORMAT_HINT)
    return '\n'.join(lines + ['Answer:'])


# ---- batch sizes (Lemmas 5.4-5.5; formula as in llmjoin/common/tuning.py) ----------------------------------------
def optimal_block_size(s1: float, s2: float, s3: float, t: float, p: float, estimate: float) -> tuple[int, int]:
    """Unchanged from the code: b1 from Lemma 5.5, b2 from Lemma 5.4, with t - p tokens for tuples + output."""
    estimate = max(estimate, 0.0000001)
    if t - p <= 0:
        return 0, 0
    b1 = math.floor((math.sqrt(s1 * s1 * s2 * s2 + s1 * s2 * s3 * estimate * (t - p)) - s1 * s2)
                    / (s1 * s3 * estimate))
    b2 = math.floor(((t - p) - b1 * s1) / (s2 + b1 * s3 * estimate))
    return b1, b2


def capped_block_size(s1: float, s2: float, s3: float, t: float, p: float, estimate: float, r1: int,
                      r2: int) -> tuple[int, int]:
    """``optimal_block_size`` capped at the list sizes r1, r2; a capped side frees budget for the other side, which
    is re-solved from b1*s1 + b2*s2 + b1*b2*s3*e = t - p (Lemma 5.4 and its mirror)."""
    b1, b2 = optimal_block_size(s1, s2, s3, t, p, estimate)
    e = max(estimate, 0.0000001)
    if t - p > 0 and (b1 < 1 or b2 < 1):
        # the unconstrained optimum is below 1 on one side (e.g. long source values, short targets); a batch of 1
        # on that side may still fit: clamp it and re-solve the other side from the same budget
        if b1 < 1:
            b1 = 1
            b2 = math.floor(((t - p) - s1) / (s2 + s3 * e))
        else:
            b2 = 1
            b1 = math.floor(((t - p) - s2) / (s1 + s3 * e))
        if b1 < 1 or b2 < 1:
            return 0, 0
    if b1 > r1:
        b1 = r1
        b2 = math.floor(((t - p) - b1 * s1) / (s2 + b1 * s3 * e))
    if b2 > r2:
        b2 = r2
        b1 = min(r1, math.floor(((t - p) - b2 * s2) / (s1 + b2 * s3 * e)))
    return b1, b2


# ---- parsing ------------------------------------------------------------------------------------------------------
def parse_pairs(text: str, n1: int, n2: int) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """0-based (x, y) index pairs from an answer. Only text before "Finished" counts; duplicates and out-of-range
    indexes are dropped. Returns (pairs, counts)."""
    k = text.find(STOP)
    if k >= 0:
        text = text[:k]
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    c = {"found": 0, "duplicates": 0, "out_of_range": 0, "colon_sep": 0}
    for xs, sep, ys in PAIR_RE.findall(text):
        c["found"] += 1
        c["colon_sep"] += sep == ":"
        x, y = int(xs) - 1, int(ys) - 1
        if not (0 <= x < n1 and 0 <= y < n2):
            c["out_of_range"] += 1
            continue
        if (x, y) in seen:
            c["duplicates"] += 1
            continue
        seen.add((x, y))
        out.append((x, y))
    return out, c


_YESNO_RE = re.compile(r'(?<!/)(?<!/")\b(yes|no)\b(?!"?/)', re.IGNORECASE)  # skips an echoed "Yes"/"No"


# the prompt's own Yes/No wording echoed back (whole, or cut off anywhere by the token limit) is not an answer
_ECHO_TEMPLATES = ('reply with only "yes" or "no".', 'is the following true ("yes"/"no"):')
_ECHO_RE = re.compile(r'"?yes"?\s*(?:or|/)\s*"?no"?', re.IGNORECASE)


def _strip_echo_prefix(text: str) -> str:
    """Remove, at the start of the answer (after an optional "Answer:"), any prefix of the prompt's own lines."""
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"^answer\s*:\s*", "", t, flags=re.IGNORECASE)
    low = t.lower()
    for tpl in _ECHO_TEMPLATES:
        k = 0
        while k < min(len(low), len(tpl)) and low[k] == tpl[k]:
            k += 1
        if k >= 5 and (k == len(low) or k == len(tpl)):  # the answer starts with (a cut-off copy of) that line
            return t[k:]
    return t


def parse_yes(text: str) -> bool | None:
    """The first standalone Yes/No in the answer (Qwen3 often starts with "Answer: Yes"); an echoed "Yes"/"No"
    from the question, or an echo of 'Reply with only "Yes" or "No".' cut off anywhere, is skipped."""
    text = _ECHO_RE.sub(" ", _strip_echo_prefix(text))
    m = _YESNO_RE.search(text)
    return None if m is None else m.group(1).lower() == "yes"


_INDEX_LIST_RE = re.compile(r"(?:\s*index pairs:)?[\s\d,:;()\[\]]*", re.IGNORECASE)  # fullmatch: linear time


def is_index_list(text: str) -> bool:
    """True if an answer is only index pairs (digits, separators, whitespace), i.e. the model followed the format."""
    return _INDEX_LIST_RE.fullmatch(text.split(STOP)[0]) is not None


def _complete_part(text: str) -> str:
    """A truncated answer up to its last separator (";" or a line break): the cut can land inside the last pair
    ("3,12" cut to "3,1")."""
    k = max(text.rfind(";"), text.rfind("\n"))
    return text[:k] if k >= 0 else ""


def is_looping(text: str, n1: int, n2: int) -> bool:
    """True if a (truncated) answer repeats an index pair or names an index outside the batch: a clean list never
    does, so such an answer is a decoding loop or nonsense, not a selectivity signal. Only the complete part of the
    answer is checked."""
    _, c = parse_pairs(_complete_part(text), n1, n2)
    return c["duplicates"] > 0 or c["out_of_range"] > 0


def is_real_overflow(text: str, completion_tokens: int, n1: int, n2: int, s3: float) -> bool:
    """A truncated answer is a REAL overflow (the paper's selectivity signal) only if it is a clean list of distinct,
    in-range pairs that fills most of the output room: its pairs account for at least half of the tokens written.
    Separator or whitespace loops (";;;;", "1,; 1,;", blank lines), empty answers and a few pairs followed by a loop
    are runaways."""
    part = _complete_part(text)
    if not is_index_list(part) or is_looping(text, n1, n2):
        return False
    pairs, _ = parse_pairs(part, n1, n2)
    return len(pairs) * s3 >= 0.5 * max(completion_tokens, 1)


def _partition(idx: Sequence[int], size: int) -> list[list[int]]:
    return [list(idx[i:i + size]) for i in range(0, len(idx), size)]


# ---- the matcher --------------------------------------------------------------------------------------------------
class LLMJoinMatcher(ValueMatcher):
    name = "llm_join"

    @dataclass
    class Config:
        variant: str = "adaptive"          # "adaptive" | "block" | "tuple"
        t: int = 4000                      # tokens per call (prompt + output); the code's default
        alpha: float = 4.0                 # growth factor of the selectivity estimate (Algorithm 3)
        selectivity: float | None = None  # starting estimate; None = 0.001 (adaptive) / 1.0 (block), as in code
        restart: str = "full"              # "full" (paper) | "pair" (re-split only the overflowed batch pair)
        temperature: float = 0.0
        model: str | None = None           # None = SEMJOIN_LLM_MODEL
        predicate: str | None = None       # join condition; None = built from context["entity_type"]
        # "the same galaxy" rather than "the same entity (entity type: Galaxy)", which Qwen3-32B read as "both are
        # galaxies" in the tuple join (a test run: "Yes." to two different galaxies)
        predicate_template: str = "the two values refer to the same {entity_type}"
        predicate_fallback: str = "the two values refer to the same real-world entity"
        tuple_max_tokens: int = 8          # code: 1; Qwen3 often spends its first tokens on "Answer:" (2026-12-02)
        format_hint: bool = True           # add the format instructions; False = the paper's exact wording
        format_hint_version: int = 2       # 2 = FORMAT_HINT + TUPLE_FORMAT_HINT (2026-12-02); 1 = FORMAT_HINT_V1 only
        tuple_chunk: int = 20000           # tuple requests handed to chat_many at a time (memory bound only)
        check_context_len: bool = True     # fail early if t exceeds the server's max_model_len

    def __init__(self, config: "LLMJoinMatcher.Config | None" = None, client: LLMClient | None = None):
        super().__init__(config or self.Config())
        c = self.config
        if c.variant not in ("adaptive", "block", "tuple"):
            raise ValueError(f"variant must be adaptive|block|tuple, got {c.variant!r}")
        if c.restart not in ("full", "pair"):
            raise ValueError(f"restart must be full|pair, got {c.restart!r}")
        if c.alpha <= 1:
            raise ValueError("alpha must be > 1")
        if c.selectivity is not None and c.selectivity <= 0:
            raise ValueError("selectivity must be > 0 (the estimate is multiplied by alpha after an overflow)")
        self._client = client

    # -- helpers ------------------------------------------------------------------------------------------------
    def predicate(self, context: dict[str, Any] | None) -> str:
        c = self.config
        if c.predicate:
            return c.predicate
        et = (context or {}).get("entity_type")
        if not et:
            return c.predicate_fallback
        # lower-case ordinary words, keep acronyms: "NCAA Team Season" -> "NCAA team season"
        et = " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in str(et).split())
        return c.predicate_template.format(entity_type=et)

    def _sizes(self, cl: LLMClient, src: list[str], tgt: list[str], predicate: str,
               w1: int | None = None, w2: int | None = None) -> dict[str, float]:
        """Average tokens per list line (s1, s2) and per output pair (s3), and the static prompt (p), for index
        numbers of w1/w2 digits (default: the widest index of the whole list; batches use their own width)."""
        w1 = w1 or len(str(len(src)))
        w2 = w2 or len(str(len(tgt)))

        def line_size(vals: list[str], w: int) -> float:
            idx = "9" * w  # an index with w digits (Qwen-style tokenizers spend one token per digit)
            return sum(cl.count_tokens(f"\n{idx}: {v}") for v in vals) / len(vals)

        n = 8
        pair_str = "; ".join(["9" * w1 + "," + "9" * w2] * n) + "; "
        static = [{"role": "user", "content": block_prompt([], [], predicate, self.config.format_hint,
                                                                self.config.format_hint_version)}]
        return {"s1": line_size(src, w1), "s2": line_size(tgt, w2), "s3": cl.count_tokens(pair_str) / n,
                "p": float(cl.count_chat_tokens(static) + cl.count_tokens(" " + STOP)), "w1": w1, "w2": w2}

    def _block_request(self, cl: LLMClient, b1: list[str], b2: list[str], predicate: str) -> dict[str, Any] | None:
        msgs = [{"role": "user", "content": block_prompt(b1, b2, predicate, self.config.format_hint,
                                                         self.config.format_hint_version)}]
        max_tokens = self.config.t - cl.count_chat_tokens(msgs)
        if max_tokens < 1:
            return None  # prompt alone exceeds t: an overflow without a call (as in the code)
        return {"messages": msgs, "max_tokens": max_tokens, "temperature": self.config.temperature,
                "stop": [STOP]}

    @staticmethod
    def _parse(text: str, item: tuple[list[int], list[int]], counts: dict[str, int]) -> set[tuple[int, int]]:
        i1, i2 = item
        got, cnt = parse_pairs(text, len(i1), len(i2))
        for key in counts:
            if key in cnt:
                counts[key] += cnt[key]
        if got and set(got) <= _HINT_EXAMPLE_PAIRS:  # the format hint's example copied, not an answer
            counts["copied_example"] = counts.get("copied_example", 0) + 1
            return set()
        return {(i1[x], i2[y]) for x, y in got}

    def _resolve_runaway(self, cl, items, esrc, etgt, predicate, counts, meta,
                         s3: float = 8.0) -> list[set[tuple[int, int]]]:
        """Re-ask runaway batch pairs in halves (the larger side split), recursively, all halves of a round in one
        concurrent call batch. A 1x1 pair that still runs away contributes nothing (meta["runaway_dropped_pairs"]).
        Each retry may write at most what listing every pair of its batch takes (plus slack), not the whole room:
        a model that keeps looping must not write t tokens per call."""
        out: list[set[tuple[int, int]]] = [set() for _ in items]
        todo = [(k, a, b) for k, (a, b) in enumerate(items)]
        while todo:
            nxt, parts = [], []
            for k, a, b in todo:
                if len(a) == 1 and len(b) == 1:
                    meta["runaway_dropped_pairs"] += 1
                    continue
                if len(a) >= len(b):
                    h = (len(a) + 1) // 2
                    parts += [(k, a[:h], b), (k, a[h:], b)]
                else:
                    h = (len(b) + 1) // 2
                    parts += [(k, a, b[:h]), (k, a, b[h:])]
            reqs = [self._block_request(cl, [esrc[i] for i in a], [etgt[j] for j in b], predicate) for _, a, b in parts]
            for (_, a, b), rq in zip(parts, reqs):
                if rq is None:  # cannot happen in practice (a half's prompt is shorter), but never silently
                    meta["prompt_too_long"] += 1
                    meta["runaway_dropped_pairs"] += len(a) * len(b)
                else:
                    rq["max_tokens"] = min(rq["max_tokens"], math.ceil(len(a) * len(b) * s3 * 1.5) + 32)
            live = [(p, rq) for p, rq in zip(parts, reqs) if rq is not None]
            for (k, a, b), r in zip([p for p, _ in live], cl.chat_many([rq for _, rq in live])):
                self._check_finish(r)
                if r.truncated:
                    nxt.append((k, a, b))
                else:
                    out[k] |= self._parse(r.text, (a, b), counts)
            meta["runaway_retry_calls"] = meta.get("runaway_retry_calls", 0) + len(live)
            todo = nxt
        return out

    @staticmethod
    def _check_finish(r: LLMResponse) -> None:
        if r.finish_reason not in ("stop", "length"):
            raise LLMJoinError(f"unexpected finish_reason {r.finish_reason!r} (server error/abort?)")

    # -- entry point --------------------------------------------------------------------------------------------
    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        c = self.config
        t0 = time.time()
        cl = self._client or LLMClient(model=c.model)
        self._client = cl
        src, tgt = list(source), list(target)
        predicate = self.predicate(context)
        meta: dict[str, Any] = {"variant": c.variant, "predicate": predicate, "config": asdict(c),
                                "collection_1": "source", "collection_2": "target"}
        if not src or not tgt:
            meta.update(llm=cl.stats_dict(), wall_time_s=time.time() - t0)
            return MatchResult([], meta)
        if c.check_context_len and c.variant != "tuple":
            mml = cl.max_model_len()
            meta["max_model_len"] = mml
            if c.t > mml:
                raise LLMJoinError(f"t={c.t} exceeds the server's max_model_len={mml}")
        if c.variant == "tuple":
            pairs = self._tuple_join(cl, src, tgt, predicate, meta)
        else:
            pairs = self._block_join(cl, src, tgt, predicate, meta)
        matches = [Match(src[i], tgt[j], 1.0, True) for i, j in sorted(pairs)]
        meta.update(llm=cl.stats_dict(), n_pairs=len(matches), wall_time_s=time.time() - t0)
        return MatchResult(matches, meta)

    # -- Algorithm 1 --------------------------------------------------------------------------------------------
    def _tuple_join(self, cl, src, tgt, predicate, meta) -> set[tuple[int, int]]:
        c = self.config
        jobs = [(i, j) for i in range(len(src)) for j in range(len(tgt))]
        out: set[tuple[int, int]] = set()
        unparsed = length_finishes = 0
        samples: dict[str, int] = {}
        for k in range(0, len(jobs), c.tuple_chunk):
            chunk = jobs[k:k + c.tuple_chunk]
            reqs = [{"messages": [{"role": "user", "content": tuple_prompt(escape_value(src[i]), escape_value(tgt[j]),
                                                                           predicate, c.format_hint,
                                                                           c.format_hint_version)}],
                     "max_tokens": c.tuple_max_tokens, "temperature": c.temperature} for i, j in chunk]
            for (i, j), r in zip(chunk, cl.chat_many(reqs)):
                self._check_finish(r)
                length_finishes += r.truncated  # expected with max_tokens=1: the first token is the answer
                key = r.text.strip()[:40]
                if key in samples or len(samples) < 50:
                    samples[key] = samples.get(key, 0) + 1
                yes = parse_yes(r.text)
                if yes is None:
                    unparsed += 1
                elif yes:
                    out.add((i, j))
        meta.update(calls=len(jobs), unparsed_answers=unparsed, tuple_length_finishes=length_finishes,
                    yes=len(out), answer_samples=dict(sorted(samples.items(), key=lambda kv: -kv[1])[:15]))
        return out

    # -- Algorithms 2 and 3 -------------------------------------------------------------------------------------
    def _block_join(self, cl, src, tgt, predicate, meta) -> set[tuple[int, int]]:
        c = self.config
        e = c.selectivity if c.selectivity is not None else (0.001 if c.variant == "adaptive" else 1.0)
        size_cache: dict[tuple[int, int], dict[str, float]] = {}

        def sizes_for(w1: int, w2: int) -> dict[str, float]:
            if (w1, w2) not in size_cache:
                size_cache[(w1, w2)] = self._sizes(cl, esrc, etgt, predicate, w1, w2)  # the prompt's own lines
            return size_cache[(w1, w2)]

        esrc, etgt = [escape_value(v) for v in src], [escape_value(v) for v in tgt]
        meta["sizes"] = sizes_for(len(str(len(src))), len(str(len(tgt))))
        parse_counts = {"found": 0, "duplicates": 0, "out_of_range": 0, "colon_sep": 0}
        meta.update(overflows=0, prompt_too_long=0, restarts=0, discarded_calls=0, passes=[], runaway=0,
                    runaway_dropped_pairs=0, parse=parse_counts)

        def sizes_at(est: float, r1: int, r2: int) -> tuple[int, int]:
            """Lemma 5.4-5.5 batch sizes, with token sizes measured at the batches' own index widths: start from
            the widest index of the lists, shrink the widths to the resulting batch sizes and re-solve until stable
            (never using a width smaller than the batch sizes need)."""
            w1, w2 = len(str(r1)), len(str(r2))
            for _ in range(4):
                sz = sizes_for(w1, w2)
                b1, b2 = capped_block_size(sz["s1"], sz["s2"], sz["s3"], c.t, sz["p"], est, r1, r2)
                if b1 < 1 or b2 < 1:
                    raise LLMJoinError(
                        f"batch size reached 0 (b1={b1}, b2={b2}) at selectivity estimate {est:g}: the budget "
                        f"t={c.t} is too small for these values (s1={sz['s1']:.1f}, s2={sz['s2']:.1f}, "
                        f"p={sz['p']:.0f} tokens)")
                n1, n2 = len(str(b1)), len(str(b2))
                if (n1, n2) == (w1, w2):
                    break
                if n1 > w1 or n2 > w2:
                    # sizes need wider indexes than they were measured at: re-solve at the wider widths. The widened
                    # side gets no larger; the other side can grow by about one (off by at most a token per line).
                    w1, w2 = max(w1, n1), max(w2, n2)
                    sz = sizes_for(w1, w2)
                    b1, b2 = capped_block_size(sz["s1"], sz["s2"], sz["s3"], c.t, sz["p"], est, r1, r2)
                    if b1 < 1 or b2 < 1:
                        raise LLMJoinError(f"batch size reached 0 (b1={b1}, b2={b2}) at selectivity estimate "
                                           f"{est:g}: the budget t={c.t} is too small for these values")
                    break
                w1, w2 = n1, n2
            return b1, b2

        def build(items: list[tuple[list[int], list[int]]]) -> list[dict[str, Any] | None]:
            return [self._block_request(cl, [esrc[i] for i in a], [etgt[j] for j in b], predicate) for a, b in items]

        def run(items, reqs, est) -> tuple[list[tuple[str, Any]], int]:
            """Issue every buildable batch pair concurrently (one chat_many). Per item: ("ok", pairs),
            ("overflow", None) after a truncated answer, or ("too_long", None) when the prompt alone exceeds t.
            A truncated answer that is a RUNAWAY (not a plain index-pair list; a list that repeats a pair or names
            an index outside the batch, i.e. a decoding loop; or overflowing although the output room covers every
            possible pair: est >= 1 or a 1x1 batch pair) is no selectivity signal: that batch pair is split in half
            and retried on its own (see _resolve_runaway) instead of triggering a restart. Deviation from the
            paper, which assumes the model follows the format; counted in meta["runaway"]."""
            res: list[tuple[str, Any]] = [("too_long", None) if rq is None else ("overflow", None) for rq in reqs]
            meta["prompt_too_long"] += sum(rq is None for rq in reqs)
            slots = [k for k, rq in enumerate(reqs) if rq is not None]
            runaway = []
            for k, r in zip(slots, cl.chat_many([reqs[k] for k in slots])):
                self._check_finish(r)
                if r.truncated:
                    a, b = items[k]
                    s3 = sizes_for(len(str(len(a))), len(str(len(b))))["s3"]
                    est_k = est[k] if isinstance(est, list) else est  # pair mode: each batch pair's own estimate
                    if (est_k >= 1.0 or (len(a) == 1 and len(b) == 1)
                            or not is_real_overflow(r.text, r.completion_tokens, len(a), len(b), s3)):
                        runaway.append(k)
                    else:
                        meta["overflows"] += 1
                    continue
                res[k] = ("ok", self._parse(r.text, items[k], parse_counts))
            slot_set, runaway_set = set(slots), set(runaway)
            # a pass with a real overflow is thrown away (adaptive, full restart) or fails (block variant)
            discard_pass = (c.variant == "block" or c.restart == "full") and any(
                st == "overflow" for k_, (st, _) in enumerate(res) if k_ in slot_set and k_ not in runaway_set)
            if runaway and discard_pass:
                # a real overflow already forces a full restart, so retrying runaways now would be thrown away
                meta["runaway"] += len(runaway)
                runaway = []
            if runaway:
                meta["runaway"] += len(runaway)
                got = self._resolve_runaway(cl, [items[k] for k in runaway], esrc, etgt, predicate, parse_counts,
                                            meta, s3=meta["sizes"]["s3"])
                for k, g in zip(runaway, got):
                    res[k] = ("ok", g)
            return res, len(slots)

        def next_estimate(est: float) -> float:
            return est * c.alpha  # Algorithm 3: no cap (batch sizes stop at 1; size 0 raises)

        r1, r2 = len(src), len(tgt)
        if c.variant == "block" or c.restart == "full":
            while True:
                b1, b2 = sizes_at(e, r1, r2)
                items = [(a, b) for a in _partition(range(r1), b1) for b in _partition(range(r2), b2)]
                reqs = build(items)
                # A prompt longer than t makes the pass fail before its call (Algorithm 2 stops at the first
                # overflow), so a pass with one is not issued at all.
                too_long = any(rq is None for rq in reqs)
                if too_long:
                    meta["prompt_too_long"] += sum(rq is None for rq in reqs)
                    res, n_calls = [("too_long", None)], 0
                else:
                    res, n_calls = run(items, reqs, e)
                n_over = sum(s != "ok" for s, _ in res)
                meta["passes"].append({"estimate": e, "b1": b1, "b2": b2, "batch_pairs": len(items),
                                       "calls": n_calls, "overflows": n_over, "skipped_prompt_too_long": too_long})
                meta.update(final_estimate=e, final_b1=b1, final_b2=b2)
                if n_over == 0:
                    return set().union(*(p for _, p in res))
                meta["discarded_calls"] += n_calls
                if c.variant == "block":
                    raise LLMJoinError(f"block join overflowed in {n_over} batch pair(s) at selectivity estimate "
                                       f"{e:g}; use variant='adaptive' or a higher selectivity")
                e = next_estimate(e)
                meta["restarts"] += 1

        # restart == "pair": keep finished batch pairs, re-split only the ones that overflowed
        b1, b2 = sizes_at(e, r1, r2)
        meta.update(initial_b1=b1, initial_b2=b2)  # re-split pairs use smaller batches; see "passes"
        pending = [(a, b, e) for a in _partition(range(r1), b1) for b in _partition(range(r2), b2)]
        out: set[tuple[int, int]] = set()
        max_e = e
        while pending:
            items = [(a, b) for a, b, _ in pending]
            res, n_calls = run(items, build(items), [est for _, _, est in pending])
            n_over = sum(s != "ok" for s, _ in res)
            meta["passes"].append({"batch_pairs": len(pending), "calls": n_calls, "overflows": n_over,
                                   "estimates": sorted({x for _, _, x in pending})})
            nxt = []
            for (a, b, est), (status, got) in zip(pending, res):
                if status == "ok":
                    out |= got
                    continue
                meta["discarded_calls"] += status == "overflow"
                while True:  # grow the estimate until the batch pair actually splits
                    est = next_estimate(est)
                    nb1, nb2 = sizes_at(est, len(a), len(b))
                    if nb1 < len(a) or nb2 < len(b):
                        break
                max_e = max(max_e, est)
                nxt += [(sa, sb, est) for sa in _partition(a, nb1) for sb in _partition(b, nb2)]
                meta["restarts"] += 1
            pending = nxt
        meta["final_estimate"] = max_e
        return out
