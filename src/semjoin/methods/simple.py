"""Simple floors that every real method should beat."""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Sequence

from ..types import Match, MatchResult, ValueMatcher


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class ExactNormMatcher(ValueMatcher):
    """Match values that are equal after case folding and punctuation/space normalization. Note the AutoFJ benchmark
    removed exact matches, so this scores near zero there by construction."""

    name = "exact_norm"
    fingerprint_env = ()  # see ValueMatcher.fingerprint_env

    @dataclass
    class Config:
        pass

    def __init__(self, config: "ExactNormMatcher.Config | None" = None):
        super().__init__(config or self.Config())

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        t0 = time.time()
        idx: dict[str, list[str]] = {}
        for t in target:
            idx.setdefault(normalize(t), []).append(t)
        # values that normalize to nothing ("!!!", "(-)") are not equal to each other
        ms = [Match(s, t, 1.0, True) for s in source if normalize(s) for t in idx.get(normalize(s), [])]
        return MatchResult(ms, {"wall_time_s": time.time() - t0})


class FuzzyNNMatcher(ValueMatcher):
    """Nearest target by rapidfuzz similarity. Keeps the top ``k`` candidates per source (scored 0-1); the top one is
    selected if its score >= ``threshold`` (default 0: always output the nearest target). Ties on the main scorer
    (token_set_ratio often gives several targets 100) are broken by ``tie_scorer`` (plain ``ratio``), then by target
    order; tied candidates are never cut off by ``k`` before the tie is broken."""

    name = "fuzzy_nn"
    fingerprint_env = ()  # see ValueMatcher.fingerprint_env

    @dataclass
    class Config:
        scorer: str = "token_set_ratio"  # any rapidfuzz.fuzz scorer name
        k: int = 5
        threshold: float = 0.0
        normalize: bool = True
        tie_scorer: str | None = "ratio"  # rapidfuzz.fuzz scorer that breaks ties; None = target order only

    def __init__(self, config: "FuzzyNNMatcher.Config | None" = None):
        super().__init__(config or self.Config())
        if self.config.k < 1:
            raise ValueError(f"k must be >= 1, got {self.config.k}")

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        from rapidfuzz import fuzz, process

        c = self.config
        t0 = time.time()
        scorer = getattr(fuzz, c.scorer)
        proc = normalize if c.normalize else None
        tie = getattr(fuzz, c.tie_scorer) if c.tie_scorer else None
        target = list(target)
        ms: list[Match] = []
        for s in source:
            hits = process.extract(s, target, scorer=scorer, processor=proc, limit=None)
            if hits and len(hits) > c.k:  # keep every candidate tied with the k-th
                cut = hits[c.k - 1][1]
                hits = [h for h in hits if h[1] >= cut]
            if tie is not None:
                ps = proc(s) if proc else s
                hits.sort(key=lambda h: (-h[1], -tie(ps, proc(h[0]) if proc else h[0]), h[2]))
            for rank, (t, sc, _) in enumerate(hits[:c.k]):
                score = sc / 100.0
                ms.append(Match(s, t, score, rank == 0 and score >= c.threshold, {"rank": rank}))
        return MatchResult(ms, {"wall_time_s": time.time() - t0})
