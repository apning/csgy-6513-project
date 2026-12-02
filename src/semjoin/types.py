"""The common interface every value matcher implements (baselines and our own methods alike).

Direction: ``source`` is the column whose values get mapped (AutoFJ's messy ``right`` table); ``target`` is the
reference column (AutoFJ's ``left``). This matches BDIKit's value matchers (source -> target).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class Match:
    """One scored (source value, target value) candidate.

    score:    higher = more confident. 1.0 when the method has no notion of a score.
    selected: True if the pair is part of the method's own default output (its "answer" at default settings).
              Unselected candidates are still returned so precision-recall curves can be drawn.
    evidence: free-form, JSON-serializable details (learned program, generated string, raw LLM output id, ...).
    """

    source: str
    target: str
    score: float = 1.0
    selected: bool = True
    evidence: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def to_json(self) -> dict[str, Any]:
        d = {"source": self.source, "target": self.target, "score": float(self.score), "selected": bool(self.selected)}
        if self.evidence:
            d["evidence"] = self.evidence
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> "Match":
        return Match(d["source"], d["target"], float(d.get("score", 1.0)), bool(d.get("selected", True)),
                     d.get("evidence") or {})


@dataclass
class MatchResult:
    """What a matcher returns.

    matches: every candidate the method scored, not only the selected ones.
    meta:    run details: config, wall time, device, model name, LLM calls/tokens, warnings, etc.
             Must be JSON-serializable.
    """

    matches: list[Match]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def selected(self) -> list[Match]:
        return [m for m in self.matches if m.selected]


class ValueMatcher(ABC):
    """Base class for every method.

    Subclasses set ``name``, define a config dataclass (defaults = the paper's or code's defaults), and implement
    ``match``. Inputs arrive already cleaned (see ``semjoin.clean``): distinct, stripped, non-empty strings.
    """

    name: str = "base"
    # Environment variables that change this method's results. They are part of the resume fingerprint, so a run
    # resumed under different values re-runs its tasks. The default (the shared LLM's settings) suits any method
    # that may call the LLM; methods that never do set ().
    fingerprint_env: tuple[str, ...] = ("SEMJOIN_LLM_MODEL", "SEMJOIN_LLM_EXTRA_BODY", "SEMJOIN_LLM_TOKENIZER")

    def __init__(self, config: Any = None):
        self.config = config

    @abstractmethod
    def match(
        self,
        source: Sequence[str],
        target: Sequence[str],
        *,
        examples: Sequence[tuple[str, str]] | None = None,
        context: dict[str, Any] | None = None,
    ) -> MatchResult:
        """Return scored candidate pairs.

        examples: (source, target) pairs. Only example-driven methods (DTT) use them; others ignore them.
        context:  task/column description, e.g. {"task": "Country", "entity_type": "Country",
                  "source_column": "title", "target_column": "title"}. LLM prompts may use it.
        """
