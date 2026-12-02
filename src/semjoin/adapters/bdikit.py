"""Use any semjoin matcher as a BDIKit value matcher (optional; `pip install -e ".[bdikit]"`).

    from semjoin import registry
    from semjoin.adapters.bdikit import as_bdikit
    vm = as_bdikit(registry.build("autofj"))
    vm.match_values(source_values, target_values)            # top-1 per source value
    vm.rank_value_matches(source_values, target_values, 5)   # top-k per source value

Interface as of BDIKit's `BaseValueMatcher` / `BaseTopkValueMatcher` (source -> target, `ValueMatch(source_attribute,
target_attribute, source_value, target_value, similarity)`). If bdikit is not installed, a plain class with the same
methods and a local `ValueMatch` namedtuple is returned, so this module never forces the dependency.
"""
from __future__ import annotations

from collections import namedtuple
from typing import Any, Sequence

from ..clean import clean_values
from ..metrics import group_by_source
from ..types import ValueMatcher

try:  # pragma: no cover - depends on the optional install
    from bdikit.value_matching.base import BaseTopkValueMatcher as _Base
    from bdikit.value_matching.base import ValueMatch
except Exception:  # bdikit absent or moved
    _Base = object
    ValueMatch = namedtuple("ValueMatch", "source_attribute target_attribute source_value target_value similarity")


def as_bdikit(matcher: ValueMatcher):
    class _Adapter(_Base):  # type: ignore[misc, valid-type]
        def __init__(self):
            self.matcher = matcher
            self.last_meta: dict[str, Any] = {}

        def _ranked(self, source_values: Sequence[Any], target_values: Sequence[Any], source_context, target_context):
            sc, tc = dict(source_context or {}), dict(target_context or {})
            ctx = {"source_column": sc.get("attribute_name"), "target_column": tc.get("attribute_name"),
                   "source_context": sc, "target_context": tc}
            res = self.matcher.match(clean_values(source_values), clean_values(target_values), context=ctx)
            self.last_meta = res.meta
            ranked = {s: sorted(ms, key=lambda m: (-m.selected, -m.score)) for s, ms in group_by_source(res.matches).items()}
            return ranked, ctx

        def _vm(self, m, ctx):
            return ValueMatch(ctx["source_column"], ctx["target_column"], m.source, m.target, float(m.score))

        def match_values(self, source_values, target_values, source_context=None, target_context=None):
            """Top-1 per source value, only among the matcher's selected pairs (its own default output)."""
            ranked, ctx = self._ranked(source_values, target_values, source_context, target_context)
            return [self._vm(ms[0], ctx) for ms in ranked.values() if ms and ms[0].selected]

        def rank_value_matches(self, source_values, target_values, top_k, source_context=None, target_context=None):
            """Top-k candidates per source value (selected first, then by score)."""
            ranked, ctx = self._ranked(source_values, target_values, source_context, target_context)
            return [[self._vm(m, ctx) for m in ms[:top_k]] for ms in ranked.values()]

    return _Adapter()
