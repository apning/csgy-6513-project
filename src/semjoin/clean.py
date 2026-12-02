"""Shared input cleaning, applied before any method sees the data. Deliberately minimal: cast to str, strip, drop
null/empty, de-duplicate (keeping first-seen order). Anything else (lowercasing, punctuation, splitting cells) is a
method's own preprocessing."""
from __future__ import annotations

import math
from typing import Any, Iterable


def _is_null(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    try:  # pandas NA / NaT without importing pandas
        import pandas as pd

        return v is pd.NA or v is pd.NaT
    except Exception:  # pragma: no cover
        return False


def clean_values(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for v in values:
        if _is_null(v):
            continue
        s = str(v).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out
