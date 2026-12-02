"""Loader for the AutoFJ benchmark (50 single-column fuzzy-join tasks), which ships inside ``autofj==0.0.6``.

source = right.csv (messy), target = left.csv (reference).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ..clean import clean_values


@dataclass
class Task:
    name: str
    source: list[str]
    target: list[str]
    gold: set[tuple[str, str]]
    context: dict[str, Any] = field(default_factory=dict)

    @property
    def n_gold(self) -> int:
        return len(self.gold)


def benchmark_dir() -> str:
    env = os.environ.get("SEMJOIN_AUTOFJ_DIR")
    if env:
        return env
    import importlib.util

    spec = importlib.util.find_spec("autofj")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("autofj is not installed; `pip install autofj==0.0.6` or set SEMJOIN_AUTOFJ_DIR")
    return os.path.join(list(spec.submodule_search_locations)[0], "benchmark")


def list_tasks() -> list[str]:
    root = benchmark_dir()
    return sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "gt.csv")))


def _humanize(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)


@lru_cache(maxsize=64)
def _read(name: str):
    import pandas as pd

    d = os.path.join(benchmark_dir(), name)
    kw = dict(dtype=str, keep_default_na=False)  # never turn "NA"/"None"/"null" titles into NaN
    return (pd.read_csv(os.path.join(d, "left.csv"), **kw), pd.read_csv(os.path.join(d, "right.csv"), **kw),
            pd.read_csv(os.path.join(d, "gt.csv"), **kw))


def load_task(name: str) -> Task:
    left, right, gt = _read(name)
    lmap = dict(zip(left["id"], left["title"]))
    rmap = dict(zip(right["id"], right["title"]))
    gold = {(rmap[r].strip(), lmap[l].strip()) for l, r in zip(gt["id_l"], gt["id_r"])}
    return Task(
        name=name,
        source=clean_values(right["title"]),
        target=clean_values(left["title"]),
        gold=gold,
        context={"task": name, "entity_type": _humanize(name), "source_column": "title", "target_column": "title",
                 "benchmark": "autofj"},
    )


def resolve_tasks(spec: str | list[str]) -> list[str]:
    """'all' | 'small' | comma list. 'small' = 3 small tasks for smoke tests and canaries."""
    if isinstance(spec, list):
        return spec
    if spec == "all":
        return list_tasks()
    if spec == "small":
        return ["Galaxy", "TennisTournament", "RugbyLeague"]
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = sorted(set(names) - set(list_tasks()))
    if unknown:
        raise ValueError(f"unknown AutoFJ tasks: {unknown}")
    return names
