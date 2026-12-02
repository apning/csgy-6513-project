"""Importable test matchers (process-executor workers can only use importable classes)."""
import os
from dataclasses import dataclass

from semjoin import Match, MatchResult, ValueMatcher


class Crashy(ValueMatcher):
    """Kills its own process on tasks named in CRASHY_TASKS; otherwise returns one pair."""
    name = "crashy"

    @dataclass
    class Config:
        threshold: float = 0.0

    def __init__(self, config=None):
        super().__init__(config or self.Config())

    def match(self, source, target, *, examples=None, context=None):
        if context and context.get("task") in os.environ.get("CRASHY_TASKS", "").split(","):
            os._exit(9)
        return MatchResult([Match(source[0], target[0], 0.5)], {"threshold": self.config.threshold})


class NaNy(ValueMatcher):
    name = "nany"

    def match(self, source, target, *, examples=None, context=None):
        return MatchResult([Match(source[0], target[0], float("nan"))], {})


class Sleepy(ValueMatcher):
    """Sleeps SLEEPY_SECONDS per task (for tests that stop a run midway)."""
    name = "sleepy"

    def match(self, source, target, *, examples=None, context=None):
        import time
        time.sleep(float(os.environ.get("SLEEPY_SECONDS", "30")))
        return MatchResult([Match(source[0], target[0], 0.5)], {})
