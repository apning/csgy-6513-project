"""AU-Join (Xu & Lu, VLDB 2019) behind the ValueMatcher interface: the no-knowledge version (q-gram Jaccard only).

Calls the authors' Kotlin jar (MIT) through ``java`` (docs/baselines-plan.md, section 1 "AU-Join"). Install the jar
with ``scripts/setup/aujoin.sh``; it lands in ``$SEMJOIN_HOME/aujoin/`` (``au-join.jar`` + ``lib/``).

What the wrapper does, because AU-Join has none of it:
* text normalization: lowercase, every non-word character to a space, whitespace collapsed (as the prototype). This also removes
  every character that breaks AU-Join's input format (``;``, tab, ``:``, and spaces inside a token);
* values that normalize to nothing are left out (AU-Join throws on empty strings) and counted in ``meta``;
* contiguous integer ids, both for strings (0..n-1 per list) and for token positions inside a string (non-contiguous
  token ids make AU-Join loop forever);
* one run at the low threshold ``run_theta`` gives the scored candidates (every pair with ``sim_min >= run_theta``;
  ``score = sim_min``, ``evidence.sim_max``); a second run at ``theta`` decides ``selected``, so the selected pairs
  are exactly AU-Join's own output at ``theta``. (Its prefix filter depends on the threshold, so "sim_min >= theta
  among the low-threshold candidates" can contain pairs AU-Join itself would not output: 88 extra pairs on Election.)

Fixed flags (the plan's choices): ``--verify-squareimp-improved`` (closest to the paper's Algorithm 1; the default
``--verify-greedy`` is a heuristic), ``--filter-fast -c 1`` (``--filter-dp`` and ``-c`` > 1 lose true pairs).
list 1 = target, list 2 = source. AU-Join is many-to-many: one source value can match several targets.
Synonym / taxonomy knowledge is out of scope for now: setting those fields raises NotImplementedError.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from .. import procs
from ..paths import semjoin_home
from ..types import Match, MatchResult, ValueMatcher

MAIN_CLASS = "fi.helsinki.cs.udbms.MainJoinKt"
_TOKEN_OK = re.compile(r"^[^\s;:]+$")


def normalize(s: str) -> str:
    """AU-Join's preprocessing in this project: lowercase, non-word characters -> space, collapse spaces."""
    s = str(s).lower()
    s = re.sub(r"[\W_]+", " ", s)  # "_" is a word character for re, but a separator here
    return " ".join(s.split())


def tokens_of(s: str) -> list[str]:
    return normalize(s).split()


def segment_line(sid: int, toks: Sequence[str]) -> str:
    """One line of AU-Join's segmented-string format with single-token segments: ``<id>\\t0:tok;1:tok;...``."""
    if not toks:
        raise ValueError("AU-Join cannot read an empty string")
    for t in toks:
        if not _TOKEN_OK.match(t):
            raise ValueError(f"token {t!r} would break AU-Join's input format")
    return f"{sid}\t" + ";".join(f"{i}:{t}" for i, t in enumerate(toks))


def write_list(path: str, values: Sequence[str]) -> tuple[list[int], list[int]]:
    """Write ``values`` as an AU-Join list file. Returns (index into ``values`` of each written id 0..n-1,
    indices of values that normalized to nothing and were left out)."""
    kept, dropped = [], []
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, v in enumerate(values):
            toks = tokens_of(v)
            if not toks:
                dropped.append(i)
                continue
            f.write(segment_line(len(kept), toks) + "\n")
            kept.append(i)
    return kept, dropped


def read_result(path: str) -> list[tuple[int, int, float, float]]:
    """Parse AU-Join's output CSV (string_1,string_2,sim_min,sim_max)."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append((int(r["string_1"]), int(r["string_2"]), float(r["sim_min"]), float(r["sim_max"])))
    return out


class AUJoinMatcher(ValueMatcher):
    name = "aujoin"
    fingerprint_env = ("SEMJOIN_AUJOIN_JAR",)  # see ValueMatcher.fingerprint_env

    @dataclass
    class Config:
        q: int = 3  # q-gram length for the Jaccard measure (--jaccard q)
        theta: float = 0.7  # default output threshold (decided 2026-12-01; the paper reports 0.7 and 0.75)
        run_theta: float = 0.3  # AU-Join is run once at this threshold; pairs below it are never scored
        verifier: str = "--verify-squareimp-improved"
        filter: str = "--filter-fast"
        common: int = 1  # -c, number of common signatures
        single_thread: bool = False  # --single
        java: str | None = None  # default: $SEMJOIN_JAVA or "java"
        jar: str | None = None  # default: $SEMJOIN_AUJOIN_JAR or $SEMJOIN_HOME/aujoin/au-join.jar (lib/ next to it)
        java_heap: str = "8g"  # -Xmx
        timeout_s: float | None = 3600.0
        synonym_file: str | None = None  # not implemented yet
        taxonomy_file: str | None = None  # not implemented yet

    def __init__(self, config: "AUJoinMatcher.Config | None" = None):
        super().__init__(config or self.Config())
        c = self.config
        if c.synonym_file or c.taxonomy_file:
            raise NotImplementedError("AU-Join synonym/taxonomy knowledge is not supported yet (needs the segment "
                                      "listing and the two Kotlin patches in docs/baselines-plan.md)")
        if c.q < 2:
            raise ValueError(f"q must be >= 2 (AU-Join's --jaccard), got {c.q}")
        if not (0 < c.run_theta <= 1 and 0 < c.theta <= 1):
            raise ValueError(f"theta and run_theta must be in (0, 1], got {c.theta}, {c.run_theta}")
        if c.run_theta > c.theta:
            raise ValueError(f"run_theta ({c.run_theta}) must be <= theta ({c.theta})")
        if c.verifier not in ("--verify-greedy", "--verify-squareimp", "--verify-squareimp-improved"):
            raise ValueError(f"unknown verifier {c.verifier!r}")
        if c.filter not in ("--filter-fast", "--filter-dp"):
            raise ValueError(f"unknown filter {c.filter!r}")
        if c.common < 1:
            raise ValueError("common (-c) must be >= 1")

    # -- resolution of external files --------------------------------------------------------------------------
    def java_cmd(self) -> str:
        return self.config.java or os.environ.get("SEMJOIN_JAVA") or "java"

    def jar_path(self) -> str:
        return self.config.jar or os.environ.get("SEMJOIN_AUJOIN_JAR") or semjoin_home("aujoin", "au-join.jar")

    def classpath(self) -> str:
        jar = self.jar_path()
        if not os.path.isfile(jar):
            raise FileNotFoundError(f"AU-Join jar not found at {jar}. Run scripts/setup/aujoin.sh, or set "
                                    "SEMJOIN_AUJOIN_JAR / SEMJOIN_HOME.")
        lib = os.path.join(os.path.dirname(os.path.abspath(jar)), "lib")
        if not glob.glob(os.path.join(lib, "*.jar")):
            raise FileNotFoundError(f"AU-Join dependencies not found in {lib} (expected the Kotlin stdlib, "
                                    "argparser and coroutines jars). Run scripts/setup/aujoin.sh.")
        return os.pathsep.join([os.path.abspath(jar), os.path.join(lib, "*")])

    def command(self, list1: str, list2: str, out_csv: str, theta: float | None = None) -> list[str]:
        c = self.config
        cp = self.classpath()
        java = self.java_cmd()
        if shutil.which(java) is None:
            raise FileNotFoundError(f"java not found ({java!r}); install Java 17 or set SEMJOIN_JAVA")
        cmd = [java, f"-Xmx{c.java_heap}", "-Dfile.encoding=UTF-8", "-cp", cp, MAIN_CLASS,
               "--jaccard", str(c.q), c.verifier, c.filter, "-c", str(c.common)]
        if c.single_thread:
            cmd.append("--single")
        return cmd + ["-o", out_csv, repr(float(c.run_theta if theta is None else theta)), list1, list2]

    def _run(self, cmd: list[str], work: str) -> subprocess.CompletedProcess:
        c = self.config
        pr = procs.start(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out_, err_ = procs.communicate(pr, timeout=c.timeout_s)
        except subprocess.TimeoutExpired as e:
            procs.kill(pr)
            pr.communicate()
            procs.finish(pr)
            raise TimeoutError(f"AU-Join exceeded timeout_s={c.timeout_s}") from e
        return subprocess.CompletedProcess(cmd, pr.returncode, out_, err_)

    # -- matching ----------------------------------------------------------------------------------------------
    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        c = self.config
        t0 = time.time()
        source, target = list(source), list(target)
        meta: dict[str, Any] = {"config": asdict(c), "direction": "list1=target, list2=source", "warnings": []}
        work = tempfile.mkdtemp(prefix="semjoin_aujoin_")
        try:
            l1, l2, res = (os.path.join(work, n) for n in ("list_target.txt", "list_source.txt", "result.csv"))
            t_idx, t_drop = write_list(l1, target)
            s_idx, s_drop = write_list(l2, source)
            meta.update(n_source=len(s_idx), n_target=len(t_idx), n_source_dropped_empty=len(s_drop),
                        n_target_dropped_empty=len(t_drop))
            if s_drop or t_drop:
                meta["warnings"].append(f"{len(s_drop)} source and {len(t_drop)} target values are empty after "
                                        "normalization and were left out")
            if not s_idx or not t_idx:
                meta["warnings"].append("nothing to join after normalization: AU-Join not run")
                meta["wall_time_s"] = time.time() - t0
                return MatchResult([], meta)

            cmd = self.command(l1, l2, res)
            meta.update(java=cmd[0], jar=self.jar_path(), jar_sha256=_sha256(self.jar_path()),
                        aujoin_args=cmd[cmd.index(MAIN_CLASS) + 1:-3])
            t1 = time.time()
            p = self._run(cmd, work)
            meta["java_wall_time_s"] = time.time() - t1
            if p.returncode != 0 or not os.path.isfile(res):
                raise RuntimeError(f"AU-Join failed (exit {p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")
            meta["aujoin_log"] = [ln.strip() for ln in p.stdout.splitlines()
                                  if any(k in ln for k in ("loaded", "pebbles", "candidates", "results"))]
            rows = read_result(res)
            sel_rows = rows
            if c.theta > c.run_theta:  # AU-Join's own output at theta decides `selected`
                res_t = os.path.join(work, "result_theta.csv")
                t2 = time.time()
                pt = self._run(self.command(l1, l2, res_t, theta=c.theta), work)
                meta["java_wall_time_theta_s"] = time.time() - t2
                if pt.returncode != 0 or not os.path.isfile(res_t):
                    raise RuntimeError(f"AU-Join (theta run) failed (exit {pt.returncode}):\n"
                                       f"{(pt.stdout + pt.stderr)[-3000:]}")
                sel_rows = read_result(res_t)
        finally:
            shutil.rmtree(work, ignore_errors=True)

        selected = {(tid, sid) for tid, sid, smin, _ in sel_rows if smin >= c.theta}
        ms, seen = [], set()
        for tid, sid, smin, smax in rows:
            if smin < c.run_theta:  # AU-Join already filters these; kept as a guard
                continue
            seen.add((tid, sid))
            ms.append(Match(source[s_idx[sid]], target[t_idx[tid]], smin, (tid, sid) in selected, {"sim_max": smax}))
        for tid, sid, smin, smax in sel_rows:  # selected at theta but missed by the low-threshold run (not expected)
            if (tid, sid) in selected and (tid, sid) not in seen:
                ms.append(Match(source[s_idx[sid]], target[t_idx[tid]], smin, True, {"sim_max": smax}))
        meta["n_selected_not_in_candidates"] = sum(1 for k in selected if k not in seen)
        meta.update(n_candidates=len(ms), n_selected=sum(m.selected for m in ms), wall_time_s=time.time() - t0)
        return MatchResult(ms, meta)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
