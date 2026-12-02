"""Auto-Join (Zhu, He, Chaudhuri. VLDB 2017) through the official .NET DLLs, run under Mono.

Setup: ``scripts/setup/autojoin.sh`` downloads the DLLs (Microsoft Research License: research use only, never commit
them) into ``$SEMJOIN_HOME/autojoin`` and compiles our driver (``autojoin_driver/AjDriver.cs``) next to them.

Tables. Auto-Join joins two tables and itself decides which one to transform. We give it two single-column tables:
table "source" = our ``source`` (the messy side, AutoFJ's right) and table "target" = our ``target`` (the reference
side, AutoFJ's left), added in that order. Its best join path may transform either one; ``meta["transformed_side"]``
records which, and pairs are always reported as (our source value, our target value).

Output (docs/baselines-plan.md, section 2.2):
  - selected: the equality join on the learned transformation (score 1.0) and, when ``fuzzy_join`` is on, its
    constrained fuzzy join (score = 2-gram Jaccard similarity of the transformed value and the other value);
  - unselected: each source value's best fuzzy candidate (same similarity), for PR curves;
  - no join path: nothing (``on_no_transform="empty"``, faithful to the paper), or the same constrained fuzzy
    join on the raw values (``"fuzzy"``, our fallback variant; pairs marked ``kind="fallback_fuzzy"``).

Mono command. A prefix to which ``<home>/AjDriver.exe <workdir>`` is appended. Taken from ``Config.mono_cmd``, else
the env var ``SEMJOIN_MONO_CMD``, else auto-detected: ``mono`` on PATH; else apptainer/singularity with
``<home>/mono_6.12.sif``; else Docker with the ``mono:6.12`` image. Placeholders filled per call: ``{home}`` (the
autojoin dir), ``{work}`` (the per-call temp dir), ``{name}`` (a unique container name), ``{sif}``. Examples:
  SEMJOIN_MONO_CMD="mono"
  SEMJOIN_MONO_CMD="apptainer exec --bind {home},{work} {home}/mono_6.12.sif mono"
  SEMJOIN_MONO_CMD="docker run --rm --network none --name {name} -v {home}:{home}:ro -v {work}:{work} mono:6.12 mono"
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from .. import procs
from ..paths import semjoin_home
from ..types import Match, MatchResult, ValueMatcher

DRIVER_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "autojoin_driver", "AjDriver.cs")
REQUIRED_DLLS = ("Microsoft.DataIntegration.AutoJoin.Common.dll", "Microsoft.DataIntegration.AutoJoin.JoinGuru.dll",
                 "Microsoft.DataIntegration.ProgramComposition.dll", "Newtonsoft.Json.dll")
SIF_NAME = "mono_6.12.sif"
DOCKER_IMAGE = "mono:6.12"
DOCKER_TEMPLATE = ("docker run --rm --network none --name {name} -v {home}:{home}:ro -v {work}:{work} "
                   + DOCKER_IMAGE + " mono")
CONTAINER_TEMPLATE = "{tool} exec --bind {home},{work} {sif} mono"
ON_NO_TRANSFORM = ("empty", "fuzzy")


# ---------------------------------------------------------------- helpers (pure; unit-tested without Mono)

def escape_value(s: str) -> str:
    """One value per line for the driver: backslash, newline, CR and tab are escaped (the driver unescapes)."""
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def unescape_value(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            n = s[i + 1]
            out.append({"n": "\n", "r": "\r", "t": "\t"}.get(n, n))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def write_values(path: str, values: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for v in values:
            f.write(escape_value(v) + "\n")


def driver_params(c: "AutoJoinMatcher.Config") -> dict[str, Any]:
    """The key=value settings the driver reads (params.txt)."""
    return {"min_q": c.min_q, "num_tries": c.num_tries, "example_batch_size": c.example_batch_size,
            "max_num_example": c.max_num_example, "num_row_match": c.num_row_match,
            "probe_sample_size": c.probe_sample_size, "min_path_score": c.min_path_score,
            "fuzzy_join": int(c.fuzzy_join), "fuzzy_q": c.fuzzy_q, "fuzzy_delta": c.fuzzy_delta,
            "on_no_transform": c.on_no_transform, "fallback_max_multiplicity": c.fallback_max_multiplicity,
            "best_candidates": int(c.best_candidates),
            "max_paths_logged": c.max_paths_logged}


def write_params(path: str, params: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for k, v in params.items():
            f.write(f"{k}={v}\n")


def driver_sha256() -> str:
    with open(DRIVER_SRC, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def resolve_mono_template(explicit: str | None, home: str, env: dict[str, str] | None = None,
                          which=shutil.which) -> tuple[str, str]:
    """Return (template, runtime label). Order: explicit config > SEMJOIN_MONO_CMD > mono > apptainer/singularity
    (needs <home>/mono_6.12.sif) > docker."""
    env = os.environ if env is None else env
    if explicit:
        return explicit, "config"
    if env.get("SEMJOIN_MONO_CMD"):
        return env["SEMJOIN_MONO_CMD"], "env"
    if which("mono"):
        return "mono", "native"
    sif = os.path.join(home, SIF_NAME)
    for tool in ("apptainer", "singularity"):
        if which(tool) and os.path.isfile(sif):
            return CONTAINER_TEMPLATE.replace("{tool}", tool), tool
    if which("docker"):
        return DOCKER_TEMPLATE, "docker"
    raise RuntimeError("Auto-Join: no Mono runtime found (mono, apptainer/singularity + "
                       f"{sif}, or docker). Run scripts/setup/autojoin.sh or set SEMJOIN_MONO_CMD.")


def build_command(template: str, home: str, work: str, name: str) -> list[str]:
    """Split the template first, then fill placeholders per token, so paths with spaces stay one argument."""
    fill = {"home": home, "work": work, "name": name, "sif": os.path.join(home, SIF_NAME)}
    toks = []
    for t in shlex.split(template):
        for k, v in fill.items():
            t = t.replace("{" + k + "}", v)
        toks.append(t)
    return toks + [os.path.join(home, "AjDriver.exe"), work]


def check_install(home: str) -> None:
    missing = [f for f in (*REQUIRED_DLLS, "AjDriver.exe") if not os.path.isfile(os.path.join(home, f))]
    if missing:
        raise RuntimeError(f"Auto-Join is not set up in {home} (missing {missing}); run scripts/setup/autojoin.sh")
    stamp = os.path.join(home, "AjDriver.cs.sha256")
    built = open(stamp).read().strip() if os.path.isfile(stamp) else None
    if built != driver_sha256():
        raise RuntimeError(f"Auto-Join driver in {home} was built from a different AjDriver.cs; "
                           "rerun scripts/setup/autojoin.sh")


def parse_result(res: dict[str, Any], source: Sequence[str], target: Sequence[str],
                 fuzzy_join: bool = True) -> tuple[list[Match], dict[str, Any]]:
    """Turn the driver's result.json into Matches (our orientation) and meta.

    Driver indices are [aj_source_row, aj_target_row(, sim)] where aj_source is the table the library transformed
    (``aj_source_table`` = "source" or "target"). We flip to (our source, our target) when it transformed target.
    """
    status = res.get("status")
    meta: dict[str, Any] = {"status": status, "warnings": []}
    if status == "error":
        raise RuntimeError("Auto-Join driver failed: " + str(res.get("error", ""))[:2000])
    ns, nt = res.get("n_source_rows"), res.get("n_target_rows")
    if ns != len(source) or nt != len(target):
        raise RuntimeError(f"Auto-Join driver read {ns}/{nt} rows, expected {len(source)}/{len(target)}")
    meta.update(n_paths=res.get("n_paths", 0), library_success=res.get("library_success"),
                min_path_score=res.get("min_path_score"),
                join_paths=[{"score": p.get("score"), "source_join_perc": p.get("source_join_perc"),
                             "target_join_perc": p.get("target_join_perc"),
                             "transformed_side": p.get("source_table"), "n_examples_used": p.get("n_examples_used"),
                             "program": p.get("program")} for p in res.get("paths", [])],
                timings_s={k[2:-2]: res[k] for k in res if k.startswith("t_") and k.endswith("_s")})
    if status == "no_join_path":
        meta["warnings"].append("no join path: Auto-Join learned no transformation (output is empty)")
        meta.update(transformed_side=None, n_exact=0, n_fuzzy=0, n_best_candidates_added=0, n_selected=0)
        return [], meta
    if status not in ("ok", "fallback_fuzzy"):
        raise RuntimeError(f"Auto-Join driver returned unknown status {status!r}")
    if status == "fallback_fuzzy":
        meta["warnings"].append("no join path: fell back to the constrained fuzzy join on raw values "
                                "(on_no_transform=fuzzy)")

    side = res.get("aj_source_table")
    if side not in ("source", "target"):
        raise RuntimeError(f"Auto-Join driver returned aj_source_table={side!r}")
    flip = side == "target"
    aj_src, aj_tgt = (target, source) if flip else (source, target)
    transformed = res.get("transformed") or []
    if len(transformed) != len(aj_src):
        raise RuntimeError("Auto-Join driver returned a transformed column of the wrong length")
    meta.update(transformed_side=side if status == "ok" else None,
                direction=("transforms source, matches target" if not flip else "transforms target, matches source")
                if status == "ok" else "raw values, source to target",
                fuzzy_mode=res.get("fuzzy_mode"), fuzzy_threshold=res.get("fuzzy_threshold"),
                max_multiplicity=res.get("max_multiplicity"),
                max_multiplicity_forced=res.get("max_multiplicity_forced"))
    if status == "ok" and meta["join_paths"]:
        meta["program"] = meta["join_paths"][0]["program"]

    def pair(i: int, j: int) -> tuple[str, str]:
        a, b = aj_src[i], aj_tgt[j]
        return (b, a) if flip else (a, b)

    def ev(i: int, kind: str, sim: float | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": kind}
        if sim is not None:
            d["sim"] = sim
        if status == "ok":
            d["transformed"] = transformed[i]
            d["transformed_side"] = side
        return d

    out: dict[tuple[str, str], Match] = {}
    for i, j in res.get("eq") or []:
        out[pair(i, j)] = Match(*pair(i, j), 1.0, True, ev(i, "exact"))
    fuzzy_kind = "fuzzy" if status == "ok" else "fallback_fuzzy"
    n_fuzzy = 0
    if fuzzy_join or status == "fallback_fuzzy":
        for i, j, sim in res.get("fuzzy") or []:
            n_fuzzy += 1
            k = pair(i, j)
            if k in out:  # also an exact pair: keep score 1.0, note both
                out[k] = Match(*k, 1.0, True, {**out[k].evidence, "kind": "exact+fuzzy", "sim": sim})
            else:
                out[k] = Match(*k, float(sim), True, ev(i, fuzzy_kind, sim))
    n_best = 0
    for i, j, sim in res.get("best") or []:
        k = pair(i, j)
        if k not in out:
            n_best += 1
            out[k] = Match(*k, float(sim), False, ev(i, "best_candidate", sim))
    meta.update(n_exact=len(res.get("eq") or []), n_fuzzy=n_fuzzy, n_best_candidates_added=n_best,
                n_selected=sum(m.selected for m in out.values()))
    if status == "ok" and not res.get("eq"):
        meta["warnings"].append("join path found but its equality join is empty")
    return list(out.values()), meta


# ---------------------------------------------------------------- the matcher

class AutoJoinMatcher(ValueMatcher):
    """Auto-Join through the official DLLs (see module docstring). Parameters default to the shipped demo's."""

    name = "autojoin"
    fingerprint_env = ()  # see ValueMatcher.fingerprint_env

    @dataclass
    class Config:
        min_q: int = 3                 # min q-gram length for row matching (demo MinQGramSize)
        num_tries: int = 64            # total transformation-learning attempts (demo MaxTotalNumTransformationLearning)
        example_batch_size: int = 4    # rows per example set (demo ExampleBatchSize)
        max_num_example: int = 16      # example sets per column-aligned group (demo)
        num_row_match: int = 6         # top row matches per column-aligned group (demo)
        probe_sample_size: int = 50    # rows sampled to probe for row matches (demo SampleSize)
        min_path_score: float = 2.0    # demo: drop join paths with Score < 2 (score ~ rows joined); not in the library
        fuzzy_join: bool = True        # also select the constrained fuzzy-join pairs (demo EnableFuzzyJoin)
        fuzzy_q: int = 2               # q of the fuzzy join's q-gram analyzer (demo: 2); similarity = Jaccard
        fuzzy_delta: float = 0.05      # step of the fuzzy threshold search (demo)
        on_no_transform: str = "empty"  # "empty" (faithful) or "fuzzy" (fuzzy join on the raw values)
        fallback_max_multiplicity: int = 1  # fuzzy-join cap used when the library cannot derive one (empty exact join)
        best_candidates: bool = True   # log each source value's best fuzzy candidate (unselected), for PR curves
        max_paths_logged: int = 5
        timeout_s: float = 3600.0      # on timeout: TimeoutError (the task fails and is re-run on resume)
        mono_cmd: str | None = None    # Mono command prefix; None -> $SEMJOIN_MONO_CMD -> auto-detect
        tmp_dir: str | None = None     # parent of the per-call temp dir (default: system temp)
        keep_workdir: bool = False     # keep the temp dir (debugging); its path goes into meta

    def __init__(self, config: "AutoJoinMatcher.Config | None" = None):
        super().__init__(config or self.Config())
        if self.config.on_no_transform not in ON_NO_TRANSFORM:
            raise ValueError(f"on_no_transform must be one of {ON_NO_TRANSFORM}, got {self.config.on_no_transform!r}")

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        c = self.config
        t0 = time.time()
        source, target = list(source), list(target)
        home = os.path.realpath(semjoin_home("autojoin"))
        meta: dict[str, Any] = {"config": asdict(c), "autojoin_home": home, "tables": {
            "source": "our source (messy side), added first", "target": "our target (reference side), added second"}}
        if not source or not target:
            meta.update(status="empty_input", warnings=["empty input: nothing to join"], wall_time_s=0.0)
            return MatchResult([], meta)
        check_install(home)
        template, runtime = resolve_mono_template(c.mono_cmd, home)
        work = os.path.realpath(tempfile.mkdtemp(prefix="semjoin_autojoin_", dir=c.tmp_dir))
        name = "semjoin-autojoin-" + uuid.uuid4().hex[:12]
        cmd = build_command(template, home, work, name)
        meta.update(runtime=runtime, mono_cmd_template=template, driver_sha256=driver_sha256(),
                    dll_sha256=_dll_hashes(home))
        is_docker = any(os.path.basename(tok) in ("docker", "podman") for tok in shlex.split(template)[:3])
        if is_docker and "{name}" not in template:
            raise ValueError("a Docker Mono command must name its container with {name} (e.g. docker run --rm "
                             "--name {name} ...), so a timeout or a stopped run can remove it")
        if is_docker:
            meta["cost"] = {"note": "Auto-Join ran in Docker: its CPU time and memory are not in the task's cost "
                                    "record (the container is not a child process)"}
        try:
            write_values(os.path.join(work, "source.txt"), source)
            write_values(os.path.join(work, "target.txt"), target)
            write_params(os.path.join(work, "params.txt"), driver_params(c))
            rc, out, err, timed_out = _run(cmd, c.timeout_s, container_name=name if "{name}" in template else None,
                                           docker=is_docker)
            meta["driver_wall_s"] = time.time() - t0
            meta["driver_stdout"] = out.strip()[-2000:]
            if err.strip():
                meta["driver_stderr_tail"] = err.strip()[-2000:]
            if timed_out:  # an error (retried on resume), as for AutoFJ and AU-Join, not an empty result
                raise TimeoutError(f"Auto-Join did not finish within timeout_s={c.timeout_s}")
            rpath = os.path.join(work, "result.json")
            if not os.path.isfile(rpath):
                raise RuntimeError(f"Auto-Join driver wrote no result (exit {rc}): {err.strip()[-2000:]}")
            with open(rpath, encoding="utf-8") as f:
                res = json.load(f)
            if rc != 0 and res.get("status") != "error":
                raise RuntimeError(f"Auto-Join driver exited {rc}: {err.strip()[-2000:]}")
            matches, rmeta = parse_result(res, source, target, fuzzy_join=c.fuzzy_join)
            meta.update(rmeta)
            meta["timed_out"] = False
        finally:
            if c.keep_workdir:
                meta["workdir"] = work
            else:
                shutil.rmtree(work, ignore_errors=True)
        meta["wall_time_s"] = time.time() - t0
        return MatchResult(matches, meta)


def _dll_hashes(home: str) -> dict[str, str]:
    """sha256 of the Auto-Join DLLs used (the download is not pinned, so record what ran)."""
    out = {}
    for dp, _, fs in os.walk(home):
        for f in sorted(fs):
            if f.lower().endswith(".dll"):
                h = hashlib.sha256()
                with open(os.path.join(dp, f), "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                out[os.path.relpath(os.path.join(dp, f), home)] = h.hexdigest()
    return out


def _run(cmd: list[str], timeout_s: float, container_name: str | None, docker: bool) -> tuple[int, str, str, bool]:
    """Run the driver in its own process group; on timeout kill the group (and the Docker container, which a killed
    `docker run` client would leave running)."""
    def kill_container() -> None:
        if docker and container_name:
            # own session: the cleanup survives even if this process is killed right after; `rm -f` also removes a
            # container that was still being created when `kill` ran (--rm never applies to it)
            try:
                subprocess.Popen(["sh", "-c", f'docker kill "$1" >/dev/null 2>&1; sleep 2; '
                                  f'docker rm -f "$1" >/dev/null 2>&1', "sh", container_name],
                                 start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:  # the process group is killed regardless
                pass
    p = procs.start(cmd, on_kill=kill_container, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = procs.communicate(p, timeout=timeout_s, on_kill=kill_container)
        return p.returncode, out, err, False
    except subprocess.TimeoutExpired:
        procs.kill(p, kill_container)
        out, err = p.communicate()
        procs.finish(p)
        return p.returncode, out or "", err or "", True
