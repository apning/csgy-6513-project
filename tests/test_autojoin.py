"""Auto-Join wrapper tests. The fast tests need no Mono (a fake driver stands in for it); the real-run tests are
marked slow and skip unless scripts/setup/autojoin.sh has been run."""
import json
import os
import sys
import time

import pytest

from semjoin import registry
from semjoin.methods import autojoin as aj
from semjoin.methods.autojoin import AutoJoinMatcher

SRC = ["Ann Lee", "Bob Stone", "Cy Young"]
TGT = ["alee@x.org", "bstone@x.org", "cyoung@x.org", "zzz@x.org"]


# ---------------------------------------------------------------- IO helpers

def test_escape_roundtrip_and_one_line_per_value(tmp_path):
    vals = ["plain", "a\\b", "line1\nline2", "tab\there", "cr\rx", "\\n literal", 'quote " and , comma']
    for v in vals:
        assert "\n" not in aj.escape_value(v)
        assert aj.unescape_value(aj.escape_value(v)) == v
    p = tmp_path / "v.txt"
    aj.write_values(str(p), vals)
    lines = p.read_text(encoding="utf-8").split("\n")[:-1]
    assert [aj.unescape_value(l) for l in lines] == vals


def test_params_file(tmp_path):
    c = AutoJoinMatcher.Config(min_q=4, fuzzy_join=False, on_no_transform="fuzzy")
    p = tmp_path / "params.txt"
    aj.write_params(str(p), aj.driver_params(c))
    kv = dict(l.split("=", 1) for l in p.read_text().splitlines())
    assert kv["min_q"] == "4" and kv["fuzzy_join"] == "0" and kv["on_no_transform"] == "fuzzy"
    assert kv["num_tries"] == "64" and kv["example_batch_size"] == "4" and kv["min_path_score"] == "2.0"


def test_build_command_keeps_paths_with_spaces_whole():
    cmd = aj.build_command(aj.DOCKER_TEMPLATE, "/h/my home", "/w/a b", "n1")
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert "/h/my home:/h/my home:ro" in cmd and "/w/a b:/w/a b" in cmd and "n1" in cmd
    assert cmd[-2:] == ["/h/my home/AjDriver.exe", "/w/a b"]
    cmd = aj.build_command("apptainer exec --bind {home},{work} {sif} mono", "/s/aj", "/tmp/w", "x")
    assert cmd == ["apptainer", "exec", "--bind", "/s/aj,/tmp/w", "/s/aj/mono_6.12.sif", "mono",
                   "/s/aj/AjDriver.exe", "/tmp/w"]


def test_resolve_mono_template_order(tmp_path):
    home = str(tmp_path)
    which = lambda tools: (lambda t: f"/usr/bin/{t}" if t in tools else None)  # noqa: E731
    assert aj.resolve_mono_template("mono --debug", home, {}, which(set()))[0] == "mono --debug"
    assert aj.resolve_mono_template(None, home, {"SEMJOIN_MONO_CMD": "X"}, which({"mono"})) == ("X", "env")
    assert aj.resolve_mono_template(None, home, {}, which({"mono", "docker"})) == ("mono", "native")
    # apptainer only counts when the image exists
    assert aj.resolve_mono_template(None, home, {}, which({"apptainer", "docker"}))[1] == "docker"
    (tmp_path / aj.SIF_NAME).write_text("")
    t, rt = aj.resolve_mono_template(None, home, {}, which({"apptainer", "docker"}))
    assert rt == "apptainer" and t.startswith("apptainer exec")
    assert aj.resolve_mono_template(None, home, {}, which({"singularity"}))[1] == "singularity"
    with pytest.raises(RuntimeError, match="no Mono runtime"):
        aj.resolve_mono_template(None, str(tmp_path / "nope"), {}, which(set()))


def test_check_install(tmp_path):
    with pytest.raises(RuntimeError, match="not set up"):
        aj.check_install(str(tmp_path))
    for f in (*aj.REQUIRED_DLLS, "AjDriver.exe"):
        (tmp_path / f).write_text("")
    with pytest.raises(RuntimeError, match="different AjDriver.cs"):
        aj.check_install(str(tmp_path))
    (tmp_path / "AjDriver.cs.sha256").write_text(aj.driver_sha256() + "\n")
    aj.check_install(str(tmp_path))


def test_config_validation_and_registry():
    with pytest.raises(ValueError):
        AutoJoinMatcher(AutoJoinMatcher.Config(on_no_transform="nearest"))
    m = registry.build("autojoin", {"on_no_transform": "fuzzy", "timeout_s": "10", "fuzzy_join": "false"})
    assert isinstance(m, AutoJoinMatcher) and m.config.timeout_s == 10.0 and m.config.fuzzy_join is False


# ---------------------------------------------------------------- result parsing / selection

def _res(**kw):
    base = {"status": "ok", "n_source_rows": len(SRC), "n_target_rows": len(TGT), "library_success": True,
            "n_paths": 1, "min_path_score": 2.0,
            "paths": [{"score": 2, "source_join_perc": 0.6, "target_join_perc": 0.5, "source_table": "source",
                       "target_table": "target", "n_examples_used": 4, "program": "PROG"}],
            "aj_source_table": "source", "transformed": ["alee@x.org", "bstone@x.org", "cyoung@x.or"],
            "eq": [[0, 0], [1, 1]], "fuzzy_mode": "threshold", "fuzzy_threshold": 0.8, "max_multiplicity": 1,
            "fuzzy": [[0, 0, 1.0], [2, 2, 0.9]], "best": [[0, 0, 1.0], [1, 1, 1.0], [2, 2, 0.9]],
            "t_index_s": 0.1, "t_total_s": 0.5}
    base.update(kw)
    return base


def _by_pair(ms):
    return {(m.source, m.target): m for m in ms}


def test_parse_selection_and_scores():
    ms, meta = aj.parse_result(_res(), SRC, TGT)
    d = _by_pair(ms)
    assert len(ms) == 3 and all(m.selected for m in ms)
    assert d[("Ann Lee", "alee@x.org")].score == 1.0 and d[("Ann Lee", "alee@x.org")].evidence["kind"] == "exact+fuzzy"
    assert d[("Bob Stone", "bstone@x.org")].evidence["kind"] == "exact"
    cy = d[("Cy Young", "cyoung@x.org")]
    assert cy.score == 0.9 and cy.evidence == {"kind": "fuzzy", "sim": 0.9, "transformed": "cyoung@x.or",
                                               "transformed_side": "source"}
    assert meta["program"] == "PROG" and meta["transformed_side"] == "source" and meta["n_exact"] == 2
    assert meta["n_fuzzy"] == 2 and meta["n_selected"] == 3 and meta["warnings"] == []
    assert meta["timings_s"] == {"index": 0.1, "total": 0.5}
    json.dumps(meta)


def test_parse_best_candidates_are_unselected():
    ms, meta = aj.parse_result(_res(fuzzy=[], best=[[0, 0, 1.0], [2, 3, 0.4]]), SRC, TGT)
    d = _by_pair(ms)
    assert d[("Cy Young", "zzz@x.org")].selected is False and d[("Cy Young", "zzz@x.org")].score == 0.4
    assert d[("Cy Young", "zzz@x.org")].evidence["kind"] == "best_candidate"
    assert meta["n_best_candidates_added"] == 1  # (Ann Lee, alee) was already an exact pair


def test_parse_fuzzy_join_off_keeps_exact_only():
    ms, meta = aj.parse_result(_res(), SRC, TGT, fuzzy_join=False)
    sel = {(m.source, m.target) for m in ms if m.selected}
    assert sel == {("Ann Lee", "alee@x.org"), ("Bob Stone", "bstone@x.org")}
    # Cy Young's best candidate is still logged, unselected
    assert _by_pair(ms)[("Cy Young", "cyoung@x.org")].selected is False


def test_parse_flipped_direction():
    # the library transformed OUR target: driver indices are [target_row, source_row]
    r = _res(aj_source_table="target", transformed=["a", "b", "c", "d"], eq=[[1, 1]], fuzzy=[[3, 2, 0.7]],
             best=[[0, 0, 0.5]])
    ms, meta = aj.parse_result(r, SRC, TGT)
    d = _by_pair(ms)
    assert set(d) == {("Bob Stone", "bstone@x.org"), ("Cy Young", "zzz@x.org"), ("Ann Lee", "alee@x.org")}
    assert d[("Cy Young", "zzz@x.org")].evidence["transformed"] == "d"
    assert meta["transformed_side"] == "target" and meta["direction"].startswith("transforms target")


def test_parse_no_join_path_is_empty_with_warning():
    ms, meta = aj.parse_result({"status": "no_join_path", "n_source_rows": 3, "n_target_rows": 4, "n_paths": 0,
                                "paths": []}, SRC, TGT)
    assert ms == [] and any("no join path" in w for w in meta["warnings"]) and meta["n_selected"] == 0


def test_parse_fallback_fuzzy():
    r = _res(status="fallback_fuzzy", paths=[], n_paths=0, eq=[], transformed=SRC, fuzzy=[[2, 2, 0.6]],
             best=[[0, 0, 0.3]], max_multiplicity_forced=True)
    ms, meta = aj.parse_result(r, SRC, TGT, fuzzy_join=False)  # the fallback ignores fuzzy_join
    d = _by_pair(ms)
    assert d[("Cy Young", "cyoung@x.org")].selected and d[("Cy Young", "cyoung@x.org")].evidence == {
        "kind": "fallback_fuzzy", "sim": 0.6}
    assert d[("Ann Lee", "alee@x.org")].selected is False
    assert meta["transformed_side"] is None and meta["max_multiplicity_forced"] is True
    assert any("fell back" in w for w in meta["warnings"])


def test_parse_errors():
    with pytest.raises(RuntimeError, match="driver failed"):
        aj.parse_result({"status": "error", "error": "boom"}, SRC, TGT)
    with pytest.raises(RuntimeError, match="rows"):
        aj.parse_result(_res(n_source_rows=2), SRC, TGT)
    with pytest.raises(RuntimeError, match="wrong length"):
        aj.parse_result(_res(transformed=["x"]), SRC, TGT)


# ---------------------------------------------------------------- the subprocess pipeline, with a fake driver

FAKE_DRIVER = r'''
import json, os, sys, time
exe, work = sys.argv[1], sys.argv[2]
params = dict(l.split("=", 1) for l in open(os.path.join(work, "params.txt")).read().splitlines())
if params.get("min_q") == "99":
    time.sleep(30)
if params.get("min_q") == "98":
    sys.stderr.write("crash"); sys.exit(2)
src = open(os.path.join(work, "source.txt"), encoding="utf-8").read().split("\n")[:-1]
tgt = open(os.path.join(work, "target.txt"), encoding="utf-8").read().split("\n")[:-1]
res = {"status": "ok", "n_source_rows": len(src), "n_target_rows": len(tgt), "n_paths": 1, "library_success": True,
       "paths": [{"score": 1, "source_table": "source", "program": "P:" + exe}], "aj_source_table": "source",
       "transformed": src, "eq": [[0, 0]], "fuzzy": [], "best": [[1, 1, 0.25]], "t_total_s": 0.0}
json.dump(res, open(os.path.join(work, "result.json"), "w"))
print("ok")
'''


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "semjoin_home"
    d = home / "autojoin"
    d.mkdir(parents=True)
    for f in (*aj.REQUIRED_DLLS, "AjDriver.exe"):
        (d / f).write_text("")
    (d / "AjDriver.cs.sha256").write_text(aj.driver_sha256())
    drv = tmp_path / "fake driver.py"
    drv.write_text(FAKE_DRIVER)
    monkeypatch.setenv("SEMJOIN_HOME", str(home))
    monkeypatch.setenv("SEMJOIN_MONO_CMD", f'"{sys.executable}" "{drv}"')
    return d


def test_match_end_to_end_with_fake_driver(fake_home, tmp_path):
    m = AutoJoinMatcher(AutoJoinMatcher.Config(tmp_dir=str(tmp_path)))
    res = m.match(["x\ny", "b"], ["X", "B"])
    d = _by_pair(res.matches)
    assert d[("x\ny", "X")].selected and d[("x\ny", "X")].score == 1.0
    assert d[("b", "B")].selected is False and d[("b", "B")].score == 0.25
    assert res.meta["runtime"] == "env" and res.meta["timed_out"] is False
    assert res.meta["program"].endswith("AjDriver.exe")
    assert not [p for p in os.listdir(tmp_path) if p.startswith("semjoin_autojoin_")]  # temp dir removed
    json.dumps(res.meta)


def test_match_timeout_raises(fake_home):
    t0 = time.time()
    with pytest.raises(TimeoutError):  # an error (retried on resume), not a silent empty result
        AutoJoinMatcher(AutoJoinMatcher.Config(min_q=99, timeout_s=1)).match(["a"], ["b"])
    assert time.time() - t0 < 15


def test_match_driver_crash_raises(fake_home):
    with pytest.raises(RuntimeError, match="no result"):
        AutoJoinMatcher(AutoJoinMatcher.Config(min_q=98)).match(["a"], ["b"])


def test_match_empty_input_needs_no_install(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMJOIN_HOME", str(tmp_path))
    res = AutoJoinMatcher().match([], ["b"])
    assert res.matches == [] and res.meta["status"] == "empty_input"


# ---------------------------------------------------------------- real runs (Mono via SEMJOIN_MONO_CMD / auto-detect)

def _installed() -> bool:
    try:
        home = os.path.realpath(aj.semjoin_home("autojoin"))
        aj.check_install(home)
        aj.resolve_mono_template(None, home)
        return True
    except RuntimeError:
        return False


real = pytest.mark.skipif(not _installed(), reason="Auto-Join not set up (scripts/setup/autojoin.sh)")

NAMES = ["Suhela Chowdhury", "Maureen Paluzzi", "Missy Payne", "Carolyn Craddock", "Jennifer Smith", "Robert Jones",
         "Linda Garcia", "Michael Brown", "Patricia Miller", "David Wilson", "Barbara Moore", "Thomas Taylor",
         "Susan Anderson", "Charles Thomas", "Karen Jackson", "Daniel White", "Nancy Harris", "Paul Martin",
         "Betty Thompson", "Mark Robinson"]


@pytest.mark.slow
@real
def test_real_name_to_email():
    emails = [n.split()[0][0].lower() + n.split()[1].lower() + "@forsyth.k12.ga.us" for n in NAMES]
    res = AutoJoinMatcher().match(NAMES, list(reversed(emails)))
    sel = {(m.source, m.target) for m in res.selected}
    gold = set(zip(NAMES, emails))
    assert res.meta["status"] == "ok" and res.meta["transformed_side"] == "source"
    assert len(sel & gold) >= 18 and sel <= gold
    assert "forsyth" in res.meta["program"]


@pytest.mark.slow
@real
def test_real_no_join_path_and_fallback():
    src = ["NGC 3344", "Andromeda Galaxy", "Pinwheel Galaxy", "Sombrero Galaxy", "Whirlpool Galaxy"]
    tgt = ["Messier 31", "Messier 101", "Messier 104", "Messier 51", "NGC 4565"]
    res = AutoJoinMatcher().match(src, tgt)
    assert res.matches == [] and res.meta["status"] == "no_join_path"
    res = AutoJoinMatcher(AutoJoinMatcher.Config(on_no_transform="fuzzy")).match(src, tgt)
    assert res.meta["status"] == "fallback_fuzzy" and res.matches
