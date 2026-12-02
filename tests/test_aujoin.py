"""Tests for the AU-Join wrapper. Fast tests use a fake ``java`` (a Python script that writes AU-Join's output format);
tests marked slow run the real jar and are skipped when it is not installed (scripts/setup/aujoin.sh)."""
from __future__ import annotations

import os
import stat
import sys
import textwrap

import pytest

from semjoin.methods.aujoin import AUJoinMatcher, normalize, read_result, segment_line, write_list

# ---- input format ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,norm", [
    ("Hello, World!", "hello world"),
    ("a;b\tc", "a b c"),  # ';' and tab break AU-Join's format
    ("key: value", "key value"),  # ':' separates token id and token
    ("  São   Paulo  ", "são paulo"),  # unicode letters kept
    ("C++ / C#", "c c"),
    ("!!!", ""),
])
def test_normalize(raw, norm):
    assert normalize(raw) == norm


def test_segment_line_uses_contiguous_token_ids():
    assert segment_line(7, ["new", "york", "new"]) == "7\t0:new;1:york;2:new"
    with pytest.raises(ValueError):
        segment_line(0, [])
    for bad in ("a b", "a;b", "a\tb", "a:b"):
        with pytest.raises(ValueError):
            segment_line(0, [bad])


def test_write_list_drops_empty_and_uses_contiguous_string_ids(tmp_path):
    p = tmp_path / "l.txt"
    kept, dropped = write_list(str(p), ["Foo; Bar", "???", "baz\tqux", ""])
    assert kept == [0, 2] and dropped == [1, 3]
    assert p.read_text().splitlines() == ["0\t0:foo;1:bar", "1\t0:baz;1:qux"]


# ---- config ------------------------------------------------------------------------------------------------------

def test_knowledge_files_not_implemented():
    with pytest.raises(NotImplementedError):
        AUJoinMatcher(AUJoinMatcher.Config(synonym_file="syn.txt"))
    with pytest.raises(NotImplementedError):
        AUJoinMatcher(AUJoinMatcher.Config(taxonomy_file="tax.txt"))


def test_config_validation():
    with pytest.raises(ValueError):
        AUJoinMatcher(AUJoinMatcher.Config(theta=0.5, run_theta=0.6))
    with pytest.raises(ValueError):
        AUJoinMatcher(AUJoinMatcher.Config(verifier="--verify-magic"))
    with pytest.raises(ValueError):
        AUJoinMatcher(AUJoinMatcher.Config(q=1))


# ---- fake java ---------------------------------------------------------------------------------------------------

FAKE_JAVA = r'''
import sys, time, os
args = sys.argv[1:]
mode = os.environ.get("FAKE_AUJOIN_MODE", "ok")
if mode == "fail":
    print("Exception in thread main", file=sys.stderr); sys.exit(1)
if mode == "sleep":
    time.sleep(30)
with open(os.environ["FAKE_AUJOIN_ARGS"], "a") as f:  # one block per call, separated by ---
    f.write("\n".join(args) + "\n---\n")
out = args[args.index("-o") + 1]
theta = float(args[-3]); l1, l2 = args[-2], args[-1]
def read(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        sid, segs = line.rstrip("\n").split("\t")
        d[int(sid)] = {s.split(":", 1)[1] for s in segs.split(";")}
    return d
A, B = read(l1), read(l2)
with open(out, "w") as f:
    f.write("string_1,string_2,sim_min,sim_max\n")
    for a, ta in A.items():
        for b, tb in B.items():
            j = len(ta & tb) / len(ta | tb)
            if j >= theta:
                f.write(f"{a},{b},{j},{min(1.0, j + 0.1)}\n")
'''


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    java = tmp_path / "java"
    java.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_JAVA))
    java.chmod(java.stat().st_mode | stat.S_IXUSR)
    jar_dir = tmp_path / "aujoin"
    (jar_dir / "lib").mkdir(parents=True)
    (jar_dir / "au-join.jar").write_bytes(b"not a real jar")
    (jar_dir / "lib" / "kotlin-stdlib.jar").write_bytes(b"x")
    monkeypatch.setenv("SEMJOIN_JAVA", str(java))
    monkeypatch.setenv("SEMJOIN_HOME", str(tmp_path))
    monkeypatch.delenv("SEMJOIN_AUJOIN_JAR", raising=False)
    monkeypatch.setenv("FAKE_AUJOIN_ARGS", str(tmp_path / "args.txt"))
    return tmp_path


def test_selected_and_scores(fake_env):
    target = ["New York City", "Los Angeles", "San Francisco", "!!!"]
    source = ["new york", "Los Angeles, CA", "San Francisco Bay", "Chicago", ""]
    r = AUJoinMatcher().match(source, target)
    calls = [c.strip().splitlines() for c in (fake_env / "args.txt").read_text().split("---") if c.strip()]
    assert len(calls) == 2 and calls[1][-3] == "0.7"  # the candidates run, then AU-Join's own run at theta
    args = calls[0]
    i = args.index("fi.helsinki.cs.udbms.MainJoinKt")
    assert args[i + 1:i + 8] == ["--jaccard", "3", "--verify-squareimp-improved", "--filter-fast", "-c", "1", "-o"]
    assert args[-3] == "0.3" and args[-2].endswith("list_target.txt") and args[-1].endswith("list_source.txt")
    assert "-Dfile.encoding=UTF-8" in args
    got = {(m.source, m.target): (round(m.score, 4), m.selected) for m in r.matches}
    # token Jaccard: {new,york}/{new,york,city} = 2/3; {los,angeles}/{los,angeles,ca} = 2/3;
    # {san,francisco}/{san,francisco,bay} = 2/3; all >= run_theta 0.3, none >= theta 0.7
    assert got == {("new york", "New York City"): (0.6667, False),
                   ("Los Angeles, CA", "Los Angeles"): (0.6667, False),
                   ("San Francisco Bay", "San Francisco"): (0.6667, False)}
    assert all(m.evidence["sim_max"] >= m.score for m in r.matches)
    assert r.meta["n_source_dropped_empty"] == 1 and r.meta["n_target_dropped_empty"] == 1
    assert r.meta["jar_sha256"] and r.meta["java"].endswith("java")

    r2 = AUJoinMatcher(AUJoinMatcher.Config(theta=0.6)).match(source, target)
    assert sum(m.selected for m in r2.matches) == 3
    assert all(m.selected == (m.score >= 0.6) for m in r2.matches)


def test_nothing_to_join_skips_java(fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_AUJOIN_MODE", "fail")
    r = AUJoinMatcher().match(["???"], ["a"])
    assert r.matches == [] and any("not run" in w for w in r.meta["warnings"])


def test_java_failure_raises(fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_AUJOIN_MODE", "fail")
    with pytest.raises(RuntimeError, match="AU-Join failed"):
        AUJoinMatcher().match(["a b"], ["a b"])


def test_timeout(fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_AUJOIN_MODE", "sleep")
    with pytest.raises(TimeoutError):
        AUJoinMatcher(AUJoinMatcher.Config(timeout_s=1)).match(["a b"], ["a b"])


def test_missing_jar(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMJOIN_HOME", str(tmp_path))
    monkeypatch.delenv("SEMJOIN_AUJOIN_JAR", raising=False)
    with pytest.raises(FileNotFoundError, match="scripts/setup/aujoin.sh"):
        AUJoinMatcher().match(["a"], ["a"])


def test_missing_java(fake_env, monkeypatch):
    monkeypatch.setenv("SEMJOIN_JAVA", str(fake_env / "no-such-java"))
    with pytest.raises(FileNotFoundError, match="SEMJOIN_JAVA"):
        AUJoinMatcher().match(["a"], ["a"])


def test_explicit_jar_setting_wins(fake_env, monkeypatch):
    monkeypatch.setenv("SEMJOIN_AUJOIN_JAR", str(fake_env / "elsewhere.jar"))
    with pytest.raises(FileNotFoundError, match="elsewhere.jar"):
        AUJoinMatcher().match(["a"], ["a"])
    r = AUJoinMatcher(AUJoinMatcher.Config(jar=str(fake_env / "aujoin" / "au-join.jar"))).match(["a b"], ["a b"])
    assert [(m.source, m.target, m.score, m.selected) for m in r.matches] == [("a b", "a b", 1.0, True)]


def test_read_result(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("string_1,string_2,sim_min,sim_max\n0,3,0.5,0.75\n")
    assert read_result(str(p)) == [(0, 3, 0.5, 0.75)]


# ---- real jar ----------------------------------------------------------------------------------------------------

def _have_real_aujoin() -> bool:
    try:
        m = AUJoinMatcher()
        m.classpath()
        import shutil

        return shutil.which(m.java_cmd()) is not None
    except FileNotFoundError:
        return False


real = pytest.mark.skipif(not _have_real_aujoin(), reason="AU-Join jar or java not installed")


@pytest.mark.slow
@real
def test_real_jar_survives_input_bugs():
    target = ["United States of America", "Germany", "Côte d'Ivoire", "Korea; Republic of", "Bosnia\tand Herzegovina",
              "Trinidad and Tobago", "x:y"]
    source = ["United States", "Germny", "Cote d'Ivoire", "Korea, Republic", "Bosnia & Herzegovina", "Trinidad & Tobago",
              "???", "x y"]
    r = AUJoinMatcher().match(source, target)
    pairs = {(m.source, m.target) for m in r.matches}
    assert ("Germny", "Germany") not in pairs  # 3-gram Jaccard 2/7 < run_theta 0.3: no q-gram padding
    assert ("x y", "x:y") in pairs and ("Cote d'Ivoire", "Côte d'Ivoire") in pairs
    assert ("Korea, Republic", "Korea; Republic of") in pairs
    assert ("Bosnia & Herzegovina", "Bosnia\tand Herzegovina") in pairs
    assert all(m.score >= 0.3 for m in r.matches)
    assert all(m.selected == (m.score >= 0.7) for m in r.matches)
    assert r.meta["n_source_dropped_empty"] == 1


@pytest.mark.slow
@real
def test_real_jar_galaxy_matches_prototype():
    from semjoin import metrics
    from semjoin.data import autofj_bench

    task = autofj_bench.load_task("Galaxy")
    r = AUJoinMatcher().match(task.source, task.target)
    s = metrics.score_task(r.matches, task.gold)["selected"]
    # prototype (q=3, squareimp-improved, fast filter, c=1, run at 0.3): 1592 pairs out, 6 at sim_min >= 0.7, 2 correct
    assert r.meta["n_candidates"] == 1592
    assert (s["n_pred"], s["tp"]) == (6, 2)
