"""Tests for the AutoFJ wrapper. Fast tests cover the score replay and the parent-side plumbing; tests marked slow run
real AutoFJ in its subprocess."""
from __future__ import annotations

import os
import threading

import pytest

from semjoin.methods import autofj as afj
from semjoin.methods.autofj import AutoFJMatcher, score_from_trace, stop_index, tau_grid


# ---- stopping-rule replay ----------------------------------------------------------------------------------------

def test_stop_index_replays_greedy_stopping_rule():
    precs = [1.0, 0.97, 0.93, 0.88, 0.86, 0.80, 0.95]
    assert stop_index(precs, 0.9) == 2  # rounds 0-2 are > 0.9; round 5 < 0.85 stops before round 6 is seen
    assert stop_index(precs, 0.0) == 6  # target 0: the whole path
    assert stop_index(precs, 0.99) == 0
    assert stop_index(precs, 1.0) == -1  # nothing has precision > 1
    # patience: 0.86 is not < 0.9 - 0.05, so the search continues and finds 0.95 > 0.9 later
    assert stop_index([0.95, 0.86, 0.95], 0.9) == 2
    assert stop_index([0.95, 0.84, 0.99], 0.9) == 0


def test_stop_index_is_monotone_in_tau():
    precs = [1.0, 0.92, 0.97, 0.7, 0.9, 0.5, 0.8]
    ks = [stop_index(precs, t / 100) for t in range(101)]
    assert all(a >= b for a, b in zip(ks, ks[1:]))


def test_tau_grid_contains_target():
    g = tau_grid(0.01, 0.9)
    assert g[0] == 0.0 and g[-1] == 1.0 and 0.9 in g and len(g) == 101
    assert 0.875 in tau_grid(0.01, 0.875)


# ---- scores from a trace -----------------------------------------------------------------------------------------

def _trace():
    # round:     0          1          2               3          4
    precs = [0.98,      0.95,      0.92,           0.85,      0.6]
    diffs = [{0: 10},   {1: 11},   {2: 12, 0: 13}, {3: 14},   {2: 15, 4: 16}]
    return precs, diffs


def test_score_selected_iff_at_or_above_target():
    precs, diffs = _trace()
    out = {r: (l, s, sel) for r, l, s, sel, _ in score_from_trace(precs, diffs, 0.9, 0.01)}
    # at tau=0.9 the library returns round 2: {0:13, 1:11, 2:12}
    assert {r for r, (_, _, sel) in out.items() if sel} == {0, 1, 2}
    for r, (l, s, sel) in out.items():
        assert sel == (s >= 0.9)
    assert out[1] == (11, 0.94, True)  # output up to tau 0.94 (0.95 > tau)
    assert out[2] == (12, 0.91, True)


def test_one_target_per_source_keeps_the_target_at_the_precision_target():
    precs, diffs = _trace()
    out = score_from_trace(precs, diffs, 0.9, 0.01)
    assert len({r for r, *_ in out}) == len(out)  # one row per source
    row0 = [x for x in out if x[0] == 0][0]
    # source 0 maps to 10 for tau in [0.95, 0.97] and to 13 at tau 0.9: keep 13 (what join() returns at 0.9),
    # scored by the highest tau at which (0, 13) itself is output
    assert row0[1] == 13 and row0[2] == pytest.approx(0.91) and row0[3] is True
    assert row0[4]["n_path_targets"] == 2


def test_unselected_sources_get_their_first_target_and_its_tau():
    precs, diffs = _trace()
    out = {r: (l, s, sel) for r, l, s, sel, _ in score_from_trace(precs, diffs, 0.9, 0.01)}
    assert out[3] == (14, 0.84, False)  # appears in round 3 (prec 0.85)
    assert out[4] == (16, 0.59, False)  # round 4 (0.6) is reached only when tau < 0.6 and tau >= 0.55 is not stopped


def test_nothing_selected_when_target_unreachable():
    out = score_from_trace([0.8, 0.7], [{0: 1}, {1: 2}], 0.9, 0.01)
    assert out and not any(sel for *_, sel, _ in out)


# ---- parent-side plumbing (no AutoFJ) -----------------------------------------------------------------------------

def test_config_validation():
    with pytest.raises(ValueError):
        AutoFJMatcher(AutoFJMatcher.Config(precision_target=1.5))
    with pytest.raises(ValueError):
        AutoFJMatcher(AutoFJMatcher.Config(space="nope"))


def test_empty_inputs_do_not_start_autofj(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("subprocess should not run")

    monkeypatch.setattr(afj, "_run_subprocess", boom)
    for s, t in (([], ["a"]), (["a"], []), (["  "], ["a"])):
        r = AutoFJMatcher().match(s, t)
        assert r.matches == [] and r.meta["warnings"]


def test_ids_map_back_to_values_and_dedupe(monkeypatch):
    seen = {}

    def fake(payload, timeout_s):
        seen.update(payload)
        return {"pairs": [[1, 0, 0.95, True, {"tau_max": 0.95}], [0, 1, 0.5, False, {}]],
                "meta": {"n_greedy_rounds": 3}, "warnings": ["w"]}

    monkeypatch.setattr(afj, "_run_subprocess", fake)
    r = AutoFJMatcher().match(["s0", "s1", "s0"], ["t0", "t1"])
    assert seen["source"] == ["s0", "s1"]  # deduplicated, order kept
    assert [(m.source, m.target, m.score, m.selected) for m in r.matches] == [
        ("s1", "t0", 0.95, True), ("s0", "t1", 0.5, False)]
    assert r.meta["n_selected"] == 1 and r.meta["warnings"] == ["w"] and r.meta["n_greedy_rounds"] == 3
    assert r.meta["config"]["precision_target"] == 0.9


def test_worker_failure_raises(monkeypatch):
    monkeypatch.setattr(afj.sys, "executable", "/bin/false" if os.path.exists("/bin/false") else "false")
    with pytest.raises(RuntimeError):
        AutoFJMatcher().match(["a"], ["a b"])


# ---- real AutoFJ -------------------------------------------------------------------------------------------------

CFG = AutoFJMatcher.Config(n_jobs=4)


@pytest.mark.slow
@pytest.mark.parametrize("source,target,needle", [
    (["Frnace", "France x"], ["France"], "share no 3-gram or word with each other"),  # single target value
    (["xyz"], ["alpha", "beta", "gamma", "delta"], "no source value shares"),  # no overlap
    (["alpha x", "zzzz"], ["alpha", "zzzz", "qqqq"], "share no 3-gram or word with each other"),
])
def test_known_crashes_return_empty_with_warning(source, target, needle):
    r = AutoFJMatcher(CFG).match(source, target)
    assert r.matches == []
    assert any(needle in w for w in r.meta["warnings"]), r.meta["warnings"]


@pytest.mark.slow
def test_galaxy_matches_join_and_reference(tmp_path, monkeypatch):
    from semjoin import metrics
    from semjoin.data import autofj_bench

    # a stale AutoFJ cache in the caller's directory must not be read
    (tmp_path / "autofj_temp").mkdir()
    (tmp_path / "autofj_temp" / "junk").write_text("stale")
    monkeypatch.chdir(tmp_path)
    task = autofj_bench.load_task("Galaxy")
    r = AutoFJMatcher(AutoFJMatcher.Config(n_jobs=4, check_against_join=True)).match(task.source, task.target)
    assert r.meta["check_against_join"]["identical"] is True
    s = metrics.score_task(r.matches, task.gold)["selected"]
    assert (s["n_pred"], s["tp"]) == (6, 5)  # prototype reference: autofj_sm, tau 0.9
    assert all(m.selected == (m.score >= 0.9) for m in r.matches)
    assert len({m.source for m in r.matches}) == len(r.matches)
    assert (tmp_path / "autofj_temp" / "junk").exists()


@pytest.mark.slow
def test_concurrent_calls_in_threads_are_isolated():
    a = (["Frnace", "Germny", "Itly"], ["France", "Germany", "Italy", "Spain", "Franconia", "Germania"])
    b = (["Brazl", "Argentna"], ["Brazil", "Argentina", "Chile", "Bolivia", "Brasilia", "Argentine"])
    solo = {k: AutoFJMatcher(CFG).match(*v) for k, v in (("a", a), ("b", b))}
    res = {}
    ts = [threading.Thread(target=lambda k=k, v=v: res.__setitem__(k, AutoFJMatcher(CFG).match(*v)))
          for k, v in (("a", a), ("b", b))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for k in ("a", "b"):
        assert [(m.source, m.target, m.score) for m in res[k].matches] == \
               [(m.source, m.target, m.score) for m in solo[k].matches]
