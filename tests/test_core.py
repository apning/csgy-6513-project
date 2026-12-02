import json
import math

import pytest

from semjoin import Match, registry, runner
from semjoin.clean import clean_values
from semjoin.data import autofj_bench
from semjoin.llm.client import FakeLLM, LLMClient
from semjoin.metrics import adjusted_recall, aggregate, best_per_source, pr_curve, prf, score_task


def test_clean_values():
    assert clean_values([" a", "a", None, float("nan"), "", "  ", 3, "b "]) == ["a", "3", "b"]


def test_prf_empty_and_basic():
    gold = {("x", "X"), ("y", "Y")}
    assert prf(set(), gold)["p"] == 0.0 and prf(set(), gold)["empty"]
    r = prf({("x", "X"), ("y", "Z")}, gold)
    assert (r["p"], r["r"], r["tp"]) == (0.5, 0.5, 1)


def test_best_per_source_keeps_ties():
    ms = [Match("a", "A", 0.9), Match("a", "B", 0.9), Match("a", "C", 0.1), Match("b", "B", 0.5)]
    assert {(m.source, m.target) for m in best_per_source(ms)} == {("a", "A"), ("a", "B"), ("b", "B")}


def test_pr_curve_and_ap():
    gold = {("a", "A"), ("b", "B")}
    ms = [Match("a", "A", 0.9), Match("b", "X", 0.8), Match("b", "B", 0.7)]
    c = pr_curve(ms, gold)
    assert [round(p["p"], 3) for p in c] == [1.0, 0.5, 0.667]
    assert [p["r"] for p in c] == [0.5, 0.5, 1.0]
    s = score_task(ms, gold)
    assert math.isclose(s["curve"]["ap"], 0.5 * 1.0 + 0.5 * (2 / 3))
    # adjusted recall: precision closest to but not above the reference
    # paper rule: closest precision not above 0.6 is 0.5 (recall 0.5); but recall 1.0 is reached at precision 0.667
    assert adjusted_recall(c, 0.6, with_info=True)[1]["paper_ar"] == 0.5 and adjusted_recall(c, 0.6) == 1.0
    assert adjusted_recall(c, 0.7) == 1.0
    # more precise than the reference everywhere: its highest recall counts (the paper's rule would give 0)
    ar, info = adjusted_recall(c, 0.4, with_info=True)
    assert ar == 1.0 and info["paper_ar"] == 0.0 and info["used_meets_ref"]
    assert adjusted_recall([], 0.4) == 0.0
    # one low-recall point just under p_ref must not hide a better point above it
    c2 = [{"p": 0.95, "r": 0.5}, {"p": 0.89, "r": 0.55}, {"p": 0.92, "r": 0.9}]
    ar2, info2 = adjusted_recall(c2, 0.9, with_info=True)
    assert ar2 == 0.9 and info2["paper_ar"] == 0.55


def test_record_level_scores():
    from semjoin.metrics import prf_records
    gold = {("a", "A"), ("b", "B")}
    r = prf_records({("a", "A"), ("b", "B"), ("b", "X"), ("c", "C")}, gold)
    # a right; b has two targets (wrong as a record); c has no gold (counts in precision only)
    assert (r["tp"], r["n_pred"], r["n_gold"]) == (1, 3, 2) and r["n_multi_target_sources"] == 1
    assert prf_records(set(), gold)["empty"] and prf_records(set(), gold)["p"] == 0.0


def test_duplicate_pairs_are_merged():
    gold = {("a", "A")}
    s = score_task([Match("a", "A", 0.2, False), Match("a", "A", 0.9, True)], gold)
    assert s["selected"]["n_pred"] == 1 and s["selected"]["p"] == 1.0


def test_aggregate_macro_micro():
    t1 = score_task([Match("a", "A")], {("a", "A")})
    t2 = score_task([Match("b", "X"), Match("c", "C")], {("b", "B"), ("c", "C"), ("d", "D")})
    ag = aggregate({"t1": t1, "t2": t2})
    assert math.isclose(ag["selected"]["macro_p"], (1 + 0.5) / 2)
    assert math.isclose(ag["selected"]["micro_p"], 2 / 3)
    assert math.isclose(ag["selected"]["micro_r"], 2 / 4)


def test_autofj_loader():
    names = autofj_bench.list_tasks()
    assert len(names) == 50
    t = autofj_bench.load_task("Country")
    assert ("Myanmar", "Burma") in t.gold
    assert len(t.source) == len(set(t.source)) and len(t.target) == len(set(t.target))
    assert all(s in set(t.source) and g in set(t.target) for s, g in t.gold)
    assert t.context["entity_type"] == "Country"
    assert autofj_bench.load_task("NCAATeamSeason").context["entity_type"] == "NCAA Team Season"


def test_registry_coercion():
    m = registry.build("fuzzy_nn", {"k": "3", "threshold": "0.5", "normalize": "false"})
    assert (m.config.k, m.config.threshold, m.config.normalize) == (3, 0.5, False)
    with pytest.raises(ValueError):
        registry.build("fuzzy_nn", {"nope": "1"})


def test_runner_resume_and_invalid_pairs(tmp_path, monkeypatch):
    from semjoin.types import MatchResult, ValueMatcher

    class Bad(ValueMatcher):
        name = "bad"
        Config = None

        def match(self, source, target, *, examples=None, context=None):
            return MatchResult([Match(source[0], target[0]), Match("not-a-source", target[0])], {"x": 1})

    registry.register("bad_test", Bad)
    s = runner.run("bad_test", "Galaxy", str(tmp_path), log=lambda *_: None)
    rec = json.load(open(tmp_path / "bad_test" / "Galaxy" / "run.json"))
    assert rec["status"] == "ok" and rec["n_invalid_dropped"] == 1 and rec["n_matches"] == 1
    assert s["aggregate"]["n_tasks"] == 1
    calls = []
    runner.run("bad_test", "Galaxy", str(tmp_path), log=calls.append)
    assert "1 tasks already done, 0 to run" in calls[0]


def test_runner_records_errors(tmp_path):
    from semjoin.types import ValueMatcher

    class Boom(ValueMatcher):
        name = "boom"

        def match(self, source, target, *, examples=None, context=None):
            raise RuntimeError("kaboom")

    registry.register("boom_test", Boom)
    s = runner.run("boom_test", "Galaxy", str(tmp_path), log=lambda *_: None)
    assert "kaboom" in s["errors"]["Galaxy"]


def test_fake_llm_cache_stats_and_truncation(tmp_path):
    fake = FakeLLM(lambda req: "one two three four", cache_path=str(tmp_path / "c.sqlite"))
    r = fake.chat([{"role": "user", "content": "hi"}], max_tokens=2)
    assert r.truncated and r.text.strip() == "one two"
    r2 = fake.chat([{"role": "user", "content": "hi"}], max_tokens=2)
    assert r2.cached and fake.stats.calls == 2 and fake.stats.cached_calls == 1 and len(fake.requests) == 1
    outs = fake.chat_many([{"messages": [{"role": "user", "content": str(i)}]} for i in range(20)], max_workers=8)
    assert len(outs) == 20 and all(o.text == "one two three four" for o in outs)


def test_llm_client_requires_model(monkeypatch):
    monkeypatch.delenv("SEMJOIN_LLM_MODEL", raising=False)
    c = LLMClient(cache_path="off")
    with pytest.raises(RuntimeError):
        c.chat([{"role": "user", "content": "x"}])


def test_bdikit_adapter_without_bdikit():
    from semjoin.adapters.bdikit import as_bdikit

    vm = as_bdikit(registry.build("fuzzy_nn", {"k": 2}))
    top1 = vm.match_values(["Brlin", "Paris "], ["Berlin", "Paris", "Rome"], {"attribute_name": "city"})
    assert {(v.source_value, v.target_value) for v in top1} == {("Brlin", "Berlin"), ("Paris", "Paris")}
    assert top1[0].source_attribute == "city"
    topk = vm.rank_value_matches(["Brlin"], ["Berlin", "Paris", "Rome"], 2)
    assert len(topk) == 1 and len(topk[0]) == 2 and topk[0][0].target_value == "Berlin"


def test_count_chat_tokens_handles_batchencoding_like_returns():
    from collections import UserDict

    class Tok:
        def __init__(self, form):
            self.form = form

        def apply_chat_template(self, messages, **kw):
            ids = list(range(32))
            return {"plain": ids, "userdict": UserDict({"input_ids": ids, "attention_mask": [1] * 32}),
                    "batched": UserDict({"input_ids": [ids]})}[self.form]

    for form in ("plain", "userdict", "batched"):
        c = LLMClient(model="m", cache_path="off")
        c._tok = Tok(form)
        assert c.count_chat_tokens([{"role": "user", "content": "x"}]) == 32, form
