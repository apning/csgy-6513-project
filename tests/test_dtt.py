"""DTT wrapper tests with a tiny randomly initialized ByT5-shaped model (no weight download) and a fake LLM."""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from semjoin.llm.client import FakeLLM  # noqa: E402
from semjoin.methods import dtt  # noqa: E402
from semjoin.methods.dtt import DTTMatcher  # noqa: E402
from semjoin.methods import dtt_examples  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model_path(tmp_path_factory):
    from transformers import T5Config, T5ForConditionalGeneration

    cfg = T5Config(vocab_size=384, d_model=32, d_ff=64, num_layers=2, num_decoder_layers=1, num_heads=2, d_kv=16,
                   feed_forward_proj="gated-gelu", tie_word_embeddings=False, decoder_start_token_id=0,
                   eos_token_id=1, pad_token_id=0)
    torch.manual_seed(0)
    model = T5ForConditionalGeneration(cfg)
    path = tmp_path_factory.mktemp("tiny_dtt")
    model.save_pretrained(path)
    return str(path)


def cfg(path, **kw):
    base = dict(model_path=path, device="cpu", batch_size=8, examples_source="given")
    base.update(kw)
    return DTTMatcher.Config(**base)


# ---- serialization and byte encoding --------------------------------------------------------------------------
def test_serialize_format():
    s = dtt.serialize([("a b", "ab"), ("c d", "cd")], "e f")
    assert s == "a b</tr>ab</eoe>c d</tr>cd</eoe>e f</tr>"


def test_encode_decode_match_byt5_tokenizer():
    from transformers import ByT5Tokenizer

    tok = ByT5Tokenizer(extra_ids=5)
    tok.add_special_tokens({"additional_special_tokens": [dtt.TR, dtt.EOE]})
    for text in ["Barack Obama</tr>b. obama</eoe>Ünïcødé 東京</tr>", "x</tr>", "plain"]:
        assert dtt.encode(text) == tok(text, add_special_tokens=False)["input_ids"]
    ids = dtt.encode("héllo") + [264, 1, 0]
    assert dtt.decode(ids) == tok.decode(ids, skip_special_tokens=True) == "héllo"
    assert dtt.decode([dtt.encode("a")[0], 300]) == "a?"  # unknown ids -> "?" like the authors' code


# ---- contexts and voting ---------------------------------------------------------------------------------------
def test_contexts_unordered_distinct_seeded():
    c1 = dtt.sample_contexts(5, 2, 5, seed=0, key="value")
    assert len(c1) == 5 and len(set(c1)) == 5
    assert all(len(c) == 2 and c[0] < c[1] for c in c1)  # unordered subsets, written sorted
    assert c1 == dtt.sample_contexts(5, 2, 5, seed=0, key="value")  # deterministic
    others = {tuple(dtt.sample_contexts(5, 2, 5, seed=s, key=k)) for s in range(3) for k in ("a", "b", "c")}
    assert len(others) > 1  # depends on seed / value
    # fewer subsets than prompts: every subset once
    assert sorted(dtt.sample_contexts(3, 2, 5, 0, "v")) == [(0, 1), (0, 2), (1, 2)]
    assert dtt.sample_contexts(1, 2, 5, 0, "v") == [(0,)]
    assert dtt.sample_contexts(0, 2, 5, 0, "v") == []
    big = dtt.sample_contexts(500, 2, 5, 0, "v")
    assert len(set(big)) == 5


def test_majority_vote_ties_first_seen():
    assert dtt.majority_vote(["a", "b", "b", "a", "c"]) == ("a", 0.4, {"a": 2, "b": 2, "c": 1})
    w, share, _ = dtt.majority_vote(["x", "y", "y"])
    assert (w, share) == ("y", 2 / 3)


# ---- join over the whole column --------------------------------------------------------------------------------
def test_nearest_over_whole_column_and_ties():
    targets = ["zzzz", "abcd", "abce", "abcf"]
    res = dtt.nearest_targets(["abcx", "zzzy"], targets, k=3, chunk=1)
    assert res[0] == [(1, 1), (2, 1), (3, 1)]  # ties in column order
    assert res[1][0] == (0, 1)


def _fixed_generate(monkeypatch, mapping):
    """Replace the model's generation with a lookup on the query part of the prompt."""
    seen = {}

    def fake(model, prompts, **kw):
        seen["prompts"] = list(prompts)
        outs = [mapping(p.split(dtt.EOE)[-1][: -len(dtt.TR)]) for p in prompts]
        return outs, {"n_prompts": len(prompts), "n_input_truncated": 0, "n_hit_max_length": 0}

    monkeypatch.setattr(dtt, "generate", fake)
    monkeypatch.setattr(dtt, "load_model", lambda *a, **k: object())
    return seen


def test_join_whole_column_scores_and_cutoff(monkeypatch):
    seen = _fixed_generate(monkeypatch, lambda q: {"s1": "apple", "s2": "qqqqqqqq"}[q])
    source, target = ["s1", "s2"], ["banana", "apples", "apple pie", "zz"]
    ex = [("e1", "f1"), ("e2", "f2"), ("e3", "f3")]
    m = DTTMatcher(cfg(None, candidates=2))
    res = m.match(source, target, examples=ex)
    assert len(seen["prompts"]) == 2 * 3  # 3 distinct subsets of a 3-pool, per source
    top = {x.source: x for x in res.matches if x.evidence["rank"] == 0}
    assert top["s1"].target == "apples" and top["s1"].selected
    assert math.isclose(top["s1"].score, 1 - 1 / 6)
    assert top["s1"].evidence["vote_share"] == 1.0 and len(top["s1"].evidence["outputs"]) == 3
    assert len([x for x in res.matches if x.source == "s1"]) == 2
    assert sum(x.selected for x in res.matches) == 2  # DTT always outputs a match by default
    # cutoff: s2's prediction is far from everything -> not selected
    res2 = DTTMatcher(cfg(None, cutoff=0.5)).match(source, target, examples=ex)
    sel = {x.source for x in res2.matches if x.selected}
    assert sel == {"s1"}


def test_vote_share_score(monkeypatch):
    calls = iter(range(10 ** 6))
    _fixed_generate(monkeypatch, lambda q: "apples" if next(calls) % 3 else "zz")
    ex = [("e1", "f1"), ("e2", "f2"), ("e3", "f3")]
    res = DTTMatcher(cfg(None, score_vote_share=True, candidates=1)).match(["s1"], ["apples", "zz"], examples=ex)
    (mt,) = res.matches
    assert mt.target == "apples" and math.isclose(mt.score, 2 / 3)


def test_no_examples_fallback(monkeypatch):
    _fixed_generate(monkeypatch, lambda q: "unused")
    res = DTTMatcher(cfg(None)).match(["apple"], ["apples", "zz"], examples=[])
    (top,) = [x for x in res.matches if x.selected]
    assert top.target == "apples" and top.evidence["fallback"] == "no_examples"
    assert any("no example pairs" in w for w in res.meta["warnings"])


# ---- the real (tiny, random) model, batching -------------------------------------------------------------------
def test_generate_batching_order_independent(tiny_model_path):
    model = dtt.load_model(tiny_model_path, "cpu")
    prompts = [dtt.serialize([("a", "b"), ("cc", "dd")], q) for q in ["x", "yyyy yyyy", "zz", "a much longer value"]]
    outs_b, st = dtt.generate(model, prompts, device="cpu", batch_size=3)
    assert st["n_batches"] == 2 and st["n_prompts"] == 4
    outs_1, _ = dtt.generate(model, prompts, device="cpu", batch_size=1)
    assert outs_b == outs_1  # padding/sorting does not change greedy outputs or their order
    assert all(isinstance(o, str) for o in outs_b)
    # max_length 50 means at most 49 generated bytes
    assert all(len(o.encode("utf-8")) <= 49 for o in outs_b)


def test_input_truncated_from_left(tiny_model_path):
    model = dtt.load_model(tiny_model_path, "cpu")
    _, st = dtt.generate(model, ["x" * 600 + dtt.TR], device="cpu", max_input_length=500)
    assert st["n_input_truncated"] == 1 and st["max_input_tokens"] == 500


def test_end_to_end_given_examples(tiny_model_path):
    source = ["Apple Inc", "Banana Co", "Cherry Ltd"]
    target = ["apple", "banana", "cherry", "durian"]
    ex = [("Apple Inc", "apple"), ("Banana Co", "banana"), ("Cherry Ltd", "cherry")]
    res = DTTMatcher(cfg(tiny_model_path, candidates=3)).match(source, target, examples=ex)
    assert res.meta["examples_source_used"] == "given"
    assert res.meta["generation"]["n_prompts"] == 3 * 3
    assert len(res.selected) == 3 and {m.source for m in res.selected} == set(source)
    assert all(m.target in target for m in res.matches)
    assert all(0.0 <= m.score <= 1.0 for m in res.matches)
    import json

    json.dumps(res.meta)  # JSON-serializable
    with pytest.raises(ValueError):
        DTTMatcher(cfg(tiny_model_path)).match(source, target)  # "given" without examples


# ---- LLM-chosen examples ---------------------------------------------------------------------------------------
class LogprobFakeLLM(FakeLLM):
    """FakeLLM plus logprobs: answers ``letter_for(request)`` with probability ``prob_for(request)``."""

    def __init__(self, letter_for, prob_for):
        super().__init__(lambda req: letter_for(req))
        self.prob_for = prob_for

    def _call(self, req):
        r = super()._call(req)
        lp = math.log(self.prob_for(req))
        r.logprobs = [{"token": r.text, "logprob": lp, "top": {r.text: lp, " " + r.text: math.log(0.01)}}]
        return r


def _value(req):
    return req["messages"][0]["content"].split("Value: ")[1].split("\n")[0]


def test_parse_letter_and_probability():
    v = dtt_examples.letters(5)
    assert v == list("ABCDEF")
    assert dtt_examples.parse_letter("B", v) == "B"
    assert dtt_examples.parse_letter(" c.", v) == "C"
    assert dtt_examples.parse_letter("Answer: D", v) == "D"
    assert dtt_examples.parse_letter("no idea", v) is None
    lp = [{"token": "A", "logprob": math.log(0.5), "top": {"A": math.log(0.5), " A": math.log(0.2)}}]
    assert math.isclose(dtt_examples.letter_probability(lp, "A"), 0.7)
    assert dtt_examples.letter_probability(None, "A") is None


def test_prompt_wording():
    p = dtt_examples.build_prompt("Paris FR", ["paris", "rome"], "City")
    assert p == ("Which option is the same City as the value below, possibly written differently? If none is, "
                 "answer C.\nValue: Paris FR\nA. paris\nB. rome\nC. none of these\nAnswer with the letter only.")


def test_llm_examples_ranked_by_confidence(monkeypatch):
    _fixed_generate(monkeypatch, lambda q: q.lower())
    source = [f"Item {i}" for i in range(12)]
    target = [f"item {i}" for i in range(12)] + ["other"]
    # values with an even number -> "A" (nearest candidate) with confidence rising with the number; odd -> none
    def letter(req):
        n = int(_value(req).split()[-1])
        return "A" if n % 2 == 0 else "F"

    def prob(req):
        return 0.5 + int(_value(req).split()[-1]) / 100

    llm = LogprobFakeLLM(letter, prob)
    m = DTTMatcher(DTTMatcher.Config(device="cpu", example_sample_size=10, n_examples=3, seed=1), llm=llm)
    res = m.match(source, target, context={"entity_type": "Item"})
    info = res.meta["example_selection"]
    assert res.meta["examples_source_used"] == "llm"
    assert info["n_asked"] == 10 and len(llm.requests) == 10
    assert all(r["temperature"] == 0.0 and r["logprobs"] for r in llm.requests)
    confs = [c["confidence"] for c in info["chosen"]]
    assert len(confs) == 3 and confs == sorted(confs, reverse=True)
    for c in info["chosen"]:
        n = int(c["source"].split()[-1])
        assert n % 2 == 0 and math.isclose(c["confidence"], 0.5 + n / 100 + 0.01)
    assert res.meta["examples"] == [[c["source"], c["target"]] for c in info["chosen"]]
    assert res.meta["llm"]["calls"] == 10
    # nothing removed from scoring: every source has a selected match
    assert {x.source for x in res.selected} == set(source)


def test_given_examples_override_llm(monkeypatch):
    _fixed_generate(monkeypatch, lambda q: q)
    llm = LogprobFakeLLM(lambda r: "A", lambda r: 0.9)
    m = DTTMatcher(DTTMatcher.Config(device="cpu"), llm=llm)
    res = m.match(["a"], ["a", "b"], examples=[("x", "y"), ("z", "w")])
    assert res.meta["examples_source_used"] == "given" and llm.requests == []


def test_registry_builds_cheaply():
    from semjoin import registry

    m = registry.build("dtt", {"batch_size": "512", "cutoff": "0.3", "examples_source": "given"})
    assert isinstance(m, DTTMatcher) and m.config.batch_size == 512 and m.config.cutoff == 0.3
    assert m.llm is None
