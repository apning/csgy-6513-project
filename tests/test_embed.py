"""Embedding nearest neighbour (semjoin.methods.embed): texts sent to the model, sampling, matching, cutoff evidence,
and the padding/pooling of the encoder (with a fake model, so no download)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from semjoin.methods import embed as E
from semjoin.methods.embed import EmbedNNMatcher


def trigram_encoder(texts):
    """Bag of character trigrams of the text after its last 'Value: ' / 'Query:' marker, hashed to 256 dims."""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        v = t.rsplit("Value: ", 1)[-1].rsplit("Query:", 1)[-1].lower()
        for j in range(max(1, len(v) - 2)):
            out[i, hash(v[j:j + 3]) % 256] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_query_format_matches_model_card():
    assert E.query_text("Do X", "Andromeda") == "Instruct: Do X\nQuery:Andromeda"


def test_no_context_texts():
    s, t, samp = E.build_texts(["a1", "b2"], ["A1", "B2"], context=False, instruction="I", entity_type="Galaxy",
                               n_own=10, n_other=10, seed=0, task_key="T")
    assert s == ["Instruct: I\nQuery:a1", "Instruct: I\nQuery:b2"]
    assert t == ["A1", "B2"] and samp == {}


def test_context_texts_both_sides_and_self_excluded():
    src = [f"s{i}" for i in range(30)]
    tgt = [f"t{i}" for i in range(40)]
    s, t, samp = E.build_texts(src, tgt, context=True, instruction="I", entity_type="Galaxy", n_own=3, n_other=2,
                               seed=0, task_key="T")
    ss, ts = samp["source_samples"], samp["target_samples"]
    assert len(ss) == 4 and len(ts) == 4  # max(n_own, n_other) + 1
    # a source value: instruction, entity type, 3 of its own column (never itself), 2 of the target column, value last
    i = src.index(ss[0])
    lines = s[i].split("\n")
    assert lines[0] == "Instruct: I" and lines[1] == "Query:Entity type: Galaxy"
    own = lines[2].removeprefix("Other values in this column: ").split("; ")
    assert own == [v for v in ss if v != src[i]][:3] and src[i] not in own
    assert lines[3] == "Values in the column it is matched with: " + "; ".join(ts[:2])
    assert lines[4] == f"Value: {src[i]}"
    # a target value: no instruction, the same layout with the columns swapped
    j = tgt.index(ts[1])
    assert t[j] == ("Entity type: Galaxy\nOther values in this column: " + "; ".join([v for v in ts if v != tgt[j]][:3])
                    + "\nValues in the column it is matched with: " + "; ".join(ss[:2]) + f"\nValue: {tgt[j]}")
    # every value of a column shares the same samples (apart from leaving itself out)
    assert all("Values in the column it is matched with: " + "; ".join(ts[:2]) in x for x in s)


def test_samples_are_deterministic_and_small_columns_work():
    v = [f"v{i}" for i in range(100)]
    assert E.column_samples(v, 10, 0, "k") == E.column_samples(v, 10, 0, "k")
    assert E.column_samples(v, 10, 0, "k") != E.column_samples(v, 10, 1, "k")
    assert sorted(E.column_samples(["x", "y"], 10, 0, "k")) == ["x", "y"]
    body = E.context_body("x", None, ["x", "y"], [], 10, 10)
    assert body == "Other values in this column: y\nValue: x"


def test_match_selects_nearest_and_keeps_k_candidates():
    src = ["Andromeda Galaxy (M31)", "Large Magelanic Cloud", "Triangulum galaxy"]
    tgt = ["Andromeda Galaxy", "Large Magellanic Cloud", "Triangulum Galaxy", "Whirlpool Galaxy", "Sombrero Galaxy",
           "Pinwheel Galaxy", "Cartwheel Galaxy"]
    for ctx in (False, True):
        m = EmbedNNMatcher(EmbedNNMatcher.Config(context=ctx, k=3), encoder=trigram_encoder)
        res = m.match(src, tgt, context={"task": "Galaxy", "entity_type": "Galaxy"})
        sel = {(x.source, x.target) for x in res.selected}
        assert sel == {(src[0], tgt[0]), (src[1], tgt[1]), (src[2], tgt[2])}
        assert len(res.matches) == 9
        for s in src:
            c = [x for x in res.matches if x.source == s]
            assert [x.evidence["rank"] for x in c] == [0, 1, 2]
            assert c[0].score >= c[1].score >= c[2].score
            assert c[0].evidence["margin"] == pytest.approx(c[0].score - c[1].score)
            assert len(c[0].evidence["nbr_dists"]) == 6 and c[0].evidence["nbr_dists"] == sorted(c[0].evidence["nbr_dists"])
        assert res.meta["context"] is ctx and res.meta["example_source_text"].startswith("Instruct: ")


def test_nearest_and_estimated_precision_on_known_vectors():
    T = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)  # unit vectors
    S = np.array([[0.995, 0.0998]], dtype=np.float32)
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    tops, nbrs, full = E.nearest(S, T, k=2, n_nbr=1)
    assert [j for j, _ in tops[0]] == [0, 1]
    assert nbrs[0] == pytest.approx([0.2], abs=1e-6)  # evidence: the n_nbr closest only
    assert list(full[0]) == pytest.approx([0.2, 1.0], abs=1e-6)  # all other targets, sorted
    d = 1 - tops[0][0][1]  # ~0.005: no other target within 0.01
    assert E.est_precision(d, full[0]) == 1.0
    assert E.est_precision(0.1001, full[0]) == 0.5   # target 1 within 0.2
    assert E.est_precision(0.6, full[0]) == pytest.approx(1 / 3)


class _FakeTok:
    """Characters as token ids (+10); appends <|endoftext|> (id 1); pad id 1."""
    pad_token_id = 1

    def convert_tokens_to_ids(self, t):
        assert t == "<|endoftext|>"
        return 1

    def __call__(self, texts, add_special_tokens=True):
        return {"input_ids": [[ord(ch) + 10 for ch in t] + [1] for t in texts]}


class _FakeCausalModel:
    """Hidden state at position p = sum of (masked) token embeddings up to p: the last position sees the whole text, so
    the result must not depend on what else is in the batch (left padding done right)."""

    def __init__(self):
        rng = np.random.default_rng(0)
        import torch
        self.emb = torch.tensor(rng.normal(size=(400, 8)), dtype=torch.float32)

    def __call__(self, input_ids, attention_mask):
        x = self.emb[input_ids] * attention_mask[..., None]
        return SimpleNamespace(last_hidden_state=x.cumsum(dim=1))


def test_encoder_left_padding_and_last_token_pooling():
    pytest.importorskip("torch")
    tok, mdl = _FakeTok(), _FakeCausalModel()
    texts = ["a", "a much longer text", "mid size"]
    kw = dict(device="cpu", max_length=100, max_batch_size=512)
    together, st = E.encode(tok, mdl, texts, max_batch_tokens=10_000, **kw)
    alone = np.vstack([E.encode(tok, mdl, [t], max_batch_tokens=10_000, **kw)[0] for t in texts])
    small_batches, st2 = E.encode(tok, mdl, texts, max_batch_tokens=20, **kw)
    assert np.allclose(together, alone, atol=1e-5) and np.allclose(small_batches, alone, atol=1e-5)
    assert np.allclose(np.linalg.norm(together, axis=1), 1.0, atol=1e-5)
    assert st["input_tokens"] == sum(len(t) + 1 for t in texts) and st["n_batches"] == 1 and st2["n_batches"] > 1
    with pytest.raises(ValueError, match="never cut"):
        E.encode(tok, mdl, texts, max_batch_tokens=10_000, device="cpu", max_length=5, max_batch_size=512)


def test_registry_presets():
    from semjoin.registry import build

    m = build("qwen3emb_4b_ctx")
    assert m.config.model == "Qwen/Qwen3-Embedding-4B" and m.config.context is True
    assert build("qwen3emb_0.6b").config.model == "Qwen/Qwen3-Embedding-0.6B"
    assert not math.isnan(m.config.seed)


def test_runs_through_the_runner_and_scores(tmp_path):
    import json

    from semjoin import registry, runner

    class FakeEmbed(EmbedNNMatcher):
        def __init__(self, config=None):
            super().__init__(config, encoder=trigram_encoder)

    registry.register("embed_fake_test", FakeEmbed, {"context": True})
    runner.run("embed_fake_test", "small", str(tmp_path), run_name="e", workers=2, log=lambda *_: None)
    summ = runner.summarize(str(tmp_path / "e"))
    for name in ("Galaxy", "TennisTournament", "RugbyLeague"):
        rec = json.load(open(tmp_path / "e" / name / "run.json"))
        assert rec["status"] == "ok", rec
        assert summ["per_task"][name]["has_scores"]
    assert summ["n_failed"] == 0 and 0 < summ["aggregate"]["selected"]["macro_f1"] <= 1


def _autofj_reference(dists, nbrs, target=0.9):
    """AutoFJ's own greedy algorithm (autofj 0.0.6) on the same distances: one join function, the nearest target per
    source (LR), and each nearest target's neighbour distances (LL, without self pairs)."""
    import pandas as pd
    from autofj.optimizer.autofj_single_column_greedy_algorithm import AutoFJGreedyAlgorithm

    lr = pd.DataFrame({"autofj_id_l": [1000 + r for r in range(len(dists))], "autofj_id_r": list(range(len(dists))),
                       "distance": dists})
    rows = [(5000 + 100 * r + i, 1000 + r, x) for r, nb in enumerate(nbrs) for i, x in enumerate(nb)]
    ll = pd.DataFrame(rows, columns=["autofj_id_l", "autofj_id_r", "distance"]).sort_values("autofj_id_r")
    alg = AutoFJGreedyAlgorithm({"jf": ll}, {"jf": lr}, target, list(np.linspace(0, 1, 50)), n_jobs=1)
    joins, _ = alg.run()
    return {r for _, r in (joins or [])}


@pytest.mark.parametrize("seed", range(16))
def test_autofj_rule_matches_autofj_code(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 60))
    dists = rng.uniform(0.02, 0.6 if seed < 8 else 0.3, n).round(4).tolist()
    # targets in crowded regions have close neighbours; others are isolated (seeds 8+: mostly isolated, so most
    # sources get selected)
    if seed < 8:
        nbrs = [sorted((rng.uniform(0.0, 1.2, 10) * rng.choice([0.2, 1.0, 3.0])).round(4).tolist()) for _ in range(n)]
    else:  # nearest neighbour of a target at least 0.05-0.7 away
        nbrs = [sorted(rng.uniform(rng.choice([0.05, 0.3, 0.5, 0.7]), 1.5, 10).round(4).tolist()) for _ in range(n)]
    ours, info = E.autofj_select(dists, nbrs, target=0.9)
    assert ours == _autofj_reference(dists, nbrs, 0.9)
    assert info["n_selected"] == len(ours)


def test_ratio_and_autofj_rules_in_the_matcher():
    src = ["Andromeda Galaxy (M31)", "Large Magelanic Cloud", "Triangulum galaxy", "zzzz qqqq"]
    tgt = ["Andromeda Galaxy", "Large Magellanic Cloud", "Triangulum Galaxy", "Whirlpool Galaxy", "Sombrero Galaxy"]
    ctx = {"task": "Galaxy", "entity_type": "Galaxy"}
    r = EmbedNNMatcher(EmbedNNMatcher.Config(rule="ratio"), encoder=trigram_encoder).match(src, tgt, context=ctx)
    assert len(r.matches) == len(src)  # nearest target only
    for m in r.matches:
        assert m.score == pytest.approx(1 - m.evidence["ratio"])
        assert m.selected == (m.evidence["ratio"] <= 0.8)
    assert {m.source for m in r.selected} >= set(src[:3]) and r.meta["rule"] == "ratio"
    a = EmbedNNMatcher(EmbedNNMatcher.Config(rule="autofj", k=3), encoder=trigram_encoder).match(src, tgt, context=ctx)
    assert len(a.matches) == 12 and all(not m.selected for m in a.matches if m.evidence["rank"] > 0)
    assert "threshold" in a.meta["autofj"] and a.meta["n_selected"] == len(a.selected)
    with pytest.raises(ValueError):
        EmbedNNMatcher(EmbedNNMatcher.Config(rule="nope"))


def _fake_model_env(monkeypatch, calls):
    """Make EmbedNNMatcher use the fake tokenizer/causal model on the CPU, counting encode calls."""
    tok, mdl = _FakeTok(), _FakeCausalModel()
    monkeypatch.setattr(E, "pick_device", lambda d="auto": "cpu")
    loaded = []

    def fake_load(model, device, dtype):  # like load_model: the load is paid once per process
        first = not loaded
        loaded.append(model)
        return tok, mdl, 1000, 0.5 if first else 0.0, 0.5
    monkeypatch.setattr(E, "load_model", fake_load)
    real = E.encode

    def counting(*a, **k):
        calls.append(len(a[2]))
        return real(*a, **k)
    monkeypatch.setattr(E, "encode", counting)
    E.cache_clear()


def test_rules_reuse_embeddings_within_a_process(monkeypatch):
    pytest.importorskip("torch")
    calls = []
    _fake_model_env(monkeypatch, calls)
    src, tgt = ["alpha one", "beta two", "gamma"], ["alpha 1", "beta 2", "gamma ray", "delta"]
    ctx = {"task": "T", "entity_type": "Thing"}
    first = EmbedNNMatcher(EmbedNNMatcher.Config(rule="top1")).match(src, tgt, context=ctx)
    assert len(calls) == 2 and "embeddings_reused" not in first.meta["cost"]
    second = EmbedNNMatcher(EmbedNNMatcher.Config(rule="ratio")).match(src, tgt, context=ctx)
    assert len(calls) == 2  # nothing encoded again
    c = second.meta["cost"]
    assert c["embeddings_reused"] and c["reused_from"]["rule"] == "top1"
    assert c["reused_encode_seconds"] == first.meta["cost"]["local_model_seconds"]
    assert c["local_model_load_seconds"] == 0.0 and c["model_first_load_seconds"] == 0.5
    # the autofj rule reuses them too, and encodes only the sources once more, in reference form
    third = EmbedNNMatcher(EmbedNNMatcher.Config(rule="autofj")).match(src, tgt, context=ctx)
    assert calls[2:] == [len(src)]
    c3 = third.meta["cost"]
    assert c3["embeddings_reused"] and c3["autofj_source_as_reference_tokens"] > 0
    assert c3["local_model_input_tokens"] == first.meta["cost"]["local_model_input_tokens"] + c3["autofj_source_as_reference_tokens"]
    assert c3["local_model_flops"] == 2 * 1000 * c3["local_model_input_tokens"]
    assert [(m.source, m.target) for m in third.matches] == [(m.source, m.target) for m in first.matches]
    calls[:] = calls[:2]
    second = third
    assert c["local_model_flops"] == first.meta["cost"]["local_model_flops"]
    assert [(m.source, m.target, m.score) for m in second.matches if m.evidence["rank"] == 0] == \
        [(m.source, m.target, m.score) for m in first.matches if m.evidence["rank"] == 0]
    # other texts (the context variant) are encoded, not reused
    EmbedNNMatcher(EmbedNNMatcher.Config(rule="top1", context=True)).match(src, tgt, context=ctx)
    assert len(calls) == 4
    E.cache_clear()


def test_out_of_memory_splits_the_batch_and_gives_the_same_embeddings():
    torch = pytest.importorskip("torch")
    tok = _FakeTok()

    class SmallGPU(_FakeCausalModel):
        def __call__(self, input_ids, attention_mask):
            if input_ids.shape[0] > 2:
                raise getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)("fake")
            return super().__call__(input_ids, attention_mask)

    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    kw = dict(device="cpu", max_length=100, max_batch_tokens=10_000, max_batch_size=512)
    big, _ = E.encode(tok, _FakeCausalModel(), texts, **kw)
    small, st = E.encode(tok, SmallGPU(), texts, **kw)
    assert np.allclose(big, small, atol=1e-5) and st["oom_splits"] >= 1


def test_standalone_cost_adds_reused_gpu_time_back():
    from semjoin import cost

    gpu = {"device": "cuda:0", "local_model_flops": 1e15, "local_model_load_seconds": 0.0,
           "model_first_load_seconds": 360.0}
    tc = {"A": {"cold": True, "method": {**gpu, "embeddings_reused": True, "reused_encode_seconds": 1800.0}},
          "B": {"cold": True, "method": {**gpu, "embeddings_reused": True, "reused_encode_seconds": 1800.0}}}
    agg = cost.aggregate(tc, [], n_tasks=2)
    # both tasks' encoding, plus ONE model load (no task of this run loaded the model)
    assert agg["reused_gpu_seconds"] == 3960.0 and agg["reused_other_seconds"] is None and agg["all_cold"] is False
    agg["sessions"] = {"gpu_hours_allocated": 0.5, "gpu_models": ["NVIDIA B200"]}
    _, tot = cost.estimates(tc, agg)
    assert tot["gpu_hours"] == 0.5 and tot["gpu_hours_standalone"] == pytest.approx(0.5 + 1.1)
    assert tot["usd_compute_standalone"] == pytest.approx(tot["usd_compute"] + 1.1 * 6.70)
    # a run that loaded the model itself (some task has a load) gets no load added; nothing reused: nothing added
    loaded = {"A": {"cold": True, "method": {**gpu, "local_model_load_seconds": 360.0}},
              "B": {"cold": True, "method": dict(gpu)}}
    assert cost.aggregate(loaded, [], n_tasks=2)["reused_gpu_seconds"] is None
    agg2 = cost.aggregate({"A": {"cold": True, "method": {}}}, [], n_tasks=1)
    assert agg2["reused_gpu_seconds"] is None and agg2["all_cold"] is True
    # work done on the CPU or Apple's MPS is never counted as GPU-hours
    cpu = {"A": {"cold": True, "method": {"device": "mps", "embeddings_reused": True, "reused_encode_seconds": 60.0}}}
    a3 = cost.aggregate(cpu, [], n_tasks=1)
    assert a3["reused_gpu_seconds"] is None and a3["reused_other_seconds"] == 60.0
    a3["sessions"] = {"gpu_hours_allocated": 0.0, "gpu_models": []}
    _, t3 = cost.estimates(cpu, a3)
    assert t3["gpu_hours_standalone"] is None and any("CPU/MPS" in w for w in t3["warnings"])


def test_cli_runs_several_methods_in_one_process(tmp_path):
    from semjoin import cli

    assert cli.main(["run", "--method", "exact_norm", "--method", "fuzzy_nn", "--tasks", "Galaxy",
                     "--out", str(tmp_path)]) == 0
    assert (tmp_path / "exact_norm" / "Galaxy" / "run.json").exists()
    assert (tmp_path / "fuzzy_nn" / "Galaxy" / "run.json").exists()
    assert cli.main(["run", "--method", "exact_norm", "--method", "fuzzy_nn", "--run-name", "x",
                     "--tasks", "Galaxy", "--out", str(tmp_path)]) == 2


def test_reuse_through_the_runner_and_summary(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from semjoin import registry, runner

    calls = []
    _fake_model_env(monkeypatch, calls)
    registry.register("emb_fake_top1", EmbedNNMatcher, {"rule": "top1"})
    registry.register("emb_fake_ratio", EmbedNNMatcher, {"rule": "ratio"})
    runner.run("emb_fake_top1", "Galaxy", str(tmp_path), log=lambda *_: None)
    n = len(calls)
    runner.run("emb_fake_ratio", "Galaxy", str(tmp_path), log=lambda *_: None)
    assert len(calls) == n  # the second run encoded nothing
    s1, s2 = runner.summarize(str(tmp_path / "emb_fake_top1")), runner.summarize(str(tmp_path / "emb_fake_ratio"))
    assert s1["cost"]["all_cold"] is True and s2["cost"]["all_cold"] is False
    # on the CPU the reused work is recorded, but never as GPU-hours
    assert s2["cost"]["reused_other_seconds"] > 0 and s2["cost"]["reused_gpu_seconds"] is None
    assert s2["cost"]["estimates"]["gpu_hours_standalone"] is None
    import json
    rec = json.load(open(tmp_path / "emb_fake_ratio" / "Galaxy" / "run.json"))
    assert rec["cost"]["cold"] is False  # the task record too, not only the run's summary
    E.cache_clear()


def test_empty_columns_give_an_empty_result():
    m = EmbedNNMatcher(encoder=trigram_encoder)
    for src, tgt in (([], ["a"]), (["a"], []), ([], [])):
        r = m.match(src, tgt, context={"task": "T"})
        assert r.matches == [] and r.meta["warnings"]


def test_ratio_does_not_apply_with_one_target():
    r = EmbedNNMatcher(EmbedNNMatcher.Config(rule="ratio"), encoder=trigram_encoder).match(
        ["alpha", "beta"], ["alpha"], context={"task": "T"})
    assert [m.selected for m in r.matches] == [False, False] and all(m.score == 0.0 for m in r.matches)
    assert all(m.evidence["ratio"] is None for m in r.matches)


def test_autofj_counts_every_target_not_only_the_shown_neighbours():
    """A matched target with 30 other targets within 2*th: AutoFJ's estimate is 1/31, not capped at 1/(1 + n_nbr)."""
    nb = [0.01 * (i + 1) for i in range(30)] + [0.9] * 5
    assert E.est_precision(0.2, nb) == pytest.approx(1 / 31)
    # through the matcher: a dense target column where the evidence shows only n_nbr=2 neighbours
    T = np.eye(40, dtype=np.float32)[:, :40]
    T[:, 0] = 1.0  # every target close to every other
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    tops, shown, full = E.nearest(T[:1], T, k=2, n_nbr=2)
    assert len(shown[0]) == 2 and len(full[0]) == 39


def test_cli_rejects_a_bad_method_before_running_any(tmp_path):
    from semjoin import cli

    assert cli.main(["run", "--method", "exact_norm", "--method", "no_such_method", "--tasks", "Galaxy",
                     "--out", str(tmp_path)]) == 2
    assert not (tmp_path / "exact_norm").exists()


def test_source_as_reference_texts_match_the_reference_layout():
    src = [f"s{i}" for i in range(30)]
    tgt = [f"t{i}" for i in range(40)]
    kw = dict(entity_type="Galaxy", n_own=3, n_other=2)
    s_t, t_t, samp = E.build_texts(src, tgt, context=True, instruction="I", seed=0, task_key="T", **kw)
    ref = E.source_as_reference_texts(src, context=True, samples=samp, **kw)
    # same prefix as a reference value not among the samples: only the value differs
    t_plain = next(x for x, v in zip(t_t, tgt) if v not in samp["target_samples"])
    assert ref[5].rsplit("\nValue: ", 1)[0] == t_plain.rsplit("\nValue: ", 1)[0]
    assert ref[5].endswith(f"Value: {src[5]}") and not ref[5].startswith("Instruct")
    assert E.source_as_reference_texts(src, context=False, samples={}, **kw) == src


def test_autofj_rule_uses_reference_form_distances():
    """An encoder that, like Qwen3-Embedding, pushes every query (instruction) far from every document: the AutoFJ
    rule must still select the clear matches, because it measures sources in reference form."""
    def asym(texts):
        base = trigram_encoder(texts)
        out = np.hstack([base, np.array([[3.0 if t.startswith("Instruct") else 0.0] for t in texts], dtype=np.float32)])
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    tgt = ["Andromeda Galaxy", "Large Magellanic Cloud", "Triangulum Galaxy", "Whirlpool Galaxy", "Sombrero Galaxy",
           "Pinwheel Galaxy", "Cartwheel Galaxy", "Black Eye Galaxy", "Sunflower Galaxy", "Tadpole Galaxy"]
    src = ["Andromeda Galaxy (M31)", "Large Magelanic Cloud", "Triangulum galaxy", "Whirlpool galaxy",
           "Sombrero Galaxy (M104)", "Pinwheel galaxy", "Cartwheel galaxy", "Black-Eye Galaxy"]
    r = EmbedNNMatcher(EmbedNNMatcher.Config(rule="autofj"), encoder=asym).match(src, tgt, context={"task": "G"})
    sel = {(m.source, m.target) for m in r.selected}
    assert len(sel) >= 6 and all(s.lower()[:5] == t.lower()[:5] for s, t in sel)
    top = [m for m in r.matches if m.evidence["rank"] == 0]
    assert all(m.evidence["ref_form_distance"] < 1 - m.evidence["cosine"] for m in top)  # the query offset is gone
    # contrast: the same rule on the query-form distances (the canary's failure) selects fewer
    S, T = asym([E.query_text(E.INSTRUCTION, x) for x in src]), asym(tgt)
    tops, _, full = E.nearest(S, T, 2, 10)
    old, _ = E.autofj_select([1 - c[0][1] for c in tops], full)
    assert len(old) < len(sel)


def test_entity_type_only_texts_on_both_sides():
    src, tgt = ["Andromeda (M31)", "LMC"], ["Andromeda Galaxy", "Large Magellanic Cloud", "Triangulum Galaxy"]
    seen = []

    def enc(texts):
        seen.append(list(texts))
        return trigram_encoder(texts)

    for rule in ("top1", "autofj"):
        seen.clear()
        EmbedNNMatcher(EmbedNNMatcher.Config(entity_type_only=True, rule=rule), encoder=enc).match(
            src, tgt, context={"task": "G", "entity_type": "Galaxy"})
        assert seen[0][0] == f"Instruct: {E.INSTRUCTION}\nQuery:Entity type: Galaxy\nValue: Andromeda (M31)"
        assert seen[1] == [f"Entity type: Galaxy\nValue: {t}" for t in tgt]
        if rule == "autofj":  # the sources in reference form: same layout as the targets
            assert seen[2] == [f"Entity type: Galaxy\nValue: {x}" for x in src]
    from semjoin.registry import build
    c = build("qwen3emb_8b_ent_autofj").config
    assert c.entity_type_only and not c.context and c.rule == "autofj" and c.model == "Qwen/Qwen3-Embedding-8B"
