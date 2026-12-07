"""Re-ranking (semjoin.methods.rerank): candidates from an embedding run, the Qwen3-Reranker input format and score,
and the LLM's multiple-choice prompt and answers. No model downloads: fake models and FakeLLM."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from semjoin.methods import embed as E
from semjoin.methods import rerank as R
from semjoin.methods.embed import EmbedNNMatcher

from test_embed import trigram_encoder

TASK = "Galaxy"


@pytest.fixture
def cand_run(tmp_path, monkeypatch):
    """An embedding run (trigram encoder, context, k=5) on Galaxy, as the candidate source."""
    from semjoin import registry, runner

    class FakeEmbed(EmbedNNMatcher):
        def __init__(self, config=None):
            super().__init__(config, encoder=trigram_encoder)

    registry.register("emb_cands_test", FakeEmbed, {"context": True, "k": 5})
    runner.run("emb_cands_test", TASK, str(tmp_path / "res"), run_name="cands", log=lambda *_: None)
    monkeypatch.setenv("SEMJOIN_RESULTS", str(tmp_path / "res"))
    return tmp_path / "res" / "cands"


def _task():
    from semjoin.data.autofj_bench import load_task
    return load_task(TASK)


def test_candidates_come_from_the_embedding_run_in_rank_order(cand_run):
    t = _task()
    c, info = R.load_candidates(str(cand_run), TASK, t.source, 3)
    rows = [json.loads(x) for x in open(cand_run / TASK / "matches.jsonl")]
    s = t.source[0]
    want = [m["target"] for m in sorted((m for m in rows if m["source"] == s), key=lambda m: m["evidence"]["rank"])][:3]
    assert c[s] == want and info["k_available"] == 5 and info["fingerprint"]
    assert R.candidates_dir("cands") == str(cand_run)  # relative to $SEMJOIN_RESULTS
    with pytest.raises(ValueError, match="fewer than k=20"):
        R._check_k(info, 20, len(t.target))
    with pytest.raises(FileNotFoundError):
        R.load_candidates(str(cand_run), "Country", ["x"], 3)


# ---- Qwen3-Reranker -------------------------------------------------------------------------------------------
def test_reranker_content_matches_the_model_card():
    assert R.rerank_content("I", "q", "d") == "<Instruct>: I\n<Query>: q\n<Document>: d"
    assert R.RERANK_PREFIX == ('<|im_start|>system\nJudge whether the Document meets the requirements based on the '
                               'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
                               '<|im_end|>\n<|im_start|>user\n')
    assert R.RERANK_SUFFIX == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_reranker_selects_the_best_candidate_above_threshold(cand_run):
    t = _task()
    seen = []

    def scorer(contents):  # P(yes) high only for the candidate sharing the source's first word
        seen.extend(contents)
        out = []
        for x in contents:
            q = x.split("\n<Query>: ")[1].split("\n<Document>: ")[0].rsplit("Value: ", 1)[-1]
            d = x.rsplit("\n<Document>: ", 1)[1]
            out.append(0.9 if q.split()[0].lower() == d.split()[0].lower() else 0.1)
        return out

    m = R.Qwen3RerankMatcher(R.Qwen3RerankMatcher.Config(candidates="cands", k=3), scorer=scorer)
    r = m.match(t.source, t.target, context=t.context)
    assert len(r.matches) == 3 * len(t.source) and len(seen) == len(r.matches)
    for s in t.source:
        ms = [x for x in r.matches if x.source == s]
        sel = [x for x in ms if x.selected]
        assert len(sel) <= 1
        if sel:
            assert sel[0].score == max(x.score for x in ms) >= 0.5
        else:
            assert max(x.score for x in ms) < 0.5
    assert seen[0].startswith(f"<Instruct>: {E.INSTRUCTION}\n<Query>: {t.source[0]}\n<Document>: ")


def test_reranker_context_is_the_embedding_runs_context_block(cand_run):
    t = _task()
    seen = []
    m = R.Qwen3RerankMatcher(R.Qwen3RerankMatcher.Config(candidates="cands", k=2, context=True),
                             scorer=lambda cs: seen.extend(cs) or [0.5] * len(cs))
    m.match(t.source, t.target, context=t.context)
    src_texts, _, _ = E.build_texts(t.source, t.target, context=True, instruction="I", entity_type=t.context["entity_type"],
                                    n_own=10, n_other=10, seed=0, task_key=TASK)
    body0 = src_texts[0].split("\nQuery:", 1)[1]  # the embedding run's source body: the same samples, same layout
    assert seen[0].startswith(f"<Instruct>: {E.INSTRUCTION}\n<Query>: {body0}\n<Document>: ")


class _CharTok:
    """Characters as ids (+10); 'no' = 1, 'yes' = 2, pad = 0."""
    pad_token_id = 0

    def convert_tokens_to_ids(self, t):
        return {"no": 1, "yes": 2, "<|endoftext|>": 0}[t]

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 300 + 10 for ch in text]

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(t) for t in texts]}


class _FakeCausalLM:
    """Hidden state = cumulative sum of token embeddings (causal); lm_head maps to 400 'vocabulary' logits."""

    def __init__(self):
        import torch
        g = torch.Generator().manual_seed(0)
        self.emb = torch.randn(400, 8, generator=g)
        self.W = torch.randn(8, 400, generator=g)
        self.model = lambda input_ids, attention_mask: SimpleNamespace(
            last_hidden_state=(self.emb[input_ids] * attention_mask[..., None]).cumsum(dim=1))
        self.lm_head = lambda h: h @ self.W


def test_reranker_ids_and_p_yes_follow_the_card(monkeypatch):
    torch = pytest.importorskip("torch")
    tok, mdl = _CharTok(), _FakeCausalLM()
    contents = ["<Instruct>: I\n<Query>: a\n<Document>: b", "<Instruct>: I\n<Query>: a longer one\n<Document>: c"]
    ids = R.rerank_ids(tok, contents, max_length=10_000)
    assert ids[0] == tok.encode(R.RERANK_PREFIX) + tok.encode(contents[0]) + tok.encode(R.RERANK_SUFFIX)
    with pytest.raises(ValueError, match="never cut"):
        R.rerank_ids(tok, contents, max_length=50)
    kw = dict(device="cpu", max_batch_size=512)
    both, st = R.p_yes(tok, mdl, ids, max_batch_tokens=10_000, **kw)
    alone = [R.p_yes(tok, mdl, [x], max_batch_tokens=10_000, **kw)[0][0] for x in ids]
    assert np.allclose(both, alone, atol=1e-5)  # left padding done right
    # the card: log_softmax over [no, yes] logits at the last position, exp of yes
    full = (mdl.emb[torch.tensor(ids[0])].sum(0) @ mdl.W)
    want = torch.log_softmax(full[[1, 2]], dim=0)[1].exp().item()
    assert both[0] == pytest.approx(want, rel=1e-5) and st["input_tokens"] == sum(map(len, ids))


# ---- the shared LLM --------------------------------------------------------------------------------------------
def test_llm_prompt_with_and_without_context():
    p = R.llm_prompt("Andromeda (M31)", ["Andromeda Galaxy", "Triangulum Galaxy"])
    assert "A. Andromeda Galaxy\nB. Triangulum Galaxy\nC. None of the candidates" in p and "Value: Andromeda (M31)" in p
    assert "same entity as the value" in p and "letter only" in p and "Other values" not in p
    assert "older or newer name, an abbreviation, or an alternative form" in p
    pc = R.llm_prompt("Andromeda (M31)", ["Andromeda Galaxy"], entity_type="Galaxy", source_samples=["NGC 34"],
                      target_samples=["NGC 1723"])
    assert "names of Galaxy entities" in pc and "same Galaxy as the value" in pc and "B. None of the candidates" in pc
    assert "Other values in the value's column: NGC 34" in pc and "Other values in the candidates' column: NGC 1723" in pc
    with pytest.raises(ValueError, match="1..25"):
        R.labels(26)
    assert R.labels(25) == (list(R.LETTERS[:25]), "Z")


@pytest.mark.parametrize("text,k,want", [("C", 5, "C"), (" B.\n", 5, "B"), ("F", 5, "F"), ("G", 5, None),
                                         ("Option C", 5, None), ("", 5, None), ("c", 5, None), ("T", 20, "T"),
                                         ("U", 20, "U")])
def test_parse_answer(text, k, want):
    assert R.parse_answer(text, k) == want


def test_label_probabilities_read_the_first_token():
    lp = [{"token": "B", "logprob": math.log(0.6), "top": {"B": math.log(0.6), "A": math.log(0.3), " C": math.log(0.05),
                                                          "The": math.log(0.01)}},
          {"token": ".", "logprob": math.log(0.9), "top": {}}]
    pr = R.label_probabilities(lp, ["A", "B", "C", "D"])
    assert pr == pytest.approx({"A": 0.3, "B": 0.6, "C": 0.05, "D": 0.0})
    assert R.label_probabilities(None, ["A"]) is None


def test_llm_rerank_scores_every_candidate_and_selects_the_greedy_letter(cand_run):
    from semjoin.llm.client import FakeLLM, LLMResponse

    t = _task()
    answers = {}

    class LogprobLLM(FakeLLM):
        def _call(self, req):
            r = super()._call(req)
            top = {R.LETTERS[i]: math.log(0.5 / 2 ** i) for i in range(4)}  # k + 1 = 4 options: A 0.5, B 0.25, ...
            top["The"] = math.log(0.01)  # a non-letter token in the top list is ignored
            return LLMResponse(r.text, r.finish_reason, r.prompt_tokens, r.completion_tokens,
                               logprobs=[{"token": r.text.strip()[:1] or "x", "logprob": math.log(0.5), "top": top}])

    def respond(req):
        p = req["messages"][0]["content"]
        s = p.split("\nValue: ", 1)[1].split("\n", 1)[0]
        a = {0: "A", 1: "D", 2: "the second one"}.get(t.source.index(s) % 3)  # k=3: D = none
        answers[s] = a
        return a

    cl = LogprobLLM(respond)
    m = R.LLMRerankMatcher(R.LLMRerankMatcher.Config(candidates="cands", k=3, context=True), client=cl)
    r = m.match(t.source, t.target, context=t.context)
    cands, _ = R.load_candidates(str(cand_run), TASK, t.source, 3)
    assert len(r.matches) == 3 * len(t.source)  # every candidate scored
    assert {(x.source, x.target) for x in r.selected} == {(s, cands[s][0]) for s in t.source if answers[s] == "A"}
    for s in t.source:
        assert [x.score for x in r.matches if x.source == s] == pytest.approx([0.5, 0.25, 0.125])
    assert r.meta["n_none"] == sum(a == "D" for a in answers.values())
    assert r.meta["n_unreadable"] == sum(a == "the second one" for a in answers.values())
    assert {x["answer"] for x in r.meta["answers"]} == set(answers.values())
    req = cl.requests[0]
    assert req["temperature"] == 0.0 and req["max_tokens"] is None and req["logprobs"] == 32
    assert "names of Galaxy entities" in req["messages"][0]["content"]
    with pytest.raises(ValueError):
        R.LLMRerankMatcher(R.LLMRerankMatcher.Config(k=30))
    with pytest.raises(ValueError, match="top_logprobs"):
        R.LLMRerankMatcher(R.LLMRerankMatcher.Config(k=20, top_logprobs=20))


def test_reranker_runs_through_the_runner(cand_run, tmp_path):
    from semjoin import registry, runner

    class FakeRerank(R.Qwen3RerankMatcher):
        def __init__(self, config=None):
            super().__init__(config, scorer=lambda cs: [0.6 + 0.001 * (len(x) % 7) for x in cs])

    registry.register("rerank_fake_test", FakeRerank, {"candidates": "cands", "k": 3})
    runner.run("rerank_fake_test", TASK, str(tmp_path / "out"), log=lambda *_: None)
    summ = runner.summarize(str(tmp_path / "out" / "rerank_fake_test"))
    assert summ["n_failed"] == 0 and summ["per_task"][TASK]["has_scores"]


def test_entity_type_only_gives_the_type_without_column_samples(cand_run):
    from semjoin.llm.client import FakeLLM

    t = _task()
    seen = []
    R.Qwen3RerankMatcher(R.Qwen3RerankMatcher.Config(candidates="cands", k=2, entity_type=True),
                         scorer=lambda cs: seen.extend(cs) or [0.5] * len(cs)).match(t.source, t.target, context=t.context)
    assert seen[0].startswith(f"<Instruct>: {E.INSTRUCTION}\n<Query>: Entity type: Galaxy\nValue: {t.source[0]}\n<Document>: ")
    assert not any("Other values" in x or "matched with" in x for x in seen)
    cl = FakeLLM(lambda req: "A")
    R.LLMRerankMatcher(R.LLMRerankMatcher.Config(candidates="cands", k=2, entity_type=True), client=cl).match(
        t.source, t.target, context=t.context)
    p = cl.requests[0]["messages"][0]["content"]
    assert "names of Galaxy entities" in p and "same Galaxy as the value" in p and "Other values" not in p
    from semjoin.registry import build
    assert build("qwen3rerank_8b_ent").config.entity_type and not build("qwen3rerank_8b_ent").config.context
    assert build("llm_rerank_ent").config.entity_type
    assert "extra" not in cl.requests[0]  # letters_only off: requests (and cache keys) as before
    cl = FakeLLM(lambda req: "A")
    R.LLMRerankMatcher(R.LLMRerankMatcher.Config(candidates="cands", k=2, entity_type=True, letters_only=True),
                       client=cl).match(t.source, t.target, context=t.context)
    assert cl.requests[0]["extra_body"]["structured_outputs"] == {"choice": ["A", "B", "C"]}  # k=2: C = none
    assert cl.requests[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}  # default kept
    assert build("llm_rerank_ent_letters").config.letters_only and build("llm_rerank_ent_letters").config.entity_type
    cl = FakeLLM(lambda req: "B")
    r = R.LLMRerankMatcher(R.LLMRerankMatcher.Config(candidates="cands", k=2, entity_type=True, letters_only=True,
                                                     prefill="<|x|> start"), client=cl).match(
        t.source, t.target, context=t.context)
    req = cl.requests[0]
    assert req["kind"] == "completion" and isinstance(req["prompt"], list)
    assert req["prompt"][-2:] == [5, 5]  # the prefill's tokens come last ("<|x|>", "start")
    assert req["max_tokens"] == 32768 - len(req["prompt"])  # no cap: the rest of the context
    assert req["extra_body"]["structured_outputs"] == {"choice": ["A", "B", "C"]}
    assert sum(m.selected for m in r.matches) == len(t.source)  # "B" read as the second candidate
    assert build("llm_rerank_ent_inkling").config.prefill == "<|message_model|><|content_text|>"
