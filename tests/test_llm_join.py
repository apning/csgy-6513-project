"""LLM join (Trummer) with a fake LLM: no server, no network."""
from __future__ import annotations

import threading
import time

import pytest

from semjoin.llm.client import FakeLLM
from semjoin.methods.llm_join import (STOP, LLMJoinError, LLMJoinMatcher, block_prompt, capped_block_size,
                                      escape_value, optimal_block_size, parse_pairs, parse_yes, tuple_prompt)

C = LLMJoinMatcher.Config


# ---- oracle fake LLM ---------------------------------------------------------------------------------------------
class Oracle:
    """Answers block prompts with exactly the gold index pairs (canonical "x,y; x,y Finished") and tuple prompts
    with Yes/No. ``decoy``: when the true answer would not fit in max_tokens, prepend a wrong pair (it lands in the
    truncated text, so it must never reach the result)."""

    def __init__(self, gold, values, decoy=False, style="canonical", delay=0.0):
        self.gold = set(gold)
        self.unesc = {escape_value(v): v for v in values}
        self.decoy = decoy
        self.style = style
        self.delay = delay
        self.in_flight = 0
        self.max_in_flight = 0
        self.lock = threading.Lock()
        self.llm = None  # set by make()
        self.decoys = 0

    def _values(self, lines, a, b):
        return [self.unesc[ln.split(": ", 1)[1]] for ln in lines[a:b]]

    def __call__(self, req):
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                time.sleep(self.delay)
            return self._answer(req)
        finally:
            with self.lock:
                self.in_flight -= 1

    def _answer(self, req):
        prompt = req["messages"][0]["content"]
        lines = prompt.split("\n")
        if prompt.startswith("Is the following true"):
            t1 = self.unesc[lines[1][len("Text 1: "):]]
            t2 = self.unesc[lines[2][len("Text 2: "):]]
            return "Yes" if (t1, t2) in self.gold else "No"
        i1, i2, ie = lines.index("Text Collection 1:"), lines.index("Text Collection 2:"), lines.index("Index pairs:")
        c1, c2 = self._values(lines, i1 + 1, i2), self._values(lines, i2 + 1, ie)
        pairs = [(x, y) for x, a in enumerate(c1, 1) for y, b in enumerate(c2, 1) if (a, b) in self.gold]
        if self.style == "newlines":
            body = "\n".join(f"({x}, {y})" for x, y in pairs)
        else:
            body = "; ".join(f"{x},{y}" for x, y in pairs)
        text = (body + " " + STOP) if body else STOP
        if self.decoy and self.llm.count_tokens(text) > req["max_tokens"]:
            wrong = next(((x, y) for x, a in enumerate(c1, 1) for y, b in enumerate(c2, 1)
                          if (a, b) not in self.gold), None)
            if wrong:  # a wrong pair that only ever appears in a truncated answer
                self.decoys += 1
                text = f"{wrong[0]},{wrong[1]}; " + text
        return text


def make(gold, src, tgt, **kw):
    llm_kw = {k: kw.pop(k) for k in list(kw) if k in ("max_model_len",)}
    o = Oracle(gold, list(src) + list(tgt), **kw)
    llm = FakeLLM(o, **llm_kw)
    o.llm = llm
    return o, llm


def pairs_of(res):
    return {(m.source, m.target) for m in res.selected}


# ---- small synthetic tasks -----------------------------------------------------------------------------------------
COUNTRIES = ["Germany", "France", "United States", "Japan", "Brazil", "India", "Canada", "Mexico", "Italy", "Spain",
             "Kenya", "Peru", "Chile", "Egypt", "Norway", "Sweden", "Poland", "Greece", "Turkey", "Vietnam"]
SRC = [f"{c} (messy {i})" for i, c in enumerate(COUNTRIES)]
TGT = [f"{c}" for c in COUNTRIES] + [f"Distractor {i}" for i in range(40)]
GOLD = {(s, t) for s, t in zip(SRC, COUNTRIES)}


def test_oracle_adaptive_perfect_on_synthetic():
    o, llm = make(GOLD, SRC, TGT)
    res = LLMJoinMatcher(C(), client=llm).match(SRC, TGT, context={"entity_type": "Country"})
    assert pairs_of(res) == GOLD
    assert all(m.score == 1.0 and m.selected for m in res.matches)
    m = res.meta
    assert m["llm"]["calls"] == llm.stats.calls > 0
    assert m["overflows"] == 0 and m["restarts"] == 0
    assert m["final_b1"] >= 1 and m["final_b2"] >= 1
    assert "refer to the same country" in llm.requests[0]["messages"][0]["content"]
    assert llm.requests[0]["stop"] == [STOP] and llm.requests[0]["temperature"] == 0.0


def test_oracle_perfect_on_autofj_galaxy():
    from semjoin.data import autofj_bench

    task = autofj_bench.load_task("Galaxy")
    for restart in ("full", "pair"):
        o, llm = make(task.gold, task.source, task.target)
        res = LLMJoinMatcher(C(restart=restart), client=llm).match(task.source, task.target,
                                                                    context=dict(task.context))
        assert pairs_of(res) == task.gold, restart


# ---- overflow paths ---------------------------------------------------------------------------------------------
# High selectivity (0.5): every source matches half the targets, so the optimistic 0.001 estimate overflows.
HS_SRC = [f"s{i}" for i in range(16)]
HS_TGT = [f"t{j}" for j in range(16)]
HS_GOLD = {(s, t) for i, s in enumerate(HS_SRC) for j, t in enumerate(HS_TGT) if (i + j) % 2 == 0}


def test_overflow_full_restart_discards_partial_results():
    o, llm = make(HS_GOLD, HS_SRC, HS_TGT, decoy=True)
    res = LLMJoinMatcher(C(t=400), client=llm).match(HS_SRC, HS_TGT)
    assert o.decoys > 0
    assert pairs_of(res) == HS_GOLD  # the wrong pairs written into truncated answers never appear
    m = res.meta
    assert m["overflows"] >= 1 and m["restarts"] >= 1
    assert llm.stats.truncated == m["overflows"]
    ests = [p["estimate"] for p in m["passes"]]
    assert ests[0] == 0.001 and all(b == pytest.approx(a * 4) for a, b in zip(ests, ests[1:]))  # uncapped
    assert m["passes"][-1]["overflows"] == 0 and all(p["overflows"] > 0 for p in m["passes"][:-1])
    assert m["discarded_calls"] == sum(p["calls"] for p in m["passes"][:-1])


def test_overflow_pair_restart():
    o, llm = make(HS_GOLD, HS_SRC, HS_TGT, decoy=True)
    res = LLMJoinMatcher(C(t=400, restart="pair"), client=llm).match(HS_SRC, HS_TGT)
    assert o.decoys > 0
    assert pairs_of(res) == HS_GOLD
    assert res.meta["overflows"] >= 1 and res.meta["restarts"] >= 1


def test_block_variant_overflow_is_an_error():
    o, llm = make(HS_GOLD, HS_SRC, HS_TGT)
    with pytest.raises(LLMJoinError, match="overflow"):
        LLMJoinMatcher(C(variant="block", t=400, selectivity=0.001), client=llm).match(HS_SRC, HS_TGT)


def test_block_variant_default_estimate_one_is_complete():
    o, llm = make(HS_GOLD, HS_SRC, HS_TGT)
    res = LLMJoinMatcher(C(variant="block", t=400), client=llm).match(HS_SRC, HS_TGT)
    assert pairs_of(res) == HS_GOLD and res.meta["overflows"] == 0


def test_endless_answer_is_a_runaway_split_down_and_dropped():
    # an answer that never ends: clean-looking index pairs, so it escalates the estimate like a real overflow until
    # the output room covers every possible pair (estimate >= 1); then it is a runaway, split in halves down to 1x1
    # pairs and dropped; no exception, bounded calls
    llm = FakeLLM(lambda req: "1,1; " * 5000)
    res = LLMJoinMatcher(C(t=400), client=llm).match(HS_SRC, HS_TGT)
    m = res.meta
    assert res.matches == [] and m["runaway"] > 0 and m["runaway_dropped_pairs"] == len(HS_SRC) * len(HS_TGT)
    assert llm.stats.calls < 2000


def test_off_format_overflow_is_split_not_restarted():
    # values written out instead of indexes (seen from Qwen3-32B): not a selectivity signal -> split, no restart
    def respond(req):
        p = req["messages"][0]["content"]
        n1 = p.count("\n", 0, p.index("Text Collection 2:")) - p.count("\n", 0, p.index("Text Collection 1:")) - 1
        if n1 > 4:
            return "1: s0 - 1: t0\n" * 400
        return "1,1; Finished"
    llm = FakeLLM(respond)
    res = LLMJoinMatcher(C(t=400), client=llm).match(HS_SRC, HS_TGT)
    m = res.meta
    assert m["restarts"] == 0 and m["overflows"] == 0 and m["runaway"] > 0 and m["runaway_dropped_pairs"] == 0
    assert len(res.matches) > 0


def test_parser_ignores_echoed_list_lines():
    from semjoin.methods.llm_join import parse_pairs, parse_yes

    pairs, _ = parse_pairs("Text Collection 1:\n3: 2nd Avenue\n1: 1. FC Koln\n2,5; 12:13", 20, 20)
    assert pairs == [(1, 4), (11, 12)]
    assert parse_yes('Is the following true ("Yes"/"No"): No') is False


def test_budget_too_small_for_values():
    long = ["word " * 300]
    llm = FakeLLM(lambda req: STOP)
    with pytest.raises(LLMJoinError, match="batch size reached 0"):
        LLMJoinMatcher(C(t=200), client=llm).match(long, ["x"])
    assert llm.stats.calls == 0


def test_t_above_context_length_rejected():
    llm = FakeLLM(lambda req: STOP, max_model_len=2048)
    with pytest.raises(LLMJoinError, match="max_model_len"):
        LLMJoinMatcher(C(t=4000), client=llm).match(["a"], ["b"])


# ---- batch sizes ------------------------------------------------------------------------------------------------
def test_batch_size_formula_matches_upstream_and_caps():
    # same numbers as upstream llmjoin.common.tuning.optimal_block_size(10, 10, 4, 4000, 100, 0.001)
    b1, b2 = optimal_block_size(10, 10, 4, 4000, 100, 0.001)
    assert (b1, b2) == (187, 188)
    assert b1 * 10 + b2 * 10 + b1 * b2 * 4 * 0.001 <= 3900
    c1, c2 = capped_block_size(10, 10, 4, 4000, 100, 0.001, 20, 1000)
    assert c1 == 20 and c2 <= 1000 and c1 * 10 + c2 * 10 + c1 * c2 * 4 * 0.001 <= 3900 and c2 > b2
    assert capped_block_size(10, 10, 4, 4000, 100, 0.001, 5, 7) == (5, 7)
    assert optimal_block_size(10, 10, 4, 100, 150, 0.5) == (0, 0)


# ---- parser -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("1,2; 3,4", [(0, 1), (2, 3)]),
    ("There are 2 pairs: 1,2; 3,4", [(0, 1), (2, 3)]),        # upstream gave (21, 2)
    ("1,2\n3,4", [(0, 1), (2, 3)]),                           # one per line (upstream dropped)
    ("(1, 2), (3, 4)", [(0, 1), (2, 3)]),                     # parenthesised (upstream dropped)
    ("1,2; 1,2; 1 , 2", [(0, 1)]),                            # duplicates
    ("5,1; 0,1; 1,9; 2,2", [(1, 1)]),                         # out of range (n1=4, n2=4)
    ("1;2, x,y, ,3; ;;", []),                                 # malformed
    ("1,2 Finished 3,4", [(0, 1)]),                           # after the terminator: ignored
    ("", []),
])
def test_parse_pairs(text, expected):
    got, counts = parse_pairs(text, 4, 4)
    assert got == expected


def test_parse_counts():
    _, c = parse_pairs("1,2; 1,2; 9,9", 4, 4)
    assert c == {"found": 3, "duplicates": 1, "out_of_range": 1, "colon_sep": 0}


def test_parse_yes():
    assert parse_yes("Yes") and parse_yes(" yes.") and parse_yes('"Yes"')
    assert parse_yes("No") is False and parse_yes("Maybe") is None


# ---- awkward values ---------------------------------------------------------------------------------------------
def test_values_with_newlines_commas_backslashes():
    src = ["New\nYork", "Paris, France", "a\\nb", "Tab\there", "Line\r\nBreak", "x y"]
    tgt = ["NYC", "Paris", "a-newline-b", "Tab here", "LB", "xy", "1, 2; 3, 4"]
    gold = {(s, t) for s, t in zip(src, tgt)}
    prompt = block_prompt([escape_value(v) for v in src], [escape_value(v) for v in tgt], "p")
    assert len(prompt.splitlines()) == 5 + len(src) + 1 + len(tgt) + 1  # 4 paper lines + format hint
    assert escape_value("a\\nb") != escape_value("a\nb")
    o, llm = make(gold, src, tgt)
    res = LLMJoinMatcher(C(), client=llm).match(src, tgt)
    assert pairs_of(res) == gold
    o, llm = make(gold, src, tgt)
    res = LLMJoinMatcher(C(variant="tuple"), client=llm).match(src, tgt)
    assert pairs_of(res) == gold


def test_alternate_answer_style_parsed():
    o, llm = make(GOLD, SRC, TGT, style="newlines")
    res = LLMJoinMatcher(C(), client=llm).match(SRC, TGT)
    assert pairs_of(res) == GOLD


# ---- tuple variant ----------------------------------------------------------------------------------------------
def test_tuple_variant_tiny():
    src, tgt = ["Germny", "Frnce", "Japn"], ["Germany", "France", "Japan", "Peru"]
    gold = {("Germny", "Germany"), ("Frnce", "France"), ("Japn", "Japan")}
    o, llm = make(gold, src, tgt)
    res = LLMJoinMatcher(C(variant="tuple"), client=llm).match(src, tgt, context={"entity_type": "Country"})
    assert pairs_of(res) == gold
    assert llm.stats.calls == 12 and res.meta["calls"] == 12
    r0 = llm.requests[0]
    assert r0["max_tokens"] == 8
    assert r0["messages"][0]["content"].startswith('Is the following true ("Yes"/"No"): the two values refer')
    assert tuple_prompt("a", "b", "P").endswith("Answer:")


def test_empty_inputs_make_no_calls():
    llm = FakeLLM(lambda req: STOP)
    assert LLMJoinMatcher(C(), client=llm).match([], ["a"]).matches == []
    assert llm.stats.calls == 0


# ---- concurrency --------------------------------------------------------------------------------------------------
class RecordingLLM(FakeLLM):
    """Records chat_many batches and fails any chat() issued outside chat_many."""

    def __init__(self, respond, **kw):
        super().__init__(respond, **kw)
        self.batches: list[int] = []
        self._many_depth = 0
        self.outside_calls = 0

    def chat_many(self, requests, max_workers=None):
        self.batches.append(len(requests))
        self._many_depth += 1
        try:
            return super().chat_many(requests, max_workers)
        finally:
            self._many_depth -= 1

    def chat(self, messages, **kw):
        if self._many_depth == 0:
            self.outside_calls += 1
        return super().chat(messages, **kw)


@pytest.mark.parametrize("cfg", [C(t=200), C(t=200, restart="pair"), C(t=300, selectivity=0.3), C(variant="tuple")])
def test_independent_calls_go_through_chat_many(cfg):
    src, tgt = SRC, TGT
    gold = {(s, t) for s, t in GOLD if s in src and t in tgt}
    o = Oracle(gold, src + tgt, delay=0.02)
    llm = RecordingLLM(o, concurrency=16)
    o.llm = llm
    res = LLMJoinMatcher(cfg, client=llm).match(src, tgt)
    assert pairs_of(res) == gold
    assert llm.outside_calls == 0
    assert sum(llm.batches) == llm.stats.calls
    assert max(llm.batches) > 1 and o.max_in_flight > 1  # really in flight together
    if cfg.variant != "tuple" and cfg.restart == "full":
        assert llm.batches == [p["calls"] for p in res.meta["passes"] if p["calls"]]  # one chat_many per pass


def test_parse_pairs_accepts_colon_separator_seen_from_qwen3():
    from semjoin.methods.llm_join import parse_pairs

    pairs, c = parse_pairs("Index pairs:  \n12:12;13:128;14:40;17:13;  \n", 20, 200)
    assert pairs == [(11, 11), (12, 127), (13, 39), (16, 12)] and c["colon_sep"] == 4
    pairs, c = parse_pairs("1,11; 4, 66;", 10, 100)
    assert pairs == [(0, 10), (3, 65)] and c["colon_sep"] == 0


def test_format_hint_toggle_and_yes_no_reader():
    from semjoin.methods.llm_join import FORMAT_HINT, block_prompt, parse_yes

    assert FORMAT_HINT in block_prompt(["a"], ["b"], "p")
    paper = block_prompt(["a"], ["b"], "p", format_hint=False)
    assert FORMAT_HINT not in paper and paper.splitlines()[1:3] == [
        "Separate index pairs by semicolons.", 'Write "Finished" after the last pair!']
    assert parse_yes("Answer: Yes") is True and parse_yes("Answer: No.") is False
    assert parse_yes("Answer") is None and parse_yes("Nobody knows") is None


def test_format_hint_versions_and_tuple_hint():
    from semjoin.methods.llm_join import FORMAT_HINT, FORMAT_HINT_V1, TUPLE_FORMAT_HINT

    assert FORMAT_HINT_V1 in block_prompt(["a"], ["b"], "p", hint_version=1)
    assert FORMAT_HINT not in block_prompt(["a"], ["b"], "p", hint_version=1)
    t = tuple_prompt("a", "b", "P")
    assert TUPLE_FORMAT_HINT in t and t.endswith("Answer:")
    assert TUPLE_FORMAT_HINT not in tuple_prompt("a", "b", "P", format_hint=False)
    assert TUPLE_FORMAT_HINT not in tuple_prompt("a", "b", "P", hint_version=1)
    # an echo of the hint (whole or cut off at 8 tokens) is not a "Yes"
    assert parse_yes(TUPLE_FORMAT_HINT) is None and parse_yes('Reply with only "Yes') is None
    assert parse_yes(TUPLE_FORMAT_HINT + " Yes") is True and parse_yes(TUPLE_FORMAT_HINT + " No") is False
    # the prompt version is a setting, so a resumed run never mixes old-prompt and new-prompt results
    from semjoin import runner
    assert runner.fingerprint("llm_join", {}) != runner.fingerprint("llm_join", {"format_hint_version": "1"})


def test_no_runaway_retries_in_a_pass_that_restarts():
    # 30 x 4 values. While batches hold >= 10 source values, the batch starting at s0 overflows with a clean index
    # list (a real overflow -> full restart) and the batch starting at s16 runs away (off-format). Those runaways
    # must not be retried, since their pass is discarded; once batches are smaller nothing overflows.
    src = [f"s{i} " + "w " * 10 for i in range(30)]  # long enough that early passes split the source side
    tgt = [f"t{j}" for j in range(4)]

    def respond(req):
        p = req["messages"][0]["content"]
        n1 = len(p.split("Text Collection 1:\n")[1].split("\nText Collection 2:")[0].split("\n"))
        if n1 >= 10 and "Text Collection 1:\n1: s0 " in p:  # a real overflow: many distinct pairs
            return "; ".join(f"{x},{y}" for x in range(1, n1 + 1) for y in range(1, 5)) + "; "
        if n1 >= 10 and "Text Collection 1:\n1: s16 " in p:
            return "1: s16 - 1: t0\n" * 400
        return "Finished"
    llm = FakeLLM(respond)
    # batch geometry tuned to the shorter v1 prompt (t=400 leaves little room)
    m = LLMJoinMatcher(C(t=400, format_hint_version=1), client=llm).match(src, tgt).meta
    assert m["restarts"] >= 1 and m["runaway"] >= 1, m
    assert m.get("runaway_retry_calls", 0) == 0


def test_aborted_responses_are_not_cached(tmp_path):
    from semjoin.llm.client import LLMResponse

    class Flaky(FakeLLM):
        def _call(self, req):
            self.requests.append(req)
            return LLMResponse(text="", finish_reason="abort", prompt_tokens=1, completion_tokens=0)

    llm = Flaky(lambda r: "", cache_path=str(tmp_path / "c.sqlite"))
    llm.chat([{"role": "user", "content": "x"}])
    llm.chat([{"role": "user", "content": "x"}])
    assert len(llm.requests) == 2 and llm.stats.cached_calls == 0


def test_a_looping_index_list_is_a_runaway_not_a_restart():
    # one batch pair loops on a repeated (valid-looking) pair until the token limit; at estimate < 1 that used to
    # count as a real overflow and restart the whole join
    src = [f"s{i}" for i in range(40)]
    tgt = [f"t{j}" for j in range(40)]

    def respond(req):
        p = req["messages"][0]["content"]
        if "Text Collection 1:\n1: s0\n" in p and "\n2: s1\n" in p:
            return "1,1; " * 5000
        return "Finished"
    m = LLMJoinMatcher(C(t=2000), client=FakeLLM(respond)).match(src, tgt).meta
    assert m["restarts"] == 0 and m["runaway"] >= 1 and m["overflows"] == 0, m


def test_is_looping():
    from semjoin.methods.llm_join import is_looping
    assert is_looping("1,1; 2,2; 1,1;", 5, 5) and is_looping("1,9; 2,2;", 5, 5)
    assert not is_looping("1,1; 2,2; 3,3", 5, 5)
    # a cut inside the last pair ("3,12" cut to "3,1") is not a repeat
    assert not is_looping("3,1; 3,5; 3,1", 20, 20)


def test_real_overflow_needs_a_long_clean_list():
    import time
    from semjoin.methods.llm_join import is_index_list, is_real_overflow
    full = "; ".join(f"{x},{y}" for x in range(1, 21) for y in range(1, 21))
    assert is_real_overflow(full, completion_tokens=1600, n1=20, n2=20, s3=4.0)
    for junk in (";" * 5000, "1,; " * 500, "\n" * 3000, "", "1,2; 3,4; " + " " * 5000):
        assert not is_real_overflow(junk, completion_tokens=1000, n1=20, n2=20, s3=4.0), repr(junk[:20])
    t0 = time.time()
    is_index_list(" " * 50000 + "x")
    assert time.time() - t0 < 0.5  # linear-time check


def test_selectivity_must_be_positive():
    with pytest.raises(ValueError):
        LLMJoinMatcher(C(selectivity=0.0), client=FakeLLM(lambda r: "Finished"))


def test_echo_cut_anywhere_is_not_yes():
    for t in ['Reply with only "Yes" or "', 'Reply with only "Yes" or', 'Reply with only "Yes"',
              'Answer: Reply with only "Yes"', 'Is the following true ("Yes', 'Yes or No', 'Reply with']:
        assert parse_yes(t) is None, t
    assert parse_yes('Reply with only "Yes" or "No". Yes') is True
    assert parse_yes("Answer: No") is False and parse_yes("Yes.") is True


def test_copied_format_example_is_not_an_answer():
    src = [f"s{i}" for i in range(30)]
    tgt = [f"t{j}" for j in range(30)]
    m = LLMJoinMatcher(C(t=4000), client=FakeLLM(lambda r: "3,7; 12,5")).match(src, tgt)
    assert m.selected == [] and m.meta["parse"]["copied_example"] >= 1


def test_batch_size_clamps_instead_of_failing():
    # long source values, short targets: the unconstrained optimum gives b1 < 1, but 1-2 sources per batch fit
    b1, b2 = capped_block_size(153, 3, 4, 600, 134, 1.0, 38, 9)
    assert b1 >= 1 and b2 >= 1 and b1 * 153 + b2 * 3 + b1 * b2 * 4 <= 600 - 134


def test_newline_style_overflow_is_real():
    from semjoin.methods.llm_join import is_real_overflow
    full = "\n".join(f"{x},{y}" for x in range(1, 21) for y in range(1, 21))
    assert is_real_overflow(full, completion_tokens=1600, n1=20, n2=20, s3=4.0)


def test_runaway_retries_get_bounded_output_room():
    src = [f"s{i}" for i in range(8)]
    tgt = [f"t{j}" for j in range(8)]
    llm = FakeLLM(lambda r: ";" * 50000)
    LLMJoinMatcher(C(t=4000), client=llm).match(src, tgt)
    retry_caps = [r["max_tokens"] for r in llm.requests[1:]]
    assert retry_caps and max(retry_caps) < 4000 // 4
