"""Gate after the canary tasks of an LLM re-ranking run (semjoin.methods.rerank.LLMRerankMatcher): exit 1 when the
answers or the scores look wrong, so a job stops before the remaining tasks.
  python scripts/rerank_gate.py <run folder, e.g. $OUT/llm_rerank_ent> --tasks A,B,... --candidates <run dir suffix>
Checks, pooled over the tasks (every task must have finished with status ok):
  candidates  each run.json used the expected candidate run, which kept at least k
  thinking    0 truncated answers; generated tokens per answer at most --max-tokens (Qwen3.8 measured 2)
  answers     unreadable answers (not one option letter) at most 1%
  scores      the chosen option has the highest probability of all options in at least 99% of answers (the scored
              token is the answer token; all-zero scores fail here); probability on the option letters: median at
              least 0.99, under 0.90 in at most 5% of answers
  spread      more than one letter used and "none" neither never nor always chosen (a share outside 5%-60% is
              printed as a warning: it is a property of the model, not of the scoring)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--candidates", required=True, help="the candidate run folder must end with this")
    ap.add_argument("--max-tokens", type=float, default=3.0)
    ap.add_argument("--letters-only", action="store_true",
                    help="the run forced letter answers (llm_rerank_*_letters): the probability on the letters is the "
                         "model's unforced preference, reported as a WARNING instead of failing")
    a = ap.parse_args(argv)
    bad: list[str] = []
    calls = toks = trunc = n = unread = none = 0
    letters: collections.Counter = collections.Counter()
    top_ok = answered = 0
    mass: list[float] = []
    for t in a.tasks.split(","):
        p = os.path.join(a.run, t, "run.json")
        if not os.path.isfile(p):
            bad.append(f"{t}: no run.json")
            continue
        r = json.load(open(p))
        if r.get("status") != "ok":
            bad.append(f"{t}: status {r.get('status')}")
            continue
        m = r["meta"]
        c = m["candidates"]
        if not c["run_dir"].rstrip("/").endswith(a.candidates.rstrip("/")) or c["k_available"] < m["k"]:
            bad.append(f"{t}: candidates {c['run_dir']} (kept {c['k_available']})")
        calls += m["llm"]["calls"]
        toks += m["llm"]["completion_tokens"]
        trunc += m["llm"]["truncated"]
        by: dict[str, list[tuple[float, bool]]] = collections.defaultdict(list)
        with open(os.path.join(a.run, t, "matches.jsonl")) as f:
            for line in f:
                x = json.loads(line)
                by[x["source"]].append((x["score"], x["selected"]))
        for ans in m["answers"]:
            n += 1
            sc = by.get(ans["source"], [])
            pn = ans.get("p_none") or 0.0
            mass.append(sum(s for s, _ in sc) + pn)
            if ans["letter"] is None:
                unread += 1
                continue
            letters[ans["letter"]] += 1
            answered += 1
            best = max([s for s, _ in sc] + [pn])
            chosen = [s for s, sel in sc if sel]
            if chosen:
                top_ok += chosen[0] > 0 and chosen[0] >= best
            else:   # "none" chosen
                none += 1
                top_ok += pn > 0 and pn >= best
    if not n:
        print("[gate] FAILED: no answers", bad)
        return 1
    per = toks / max(calls, 1)
    med = statistics.median(mass)
    low = sum(x < 0.90 for x in mass) / n
    print(f"[gate] {n} answers over {a.tasks}: {per:.2f} generated tokens per answer, {trunc} truncated, "
          f"{unread} unreadable, chosen option is the most probable in {top_ok}/{answered}, option probability "
          f"median {med:.4f} (under 0.90: {low:.1%}), none {none / n:.1%}, letters {dict(letters.most_common(5))}")
    if trunc:
        bad.append(f"{trunc} truncated answers")
    if per > a.max_tokens:
        bad.append(f"{per:.2f} generated tokens per answer (limit {a.max_tokens}): the model is not answering with a letter only")
    if unread / n > 0.01:
        bad.append(f"{unread} unreadable answers of {n}")
    if answered and top_ok / answered < 0.99:
        bad.append(f"the chosen option is the most probable in only {top_ok} of {answered} answers: the scored token is not the answer token")
    if (med < 0.99 or low > 0.05) and a.letters_only:
        print(f"[gate] WARNING: probability on the option letters: median {med:.4f}, under 0.90 in {low:.1%} of "
              "answers (answers forced to letters)")
    elif med < 0.99 or low > 0.05:
        bad.append(f"probability on the option letters: median {med:.4f}, under 0.90 in {low:.1%} of answers")
    if none in (0, n) or len(letters) < 2:
        bad.append(f"none share {none / n:.1%}, {len(letters)} different letters")
    elif not 0.05 <= none / n <= 0.60:
        print(f"[gate] WARNING: none share {none / n:.1%} is outside 5%-60% (Qwen3.8 on these tasks: 18%)")
    for b in bad:
        print("[gate] FAILED:", b)
    print("[gate]", "FAILED" if bad else "passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
