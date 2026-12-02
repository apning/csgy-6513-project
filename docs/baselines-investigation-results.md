# Baselines: results from the code investigation (2026-12-01)

These are quick runs made while checking whether each baseline's existing code works (see `baselines-plan.md`). They
are not the final evaluation:
- they used the code's default settings;
- they ran on an M2 Pro laptop that was heavily loaded at the time, so the runtimes are inflated;
- no example pairs or thresholds were chosen with a fixed protocol.

All runs are on the AutoFJ benchmark (50 tasks) unless noted. P/R/F1 are averaged over tasks.

| Baseline | What ran | P | R | F1 | Time |
|---|---|---|---|---|---|
| AutoFJ | all 50 tasks, `autofj_sm`, precision target 0.9 | 0.894 | 0.573 | 0.681 | 1,217 s total (median 19 s per task) |
| AU-Join | all 50 tasks, no synonyms or taxonomy, q = 3, paper's verifier, best target per source, θ = 0.4 | 0.596 | 0.577 | 0.585 | 144 s total |
| Auto-Join (official library) | Galaxy, TennisTournament, Country | no transformation found (3 parameter settings each) | | | 1–5 s per run |
| Auto-Join (official library) | Reptile / Amphibian | 1.0 / 1.0 | 0.30 / 0.44 | | 25 s / 120 s |
| Auto-Join (official library) | Auto-Join benchmark case "k12 name to email" | 1.0 | 0.974 | | 0.6 s |
| DTT | pipeline only, with an untrained ByT5 (the trained checkpoint was not downloaded) | n/a | n/a | n/a | 82 ms per model call on MPS |
| LLM block join | all 50 tasks with a fake LLM that returns the true pairs (checks batching, prompts, parsing; not quality) | 1.0 | 1.0 | | |

Notes:
- **AutoFJ** is close to the paper's averages for its smallest (24-function) space (about P 0.89, R 0.58, read from
  its Fig. 7c). The code's `autofj_sm` has 14 functions, so this is not exactly the same setting. Blocking alone caps
  recall at 0.893 on average, and 0.858 after negative rules. Precision fell below 0.8 on 8 tasks (Amphibian, Drug,
  NaturalEvent, Race, Reptile, SoccerLeague, SportsLeague, TelevisionStation).
- **AU-Join**:
  - θ = 0.4 was picked on these same labels, so its F1 is optimistic. Choosing θ separately per task gives 0.605.
  - Without the best-target-per-source filter, F1 is 0.047 at θ = 0.4, and at most 0.387 (θ = 0.8).
  - On Country, ISO 3166 synonym tables made no difference: they cover none of its ground-truth pairs, which are
    mostly historical states.
- **Auto-Join**: the Python reimplementation in the CST repo did not finish on Galaxy, TennisTournament or k12 within
  5–7 minutes.
- **DTT**: a no-model check that matches each raw source value to its nearest target by edit distance scores 0.463
  accuracy against the full target column. That is the floor DTT has to beat. The repo's own scoring would report
  0.627 for the same check (the candidate-list bug in the plan).
- **LLM block join, calls and input tokens** (counted with the gpt-4o tokenizer; output tokens are small):

  | Variant | Country (2,791 × 291) | All 50 tasks |
  |---|---|---|
  | Tuple join (one call per pair) | 812k calls, 39.6M tokens | 72.3M calls, 3.69B tokens |
  | Block join, selectivity 1 | 968 calls, 0.50M tokens | 85k calls, 49.5M tokens |
  | Adaptive join, context 4,000 | 33 calls, 0.09M tokens | 3.0k calls, 8.4M tokens |

  With the selectivity known ("Block-I"), the code as written made no calls and returned nothing on 37 of 50 tasks
  (plan, LLM join, issue 1).

The raw outputs and the prototype scripts of these quick runs are not in this repo.
