# Baselines: implementation plan

This plan covers the five baseline methods (December 2026; the papers are cited, not included). For each one it says
whether existing code can be reused, what must change, and how all five fit behind one interface so they can be
compared with our own operator on the same footing.

## Summary

| Baseline | Paper | Existing code | Verdict | Effort |
|---|---|---|---|---|
| Auto-Join | Zhu, He, Chaudhuri. VLDB 2017 | Official compiled .NET library, no source, research-only license | Wrap the official library; run it under Mono in Docker | ~1 day |
| Auto-FuzzyJoin (AutoFJ) | Li et al. SIGMOD 2021 | `pip install autofj` (identical to the GitHub source), MIT | Reuse; small fixes in a wrapper, plus a way to get scores | ~0.5–1 day |
| AU-Join | Xu & Lu. VLDB 2019 | Kotlin jar, MIT, runs on Java 17 | Wrap the jar as is for the no-knowledge version; the synonym/taxonomy variants need two small patches to its code | ~0.5–1 day, plus knowledge variants |
| DTT | Dargahi Nobari & Rafiei. SIGMOD 2024 | Python repo (no license, 2022-era version pins); trained ByT5 checkpoint as a 6 GB Google Drive file | Reuse the trained model; write our own inference and join code; example pairs chosen by our LLM | ~1 day, plus the checkpoint download on a GPU machine |
| LLM block join | Trummer. arXiv 2510.08489, 2025 | About 150 lines of research code, MIT | Port into our package with the prompts and formulas unchanged; fix its silent-failure bugs | ~1–1.5 days |

No baseline needs a from-scratch reimplementation. The total is about a week for one person, plus one GPU job of a few
hours (DTT and the LLM join). The quick runs made while checking the code are recorded in
`baselines-investigation-results.md`.

## 1. Each baseline: reuse or reimplement

### Auto-Join

- **Use the official library**: `AutoJoin-ReleaseDLL.zip` in github.com/Yeye-He/Auto-Join. It targets .NET Framework
  4.5 with no native code, and it runs under the `mono:6.12` Docker image (native on Apple silicon) with a small C#
  driver modeled on the shipped demo.
- **License**: the Microsoft Research License allows research use but forbids redistribution. Never commit the DLLs.
  A setup script downloads and unzips them.
- **Do not use the Python reimplementation** in github.com/arashdn/table-string-transformer (the CST repo). It is not
  faithful to the paper:
  - the fuzzy-join step is missing;
  - the program search is capped at depth 3 (at most 7 operators), with no casing operators, no backward indexing,
    and SplitSplitSubstr disabled (its `__eq__` also raises);
  - it learns from ground-truth pairs by default (`golden_rows: true`);
  - the final join is the union of every program with at least 5% support, so one source value can join several
    targets;
  - it transforms a single column only, picks the direction by average string length, and lowercases everything;
  - its evaluation drops some false positives and scores an empty output as P = 1;
  - an unseeded random sample makes results vary between runs.
  
  The CST paper reports recall 0.415 for it on the Web tables, where the Auto-Join paper reports 0.88 for the original
  (0.78 without its fuzzy step). Much of that gap is tables that ran for over a week without finishing.
- **Wrapper tweaks:**
  - Pass single-column tables. With several columns it can join on the wrong one; the authors' own demo output joined
    "us presidents 2" on term years.
  - Turn off the demo's long-text column filter (`DropLongTextColumns`). It drops key columns; in the authors' demo
    output it dropped the President column.
  - The demo discards join paths that join fewer than 2 rows. That cutoff is in the demo (and our driver), not in
    the library, so it is our choice.
  - Record which direction the library chose.
- **Output**:
  - Pairs come from two places: the learned transformation (exact join) and its constrained fuzzy join. There is no
    per-pair score.
  - Score exact pairs 1.0 and fuzzy pairs by their fuzzy similarity.
  - Also log each source value's best fuzzy candidate, so PR curves can be drawn.
- **Fit**: Auto-Join needs one consistent string rewrite for the whole column. On alias-style data like AutoFJ, it
  often learns no transformation at all (see Decisions, item 4).

### AutoFJ

- **Use** `autofj==0.0.6` with `pandas<3` (pandas 3 crashes in its blocking step). Python 3.12 works.
- **Code issues to handle in the wrapper:**
  1. A reused `AutoFJ` object keeps the previous call's blocking setting and silently changes results. Create a new
     object for every call.
  2. It caches distance tables in `./autofj_temp` (relative to the current directory) and reads that cache whenever
     it exists. A run that crashes or is killed leaves the cache behind, and the next run in the same folder
     **silently reuses the old task's data** and returns wrong results. Run each call in its own subprocess and a
     fresh temporary directory. It also starts process pools with spawn.
  3. It crashes when the target-side values share no 3-gram or word with each other (one value, or a few unrelated
     ones), and when no source value shares any token with the target side. It turns nulls into the strings "nan" or
     "none" and matches them. Clean and guard inputs first.
  4. `join(on=[...])` crashes (open issue #1). Pass a two-column frame and leave `on=None`.
- **Scores**: AutoFJ outputs pairs only. The fix:
  - Run its greedy search once at precision target 0 and record each round. Which configuration is added in each
    round does not depend on τ; τ only decides where to stop. This holds for single-column joins, which is our case.
  - Replay the stopping rule for each target τ. That gives the PR curve exactly; a prototype reproduces `join()` at
    τ = 0.9.
  - For a single score per pair, keep one target per source value. A source value's match can change along the
    path, and the prototype's "highest τ at which the pair is output" can rank several targets for one source value.
- **Direction**: target = the clean reference side (AutoFJ's `left`), source = the messy side (`right`). The
  precision estimate assumes this, and duplicate values on the target side can make it return nothing.
- **Function space**: the code default `autofj_sm` (14 functions) or `autofj_lg` (136 functions, closer to the paper,
  5–8× slower). The paper's embedding distance is not in any released space.
- **Limit**: at most one match per source value, so many-to-many data (Freyja) can't be expressed.

### AU-Join

- **Use** the Kotlin jar (the release jar or `mvn package`): `java -cp au-join.jar:lib/* fi.helsinki.cs.udbms.MainJoinKt`.
- **Code issues:**
  - The default verifier (`--verify-greedy`) is a heuristic, not the paper's Algorithm 1. Use
    `--verify-squareimp-improved`, the closest option. It starts from an empty set, has no 1/t stopping threshold,
    and skips some claws in its search (probably a small effect).
  - The DP filter (`--filter-dp`) loses true pairs at every τ (its loop skips the first segment).
  - `-c` (τ) above 1 loses true pairs on short strings; the paper's Lemma 2 has the same gap, and a heuristic in the
    code adds more. Use `--filter-fast -c 1`.
  - Input parsing:
    - non-contiguous token ids make it **loop forever**;
    - empty strings, segments without `id:`, `;` inside a value, and a space inside a token all throw;
    - a tab inside a value silently drops the rest of the value.
  - The score is a lower bound on the paper's USIM when knowledge segments exist (leftover tokens are never merged).
- **The wrapper does:**
  - text normalization, because AU-Join has none of its own (lowercase, punctuation to spaces);
  - mapping values to integer ids and writing its segment format;
  - listing the multi-token segments that match knowledge entries;
  - normalizing knowledge files the same way as the values (lookup is exact and case-sensitive);
  - one run at a low θ (0.3), then thresholding the `sim_min` score afterwards.
- **Knowledge inputs** (synonym rules, taxonomy) are the open question. Recommendation:
  - **Headline**: no knowledge (q-gram similarity only).
  - **Variant**: generic public tables, built without looking at either column (ISO 3166 names and codes, CLDR names
    in other languages). This mainly matters for Freyja's country columns.
  - **Optional variant**: synonyms generated by our local LLM, one value at a time (aliases, abbreviations, codes),
    never showing it the other column.
  - **Never use** Wikipedia or DBpedia redirects, or Wikidata former names, on AutoFJ. Its ground truth comes from
    Wikipedia renames, so this would leak the answers.
  - **Keep the taxonomy off.** By the paper's own definition, siblings (France and Germany under "Europe") score as
    similar, which is wrong for equivalence matching.
  - **The knowledge variants need two small patches to the Kotlin code** (MIT license, so allowed):
    - a length filter that is not in the paper (`AdaptivePrefixFilter.kt:57-60`) drops true pairs whenever multi-word
      synonym or taxonomy entries are present;
    - a token that appears in a knowledge file gets no q-gram similarity edge, so adding knowledge removes typo
      matches for it ("germany"/"germny"). The paper scores every single-token pair by the best of all measures.
    
    Also: synonym weight is always 1.0 (the paper's rule closeness C(R) is unsupported), and a term listed in two
    synonym groups keeps only the last one.
- **Python port**: only if BDIKit integration rules out Java. About 2–3 days.

### DTT

- **Use the authors' trained model**:
  - It is ByT5-base, checkpoint `byt5-base-basic_synth_02000_10`, a 6 GB Google Drive tarball that includes the
    optimizer state.
  - Download it on the GPU machine and keep the weights only, as a Hugging Face model folder (about 1.2 GB in bf16).
  - Load with `weights_only=True` rather than unpickling the full file.
- **Do not use the repo's `tester.py` for scoring.** It has a bug that inflates results:
  - The list of candidate targets is built inside the loop over test rows, adding each row's correct answer as it
    goes. So every row is compared only against the answers of the rows tested so far, its own included, never
    against the whole target column.
  - On AutoFJ, this alone lifts a no-model check from 0.46 to 0.63 accuracy.
  - The authors' later code (TabulaX) builds the list first, which suggests this was a bug.
  - The paper's Eq. 5 takes the nearest target over the whole target set.
  - Other issues:
    - `MATCHING_TYPE='exact'` crashes;
    - inputs run at batch size 1, padded to 500 bytes (slow, but not incorrect);
    - no random seeds are set anywhere, and the released data ships unsplit, so the paper's example splits can't be
      recreated;
    - the 5 contexts are ordered pairs of examples, so one pair can appear twice in reverse order; the paper (Eq. 2)
      uses unordered subsets. Our wrapper follows the paper.
  - The repo has no license, so we don't copy its code anyway.
- **Our wrapper** (`methods/dtt.py`; a prototype existed):
  - the same input format, `s1</tr>t1</eoe>s2</tr>t2</eoe>query</tr>`, with 2 examples per prompt and 5 prompts per
    value;
  - greedy decoding, maximum length 50, repetition penalty 2.5;
  - majority vote, then the nearest target by edit distance over the **whole** target column;
  - score = 1 − normalized edit distance (optionally × vote share);
  - an optional distance cutoff, because DTT always outputs a match and Freyja needs "no match".
- **Example pairs come from our shared local LLM, not the ground truth (decided 2026-12-01).** So this baseline is
  "DTT with LLM-chosen examples", an augmented version of DTT:
  - 5 example pairs per column pair, a pool from which each prompt draws its 2;
  - how they are found: for a seeded sample of source values, list each one's nearest target candidates (q-gram or
    edit distance), let the LLM pick the match or "none", and keep the 5 it is most confident about;
  - the examples may be wrong, which the paper's noise experiment suggests DTT tolerates. Log them, and how many are
    correct against `gt.csv`, for reporting only;
  - those LLM calls count toward DTT's cost;
  - nothing is set aside from scoring, for DTT or any other method. DTT's output for the 5 example sources comes from
    its normal pipeline, like every other value.
- The paper itself uses half of each table's rows as the example pool (Section 5.3) and never tests a smaller pool,
  so its numbers are not a reference point for this setting.
- **Compute**: minutes on one GPU, or 1–2 hours on an M2 laptop (MPS).
- **If the checkpoint won't load**: regenerate the synthetic data (CPU, minutes) and fine-tune for 2–3 GPU-hours on a
  current PyTorch. The authors' version pins don't run on B200 GPUs. When retraining:
  - From Lightning 2.2 on, `fit()` no longer switches the model to train mode, and `from_pretrained` returns it in
    eval mode, so dropout stays off for the whole run. Call `self.model.train()` in `on_train_start`.
  - Set the generator to the paper's settings (2,000 transformations, strings of 8–35 characters); the repo's
    defaults are 15,000 and 5–60.
  - The loss includes padding tokens (the masking line is commented out). The released checkpoint was trained this
    way, so keep it for fidelity.
- **`load_model.py`** points to a checkpoint that was never released (`..._40000_10`); `tester.py` uses the released
  `..._02000_10`.
- **GPT-3 variant**: the model the paper used (text-curie-001) is retired. A substitute would be our shared local LLM
  with the same raw prompt (Decisions, item 8).
- **TabulaX**, the same authors' 2025 LLM-based successor: on AutoFJ it reduces to rewriting each value with an LLM,
  which overlaps with the LLM join. Not recommended as an extra.

### LLM block join (Trummer)

- **Port** the tuple, block and adaptive joins and the batch-size formula into our package. Keep the prompts and the
  formulas unchanged.
- **Code issues** (all silent; none of these fixes changes the algorithm):
  1. **Batch sizing undercounts prompt tokens.** It counts only the bare value and ignores each line's `12: ` prefix
     and newline (about 3 tokens per value), so on short values like ours real prompts are about 55% larger than
     planned. Consequences:
     - With known selectivity, the first prompt exceeds the limit, and the code makes **no calls and returns no
       matches**, recording it only in a stats flag. The paper used known selectivity only in its simulations, and
       we won't use that mode.
     - In the modes we will use, it causes extra overflows and wasted calls.
     
     Fix: count each formatted line.
  2. **The parser can return wrong pairs and silently drops others.** Digits in any text before the list merge into
     the first index (`"There are 2 pairs: 1,2; 3,4"` gives (21, 2)). Pairs written one per line, or as
     `(1, 2), (3, 4)`, are dropped. Fix: parse with `(\d+)\s*,\s*(\d+)` and remove duplicates.
  3. **After an overflow, the block join still returns pairs parsed from the cut-off answer,** plus a flag that
     nothing checks. The paper's Algorithm 2 returns only "overflow". Discard partial results, and count and log
     overflows.
  4. **The adaptive join can crash.** Its selectivity estimate grows without limit, and once the batch size reaches 0
     it raises `ValueError`; very long values trigger this at once. Stop with a clear error instead.
  5. **NaN, None and numeric cells crash the size estimate** (`read_csv` turns empty cells into NaN), and newlines
     inside a value corrupt the numbered list. Clean inputs first.
  6. **Fixed constants**: the output allowance per pair is 4 tokens, but `"1,2; "` takes 5; the context limit t (4,000)
     is a module constant (the paper's real runs used 2,000), and the tokenizer is fixed to gpt-4o's. Make these
     settings, and use the served model's tokenizer.
  7. **Retries**: after 4 attempts the block join raises `BaseException`, which escapes `except Exception`. Our client
     handles retries instead.
  8. **Batch sizes are not capped at the table sizes.** Minor: it only wastes budget. Cap them.
- **Faithful as written**: the batch-size formula matches the paper (Lemmas 5.4–5.5). Restarting the whole join after
  an overflow is what the paper's Algorithm 3 specifies, and α = 4 matches. The starting estimate of 0.001 is a code
  default, not from the paper.
- **Behind a flag**: after an overflow, re-split only the batch pair that overflowed, instead of restarting the whole
  join as the paper does. The paper's behavior stays the default.
- **Variants**: the adaptive join is the headline. The tuple join (one call per pair) is a quality reference on the
  smallest tasks only; it would need 72 million calls for all 50 AutoFJ tasks.
- **Scores**: it outputs pairs only. Optional extension for PR curves: re-ask each returned pair with the tuple prompt,
  and use the probability of "Yes" (from logprobs) as the score.
- **Related**: LOTUS `sem_join` with its cascade (an embedding pre-filter and learned thresholds, with the LLM deciding
  only the uncertain pairs). It scales and gives scores. Plain `sem_join` is just the tuple join.

## 2. The common interface

### 2.1 Conventions

- **Input**: two lists of strings.
  - `source` is the column whose values we map: AutoFJ's `right`, the messy side.
  - `target` is the reference column: AutoFJ's `left`.
  - This is the same direction as BDIKit's value matchers (source to target).
- **Shared cleaning, before any method sees the data**: cast to `str`, strip whitespace, drop null or empty values,
  remove duplicates. Nothing else at this layer (no lowercasing, punctuation handling or cell splitting). Each method's
  own preprocessing is part of that method; AU-Join's wrapper supplies one because AU-Join has none.
- **Unit of evaluation**: distinct (source value, target value) pairs. AutoFJ's values are unique strings, so for a
  method that gives each source value at most one target this equals the paper's scoring. The paper scores per source
  value ("record": right only if its whole set of predicted targets is right), which is lower for methods that give
  several targets (AU-Join, the LLM join); that score is reported too (`selected_records`).

### 2.2 Types

```python
@dataclass(frozen=True)
class Match:
    source: str
    target: str
    score: float      # higher = more confident; 1.0 when the method has no score
    selected: bool    # part of the method's own default output
    evidence: dict = field(default_factory=dict)  # e.g. learned program, generated string, sim_max

@dataclass
class MatchResult:
    matches: list[Match]  # every candidate the method scored, not only the selected ones
    meta: dict            # config, code version, model name/revision, wall time, device,
                          # LLM calls/tokens, overflow count, warnings ("no join path"), direction used

class ValueMatcher(ABC):
    name: str

    @abstractmethod
    def match(self, source: Sequence[str], target: Sequence[str], *,
              examples: Sequence[tuple[str, str]] | None = None,
              context: dict | None = None) -> MatchResult: ...
```

- `examples`: (source, target) pairs. Only DTT and its LLM variant use them, and they come from the shared LLM, not
  the ground truth (section 1, DTT). The other methods ignore them. Nothing is removed from scoring.
- `context`: column names and entity type (e.g. "Country"). LLM prompts and the BDIKit adapter use it.
- Each method's settings are a config dataclass, defaulting to the paper's or code's defaults, and copied into `meta`.

| Method | `selected` | `score` | Settings exposed |
|---|---|---|---|
| Auto-Join | exact-join and constrained-fuzzy pairs | 1.0 for exact pairs, fuzzy similarity for fuzzy pairs; best fuzzy candidate per source logged unselected | min q-gram length, number of tries, example batch size, fuzzy join on/off, behavior when no transformation is found |
| AutoFJ | `join()` at τ = 0.9 | highest τ at which the pair is output | precision target, function space, number of blocking candidates |
| AU-Join | `sim_min` ≥ θ | `sim_min` | q, θ, verifier, synonym and taxonomy files |
| DTT | nearest target per source (optionally within a distance cutoff) | 1 − normalized edit distance (× vote share) | examples per prompt, prompts per value, maximum length, cutoff, model path, device |
| LLM join | the pairs the LLM returns | 1.0, or P("Yes") with the extension | model, context budget, starting selectivity estimate, growth factor, variant, restart mode |

### 2.3 Shared components

- **LLM client**:
  - one client for an OpenAI-compatible endpoint: vLLM serving a local open-weight model, with no hosted APIs;
  - it supports chat (LLM join) and raw completion (DTT's LLM variant), stop sequences, logprobs and seeds;
  - every request and response is cached on disk (SQLite, keyed by a hash of model, prompt and parameters), so GPU
    jobs can resume and runs can be reproduced exactly;
  - raw responses are stored in full;
  - call and token counts go into `meta`.
- **One LLM for every LLM-based method, including our own operator, in non-thinking mode.** The LLM join gives the
  model a fixed output budget, and a thinking model would spend it on reasoning. Overflows are detected and logged;
  outputs are never silently cut off.
- **External tools**: the wrappers call AU-Join through `java` and Auto-Join through Mono (Apptainer/Singularity, Docker `mono:6.12`, or a native `mono`), exchange
  temporary files, and map ids back to values.
- **Environments**:
  - one Python package (Python 3.12, `pandas<3`);
  - optional extras: `[dtt]` (torch, transformers) and `[llm]` (the OpenAI client, transformers for token counts);
  - the vLLM server runs in its own environment on the GPU machine;
  - Java 17 and Docker are system requirements for AU-Join and Auto-Join.
- **BDIKit adapter**:
  - `as_bdikit(matcher)` returns a `BaseValueMatcher` subclass that emits
    `ValueMatch(source_attribute, target_attribute, source_value, target_value, similarity=score)`;
  - top 1 per source value for `match_values`, top k for `rank_value_matches`;
  - BDIKit stays an optional dependency, because it pulls in torch, flair and litellm.
- **Simple baselines** through the same interface, as a sanity floor:
  - exact match after normalization;
  - rapidfuzz `token_set_ratio` nearest neighbour;
  - (planned, not implemented) BDIKit's own matchers; the adapter currently goes the other way: it wraps our methods
    for BDIKit.

### 2.4 Adding your own methods

The baselines get no special treatment, so a new method plugs in the same way:
- subclass `ValueMatcher`, implement `match()`, and give it a config dataclass with its default settings;
- register it by name, so the runner can run `run --method <name> --tasks all` for it like any baseline;
- if it uses an LLM, call the shared LLM client, so its calls, tokens and cache are counted the same way as the LLM
  baselines';
- return a `score` on every candidate (not only the selected ones), so it gets PR curves and a best-cutoff number;
- it then gets the same metrics, output files and BDIKit adapter with no extra code.

### 2.5 Evaluation protocol (the same for every method)

- **Metrics**:
  - P, R and F1 per task on the selected pairs, averaged over tasks (as in the AutoFJ paper) and pooled over all pairs;
  - the same at the AutoFJ paper's record level (Eq. 3-4), for comparisons with the paper;
  - for methods with scores, also a PR curve, average precision, and recall at AutoFJ's precision (the AutoFJ paper's
    "adjusted recall"). Two cases the paper leaves open: a method more precise than AutoFJ at every threshold gets its
    highest recall (not 0), and tasks where AutoFJ failed or output nothing are left out; both are listed.
    Methods that give every pair the same score (the LLM join, exact_norm) get no AR: with one operating point the
    paper's rule returns plain recall whatever the precision (the LLM join would show 0.740 at precision 0.474).
    `semjoin compare` prints `n/a` for them (decision 11).
  - Precision of an empty output is 0 (macro precision over tasks with output is also given).
- **AutoFJ's benchmark is many-to-one.** Also report every method after a "best target per source" filter, keeping
  ties. Methods that output many-to-many pairs (AU-Join) change a lot under it. Methods whose scores are all equal
  (the LLM join, exact_norm) keep every pair: the filter changes nothing for them, the record-level score does.
- **Thresholds (decided 2026-12-01): defaults, plus the best score.** No development split. Each method is reported
  twice:
  - **at its default**, fixed before any results are seen:
    - AU-Join θ = 0.7 (the lower of the two settings in the paper's quality table, Table 8; the paper has no single
      default);
    - AutoFJ's precision target 0.9 (the code's default);
    - DTT with no cutoff (the paper always outputs the nearest target);
    - our own method's settings, fixed the same way;
  - **at its best cutoff**, read off the PR curve, labeled as an upper bound because it was chosen on the reported
    labels.
- Freyja uses the defaults only, since it has no labels to pick a best cutoff from.
- **Examples** (DTT only): chosen by the shared LLM (section 1, DTT). Nothing is removed from scoring.
- **Cost**: recorded for every method and task by the runner, as section 2.6 defines. A run over the time limit
  counts as a failure.
- **Freyja** has no value-level ground truth:
  - pool the pairs every method outputs and hand-label the pool once;
  - report precision on the pool, and recall relative to all correct pairs any method found.
- **Files per (method, task, config)**: `matches.jsonl` (all candidates) and `run.json` (the `meta`). Results can then
  be re-scored without re-running.

### 2.6 Cost metrics (recorded with every result, from 2026-12-02)

Every result is saved with its cost, measured the same way for every method by the runner (`semjoin.cost`). A new
method gets all of it without extra code, as long as it calls LLMs through the shared `LLMClient` and creates its
clients in the task's own thread (a client created inside the method's own thread pool is not counted).

**Work done, independent of hardware** (comparable across machines):
- LLM calls, input (prompt) tokens and output (completion) tokens, summed over every LLM client the method used
  (e.g. DTT's example chooser). Answers replayed from the cache are included, so the totals are the cost of running
  from scratch; the replayed part is also given separately.
- Calls and tokens of a local model run by the method itself (DTT's ByT5: prompts, input and output tokens), its size
  in parameters, and seconds spent generating.
- Problem size: source values, target values, possible pairs (source x target), candidates scored, pairs selected.

**Resources used, measured on the hardware named alongside:**
- **Time: the method's own run time**, i.e. elapsed time from start to end of its run over all tasks (all sessions
  of a resumed run with the same settings added up), with the number of tasks run in parallel. Per-task wall times are
  also kept, but tasks overlap when several run at once (and DTT's tasks queue for the GPU), so their sum is not a
  time; a clean per-task time needs a run with one worker.
- CPU time (user + system) per task, including helper programs the method starts (AutoFJ's workers, Java for
  AU-Join, Mono for Auto-Join). Measured when each task runs in its own process (the CPU baselines); for methods run
  as threads (the LLM methods) CPU time is recorded for the whole run only.
- Peak memory (RAM) per task (same condition). For the largest helper program only a lower bound is available
  (Linux records one process, not the sum of a helper's workers). On torch, the peak memory of the whole Slurm job
  (all its processes) is recorded per session.
- GPU: number and model of GPUs, GPU-hours allocated (GPUs x run time) while the method ran, mean utilization from
  the job's utilization log, peak GPU memory of a local model. "Allocated" counts both GPUs held by the LLM server
  even when a method (DTT) mostly runs its own small model on one of them; the utilization shows how busy they were.
- LLM server: model, quantization (from the vLLM log), tensor parallelism, context length, memory fraction, vLLM
  version, startup time, and the server's own counters over the run (tokens in and out, requests, prefix-cache hits).

**Estimates, per task and per method** (derived when results are scored, so new prices or parameter counts need no
re-run; `semjoin.cost.estimates`):
- **FLOPs**: about 2 x active parameters per token, over every LLM token (input and output). Qwen3.8-Flash-Next:
  6B active parameters per token (model card: "125B with 6B activated, plus 51B n-gram embedding and 4B MTP"; the
  n-gram embeddings are lookups and MTP is unused). DTT's ByT5: 2 x encoder parameters per input token plus 2 x
  decoder parameters per output token. Attention over the context is not included, so these are lower bounds, and
  the server's prefix cache is not credited (every token counts as computed). CPU methods: none (not a neural model).
- **GPU-hours per task**: the method's allocated GPU-hours shared out over its tasks in proportion to their FLOPs.
  The shares include the server's startup and idle time.
- **Dollars**, two ways:
  - compute: GPU-hours x a GPU-hour price, plus CPU time x a CPU-hour price;
  - API: the same LLM tokens at the model's hosted-API price, i.e. what the calls would cost without our own GPUs.
- Reference prices (checked 2026-12-02; in `semjoin.cost.PRICES`, overridable with `$SEMJOIN_PRICES`):
  - B200 $6.70 per GPU-hour, the median on-demand price across cloud providers (listings range about $3.69-$16);
  - CPU $0.0446 per vCPU-hour of CPU time used (AWS c7i on-demand, us-east-1);
  - Qwen3.8-Flash-Next API $0.15 / $0.47 per million input / output tokens (Alibaba's price, as listed by Artificial
    Analysis).
- Tables: `semjoin compare --cost` adds PFLOP, $ compute and $ API per method; `semjoin cost <run>` lists every task.

**Environment:** host, CPU model, CPUs available, RAM, the Slurm job (id, account, partition, allocation), software
versions, how many tasks ran in parallel, and whether other methods ran at the same time.

**Where it is saved:**
- `<run>/<Task>/run.json`, key `cost`: one task.
- `<run>/resources.jsonl`: one line per `semjoin run` invocation (a resumed run adds a line; every line counts).
- `<run>/summary.json`, keys `cost` (totals) and `per_task_cost`.
- `semjoin compare --cost <runs>` prints one table: task time, CPU time, peak memory, run time, GPU-hours, LLM calls
  and tokens, and the hardware.

- Not a time: `llm.request_seconds` adds up the latencies of concurrent requests (up to 128 at once). It is kept for
  diagnosis only.

**When cost numbers are valid:**
- Times count only when no LLM answer came from the cache (`cold` is true for every task). A new run tag in
  `gpu_run.sbatch` starts with empty cache files for this reason. A resumed run replays part of its answers, so if a
  job is stopped and resumed, re-run under a fresh run tag to get valid times (token counts stay valid either way).
- Only sessions with the run's current settings count; a session that was stopped (time limit, cancel) is still
  recorded, marked `interrupted`. A finished task without a cost record is re-run.
- Each method runs alone (`SEQUENTIAL=1`, the default in both torch job scripts), so its time and GPU-hours are its
  own. Runs that shared a machine with other methods are marked (`co_running`).
- Reported per method: totals over the 50 tasks (wall time, CPU-hours, GPU-hours, tokens), the largest task's peak
  memory, and per-task numbers for plots of cost against problem size. vLLM startup (~10 min) is a fixed cost
  reported once, not per task.
- Results from before 2026-12-02 (the CPU baselines run on a laptop, the AutoFJ `autofj_lg` run, the canaries)
  have no cost records; the final runs on torch replace them.

## 3. Build order

1. Core types, the AutoFJ benchmark loader, metrics and the simple baselines.
2. The AutoFJ wrapper with scores.
3. The AU-Join wrapper, without knowledge.
4. The Auto-Join wrapper and its setup script. Check it on one case from the Auto-Join benchmark first.
5. The LLM client, cache and the LLM join port:
   1. test against a fake LLM;
   2. run a small GPU job on 3 small tasks;
   3. run all 50 tasks.
6. DTT: get and convert the checkpoint on the GPU machine. Check it on the authors' web-table benchmark against the
   paper before running AutoFJ.
7. Optional, only if Freyja is used: the Freyja loader and labeling. The project is developed around AutoFJ.

**Where it runs.**
- **Locally, steps 1–4 and the code of steps 5–6.** Everything except the GPU parts runs on CPU in minutes on a
  laptop: AutoFJ took about 20 minutes and AU-Join about 2 minutes for all 50 tasks. The LLM code is tested against a
  fake LLM.
- **On torch, only the GPU work.** It needs the vLLM server, the shared model and the DTT checkpoint.
- **One canary job on torch** (one B200, under an hour) before the full run. It serves the model, then runs DTT (with
  its LLM-chosen examples) and the LLM join on 3 small tasks. It checks that:
  - outputs are complete and parse correctly;
  - no response hits the token limit;
  - the cache resumes after the job stops.

  It also measures time and tokens per task, which is the input to choosing the shared LLM (Decisions, item 3).
- **Then the full run on torch.** It saves results as it goes and can be resumed.

For steps 2–4, the investigation's prototypes give reference outputs to check the wrappers against. Every code issue
listed in section 1 was checked a second time against the paper and the code (December 2026). One GPU job (1–2
GPUs, a few hours) covers DTT, its LLM variant and every LLM join variant.

## 3b. Implementation status (2026-12-02)

The code is in `src/semjoin` (see `README.md`); cluster scripts in `scripts/torch/`, tool setup in `scripts/setup/`.
Every method runs through `semjoin run`; the tests in `tests/` cover every method (`pytest -q -m "not slow"`). Deviations from the papers' code
that the implementation needed, each documented in its module and switchable where noted:

- **LLM join** (`methods/llm_join.py`): added output-format instructions (`format_hint`; Qwen models ignored the
  paper's format). Version 2 (2026-12-02, to encourage the model to output only the requested format): the
  block prompt says to write only index pairs, nothing else, and only "Finished" when nothing matches; the tuple
  prompt adds 'Reply with only "Yes" or "No".'. Version 1 (one line, block prompt only) was used in the canaries
  (`format_hint_version=1`). Tuple answers read from up to 8 tokens (paper: 1), predicate "the two values refer to
  the same <entity type>", "x:y" accepted as well as "x,y", token sizes measured at the batches' own index widths,
  and runaway answers (off-format, looping on repeated pairs, or overflowing with room for every pair) re-asked in halves instead of forcing a
  full restart. The selectivity estimate grows without a cap, as in Algorithm 3.
- **DTT** (`methods/dtt.py`): examples chosen by the shared LLM (decision 1); decoding cleans tokenization spaces as
  the authors' tester does. `scripts/check_dtt_paper.py` reproduces the paper's web-table/spreadsheet setting
  (50% example split, the authors' per-table direction) to check the checkpoint and wrapper.
- **Auto-Join** (`methods/autojoin.py`): the fuzzy fallback (`autojoin_fuzzy`) caps matches per value at 1 because
  the library's own fallback crashes when the exact join is empty.
- **AutoFJ** (`methods/autofj.py`): the per-pair score is the highest precision target, on a 0.01 grid, at which the
  pair is output; `score >= 0.9` reproduces `join()` exactly.
- **Runner**: tasks that error or never finish count as P = R = 0 in every average; a finished task is reused on
  re-run only if its settings and LLM model are unchanged; `semjoin compare --ref <autofj run>` adds adjusted recall.

## 4. Decisions

1. **Examples for DTT.** DECIDED (2026-12-01): 5 per column pair, chosen by the shared LLM, not removed from scoring;
   reported as an augmented DTT (section 1, DTT).
2. **Thresholds.** DECIDED (2026-12-01): each method's default, plus its best cutoff from the PR curve labeled as an
   upper bound (section 2.5).
3. **The shared local LLM.** DECIDED (2026-12-02): Qwen/Qwen3.8-Flash-Next (MoE, ~6B active, 262k context), served
   with vLLM in non-thinking mode as Qwen's official FP8 build on 2 B200s (`--language-model-only`; bf16 would need 4).
   FP8 confirmed (2026-12-02).
4. **Auto-Join when it finds no transformation.** DECIDED (2026-12-02): report both, plain Auto-Join (returns
   nothing, as in the paper) and `autojoin_fuzzy` (falls back to its fuzzy join on the raw values).
5. **AU-Join knowledge.** Recommended: none as the headline, plus generic tables. LLM-generated synonyms are optional.
6. **AutoFJ function space.** DECIDED (2026-12-02): report both; `autofj_lg` is the main one (macro F1 0.704 vs
   0.681 for `autofj_sm`, same precision).
7. **Extras.** The simple baselines (recommended; nearly free), LOTUS's cascade (optional; a scored LLM baseline). Skip
   CST and TabulaX.
8. **DTT's LLM variant.** Include it with the shared model, raising its output limit from 20 tokens so the longest
   target value fits (a parameter change from the paper). Or drop it.
9. **Freyja.**
   - Whether exact matches are handled before the methods run;
   - whether cells holding several values are split;
   - which column is the reference in each pair.
10. **LLM join deviations** (section 3b). DECIDED (2026-12-02): all approved, with the format instructions
   strengthened (version 2).
11. **How results are reported.** DECIDED (2026-12-02): the main number is F1 at each method's default settings,
   with best F1 (threshold picked on the labels, an upper bound) next to it. Adjusted recall only for methods with
   real scores (AutoFJ large, fuzzy_nn, AU-Join, both Auto-Join variants, DTT), labeled as the AutoFJ paper's metric
   for comparing with that paper; AutoFJ small is the reference and shows its own recall. No AR for the LLM join and
   exact_norm (section 2.5).

## Licenses

| Code | License |
|---|---|
| AutoFJ, AU-Join, the LLM join (llmjoins) | MIT |
| DTT, CST | none (do not copy their code into this repo) |
| Auto-Join DLLs | Microsoft Research License (research use only, no redistribution) |
