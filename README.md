# semjoin

Value matching (semantic joins) between two columns: baselines and our own methods behind one interface, evaluated
on the AutoFJ benchmark (50 tasks, shipped inside `autofj`). Design and decisions: `docs/baselines-plan.md`.

## Install

Python 3.11 or newer (tested with 3.12). With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"   # core + CPU baselines
source .venv/bin/activate                                                             # puts `semjoin` on PATH
```

Without uv: `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"` (Python 3.11+), then activate the same
way. Extras: `.[llm]` for the LLM methods (OpenAI client + transformers, to talk to a vLLM server); DTT needs
`.[llm,dtt]` (torch, transformers), its checkpoint, and a running LLM server too, because its examples are chosen by
the LLM; `.[bdikit]` for the BDIKit adapter.

Tests: `pytest -q -m "not slow"` (~30 s). Plain `pytest -q` also runs the slow tests; they skip tools that are not
installed.

External tools (downloaded into `$SEMJOIN_HOME`, default `~/.cache/semjoin`, never into the repo):
- `scripts/setup/aujoin.sh`: AU-Join. Needs Java 8+ (tested with 17), git and internet; takes ~3 min (it downloads
  its own Maven).
- `scripts/setup/autojoin.sh`: Auto-Join's research-only DLLs, run under Mono via Docker or Apptainer/Singularity.
- `scripts/setup/dtt_checkpoint.sh`: the DTT checkpoint (6 GB; run it on the cluster).

## Run

```bash
semjoin tasks                                         # the 50 AutoFJ tasks
semjoin methods                                       # registered methods
semjoin run --method fuzzy_nn --tasks small --out results   # small = Galaxy, TennisTournament, RugbyLeague
semjoin run --method autofj --tasks small --out results     # the reference for --ref (~30 s; ~20 min for all)
semjoin run --method aujoin --tasks all --out results --set theta=0.7 --workers 4 --executor process  # 0.7 = default
semjoin score results/fuzzy_nn                        # re-score one run
semjoin compare results/* --ref results/autofj        # one table across runs (--ref adds adjusted recall)
semjoin compare results/* --cost                      # ... plus the cost table
semjoin cost results/fuzzy_nn                         # cost per task
```

Each run writes `results/<run>/config.json` (method, settings, tasks), `<Task>/matches.jsonl` (every scored
candidate) and `<Task>/run.json` (status, settings, method diagnostics, metrics, cost), plus `resources.jsonl` (one
line per `semjoin run`) and `summary.json`. Finished tasks are skipped on re-run; tasks finished under other
settings are re-run (and until then counted as failed, never mixed in).

Metrics (`semjoin.metrics`): P/R/F1 of the method's own output; the same after a "best target per source" filter;
the AutoFJ paper's own per-source-value score (a source value counts as right only if its set of predicted targets
is exactly right); and from all scored candidates, average precision and the best F1 over thresholds (an upper
bound: the threshold is picked on the labels). `--ref` adds the AutoFJ paper's adjusted recall.

Cost (`semjoin.cost`, defined in `docs/baselines-plan.md` section 2.6): run time, CPU time, peak memory, LLM calls and
tokens, GPU-hours, and estimates of FLOPs and dollars, per task and per method. CPU time and peak memory per task
need `--executor process` (with the default thread executor, tasks share one process: CPU time is per run). The
records include the host name and, on Slurm, the account: check before sharing result files publicly.

LLM methods use a vLLM server through `semjoin.llm.LLMClient`: start one (`vllm serve <model> --port 8000`), then
set `SEMJOIN_LLM_BASE_URL=http://localhost:8000/v1` and `SEMJOIN_LLM_MODEL=<model>`. Responses are cached in SQLite
(`SEMJOIN_LLM_CACHE`, default `./.semjoin_cache/llm.sqlite` relative to the current folder).

## On the NYU torch cluster

First time, in order:

```bash
SEMJOIN_SSH_HOST=<host> bash scripts/torch/push_code.sh          # on your machine: code -> $SCRATCH/semjoin/code
# on the cluster:
mkdir -p $SCRATCH/semjoin/logs && cd $SCRATCH/semjoin/logs
MODEL=Qwen/Qwen3.8-Flash-Next-FP8 sbatch -A <account> ../code/scripts/torch/setup_env.sbatch   # CPU job, ~1 h
# then cpu_run.sbatch and gpu_run.sbatch (below)
```

`scripts/torch/`:
- `push_code.sh` (run locally): copy the code to `$SCRATCH/semjoin/code` on the cluster with rsync over ssh
  (`SEMJOIN_SSH_HOST=<host>`).
- The job scripts name no Slurm account: pass `-A <account>` to every `sbatch` (or export `SBATCH_ACCOUNT`).
- `setup_env.sbatch` (CPU job): venv on a managed Python with vLLM, the external tools, the DTT checkpoint and
  `MODEL`'s weights. All downloads happen here, never in a GPU job. Tools go to `$SCRATCH/semjoin/home`.
- `gpu_run.sbatch`: serves `MODEL` with vLLM and runs the GPU methods (`METHODS`, default `llm_join dtt`) on `TASKS`,
  one method at a time. It logs GPU utilization every 15 s and stops itself if nothing progresses for 15-25 minutes
  or vLLM dies. It asks for B200s (`--constraint=b200`); without B200 access, pass another GPU type on the command
  line (e.g. `--constraint=h200`) with a matching `-A`.
- `cpu_run.sbatch`: the CPU baselines, one crash-isolated process per task, one method at a time.

Example (shared LLM Qwen3.8-Flash-Next, official FP8 build on 2 B200s):

```bash
cd $SCRATCH/semjoin/logs
MODEL=Qwen/Qwen3.8-Flash-Next-FP8 EXTRA_VLLM_ARGS=--language-model-only TASKS=all RUN_TAG=final \
  sbatch -A <account> --gres=gpu:2 --cpus-per-task=32 --mem=320G --time=06:00:00 ../code/scripts/torch/gpu_run.sbatch
```

Runs resume: a finished task is skipped if its settings and model are unchanged, and every LLM answer is cached.
`scripts/check_dtt_paper.py` checks the DTT checkpoint against the paper's web-table/spreadsheet numbers.

## Adding your own method

```python
# mymethods/mine.py
from dataclasses import dataclass
from rapidfuzz import fuzz
from semjoin import Match, MatchResult, ValueMatcher

class MyMatcher(ValueMatcher):
    name = "mine"
    fingerprint_env = ()          # env vars that change your results; () if it never calls the shared LLM

    @dataclass
    class Config:                 # defaults are the settings you report as "default"
        threshold: float = 0.5

    def __init__(self, config=None):
        super().__init__(config or self.Config())

    def match(self, source, target, *, examples=None, context=None):
        # source: messy values, target: reference values (both cleaned, distinct strings)
        # return every candidate you scored; selected=True marks your actual answer
        ms = []
        for s in source:
            best = max(target, key=lambda t: fuzz.ratio(s, t))
            score = fuzz.ratio(s, best) / 100
            ms.append(Match(s, best, score, selected=score >= self.config.threshold))
        return MatchResult(ms, meta={"anything": "json-serializable"})
```

Run it from the folder that contains `mymethods/`: `PYTHONPATH=. semjoin run --method mymethods.mine:MyMatcher
--tasks all --out results --run-name mine` (or register a short name in `src/semjoin/registry.py` `METHODS`). If it calls an LLM, use
`semjoin.llm.LLMClient` (one instance per `match` call, created in `match`), so its calls, tokens and cost are counted
like the LLM baselines'. Return a score on every candidate to get PR curves.
A BDIKit value matcher wrapping it: `semjoin.adapters.bdikit.as_bdikit(MyMatcher())`.
