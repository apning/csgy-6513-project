#!/bin/bash
# GPU job: the embedding methods (semjoin.methods.embed; Qwen3-Embedding nearest neighbour). No LLM server: each
# model size is one process (`semjoin run` with several --method): it loads the model once, and runs its six runs one
# after another (no context: top1, ratio, autofj; then context: the same). The three rules of a variant share one
# embedding computation (the first run encodes, the next two reuse it; their cost records say so and carry the
# standalone cost). Weights come from setup_env.sbatch (MODEL="Qwen/Qwen3-Embedding-0.6B ..."), never
# downloaded here. Resumable: finished tasks are skipped on resubmission. Submit from the logs folder:
#   cd $SCRATCH/semjoin/logs && TASKS=small RUN_TAG=embed-canary sbatch -A <account> ../code/scripts/torch/embed_run.sbatch
# GPU utilization: torch cancels jobs whose GPUs sit idle, so this job does no installs or downloads, loads each model
# once, and runs two tasks at a time (TASK_WORKERS) so one tokenizes and matches on the CPU while the other encodes. A
# utilization log (every UTIL_EVERY seconds) goes to $SEMJOIN_LOGS/<jobid>.gpu_util.csv. The watchdog stops the job
# if no task finishes for WATCH_MIN minutes. CARD_CHECK=1 first checks our encoder against the model cards' example
# scores (scripts/check_embed_card.py); RERANK_CARD_CHECK=1 does the same for Qwen3-Reranker
# (scripts/check_rerank_card.py). The Qwen3-Reranker runs (semjoin.methods.rerank) also run here: METHODS="qwen3rerank_8b_ctx ...".
# Slurm account: not set here. Pass -A <account> on the sbatch command line (or export SBATCH_ACCOUNT).
#SBATCH --job-name=semjoin-embed
#SBATCH --constraint=b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
export HF_HUB_OFFLINE=1                     # weights come from setup_env.sbatch; never download on a GPU
export TOKENIZERS_PARALLELISM=true
source "${SEMJOIN_CODE:-$SCRATCH/semjoin/code}/scripts/torch/env.sh"
cd "$SEMJOIN_CODE"

TASKS=${TASKS:-small}
RUN_TAG=${RUN_TAG:-embed}
SIZES=${SIZES:-"0.6b 4b 8b"}   # one process per size, running its 6 runs (METHODS instead: those, in one process)
METHODS=${METHODS:-}
SETS=${SETS:-}                  # settings for every run, comma-separated key=value (e.g. k=100), passed as --set
TASK_WORKERS=${TASK_WORKERS:-2}
UTIL_EVERY=${UTIL_EVERY:-15}
WATCH_MIN=${WATCH_MIN:-15}
[[ $RUN_TAG =~ ^[A-Za-z0-9._-]+$ && $RUN_TAG != .* ]] || { echo "[embed] bad RUN_TAG '$RUN_TAG'"; exit 2; }
OUT=$SEMJOIN_RESULTS/$RUN_TAG
mkdir -p "$OUT"
exec 9>>"$OUT/.embed_job.lock"   # one job per run tag at a time
flock -n 9 || { echo "[embed] $OUT is in use by another job ($(tail -1 "$OUT/.embed_job.lock" 2>/dev/null)); use another RUN_TAG"; exit 1; }
echo "job ${SLURM_JOB_ID:-local} on $(hostname) since $(date -Is)" >> "$OUT/.embed_job.lock"
freeze_code
echo "[embed] $(date -Is) $(hostname) tasks=$TASKS sizes=$SIZES methods=${METHODS:-default} sets=${SETS:-none} out=$OUT"
python -c "import torch, transformers; print('[embed] torch', torch.__version__, 'transformers', transformers.__version__)"

GPU_UTIL_LOG="$SEMJOIN_LOGS/${SLURM_JOB_ID:-local}.gpu_util.csv"
export SEMJOIN_GPU_UTIL_LOG="$GPU_UTIL_LOG"
echo "timestamp, index, utilization.gpu [%], memory.used [MiB]" > "$GPU_UTIL_LOG"
( while kill -0 $$ 2>/dev/null; do
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader >> "$GPU_UTIL_LOG" 2>&1
    sleep "$UTIL_EVERY"
  done ) 9>&- & disown

RUN_PID=""
WD_PID=""
cleanup() { [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null; true; }
trap cleanup EXIT
# on a stop, the running `semjoin run` gets TERM too, so it records its cost session (up to 20 s)
trap 'echo "[embed] cancelled $(date -Is)"; [ -n "$RUN_PID" ] && kill -TERM "$RUN_PID" 2>/dev/null
      for i in $(seq 1 20); do kill -0 "$RUN_PID" 2>/dev/null || break; sleep 1; done; exit 143' TERM INT

# Watchdog: stop the job if no task finished (no new run.json, no new log line) for WATCH_MIN minutes.
( last=""; stale=0
  while kill -0 $$ 2>/dev/null; do
    sleep 300
    cur="$(find "$OUT" -name run.json 2>/dev/null | wc -l)/$(cat "$OUT"/*.log 2>/dev/null | wc -c)"
    if [ "$cur" = "$last" ]; then stale=$((stale+5)); else stale=0; fi
    last=$cur
    if [ "$stale" -ge "$WATCH_MIN" ]; then
      echo "[embed] watchdog: nothing finished for ${stale} min ($cur); stopping $(date -Is)"; kill -TERM $$; break
    fi
  done ) 9>&- & WD_PID=$!; disown

NAMES=(); FAIL=0
if [ "${CARD_CHECK:-0}" = 1 ]; then   # our encoder vs the model cards' example scores (loads each model once more)
  python scripts/check_embed_card.py Qwen/Qwen3-Embedding-0.6B Qwen/Qwen3-Embedding-4B Qwen/Qwen3-Embedding-8B \
    > "$OUT/card_check.jsonl" 2> "$OUT/card_check.err" 9>&- || { echo "[embed] card check FAILED"; FAIL=1; }
  cat "$OUT/card_check.jsonl"
fi
GROUPS_=()   # each entry: the space-separated methods one process runs
if [ -n "${METHODS// }" ]; then GROUPS_+=("$METHODS"); else
  for sz in $SIZES; do g=""; for c in "" _ctx; do for r in "" _ratio _autofj; do g+="qwen3emb_$sz$c$r "; done; done
    GROUPS_+=("$g"); done
fi
if [ "${RERANK_CARD_CHECK:-0}" = 1 ]; then   # our reranker scoring vs the reranker cards' example (loads each model)
  python scripts/check_rerank_card.py Qwen/Qwen3-Reranker-0.6B Qwen/Qwen3-Reranker-4B Qwen/Qwen3-Reranker-8B \
    > "$OUT/rerank_card_check.jsonl" 2> "$OUT/rerank_card_check.err" 9>&- || { echo "[embed] rerank card check FAILED"; FAIL=1; }
  cat "$OUT/rerank_card_check.jsonl"
fi
for g in "${GROUPS_[@]}"; do
  args=(); for m in $g; do args+=(--method "$m"); NAMES+=("$m"); done
  if [ -n "$SETS" ]; then IFS=, read -ra kv <<< "$SETS"; for x in "${kv[@]}"; do args+=(--set "$x"); done; fi
  log="$OUT/$(echo $g | cut -d' ' -f1).group.log"   # named after the group's first run
  echo "[embed] $g: start $(date -Is)"
  echo "=== job ${SLURM_JOB_ID:-local} $(date -Is): $g ===" >> "$log"   # appended: earlier attempts stay
  semjoin run "${args[@]}" --tasks "$TASKS" --out "$OUT" --workers "$TASK_WORKERS" >> "$log" 2>&1 9>&- &
  RUN_PID=$!
  wait "$RUN_PID" || FAIL=1
  RUN_PID=""
  echo "[embed] group done $(date -Is)"
done
echo "[embed] methods finished $(date -Is) (any task failed: $FAIL)"
for m in "${NAMES[@]}"; do semjoin score "$OUT/$m" || FAIL=1; done
exit "$FAIL"
