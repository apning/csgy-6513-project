#!/bin/bash
# GPU job: encode every text the embedding runs need into the embedding store (semjoin embed; semjoin.embed_job).
# The GPU only encodes: rules, scoring and result files run later in CPU jobs (store_run.sbatch) that read the
# store. One process: models load one at a time in run order (smallest first; a load must not overlap another load
# or a forward pass, since transformers changes torch's process-wide default dtype while building a model), with
# their weight files read ahead in a second thread; the GPU encodes each model as soon as it is loaded. Each model's
# checks run on the GPU before its first entry, canary tasks first. Weights come from embed_prep.sbatch (never downloaded
# here). Resumable: complete entries are skipped on resubmission (VALIDATE_EXISTING=1: existing entries are read in
# full and broken ones re-encoded). Submit from the logs folder:
#   cd $SCRATCH/semjoin/logs && RUNS="<runs file> ..." STORE=<dir> sbatch -A <account> ../code/scripts/torch/embed_store.sbatch
# GPU utilization log every UTIL_EVERY seconds: $SEMJOIN_LOGS/<jobid>.gpu_util.csv. The watchdog stops the job if
# the progress log (<store>/_progress/<jobid>.jsonl) does not grow for WATCH_MIN minutes.
# Slurm account: not set here. Pass -A <account> on the sbatch command line.
#SBATCH --job-name=semjoin-embstore
#SBATCH --constraint=b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
export HF_HUB_OFFLINE=1                     # never download on a GPU
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
source "${SEMJOIN_CODE:-$SCRATCH/semjoin/code}/scripts/torch/env.sh"
cd "$SEMJOIN_CODE"
RUNS=${RUNS:?set RUNS to one or more runs files}
TASKS=${TASKS:-all}
STORE=${STORE:-$SEMJOIN_ROOT/embstore}
UTIL_EVERY=${UTIL_EVERY:-15}
WATCH_MIN=${WATCH_MIN:-20}
mkdir -p "$STORE/_progress"
exec 9>>"$STORE/.embed_job.lock"   # one encode job per store at a time
flock -n 9 || { echo "[embstore] $STORE is in use by another job ($(tail -1 "$STORE/.embed_job.lock"))"; exit 1; }
echo "job ${SLURM_JOB_ID:-local} on $(hostname) since $(date -Is)" >> "$STORE/.embed_job.lock"
freeze_code
RUN_ARGS=(); for f in $RUNS; do RUN_ARGS+=(--runs "@$f"); done
PROGRESS="$STORE/_progress/${SLURM_JOB_ID:-local}.jsonl"
echo "[embstore] $(date -Is) $(hostname) runs=$RUNS tasks=$TASKS store=$STORE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

GPU_UTIL_LOG="$SEMJOIN_LOGS/${SLURM_JOB_ID:-local}.gpu_util.csv"
echo "timestamp, index, utilization.gpu [%], memory.used [MiB]" > "$GPU_UTIL_LOG"
( while kill -0 $$ 2>/dev/null; do
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader >> "$GPU_UTIL_LOG" 2>&1
    sleep "$UTIL_EVERY"
  done ) 9>&- & disown

RUN_PID=""
WD_PID=""
cleanup() { [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null; true; }
trap cleanup EXIT
trap 'echo "[embstore] stopped $(date -Is)"; [ -n "$RUN_PID" ] && kill -TERM "$RUN_PID" 2>/dev/null; exit 143' TERM INT
# Watchdog: entries are written as they finish; a progress log that stops growing means the job is stuck.
( last=-1; stale=0
  while kill -0 $$ 2>/dev/null; do
    sleep 300
    cur=$(stat -c %s "$PROGRESS" 2>/dev/null || echo 0)
    if [ "$cur" = "$last" ]; then stale=$((stale+5)); else stale=0; fi
    last=$cur
    if [ "$stale" -ge "$WATCH_MIN" ]; then
      echo "[embstore] watchdog: no progress for ${stale} min; stopping $(date -Is)"; kill -TERM $$; break
    fi
  done ) 9>&- & WD_PID=$!; disown

EXTRA=(); [ "${VALIDATE_EXISTING:-0}" = 1 ] && EXTRA+=(--validate-existing)   # after a CPU job reported a broken entry
semjoin embed "${RUN_ARGS[@]}" --tasks "$TASKS" --store "$STORE" --device cuda --log "$PROGRESS" "${EXTRA[@]}" \
  --report "$SEMJOIN_LOGS/${SLURM_JOB_ID:-local}.embstore_summary.json" 9>&- &
RUN_PID=$!
wait "$RUN_PID"; RC=$?
RUN_PID=""
echo "[embstore] finished $(date -Is) (exit $RC)"
exit "$RC"
