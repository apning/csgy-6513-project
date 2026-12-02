#!/bin/bash
# CPU job: run the CPU baselines on the AutoFJ tasks, each task in its own process (so its CPU time and peak memory
# are recorded, docs/baselines-plan.md 2.6). Methods run one after another (SEQUENTIAL=1, default: each method's
# times are its own); SEQUENTIAL=0 runs them concurrently (faster, but times are shared and marked so).
# Resumable: finished tasks are skipped on resubmission. Submit from the logs folder:
#   cd $SCRATCH/semjoin/logs && RUN_TAG=full TASKS=all sbatch -A <account> ../code/scripts/torch/cpu_run.sbatch
# METHODS entries are method:workers[:key=value,key=value] (settings passed with --set).
# Slurm account: not set here. Pass -A <account> on the sbatch command line (or export SBATCH_ACCOUNT); on torch
# every job needs one, and which one depends on your group.
#SBATCH --job-name=semjoin-cpu
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
source "${SEMJOIN_CODE:-$SCRATCH/semjoin/code}/scripts/torch/env.sh"
cd "$SEMJOIN_CODE"

TASKS=${TASKS:-all}
RUN_TAG=${RUN_TAG:-full}
METHODS=${METHODS:-"exact_norm:1 fuzzy_nn:4 aujoin:4 autofj:4:n_jobs=8 autofj_lg:4:n_jobs=8 autojoin:12 autojoin_fuzzy:12"}
SEQUENTIAL=${SEQUENTIAL:-1}
[ "$SEQUENTIAL" = 1 ] || export SEMJOIN_CO_RUNNING="$METHODS"
[[ $RUN_TAG =~ ^[A-Za-z0-9._-]+$ && $RUN_TAG != .* ]] || { echo "[cpu] bad RUN_TAG '$RUN_TAG'"; exit 2; }
[ -n "${METHODS// }" ] || { echo "[cpu] no METHODS"; exit 2; }
OUT=$SEMJOIN_RESULTS/$RUN_TAG
mkdir -p "$OUT"
exec 9>>"$OUT/.cpu_job.lock"   # one CPU job per run tag at a time
flock -n 9 || { echo "[cpu] $OUT is in use by another CPU job ($(cat "$OUT/.cpu_job.lock" 2>/dev/null | tail -1))"; exit 1; }
echo "job ${SLURM_JOB_ID:-local} on $(hostname) since $(date -Is)" >> "$OUT/.cpu_job.lock"
freeze_code
echo "[cpu] $(date -Is) $(hostname) tasks=$TASKS methods=$METHODS out=$OUT"

PIDS=(); NAMES=(); FAIL=0
for entry in $METHODS; do
  IFS=: read -r m w sets <<< "$entry"
  args=()
  if [ -n "${sets:-}" ]; then IFS=, read -ra kv <<< "$sets"; for x in "${kv[@]}"; do args+=(--set "$x"); done; fi
  NAMES+=("$m")
  echo "=== job ${SLURM_JOB_ID:-local} $(date -Is) ===" >> "$OUT/$m.log"   # appended: earlier attempts stay
  semjoin run --method "$m" --tasks "$TASKS" --out "$OUT" --workers "${w:-1}" --executor process "${args[@]}" \
    >> "$OUT/$m.log" 2>&1 9>&- &
  if [ "$SEQUENTIAL" = 1 ]; then wait $! || FAIL=1; else PIDS+=($!); fi
done
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
echo "[cpu] methods finished $(date -Is) (any task failed: $FAIL)"
for m in "${NAMES[@]}"; do semjoin score "$OUT/$m" || FAIL=1; done
exit "$FAIL"
