#!/bin/bash
# CPU job: the embedding runs, reading every embedding from the store that embed_store.sbatch writes (never encodes;
# a missing entry fails its task). Each line of the RUNS files is one model group, run as one process (imports paid
# once per group); all groups run at the same time. Then every run is scored.
# Waiting for the GPU job: with ENCODE_JOB=<jobid> and WAIT_MIN > 0, first waits (polling every minute) until every
# entry the runs need on TASKS is complete, or the GPU job is no longer pending or running, or WAIT_MIN minutes pass.
# Then it checks every entry (shape, finite values, norm 1) and stops if any is missing or broken (resubmit the GPU
# job to finish them). Optional: PREP_CHECKS=<dir of CPU float32 check vectors> compares them with the GPU's;
# REGRESSION="<reference run folder>:<run> ..." compares a run's matches with an earlier run's (scripts/compare_matches.py).
# Submit from the logs folder:
#   cd $SCRATCH/semjoin/logs && RUNS="<runs file> ..." STORE=<dir> RUN_TAG=<tag> sbatch -A <account> ../code/scripts/torch/store_run.sbatch
# Slurm account: not set here. Pass -A <account> on the sbatch command line.
#SBATCH --job-name=semjoin-storerun
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
export HF_HUB_OFFLINE=1
source "${SEMJOIN_CODE:-$SCRATCH/semjoin/code}/scripts/torch/env.sh"
cd "$SEMJOIN_CODE"
RUNS=${RUNS:?set RUNS to one or more runs files}
TASKS=${TASKS:-all}
STORE=${STORE:-$SEMJOIN_ROOT/embstore}
RUN_TAG=${RUN_TAG:?set RUN_TAG}
ENCODE_JOB=${ENCODE_JOB:-}
WAIT_MIN=${WAIT_MIN:-0}
WORKERS=${WORKERS:-2}
[[ $RUN_TAG =~ ^[A-Za-z0-9._-]+$ && $RUN_TAG != .* ]] || { echo "[storerun] bad RUN_TAG '$RUN_TAG'"; exit 2; }
OUT=$SEMJOIN_RESULTS/$RUN_TAG
mkdir -p "$OUT"
exec 9>>"$OUT/.storerun.lock"
flock -n 9 || { echo "[storerun] $OUT is in use by another job"; exit 1; }
echo "job ${SLURM_JOB_ID:-local} on $(hostname) since $(date -Is)" >> "$OUT/.storerun.lock"
freeze_code
RUN_ARGS=(); for f in $RUNS; do RUN_ARGS+=(--runs "@$f"); done
echo "[storerun] $(date -Is) $(hostname) runs=$RUNS tasks=$TASKS store=$STORE out=$OUT encode_job=${ENCODE_JOB:-none}"

# 1. wait for the entries
deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
while [ "$WAIT_MIN" -gt 0 ]; do
  if semjoin embed "${RUN_ARGS[@]}" --tasks "$TASKS" --store "$STORE" --check-only --no-validate > "$OUT/wait.log" 2>&1; then
    echo "[storerun] $(date -Is) all entries written"; break
  fi
  echo "[storerun] $(head -1 "$OUT/wait.log")"
  if [ -n "$ENCODE_JOB" ]; then   # stop waiting only when Slurm says the encode job has ended
    if st=$(squeue -h -j "$ENCODE_JOB" -o %T 2>/dev/null) && [ -n "$st" ]; then st=$(echo "$st" | head -1)
    else st=$(sacct -X -n -P -j "$ENCODE_JOB" -o State 2>/dev/null | head -1 | cut -d' ' -f1); fi
    case "$st" in
      PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED|"") ;;   # "" = Slurm did not answer: keep waiting
      *) echo "[storerun] encode job $ENCODE_JOB is $st"; break ;;
    esac
  fi
  [ "$(date +%s)" -lt "$deadline" ] || { echo "[storerun] waited $WAIT_MIN min"; break; }
  sleep 60
done
semjoin embed "${RUN_ARGS[@]}" --tasks "$TASKS" --store "$STORE" --check-only --report "$OUT/store_check.json" 9>&- \
  || { echo "[storerun] STOP: entries missing or broken (see $OUT/store_check.json); resubmit the encode job"; exit 1; }

# 2. GPU (bf16) check vectors vs the CPU's float32 ones; the GPU's check reports
if [ -n "${PREP_CHECKS:-}" ]; then
  semjoin embed "${RUN_ARGS[@]}" --compare-checks "$PREP_CHECKS" "$STORE/_checks" > "$OUT/checks_compare.json" \
    || echo "[storerun] WARNING: GPU and CPU check vectors differ (see $OUT/checks_compare.json)"
fi
python - "$STORE/_checks" <<'PY' > "$OUT/checks_gpu.txt"
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/*/*_cuda_*.json")):
    r = json.load(open(f))
    print(r["model"], "OK" if r["ok"] else "FAILED", [c["name"] for c in r["checks"] if not c["ok"]])
PY
cat "$OUT/checks_gpu.txt"

# 3. the runs: one process per line of the runs files, all at once
GROUPS_=(); for f in $RUNS; do while IFS= read -r line; do
  line=${line%%#*}; [ -n "${line// }" ] && GROUPS_+=("$line"); done < "$f"; done
NG=${#GROUPS_[@]}
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / (NG * WORKERS) > 0 ? ${SLURM_CPUS_PER_TASK:-32} / (NG * WORKERS) : 1 ))
echo "[storerun] $NG groups x $WORKERS workers, OMP_NUM_THREADS=$OMP_NUM_THREADS"
PIDS=(); NAMES=(); FAIL=0
for g in "${GROUPS_[@]}"; do
  args=(); for m in $g; do args+=(--method "$m"); NAMES+=("$m"); done
  log="$OUT/$(echo $g | cut -d' ' -f1).group.log"
  echo "=== job ${SLURM_JOB_ID:-local} $(date -Is): $g ===" >> "$log"
  semjoin run "${args[@]}" --tasks "$TASKS" --out "$OUT" --workers "$WORKERS" --set "store=$STORE" \
    --set dtype=bfloat16 >> "$log" 2>&1 9>&- &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
echo "[storerun] runs finished $(date -Is) (any task failed: $FAIL)"
for m in "${NAMES[@]}"; do semjoin score "$OUT/$m" > "$OUT/$m.score.txt" 2>&1 || FAIL=1; head -3 "$OUT/$m.score.txt"; done

# 4. regression against earlier runs
for x in ${REGRESSION:-}; do
  ref=${x%:*}; run=${x##*:}
  python scripts/compare_matches.py "$ref" "$OUT/$run" --tol "${REGRESSION_TOL:-0}" > "$OUT/regression_$run.json" \
    && echo "[storerun] regression $run: SAME as $ref" || { echo "[storerun] regression $run: DIFFERENT from $ref"; FAIL=1; }
  head -c 600 "$OUT/regression_$run.json"; echo
done
exit "$FAIL"
