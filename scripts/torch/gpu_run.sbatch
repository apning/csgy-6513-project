#!/bin/bash
# GPU job: serve the shared LLM with vLLM (tensor-parallel over the job's GPUs: --gres=gpu:N) and run the GPU
# methods (LLM join, DTT) against it. The GPU type is --constraint below (b200); override it on the sbatch command
# line (e.g. --constraint=h200) with a matching -A account if you have no B200 access.
# Used for both the canary (TASKS=small) and the full run (TASKS=all). Submit from the logs folder:
#   cd $SCRATCH/semjoin/logs && MODEL=<hf model id> TASKS=small RUN_TAG=canary sbatch -A <account> ../code/scripts/torch/gpu_run.sbatch
#
# GPU utilization: torch cancels jobs whose GPUs sit idle. So this job does no installs or downloads
# (setup_env.sbatch does those), starts the server, then keeps it busy: tasks of a method run in parallel
# (TASK_WORKERS) and each method issues its independent LLM calls in parallel. DTT's ByT5 shares the GPUs (its
# tasks are spread over all of them). The watchdog stops the job after 15-25 min without progress, or if vLLM dies.
# Methods run one after another (SEQUENTIAL=1, default) so each method's time, GPU-hours and server token counts are
# its own (cost metrics, docs/baselines-plan.md 2.6); SEQUENTIAL=0 runs them all at once.
# Canary first, in one job: list a method twice, METHODS="m:TaskA,TaskB m" (the second entry skips the finished
# tasks), and set GATE_CMD to a command that checks the first entry's results (e.g. scripts/rerank_gate.py; it sees
# $OUT). If it fails the job stops before the second entry. SEQUENTIAL=1 only.
# A model that needs another vLLM: VLLM_BIN=<absolute path of that venv's vllm> serves it from there (this venv
# still runs the methods). READY_MIN: minutes allowed for the server to become ready (default 15).
# A utilization log (every UTIL_EVERY seconds) goes to $SEMJOIN_LOGS/<jobid>.gpu_util.csv; the server's settings to
# $OUT/server-<jobid>.json. Each run tag gets its own LLM cache files, so a new run tag computes every answer.
# Slurm account: not set here. Pass -A <account> on the sbatch command line (or export SBATCH_ACCOUNT); on torch
# every job needs one, and which one depends on your group and the GPU type.
#SBATCH --job-name=semjoin-gpu
#SBATCH --constraint=b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn   # before any Python/CUDA
export HF_HUB_OFFLINE=1                     # weights come from setup_env.sbatch; never download on a GPU
source "${SEMJOIN_CODE:-$SCRATCH/semjoin/code}/scripts/torch/env.sh"
cd "$SEMJOIN_CODE"

: "${MODEL:?set MODEL to the shared LLM (HF id, downloaded by setup_env.sbatch)}"
TASKS=${TASKS:-small}
RUN_TAG=${RUN_TAG:-run}
METHODS=${METHODS:-"llm_join dtt"}         # entries may be method:Task1,Task2 to override TASKS for that method
RESUME_CHECK=${RESUME_CHECK:-0}            # 1 = afterwards, re-run llm_join on one task from the cache only
SETS=${SETS:-}                             # settings for every method, comma-separated key=value, passed as --set
SETARGS=()
if [ -n "$SETS" ]; then IFS=, read -ra _kv <<< "$SETS"; for x in "${_kv[@]}"; do SETARGS+=(--set "$x"); done; fi
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPU_MEM=${GPU_MEM:-0.80}               # leave room on the GPU for DTT's ByT5
TASK_WORKERS=${TASK_WORKERS:-8}         # tasks in flight per method
SEQUENTIAL=${SEQUENTIAL:-1}             # 1 = one method at a time (clean per-method cost)
UTIL_EVERY=${UTIL_EVERY:-15}            # seconds between GPU utilization readings
VLLM_BIN=${VLLM_BIN:-vllm}              # an absolute path: another venv's vllm (the server only)
READY_MIN=${READY_MIN:-15}              # minutes allowed for weights + compile
GATE_CMD=${GATE_CMD:-}                  # run after the first METHODS entry; a failure stops the job
export SEMJOIN_LLM_CONCURRENCY=${SEMJOIN_LLM_CONCURRENCY:-128}
[[ $RUN_TAG =~ ^[A-Za-z0-9._-]+$ && $RUN_TAG != .* ]] || { echo "[job] bad RUN_TAG '$RUN_TAG'"; exit 2; }
[ -n "${METHODS// }" ] || { echo "[job] no METHODS"; exit 2; }
OUT=$SEMJOIN_RESULTS/$RUN_TAG
mkdir -p "$OUT"
# one job per run tag at a time: two jobs would share result folders and SQLite cache files over NFS. (Whether flock
# holds across nodes depends on the /scratch mount; within a node it always does.) Children close fd 9 (9>&-).
exec 9>>"$OUT/.gpu_job.lock"
flock -n 9 || { echo "[job] $OUT is in use by another job ($(tail -1 "$OUT/.gpu_job.lock" 2>/dev/null)); use another RUN_TAG"; exit 1; }
echo "job ${SLURM_JOB_ID:-local} on $(hostname) since $(date -Is)" >> "$OUT/.gpu_job.lock"
freeze_code
rm -f "$OUT/.watchdog_off"
echo "[job] $(date -Is) $(hostname) model=$MODEL tasks=$TASKS methods=$METHODS sets=${SETS:-none} out=$OUT"

# GPU utilization log (Slurm keeps only the latest reading); the runner also summarizes it per method run
GPU_UTIL_LOG="$SEMJOIN_LOGS/${SLURM_JOB_ID:-local}.gpu_util.csv"
export SEMJOIN_GPU_UTIL_LOG="$GPU_UTIL_LOG"
echo "timestamp, index, utilization.gpu [%], memory.used [MiB]" > "$GPU_UTIL_LOG"
( while kill -0 $$ 2>/dev/null; do
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader >> "$GPU_UTIL_LOG" 2>&1
    sleep "$UTIL_EVERY"
  done ) 9>&- & disown

PORT=$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")
VLLM_PID=""
WD_PIDS=()   # watchdog and health checker: stopped first at exit, so they never mistake the shutdown for a crash
cleanup() { trap - TERM INT; local w; for w in "${WD_PIDS[@]}"; do kill "$w" 2>/dev/null; done
  [ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null; sleep 5; kill -9 "$VLLM_PID" 2>/dev/null; true; }
trap cleanup EXIT
RUN_PIDS=()   # running `semjoin run` processes: on a stop they get TERM too, so each records its cost session
stop_runs() { local p i; for p in "${RUN_PIDS[@]}"; do   # only our own still-running children
  [ "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')" = "$$" ] && kill -TERM "$p" 2>/dev/null; done
  for i in $(seq 1 20); do   # up to 20 s (within Slurm's kill wait) for them to write their records
    local alive=0; for p in "${RUN_PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break; sleep 1; done; true; }
trap 'echo "[job] cancelled $(date -Is)"; stop_runs; exit 143' TERM INT

# tensor parallel over all GPUs of the job (sbatch --gres=gpu:N on the command line overrides the 1 above)
TP=${TP:-$(nvidia-smi -L | wc -l)}
read -ra EXTRA <<< "${EXTRA_VLLM_ARGS:-}"   # space-separated; arguments containing spaces are not supported
VLLM_LOG="$SEMJOIN_LOGS/${SLURM_JOB_ID:-local}.vllm.log"
T_LAUNCH=$(date +%s)
SERVE=("$VLLM_BIN")   # another venv's server must not see this venv or the frozen code
[[ "$VLLM_BIN" == /* ]] && SERVE=(env -u VIRTUAL_ENV -u PYTHONPATH PATH="$(dirname "$VLLM_BIN"):$PATH" "$VLLM_BIN")
"${SERVE[@]}" serve "$MODEL" --host 127.0.0.1 --port "$PORT" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM" \
  --tensor-parallel-size "$TP" --served-model-name "$MODEL" "${EXTRA[@]}" > "$SEMJOIN_LOGS/${SLURM_JOB_ID:-local}.vllm.log" 2>&1 9>&- &
VLLM_PID=$!
for i in $(seq 1 $((READY_MIN * 12))); do   # weights + compile
  curl -sf --max-time 10 "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 "$VLLM_PID" 2>/dev/null || { echo "[job] vLLM died; see vllm.log"; tail -50 "$SEMJOIN_LOGS/${SLURM_JOB_ID:-local}.vllm.log"; exit 1; }
  sleep 5
done
curl -sf --max-time 10 "http://127.0.0.1:$PORT/health" >/dev/null || { echo "[job] vLLM not ready after $READY_MIN min"; exit 1; }
curl -sf --max-time 30 "http://127.0.0.1:$PORT/v1/models" | grep -q . || { echo "[job] vLLM answers /health but not /v1/models"; exit 1; }
echo "[job] vLLM ready $(date -Is)"
T_READY=$(date +%s)

# the server's settings, for the cost records (semjoin.cost reads $SEMJOIN_SERVER_INFO)
export SEMJOIN_SERVER_INFO="$OUT/server-${SLURM_JOB_ID:-local}.json"
SERVER_VERSION=$(curl -sf --max-time 30 "http://127.0.0.1:$PORT/version" | python -c "import json,sys; print(json.load(sys.stdin)['version'])")
echo "[job] server: vLLM ${SERVER_VERSION:-unknown} ($VLLM_BIN)"
grep -m1 -o "speculative_config=[^,]*" "$VLLM_LOG"; grep -m1 -o "reasoning_parser='[^']*'" "$VLLM_LOG"
SERVER_VERSION="$SERVER_VERSION" VLLM_BIN="$VLLM_BIN" \
MODEL="$MODEL" TP="$TP" MAX_MODEL_LEN="$MAX_MODEL_LEN" GPU_MEM="$GPU_MEM" STARTUP_S=$((T_READY - T_LAUNCH)) \
  EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}" VLLM_LOG="$VLLM_LOG" python - > "$SEMJOIN_SERVER_INFO" <<'PY'
import json, os, re
from importlib.metadata import version
e = os.environ
log = open(e["VLLM_LOG"], errors="replace").read().splitlines()
keep = [l.strip() for l in log if re.search(r"Model loading took|KV cache|Maximum concurrency|weights took|quantiz",
                                            l, re.I)][:20]
print(json.dumps({"model": e["MODEL"], "server": "vllm", "vllm_version": e["SERVER_VERSION"] or version("vllm"),
                  "vllm_bin": e["VLLM_BIN"],
                  "tensor_parallel": int(e["TP"]), "max_model_len": int(e["MAX_MODEL_LEN"]),
                  "gpu_memory_utilization": float(e["GPU_MEM"]), "extra_args": e["EXTRA_VLLM_ARGS"],
                  "startup_seconds": int(e["STARTUP_S"]), "log_lines": keep}, indent=1))
PY

export SEMJOIN_LLM_BASE_URL="http://127.0.0.1:$PORT/v1" SEMJOIN_LLM_MODEL="$MODEL"

MDIRS=(); MLOGS=()
for entry in $METHODS; do MDIRS+=("$OUT/${entry%%:*}"); MLOGS+=("$OUT/${entry%%:*}.log"); done
# Health check every 30 s: a dead vLLM (process gone, or /health failing twice in a row) stops the job at once,
# before the remaining tasks fail one by one
( fails=0
  while kill -0 $$ 2>/dev/null; do
    sleep 30
    if kill -0 "$VLLM_PID" 2>/dev/null && curl -sf --max-time 10 "http://127.0.0.1:$PORT/health" >/dev/null; then
      fails=0
    else
      fails=$((fails+1))
    fi
    if [ "$fails" -ge 2 ]; then echo "[job] health: vLLM is down; stopping $(date -Is)"; kill -TERM $$; break; fi
  done ) 9>&- & WD_PIDS+=($!); disown

# Watchdog: a hung server (e.g. a stuck tensor-parallel collective) keeps /health green while nothing happens. Every
# 5 min, compare vLLM's generated-token counter and the number of finished tasks; if neither moved for 15 min, stop
# the job instead of holding the GPUs.
WATCH_MIN=${WATCH_MIN:-15}
( last=""; stale=0
  while kill -0 $$ 2>/dev/null; do
    sleep 300
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "[job] watchdog: vLLM died; stopping $(date -Is)"; kill -TERM $$; break; }
    tok=$(curl -s --max-time 20 "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:generation_tokens_total/{s+=$NF} END{printf "%d", s}')
    # only this job's methods count as progress (another job's files in the same run tag must not hide a hang)
    done_n=$(find "${MDIRS[@]}" -name run.json 2>/dev/null | wc -l)
    logb=$(cat "${MLOGS[@]}" 2>/dev/null | wc -c)   # the runner logs a line per finished task (also re-runs)
    newest=$(find "${MDIRS[@]}" -name run.json -newermt "6 minutes ago" 2>/dev/null | wc -l)
    cur="$tok/$done_n/$logb/$newest"
    [ -f "$OUT/.watchdog_off" ] && { stale=0; last=""; continue; }
    if [ "$cur" = "$last" ]; then stale=$((stale+5)); else stale=0; fi
    last=$cur
    if [ "$stale" -ge "$WATCH_MIN" ]; then
      echo "[job] watchdog: no generated tokens and no finished task for ${stale} min ($cur); stopping $(date -Is)"
      kill -TERM $$; break
    fi
  done ) 9>&- & WD_PIDS+=($!); disown
PIDS=()
NAMES=()
FAIL=0
CACHE_BASE="${SEMJOIN_LLM_CACHE%.sqlite}"
cache_for() { [ "$SEMJOIN_LLM_CACHE" = off ] && echo off || echo "$CACHE_BASE.$RUN_TAG.$1.sqlite"; }
[ "$SEQUENTIAL" = 1 ] || export SEMJOIN_CO_RUNNING="$METHODS"   # recorded with the cost: times are shared
for entry in $METHODS; do
  m=${entry%%:*}; t=$TASKS; [[ "$entry" == *:* ]] && t=${entry#*:}
  NAMES+=("$m")
  echo "[job] $m start $(date -Is)"
  # one cache file per run tag and method: SQLite WAL on a network filesystem is not safe across processes, and a
  # new run tag must not replay another run's answers (its times would not be compute times)
  echo "=== job ${SLURM_JOB_ID:-local} $(date -Is) ===" >> "$OUT/$m.log"   # appended: earlier attempts stay
  SEMJOIN_LLM_CACHE="$(cache_for "$m")" \
    semjoin run --method "$m" --tasks "$t" --out "$OUT" --workers "$TASK_WORKERS" "${SETARGS[@]}" >> "$OUT/$m.log" 2>&1 9>&- &
  RUN_PIDS+=($!)
  if [ "$SEQUENTIAL" = 1 ]; then
    wait $! || FAIL=1
    RUN_PIDS=()   # finished: its PID may be reused, so the stop trap must not signal it
    echo "[job] $m done $(date -Is)"
    if [ -n "$GATE_CMD" ]; then   # after the first entry (the canary tasks) only
      if OUT="$OUT" bash -c "$GATE_CMD" > "$OUT/gate-${SLURM_JOB_ID:-local}.txt" 2>&1; then
        cat "$OUT/gate-${SLURM_JOB_ID:-local}.txt"
      else
        cat "$OUT/gate-${SLURM_JOB_ID:-local}.txt"; echo "[job] gate FAILED: stopping before the remaining tasks"; exit 1
      fi
      GATE_CMD=""
    fi
  else
    PIDS+=($!)
  fi
done
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
if [ -n "${DTT_PAPER_CHECK:-}" ]; then   # path to the authors' FF_AJ folder: reproduce DTT's Table 1 (WT, SS)
  touch "$OUT/.watchdog_off"   # no vLLM traffic and no run.json during this check: not a hang
  python scripts/check_dtt_paper.py "$DTT_PAPER_CHECK" --out "$OUT/dtt_paper_check.json" > "$OUT/dtt_paper_check.log" 2>&1 || FAIL=1
fi
echo "[job] methods finished $(date -Is) (any task failed: $FAIL)"
for m in "${NAMES[@]}"; do semjoin score "$OUT/$m" || FAIL=1; done

if [ "$RESUME_CHECK" = 1 ]; then   # every call must now come from the cache (needs Galaxy among the tasks run)
  SEMJOIN_LLM_CACHE="$(cache_for llm_join)" semjoin run --method llm_join --tasks Galaxy \
    --out "$OUT/resume_check" --run-name llm_join --no-resume > /dev/null 2>&1
  python -c "import json,sys; m=json.load(open(sys.argv[1]))['meta']['llm']; ok=m['calls']==m['cached_calls']; print('[job] resume check: calls', m['calls'], 'cached', m['cached_calls'], 'OK' if ok else 'FAIL'); sys.exit(0 if ok else 1)" \
    "$OUT/resume_check/llm_join/Galaxy/run.json" || { echo "[job] resume check failed"; FAIL=1; }
fi
exit "$FAIL"
