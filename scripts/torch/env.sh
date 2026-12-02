# Sourced by every torch job script. Everything heavy lives under $SCRATCH (the home quota is 30k files).
# Override any variable by exporting it before sbatch (sbatch passes the environment through by default).

# First, so /etc/profile cannot override the exports below. AU-Join needs Java 17+; torch has openjdk modules (21 runs Java 17 bytecode).
if ! type module >/dev/null 2>&1; then   # batch shells may lack `module`; /etc/profile is not `set -u` safe
  _u=$-; set +u; source /etc/profile >/dev/null || true; [[ $_u == *u* ]] && set -u
fi
if type module >/dev/null 2>&1; then module load openjdk/21.0.3 >/dev/null 2>&1 || true; fi

export SEMJOIN_ROOT=${SEMJOIN_ROOT:-$SCRATCH/semjoin}           # code, env, external binaries, results
export SEMJOIN_HOME=${SEMJOIN_HOME:-$SEMJOIN_ROOT/home}          # jars, DLLs, Mono image, DTT checkpoint
export SEMJOIN_CODE=${SEMJOIN_CODE:-$SEMJOIN_ROOT/code}          # rsync'd copy of this repo
export SEMJOIN_VENV=${SEMJOIN_VENV:-$SEMJOIN_ROOT/venv}
export SEMJOIN_RESULTS=${SEMJOIN_RESULTS:-$SEMJOIN_ROOT/results}
export SEMJOIN_LOGS=${SEMJOIN_LOGS:-$SEMJOIN_ROOT/logs}
export SEMJOIN_LLM_CACHE=${SEMJOIN_LLM_CACHE:-$SEMJOIN_ROOT/cache/llm.sqlite}
export HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/.cache/uv}
# compile/kernel caches default to ~/.cache: keep them off $HOME's 30k-file quota
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SCRATCH/.cache}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$SCRATCH/.cache/vllm}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SCRATCH/.cache/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$SCRATCH/.cache/torchinductor}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$SCRATCH/.cache}
export TMPDIR=${TMPDIR_OVERRIDE:-$SCRATCH/tmp}
export PATH=$SEMJOIN_ROOT/bin:$PATH
mkdir -p "$SEMJOIN_HOME" "$SEMJOIN_RESULTS" "$SEMJOIN_LOGS" "$(dirname "$SEMJOIN_LLM_CACHE")" "$HF_HOME" "$TMPDIR" \
         "$SEMJOIN_ROOT/bin"

export SEMJOIN_JAVA=${SEMJOIN_JAVA:-java}

# Auto-Join runs the official .NET DLL under Mono. torch has no Docker: scripts/setup/autojoin.sh pulls
# $SEMJOIN_HOME/autojoin/mono_6.12.sif and the wrapper auto-detects apptainer (with the right --bind paths).
# Override with SEMJOIN_MONO_CMD only if that fails (template fields: {home}, {work}; see methods/autojoin.py).

if [ -f "$SEMJOIN_VENV/bin/activate" ]; then source "$SEMJOIN_VENV/bin/activate"; fi

# freeze_code: run this job on a private copy of the code, so pushing new code during a run never mixes two versions
# (PYTHONPATH comes before the editable install; task worker processes inherit it).
freeze_code() {
  local snap="$SEMJOIN_ROOT/code-snapshots/${SLURM_JOB_ID:-local-$$}"
  mkdir -p "$snap" && rsync -a --delete --exclude __pycache__ --exclude '*.egg-info' "$SEMJOIN_CODE/src/" "$snap/src/" \
    && export PYTHONPATH="$snap/src${PYTHONPATH:+:$PYTHONPATH}" && echo "[job] code frozen at $snap"
}
