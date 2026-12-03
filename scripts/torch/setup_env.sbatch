#!/bin/bash
# CPU-only setup job: everything slow that must NOT happen on a GPU (installs, downloads, image builds).
# Submit from the login node after syncing the code to $SCRATCH/semjoin/code:
#   mkdir -p $SCRATCH/semjoin/logs && cd $SCRATCH/semjoin/logs
#   MODEL=<hf model id> sbatch -A <account> ../code/scripts/torch/setup_env.sbatch
# MODEL is optional: one or more HF model ids, space-separated (the shared LLM, the embedding models), downloaded only
# when set. MODELS_ONLY=1 skips everything else (venv, tools, checkpoint, tests) and only downloads MODEL.
# Slurm account: not set here. Pass -A <account> on the sbatch command line (or export SBATCH_ACCOUNT); on torch
# every job needs one, and which one depends on your group and the GPU type.
#SBATCH --job-name=semjoin-setup
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
source "${SEMJOIN_CODE:-$SCRATCH/semjoin/code}/scripts/torch/env.sh"
cd "$SEMJOIN_CODE"
echo "[setup] $(date -Is) on $(hostname)"

echo "[setup] internet check from the compute node:"
curl -sS -o /dev/null -w "  github %{http_code}\n" https://github.com || echo "  github unreachable"
curl -sS -o /dev/null -w "  huggingface %{http_code}\n" https://huggingface.co || echo "  huggingface unreachable"

MODELS_ONLY=${MODELS_ONLY:-0}
SETUP_FAIL=0
MODEL_FAIL=""   # models whose download or shard check failed
if [ "$MODELS_ONLY" != 1 ]; then
# 1. uv (into $SEMJOIN_ROOT/bin, not $HOME)
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SEMJOIN_ROOT/bin" UV_NO_MODIFY_PATH=1 sh
fi

# 2. one venv for everything: semjoin (+llm, dtt extras) and vLLM, which brings a CUDA build of torch
# Use uv's managed Python, not torch's /usr/bin/python3.12: the system one has no C headers (Python.h), and
# Triton (used by vLLM) compiles a small C helper at startup.
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$SEMJOIN_ROOT/python}
if [ -d "$SEMJOIN_VENV" ] && [[ "$(readlink -f "$SEMJOIN_VENV/bin/python")" == /usr/* ]]; then
  echo "[setup] venv uses the system Python; rebuilding it"; rm -rf "$SEMJOIN_VENV"
fi
[ -d "$SEMJOIN_VENV" ] || uv venv --managed-python --python 3.12 "$SEMJOIN_VENV"
source "$SEMJOIN_VENV/bin/activate"
uv pip install vllm
uv pip install -e ".[llm,dtt,embed,dev]"
uv pip freeze > "$SEMJOIN_LOGS/pip-freeze-${SLURM_JOB_ID:-local}.txt"
python -c "import sysconfig, os; h=os.path.join(sysconfig.get_paths()['include'], 'Python.h'); assert os.path.exists(h), h; print('[setup] Python headers OK:', h)"
python -c "import vllm, torch, transformers; print('[setup] vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"

# 3. external tools for the CPU baselines (a failure here must not block the GPU prerequisites below)
bash scripts/setup/aujoin.sh || { echo "[setup] AU-Join setup FAILED"; SETUP_FAIL=1; }
bash scripts/setup/autojoin.sh || { echo "[setup] Auto-Join setup FAILED"; SETUP_FAIL=1; }

# 4. DTT checkpoint (~6 GB), then the models' weights
bash scripts/setup/dtt_checkpoint.sh || { echo "[setup] DTT checkpoint FAILED"; SETUP_FAIL=1; }
fi
for M in ${MODEL:-}; do
  hf download "$M" --exclude "*.pth" --exclude "original/*" || { echo "[setup] download of $M FAILED"; MODEL_FAIL+="$M "; continue; }
  python - "$M" <<'PY' || MODEL_FAIL+="$M "
import glob, json, os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], local_files_only=True, ignore_patterns=["*.pth", "original/*"])
idx = os.path.join(p, "model.safetensors.index.json")
if os.path.exists(idx):  # every shard the index names must be present
    need = set(json.load(open(idx))["weight_map"].values())
    missing = sorted(f for f in need if not os.path.exists(os.path.join(p, f)))
    if missing:
        sys.exit(f"[setup] model {sys.argv[1]}: {len(missing)} shards missing, e.g. {missing[:3]}")
n = len(glob.glob(os.path.join(p, "*.safetensors")))
print(f"[setup] model {sys.argv[1]} complete in {p}: {n} safetensors files")
PY
done

# 5. fast tests (no GPU needed)
[ "$MODELS_ONLY" = 1 ] || python -m pytest -q -m "not slow" tests || echo "[setup] WARNING: some tests failed"
echo "[setup] done $(date -Is) (external CPU tools failed: $SETUP_FAIL$([ "$MODELS_ONLY" = 1 ] && echo ', not run: MODELS_ONLY=1'); models failed: ${MODEL_FAIL:-none})"
[ -z "$MODEL_FAIL" ] || exit 1
exit "$SETUP_FAIL"
