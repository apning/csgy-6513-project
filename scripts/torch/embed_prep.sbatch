#!/bin/bash
# CPU job before an embedding-store job (embed_store.sbatch): everything slow or CPU-bound that must not happen on a
# GPU. In order:
#   1. installs sentence-transformers (>= 6.1, with Pillow and torchvision, which EmbeddingGemma 2 needs even text-only)
#      into the venv with every installed package pinned (nothing may move: vLLM and the Qwen3 results depend on
#      them); stops if that does not resolve, or if any installed package changed;
#   2. downloads the models at their pinned commits (MODELS: "repo@commit ..."), without ONNX/OpenVINO files;
#   3. from here offline (as the GPU job): the fast tests;
#   4. each model's checks in float32 on the CPU (CHECK_RUNS: one run per model, the 27B excluded), loaded in
#      parallel threads as the GPU job loads them: the reference vectors the GPU's bf16 checks are compared with;
#   5. every text of every run (RUNS files) on every task tokenized through the production path, one model at a time
#      in bf16: the longest text per model and variant against its limit (a text over it stops everything: fix before
#      the GPU job), token totals (the GPU job's time estimate), each model's load time (the 27B's read from /scratch).
# Results in $OUT. Submit from the logs folder:
#   cd $SCRATCH/semjoin/logs && RUNS="<runs file> ..." CHECK_RUNS="a,b,..." MODELS="repo@sha ..." \
#     sbatch -A <account> ../code/scripts/torch/embed_prep.sbatch
# Slurm account: not set here. Pass -A <account> on the sbatch command line.
#SBATCH --job-name=semjoin-embed-prep
#SBATCH --cpus-per-task=32
#SBATCH --mem=110G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
source "${SEMJOIN_CODE:-$SCRATCH/semjoin/code}/scripts/torch/env.sh"
cd "$SEMJOIN_CODE"
RUNS=${RUNS:?set RUNS to one or more runs files}
CHECK_RUNS=${CHECK_RUNS:?set CHECK_RUNS (one run per model to check on the CPU)}
MODELS=${MODELS:-}
TASKS=${TASKS:-all}
OUT=${OUT:-$SEMJOIN_RESULTS/embed-prep-${SLURM_JOB_ID:-local}}
INSTALL=${INSTALL:-1}
mkdir -p "$OUT"
freeze_code
echo "[prep] $(date -Is) $(hostname) out=$OUT"
grep -m1 "model name" /proc/cpuinfo
RUN_ARGS=(); for f in $RUNS; do RUN_ARGS+=(--runs "@$f"); done
STOP=0
TIME=(); [ -x /usr/bin/time ] && TIME=(/usr/bin/time -v)

# 1. sentence-transformers with everything else pinned
uv pip freeze > "$OUT/freeze-before.txt"
if [ "$INSTALL" = 1 ]; then
  grep -v '^-e \|@ file://' "$OUT/freeze-before.txt" > "$OUT/constraints.txt"
  if ! uv pip install "sentence-transformers>=6.1" pillow torchvision --constraint "$OUT/constraints.txt" \
       > "$OUT/install.log" 2>&1; then
    cat "$OUT/install.log"
    echo "[prep] STOP: sentence-transformers does not install without changing the venv: decide on a new venv"; exit 3
  fi
  cat "$OUT/install.log"
fi
uv pip freeze > "$OUT/freeze-after.txt"
python - "$OUT/freeze-before.txt" "$OUT/freeze-after.txt" <<'PY' || { echo "[prep] STOP: installed packages changed"; exit 3; }
import sys
def read(p):
    return {l.split("==")[0].split(" @ ")[0].lower(): l.strip() for l in open(p) if l.strip() and not l.startswith("-e")}
a, b = read(sys.argv[1]), read(sys.argv[2])
changed = sorted(k for k in a if k in b and a[k] != b[k])
removed = sorted(set(a) - set(b))
print("[prep] added:", sorted(b[k] for k in set(b) - set(a)) or "nothing")
if changed or removed:
    print("[prep] changed:", [(a[k], b[k]) for k in changed], "removed:", removed)
    sys.exit(1)
print("[prep] no installed package changed")
PY
python - <<'PY' || { echo "[prep] STOP: imports failed"; exit 3; }
import importlib
import torch, transformers, sentence_transformers, vllm
print("[prep] torch", torch.__version__, "transformers", transformers.__version__, "sentence-transformers",
      sentence_transformers.__version__, "vllm", vllm.__version__)
for m in ("qwen3", "gemma3", "modernbert", "embedding_gemma2"):
    importlib.import_module(f"transformers.models.{m}.modeling_{m}")
print("[prep] transformers knows qwen3, gemma3, modernbert, embedding_gemma2")
PY

# 2. downloads at the pinned commits
for MR in $MODELS; do
  M=${MR%@*}; R=${MR#*@}
  hf download "$M" --revision "$R" --exclude "onnx/*" --exclude "*.onnx" --exclude "openvino/*" --exclude "*.pth" \
     --exclude "original/*" > /dev/null || { echo "[prep] download of $M FAILED"; STOP=1; continue; }
  python - "$M" "$R" <<'PY' || STOP=1
import glob, json, os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], revision=sys.argv[2], local_files_only=True,  # the same files as downloaded
                      ignore_patterns=["onnx/*", "*.onnx", "openvino/*", "*.pth", "original/*"])
idx = os.path.join(p, "model.safetensors.index.json")
if os.path.exists(idx):
    need = set(json.load(open(idx))["weight_map"].values())
    missing = sorted(f for f in need if not os.path.exists(os.path.join(p, f)))
    if missing:
        sys.exit(f"[prep] {sys.argv[1]}: {len(missing)} shards missing")
size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(p, "**", "*"), recursive=True) if os.path.isfile(f))
print(f"[prep] {sys.argv[1]}@{sys.argv[2][:10]} complete: {size / 1e9:.1f} GB in {p}")
PY
done
[ "$STOP" = 0 ] || { echo "[prep] STOP: downloads failed"; exit 3; }

# 3.-5. offline from here, as in the GPU job
export HF_HUB_OFFLINE=1
python -m pytest -q -m "not slow" tests/test_embed_models.py tests/test_embed.py > "$OUT/pytest.log" 2>&1 \
  || { echo "[prep] tests FAILED"; STOP=1; }
tail -1 "$OUT/pytest.log"
echo "[prep] checks (float32, CPU) $(date -Is)"
"${TIME[@]}" semjoin embed --runs "$CHECK_RUNS" --checks-dir "$OUT/checks_cpu" --device cpu --dtype float32 \
  > "$OUT/checks.log" 2> "$OUT/checks.err" || { echo "[prep] checks FAILED"; STOP=1; }
cat "$OUT/checks.log"; grep -i "Maximum resident\|Elapsed" "$OUT/checks.err"
grep -i "newly initialized\|not initialized\|were not used" "$OUT/checks.err" | head -5
echo "[prep] tokenizing every text $(date -Is)"
"${TIME[@]}" semjoin embed "${RUN_ARGS[@]}" --tasks "$TASKS" --tokenize-report "$OUT/tokenize.json" --device cpu \
  > "$OUT/tokenize.log" 2> "$OUT/tokenize.err" || { echo "[prep] tokenize report FAILED or a text is over its limit"; STOP=1; }
cat "$OUT/tokenize.log"; grep -i "Maximum resident\|Elapsed" "$OUT/tokenize.err"
grep -i "newly initialized\|not initialized\|were not used\|truncat" "$OUT/tokenize.err" | head -5
echo "[prep] done $(date -Is) (stop: $STOP)"
exit "$STOP"
