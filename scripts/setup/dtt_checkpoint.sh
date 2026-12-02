#!/usr/bin/env bash
# Get DTT's released model (Dargahi Nobari & Rafiei, SIGMOD 2024) and convert it to a Hugging Face folder.
#
#   bash scripts/setup/dtt_checkpoint.sh          (run in a CPU job on the cluster, with the semjoin venv active)
#
# Source: the authors' README (github.com/arashdn/dtt, "models" section) links one Google Drive file,
#   https://drive.google.com/file/d/1_7xtf9p7DZqPxbjYkRsI_Sylk2wYm34G  (~6 GB, byt5-base-basic_synth_02000_10,
#   a PyTorch Lightning checkpoint with optimizer state, possibly inside an archive).
# Result: $SEMJOIN_HOME/dtt/model/{config.json, model.safetensors, dtt_provenance.json} (weights only, float32,
#   ~2.3 GB; set DTT_DTYPE=bfloat16 for ~1.2 GB). semjoin's DTT matcher loads it from there by default.
# The download stays in $SEMJOIN_HOME/dtt/download (delete it by hand once the model works; it is ~6 GB, and
#   $SCRATCH on torch purges files unused for 60 days). Re-running skips whatever is already done.
#
# NOT for a laptop: it needs ~15 GB of disk and ~8 GB of RAM. Needs internet (Google Drive). If gdown reports
# "Too many users have viewed or downloaded this file recently", wait and rerun (it resumes).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DRIVE_ID="${DTT_DRIVE_ID:-1_7xtf9p7DZqPxbjYkRsI_Sylk2wYm34G}"
DTT_DIR="${SEMJOIN_HOME:-$HOME/.cache/semjoin}/dtt"
OUT="${SEMJOIN_DTT_MODEL:-$DTT_DIR/model}"
DL_DIR="$DTT_DIR/download"
DL_FILE="$DL_DIR/byt5-base-basic_synth_02000_10.download"
PY="${PYTHON:-python}"

if [[ "$(uname -s)" == Darwin && "${DTT_ALLOW_LOCAL:-0}" != 1 ]]; then
  echo "This downloads ~6 GB: run it on the cluster (or set DTT_ALLOW_LOCAL=1)." >&2; exit 1
fi
if [[ -f "$OUT/config.json" ]] && ls "$OUT"/*.safetensors >/dev/null 2>&1; then
  echo "[dtt] model already converted at $OUT"; exit 0
fi
echo "[dtt] $(date -Is) target $OUT"
mkdir -p "$DL_DIR"

# 1. download (gdown handles Drive's large-file confirmation page; --continue resumes a partial file)
if [[ ! -f "$DL_FILE.done" ]]; then
  if command -v uv >/dev/null; then uv pip install --quiet gdown; else "$PY" -m pip install --quiet gdown; fi
  "$PY" -m gdown --continue "https://drive.google.com/uc?id=$DRIVE_ID" -O "$DL_FILE"
  size=$(stat -c %s "$DL_FILE" 2>/dev/null || stat -f %z "$DL_FILE")
  if (( size < 1000000000 )); then
    echo "[dtt] download is only $size bytes (expected ~6 GB): probably a Drive error page:" >&2
    head -c 600 "$DL_FILE" >&2; echo >&2; exit 1
  fi
  touch "$DL_FILE.done"
fi
echo "[dtt] downloaded $(du -h "$DL_FILE" | cut -f1): $(file -b "$DL_FILE" 2>/dev/null || true)"

# 2. convert (isolated interpreter; the script is in the repo, the downloaded data is only passed as a path)
cd "$DTT_DIR"
"$PY" -I "$REPO_ROOT/scripts/setup/dtt_convert.py" --src "$DL_FILE" --out "$OUT" \
  --dtype "${DTT_DTYPE:-float32}" --drive-id "$DRIVE_ID"
ls -la "$OUT"
echo "[dtt] done. Optional cleanup: rm -rf '$DL_DIR'"
