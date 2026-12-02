#!/usr/bin/env bash
# Set up the Auto-Join baseline (Zhu, He, Chaudhuri, VLDB 2017): download the official DLLs and compile our driver.
#
#   scripts/setup/autojoin.sh [docker|apptainer|singularity|native]     (default: auto-detect)
#
# Everything goes to $SEMJOIN_HOME/autojoin (default ~/.cache/semjoin/autojoin; on torch use
# SEMJOIN_HOME=$SCRATCH/semjoin/home, as scripts/torch/env.sh does). The DLLs are under the Microsoft Research License (research use only, no
# redistribution): they are downloaded here and must NEVER be copied into the git repo.
#
# Runtimes (the Python wrapper picks the same one; override with SEMJOIN_MONO_CMD, see semjoin/methods/autojoin.py):
#   native       `mono` and `mcs` on PATH
#   apptainer    Linux without Docker (NYU torch): pulls docker://mono:6.12 into autojoin/mono_6.12.sif (~250 MB)
#   singularity  same, with the older command name
#   docker       local machine with Docker (pulls the mono:6.12 image, ~700 MB)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DRIVER_SRC="$REPO_ROOT/src/semjoin/methods/autojoin_driver/AjDriver.cs"
HOME_DIR="${SEMJOIN_HOME:-$HOME/.cache/semjoin}/autojoin"
ZIP_URL="${AUTOJOIN_ZIP_URL:-https://github.com/Yeye-He/Auto-Join/raw/master/AutoJoin-ReleaseDLL.zip}"
IMAGE="${SEMJOIN_MONO_IMAGE:-mono:6.12}"
SIF="$HOME_DIR/mono_6.12.sif"
DLLS=(Microsoft.DataIntegration.AutoJoin.Common.dll Microsoft.DataIntegration.AutoJoin.JoinGuru.dll
      Microsoft.DataIntegration.ProgramComposition.dll Newtonsoft.Json.dll)

runtime="${1:-auto}"
if [[ "$runtime" == auto ]]; then
  if command -v mono >/dev/null && command -v mcs >/dev/null; then runtime=native
  elif command -v apptainer >/dev/null; then runtime=apptainer
  elif command -v singularity >/dev/null; then runtime=singularity
  elif command -v docker >/dev/null; then runtime=docker
  else echo "No Mono runtime found: install mono, Docker, or Apptainer/Singularity." >&2; exit 1; fi
fi
echo "Auto-Join setup: runtime=$runtime home=$HOME_DIR"
mkdir -p "$HOME_DIR"
HOME_DIR="$(cd "$HOME_DIR" && pwd -P)"
SIF="$HOME_DIR/mono_6.12.sif"

# 1. DLLs (research-only license; downloaded, never committed)
if ! ls "${DLLS[@]/#/$HOME_DIR/}" >/dev/null 2>&1; then
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  echo "Downloading $ZIP_URL"
  curl -fsSL -o "$tmp/aj.zip" "$ZIP_URL"
  mkdir -p "$tmp/unzip"
  unzip -q "$tmp/aj.zip" 'AutoJoin-ReleaseDLL/Code/_DLLs/*' -d "$tmp/unzip"
  for f in "${DLLS[@]}"; do cp "$tmp/unzip/AutoJoin-ReleaseDLL/Code/_DLLs/$f" "$HOME_DIR/"; done
  # the .dll.config files carry assembly binding redirects; keep them next to the DLLs
  cp "$tmp/unzip/AutoJoin-ReleaseDLL/Code/_DLLs/"*.dll.config "$HOME_DIR/" 2>/dev/null || true
fi
echo "DLLs: OK"

# 2. Runtime image
case "$runtime" in
  docker) docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE" ;;
  apptainer|singularity)
    # Build in node-local /tmp: unpacking on an NFS scratch fails on its xattrs ("system.nfs4_dacl").
    if [[ ! -f "$SIF" ]]; then
      build_tmp=$(mktemp -d "${APPTAINER_LOCAL_TMP:-/tmp}/semjoin_sif.XXXXXX")
      APPTAINER_TMPDIR="$build_tmp" SINGULARITY_TMPDIR="$build_tmp" \
        APPTAINER_CACHEDIR="$build_tmp/cache" SINGULARITY_CACHEDIR="$build_tmp/cache" \
        "$runtime" pull "$SIF" "docker://$IMAGE"
      rm -rf "$build_tmp"
    fi ;;
  native) ;;
  *) echo "unknown runtime: $runtime" >&2; exit 1 ;;
esac

# 3. Compile the driver inside that runtime (outputs AjDriver.exe next to the DLLs, so mono finds them)
cp "$DRIVER_SRC" "$HOME_DIR/AjDriver.cs"
MCS_ARGS=(-nologo -optimize+ -out:AjDriver.exe -r:Microsoft.DataIntegration.AutoJoin.Common.dll
          -r:Microsoft.DataIntegration.AutoJoin.JoinGuru.dll AjDriver.cs)
case "$runtime" in
  native) (cd "$HOME_DIR" && mcs "${MCS_ARGS[@]}") ;;
  docker) docker run --rm --network none -v "$HOME_DIR:$HOME_DIR" -w "$HOME_DIR" "$IMAGE" mcs "${MCS_ARGS[@]}" ;;
  apptainer|singularity) (cd "$HOME_DIR" && "$runtime" exec --bind "$HOME_DIR" --pwd "$HOME_DIR" "$SIF" mcs "${MCS_ARGS[@]}") ;;
esac
# record which driver source was compiled (the wrapper refuses to run a stale build)
if command -v sha256sum >/dev/null; then sha256sum "$DRIVER_SRC" | cut -d' ' -f1 > "$HOME_DIR/AjDriver.cs.sha256"
else shasum -a 256 "$DRIVER_SRC" | cut -d' ' -f1 > "$HOME_DIR/AjDriver.cs.sha256"; fi
echo "Driver compiled: $HOME_DIR/AjDriver.exe"

case "$runtime" in
  native) echo "Runtime: mono on PATH (auto-detected; or export SEMJOIN_MONO_CMD=mono)" ;;
  docker) echo "Runtime: docker (auto-detected when mono is not on PATH)" ;;
  *) echo "Runtime: $runtime (auto-detected from $SIF), or export SEMJOIN_MONO_CMD=\"$runtime exec --bind {home},{work} {home}/mono_6.12.sif mono\"" ;;
esac
