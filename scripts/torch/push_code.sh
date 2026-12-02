#!/bin/bash
# Run on your own machine: copy the code (only src, scripts, tests, pyproject, README) to the cluster with rsync
# over ssh.
#   SEMJOIN_SSH_HOST=<ssh host or ~/.ssh/config alias> bash scripts/torch/push_code.sh [remote_dir]
# The remote folder is the argument, else $SEMJOIN_REMOTE_CODE, else <your $SCRATCH on the cluster>/semjoin/code/.
# Any other copy tool works too: the job scripts only expect the code at $SCRATCH/semjoin/code (or $SEMJOIN_CODE).
# On a cluster with a login challenge per connection, set up ssh connection sharing (ControlMaster) first: this
# script opens four connections. Jobs run on a frozen copy of the code (env.sh freeze_code), so pushing during a
# run is safe. Files deleted locally are deleted there too (build files are left alone).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
HOST=${SEMJOIN_SSH_HOST:?set SEMJOIN_SSH_HOST to the cluster ssh host (e.g. an alias from ~/.ssh/config)}
REMOTE=${1:-${SEMJOIN_REMOTE_CODE:-}}
if [ -z "$REMOTE" ]; then
  SCR=$(ssh "$HOST" 'echo "$SCRATCH"' | tr -d '\r' | tail -1)
  case "$SCR" in /*) REMOTE="$SCR/semjoin/code/" ;; *) echo "could not read \$SCRATCH on $HOST (got: $SCR)" >&2; exit 1 ;; esac
fi
echo "copying to $HOST:$REMOTE"
# --delete only ever runs on an empty folder or an earlier copy of this repo: a mistyped destination must not lose files
ssh "$HOST" "test ! -e '$REMOTE' || [ -z \"\$(ls -A '$REMOTE')\" ] || grep -q '^name = \"semjoin\"' '$REMOTE/pyproject.toml'" \
  || { echo "refusing: $REMOTE exists and is not a copy of this repo (no semjoin pyproject.toml)" >&2; exit 1; }
cd "$REPO"
ssh "$HOST" "mkdir -p '$REMOTE'"
rsync -a --delete --exclude __pycache__ --exclude '*.egg-info' --exclude .pytest_cache \
  src scripts tests pyproject.toml README.md "$HOST:$REMOTE"
