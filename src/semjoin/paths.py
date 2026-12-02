"""Where third-party binaries, checkpoints and images live (never inside the git repo).

SEMJOIN_HOME (default ~/.cache/semjoin) holds e.g. aujoin/, autojoin/, dtt/. On torch, set it to
$SCRATCH/semjoin/home, as scripts/torch/env.sh does (the home quota is small).
"""
from __future__ import annotations

import os


def semjoin_home(*parts: str) -> str:
    root = os.environ.get("SEMJOIN_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "semjoin")
    return os.path.join(root, *parts)
