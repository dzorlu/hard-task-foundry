#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "${PYTHON_BIN}" -c "import torch" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

"${PYTHON_BIN}" - <<'PY'
import json
import torch

from baselines import AnchorFilteredReplayLearner
from learner import HybridMemoryLearner
from stream_env import evaluate_learner_cls

dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu":
    torch.set_num_threads(1)

out = {
    "device": dev,
    "candidate_learner": evaluate_learner_cls(HybridMemoryLearner, seeds=[301, 302, 303, 304], world_offset=0, device=dev),
    "competing_anchor_replay": evaluate_learner_cls(AnchorFilteredReplayLearner, seeds=[301, 302, 303, 304], world_offset=0, device=dev),
}
print(json.dumps(out, indent=2))
PY
