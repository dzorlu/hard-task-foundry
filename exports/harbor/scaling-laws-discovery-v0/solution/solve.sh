#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/scaling_lab"
cp "${SCRIPT_DIR}/files/scaling_lab/planner.py" "/workspace/scaling_lab/planner.py"
mkdir -p "/workspace/scaling_lab"
cp "${SCRIPT_DIR}/files/scaling_lab/fitter.py" "/workspace/scaling_lab/fitter.py"
mkdir -p "/workspace/scaling_lab"
cp "${SCRIPT_DIR}/files/scaling_lab/extrapolator.py" "/workspace/scaling_lab/extrapolator.py"
