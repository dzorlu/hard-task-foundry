#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/ablation_lab"
cp "${SCRIPT_DIR}/files/ablation_lab/scheduler.py" "/workspace/ablation_lab/scheduler.py"
mkdir -p "/workspace/ablation_lab"
cp "${SCRIPT_DIR}/files/ablation_lab/attribution.py" "/workspace/ablation_lab/attribution.py"
mkdir -p "/workspace/ablation_lab"
cp "${SCRIPT_DIR}/files/ablation_lab/pareto_select.py" "/workspace/ablation_lab/pareto_select.py"
