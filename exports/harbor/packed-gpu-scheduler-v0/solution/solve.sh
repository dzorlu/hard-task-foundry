#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/packed_exec"
cp "${SCRIPT_DIR}/files/packed_exec/slot_queue.py" "/workspace/packed_exec/slot_queue.py"
mkdir -p "/workspace/packed_exec"
cp "${SCRIPT_DIR}/files/packed_exec/isolation.py" "/workspace/packed_exec/isolation.py"
mkdir -p "/workspace/packed_exec"
cp "${SCRIPT_DIR}/files/packed_exec/reward_bridge.py" "/workspace/packed_exec/reward_bridge.py"
