#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/v2_graft"
cp "${SCRIPT_DIR}/files/v2_graft/sv2_memory.py" "/workspace/v2_graft/sv2_memory.py"
mkdir -p "/workspace/v2_graft"
cp "${SCRIPT_DIR}/files/v2_graft/moe_graft.py" "/workspace/v2_graft/moe_graft.py"
mkdir -p "/workspace/v2_graft"
cp "${SCRIPT_DIR}/files/v2_graft/cpu_offload_opd.py" "/workspace/v2_graft/cpu_offload_opd.py"
