#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cp "${SCRIPT_DIR}/files/cp_tp_fsdp2_inkling.py" "/workspace/cp_tp_fsdp2_inkling.py"
