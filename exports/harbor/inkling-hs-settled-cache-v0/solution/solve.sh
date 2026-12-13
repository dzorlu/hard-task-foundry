#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/inkling_hs"
cp "${SCRIPT_DIR}/files/inkling_hs/layers.py" "/workspace/inkling_hs/layers.py"
mkdir -p "/workspace/inkling_hs"
cp "${SCRIPT_DIR}/files/inkling_hs/hs_core.py" "/workspace/inkling_hs/hs_core.py"
mkdir -p "/workspace/inkling_hs"
cp "${SCRIPT_DIR}/files/inkling_hs/model.py" "/workspace/inkling_hs/model.py"
