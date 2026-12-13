#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/third_party/self_ref_v0"
cp "${SCRIPT_DIR}/files/third_party/self_ref_v0/self_ref_v0.cu" "/workspace/third_party/self_ref_v0/self_ref_v0.cu"
cp "${SCRIPT_DIR}/files/srwm_layer.py" "/workspace/srwm_layer.py"
