#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/mdlarc_hs"
cp "${SCRIPT_DIR}/files/mdlarc_hs/highway.py" "/workspace/mdlarc_hs/highway.py"
mkdir -p "/workspace/mdlarc_hs"
cp "${SCRIPT_DIR}/files/mdlarc_hs/mtp_head.py" "/workspace/mdlarc_hs/mtp_head.py"
mkdir -p "/workspace/mdlarc_hs"
cp "${SCRIPT_DIR}/files/mdlarc_hs/spec_decode.py" "/workspace/mdlarc_hs/spec_decode.py"
mkdir -p "/workspace/mdlarc_hs"
cp "${SCRIPT_DIR}/files/mdlarc_hs/trainer.py" "/workspace/mdlarc_hs/trainer.py"
