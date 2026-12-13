#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/nocot_hs"
cp "${SCRIPT_DIR}/files/nocot_hs/highway_delta.py" "/workspace/nocot_hs/highway_delta.py"
mkdir -p "/workspace/nocot_hs"
cp "${SCRIPT_DIR}/files/nocot_hs/deep_adapt.py" "/workspace/nocot_hs/deep_adapt.py"
mkdir -p "/workspace/nocot_hs"
cp "${SCRIPT_DIR}/files/nocot_hs/stream_exit.py" "/workspace/nocot_hs/stream_exit.py"
