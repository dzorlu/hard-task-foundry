#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/inkling_hs"
cp "${SCRIPT_DIR}/files/inkling_hs/surgery.py" "/workspace/inkling_hs/surgery.py"
mkdir -p "/workspace/inkling_hs"
cp "${SCRIPT_DIR}/files/inkling_hs/teacher.py" "/workspace/inkling_hs/teacher.py"
mkdir -p "/workspace/inkling_hs"
cp "${SCRIPT_DIR}/files/inkling_hs/miles_adapter.py" "/workspace/inkling_hs/miles_adapter.py"
