#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/baby_surgery"
cp "${SCRIPT_DIR}/files/baby_surgery/compress.py" "/workspace/baby_surgery/compress.py"
mkdir -p "/workspace/baby_surgery"
cp "${SCRIPT_DIR}/files/baby_surgery/distill.py" "/workspace/baby_surgery/distill.py"
mkdir -p "/workspace/baby_surgery"
cp "${SCRIPT_DIR}/files/baby_surgery/student_io.py" "/workspace/baby_surgery/student_io.py"
