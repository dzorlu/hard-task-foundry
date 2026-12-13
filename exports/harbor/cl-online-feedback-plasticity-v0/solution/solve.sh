#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/feedback_cl"
cp "${SCRIPT_DIR}/files/feedback_cl/memory.py" "/workspace/feedback_cl/memory.py"
mkdir -p "/workspace/feedback_cl"
cp "${SCRIPT_DIR}/files/feedback_cl/policy.py" "/workspace/feedback_cl/policy.py"
mkdir -p "/workspace/feedback_cl"
cp "${SCRIPT_DIR}/files/feedback_cl/agent.py" "/workspace/feedback_cl/agent.py"
