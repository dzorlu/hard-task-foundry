#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/ddp_qexit"
cp "${SCRIPT_DIR}/files/ddp_qexit/ddp_trainer.py" "/workspace/ddp_qexit/ddp_trainer.py"
mkdir -p "/workspace/ddp_qexit"
cp "${SCRIPT_DIR}/files/ddp_qexit/ckpt_resume.py" "/workspace/ddp_qexit/ckpt_resume.py"
mkdir -p "/workspace/ddp_qexit"
cp "${SCRIPT_DIR}/files/ddp_qexit/chunked_qexit.py" "/workspace/ddp_qexit/chunked_qexit.py"
