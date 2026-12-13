#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
PY_BIN="$(command -v python3 || command -v python)"
exec "${PY_BIN}" check_local.py --smoke "$@"
