#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
if command -v python3 >/dev/null 2>&1 && python3 -c "import torch" >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1 && python -c "import torch" >/dev/null 2>&1; then
  PY_BIN="python"
else
  PY_BIN="python3"
fi
exec "${PY_BIN}" scripts/bench_local.py "$@"
