#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY_BIN="${PYTHON_BIN:-python3}"
if ! "$PY_BIN" -c "import torch" >/dev/null 2>&1; then
  PY_BIN="python"
fi
exec "$PY_BIN" run_local.py "$@"
