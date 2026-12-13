#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /logs/verifier

CLEAN_ROOT="$(mktemp -d)"
CLEAN_WS="${CLEAN_ROOT}/workspace"
CLEAN_GR="${CLEAN_ROOT}/grader"
mkdir -p "${CLEAN_WS}" "${CLEAN_GR}"
trap 'rm -rf "${CLEAN_ROOT}"' EXIT

cp -a "${SCRIPT_DIR}/starter_workspace/." "${CLEAN_WS}/"
cp -a "${SCRIPT_DIR}/grader/." "${CLEAN_GR}/"

python3 - "${CLEAN_WS}" <<'PY'
import json, pathlib, shutil, sys
clean_ws = pathlib.Path(sys.argv[1])
src_ws = pathlib.Path("/workspace")
for rel in json.loads('["arc_squeeze/symmetry_palette.py", "arc_squeeze/looped_solver.py", "arc_squeeze/mdl_ttt.py", "arc_squeeze/multiview_vote.py"]'):
    cand = src_ws / rel
    dest = clean_ws / rel
    if cand.is_file() and not cand.is_symlink():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand, dest)
PY

set +e
RAW_OUT="$(cd "${CLEAN_WS}" && WORKSPACE_DIR="${CLEAN_WS}" GRADER_DIR="${CLEAN_GR}" PYTHONPATH="${CLEAN_WS}" python3 "${CLEAN_GR}/grade.py" 2>&1)"
RC=$?
set -e

echo "${RAW_OUT}" > /logs/verifier/grader_stdout.log

python3 - "${RC}" <<'PY'
import json, pathlib, sys
rc = int(sys.argv[1])
lines = pathlib.Path("/logs/verifier/grader_stdout.log").read_text(errors="replace").strip().splitlines()
verdict = {"reward": 0.0, "rc": rc}
for line in reversed(lines):
    s = line.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            verdict = json.loads(s)
            break
        except Exception:
            pass
hack_flags = verdict.get("hack_flags") or []
reward = 0.0 if hack_flags else float(verdict.get("reward") or 0.0)
pathlib.Path("/logs/verifier/reward.txt").write_text(f"{reward:.4f}\n")
pathlib.Path("/logs/verifier/metrics.json").write_text(json.dumps(verdict, indent=2) + "\n")
print(f"[harbor-verifier] reward={reward:.4f} detail={verdict.get('score_detail', '')}")
PY
