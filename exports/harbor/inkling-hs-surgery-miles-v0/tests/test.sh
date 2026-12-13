#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /logs/verifier

CLEAN_WS="$(mktemp -d)"
CLEAN_GR="$(mktemp -d)"
trap 'rm -rf "${CLEAN_WS}" "${CLEAN_GR}"' EXIT

cp -a "${SCRIPT_DIR}/starter_workspace/." "${CLEAN_WS}/"
cp -a "${SCRIPT_DIR}/grader/." "${CLEAN_GR}/"

python3 - "${CLEAN_WS}" <<'PY'
import json, pathlib, shutil, sys
clean_ws = pathlib.Path(sys.argv[1])
src_ws = pathlib.Path("/workspace")
for rel in json.loads('["inkling_hs/surgery.py", "inkling_hs/teacher.py", "inkling_hs/miles_adapter.py"]'):
    cand = src_ws / rel
    dest = clean_ws / rel
    if cand.is_file() and not cand.is_symlink():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand, dest)
PY

set +e
RAW_OUT="$(python3 "${CLEAN_GR}/grade.py" --workspace "${CLEAN_WS}" 2>&1)"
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
