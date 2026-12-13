#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "/workspace/arc_squeeze"
cp "${SCRIPT_DIR}/files/arc_squeeze/symmetry_palette.py" "/workspace/arc_squeeze/symmetry_palette.py"
mkdir -p "/workspace/arc_squeeze"
cp "${SCRIPT_DIR}/files/arc_squeeze/looped_solver.py" "/workspace/arc_squeeze/looped_solver.py"
mkdir -p "/workspace/arc_squeeze"
cp "${SCRIPT_DIR}/files/arc_squeeze/mdl_ttt.py" "/workspace/arc_squeeze/mdl_ttt.py"
mkdir -p "/workspace/arc_squeeze"
cp "${SCRIPT_DIR}/files/arc_squeeze/multiview_vote.py" "/workspace/arc_squeeze/multiview_vote.py"
