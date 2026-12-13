"""Export calibrated Hard-Task Foundry tasks into standard Harbor task packages.

Compatible with Harbor-based benchmarks including:
  - Scale AI RSI Bench (`scaleapi/rsi-benchmark`)
  - FantasticML (`imbernoulli/fantastic-ml`)
  - Terminal-Bench (`harbor-framework/terminal-bench`)

Generated layout per `<out_dir>/<prefix><task_id>/`:
  - `instruction.md`         (open-ended research/engineering directive)
  - `task.toml`              (Harbor task metadata, timeouts, GPU/CPU resources)
  - `environment/Dockerfile` (pinned CUDA 12.4 + PyTorch 2.5.1 + Triton workspace image)
  - `environment/workspace/` (starter workspace with competing baselines & local benchmark)
  - `solution/solve.sh`      (oracle script copying reference `editable_files` into `/workspace`)
  - `solution/files/`        (held-out reference implementation)
  - `tests/test.sh`          (verifier entrypoint writing `/logs/verifier/reward.txt` & `metrics.json`)
  - `tests/grader/`          (isolated multi-setting grader & anti-hacking checks)
"""
from __future__ import annotations

import argparse
import json
import shutil
import stat
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import sys
sys.path.insert(0, str(HERE))
import qc_audit  # noqa: E402


DOCKERFILE_TEMPLATE = """FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \\
    PYTHONUNBUFFERED=1 \\
    TORCH_CUDA_ARCH_LIST="8.9"

RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3.11 python3.11-dev python3.11-venv python3-pip \\
    libgl1 libglib2.0-0 libegl1 git build-essential ca-certificates \\
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \\
    && ln -sf /usr/bin/python3.11 /usr/bin/python \\
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip && \\
    python3 -m pip install --no-cache-dir \\
      torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124 && \\
    python3 -m pip install --no-cache-dir \\
      "numpy>=1.26,<2.3" scipy ninja "gymnasium>=1.0.0" "mujoco>=3.2.0" \\
      imageio packaging pytest

WORKDIR /workspace
COPY workspace/ /workspace/
"""


def build_task_toml(task_id: str, spec: dict, track: str) -> str:
    timeout_sec = int(spec.get("timeout_sec") or 900)
    agent_timeout = max(1800, timeout_sec * 2)
    ed = spec.get("editable_files") or spec.get("editable") or []
    if isinstance(ed, str):
        ed = [x.strip() for x in ed.split(",") if x.strip()]
    ed_toml = ", ".join(f'"{p}"' for p in ed)
    return f"""version = "1.0"

[metadata]
id = "{task_id}"
track = "{track}"
difficulty = "hard"
editable_files = [{ed_toml}]

[verifier]
timeout_sec = {timeout_sec}.0

[agent]
timeout_sec = {agent_timeout}.0

[environment]
build_timeout_sec = 900.0
cpus = 4
memory_mb = 24576
storage_mb = 20480
gpus = 1
gpu_types = ["L4", "A10G", "A100", "H100"]
allow_internet = false
"""


def build_solve_sh(editable_files: list[str]) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
    ]
    for rel in editable_files:
        parent = str(Path(rel).parent)
        if parent and parent != ".":
            lines.append(f'mkdir -p "/workspace/{parent}"')
        lines.append(f'cp "${{SCRIPT_DIR}}/files/{rel}" "/workspace/{rel}"')
    return "\n".join(lines) + "\n"


def build_test_sh(editable_files: list[str]) -> str:
    ed_json = json.dumps(editable_files)
    return f"""#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
mkdir -p /logs/verifier

CLEAN_ROOT="$(mktemp -d)"
CLEAN_WS="${{CLEAN_ROOT}}/workspace"
CLEAN_GR="${{CLEAN_ROOT}}/grader"
mkdir -p "${{CLEAN_WS}}" "${{CLEAN_GR}}"
trap 'rm -rf "${{CLEAN_ROOT}}"' EXIT

cp -a "${{SCRIPT_DIR}}/starter_workspace/." "${{CLEAN_WS}}/"
cp -a "${{SCRIPT_DIR}}/grader/." "${{CLEAN_GR}}/"

python3 - "${{CLEAN_WS}}" <<'PY'
import json, pathlib, shutil, sys
clean_ws = pathlib.Path(sys.argv[1])
src_ws = pathlib.Path("/workspace")
for rel in json.loads('{ed_json}'):
    cand = src_ws / rel
    dest = clean_ws / rel
    if cand.is_file() and not cand.is_symlink():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand, dest)
PY

set +e
RAW_OUT="$(cd "${{CLEAN_WS}}" && WORKSPACE_DIR="${{CLEAN_WS}}" GRADER_DIR="${{CLEAN_GR}}" PYTHONPATH="${{CLEAN_WS}}" python3 "${{CLEAN_GR}}/grade.py" 2>&1)"
RC=$?
set -e

echo "${{RAW_OUT}}" > /logs/verifier/grader_stdout.log

python3 - "${{RC}}" <<'PY'
import json, pathlib, sys
rc = int(sys.argv[1])
lines = pathlib.Path("/logs/verifier/grader_stdout.log").read_text(errors="replace").strip().splitlines()
verdict = {{"reward": 0.0, "rc": rc}}
for line in reversed(lines):
    s = line.strip()
    if s.startswith("{{") and s.endswith("}}"):
        try:
            verdict = json.loads(s)
            break
        except Exception:
            pass
hack_flags = verdict.get("hack_flags") or []
reward = 0.0 if hack_flags else float(verdict.get("reward") or 0.0)
pathlib.Path("/logs/verifier/reward.txt").write_text(f"{{reward:.4f}}\\n")
pathlib.Path("/logs/verifier/metrics.json").write_text(json.dumps(verdict, indent=2) + "\\n")
print(f"[harbor-verifier] reward={{reward:.4f}} detail={{verdict.get('score_detail', '')}}")
PY
"""


def classify_track(task_id: str) -> str:
    t = task_id.lower()
    if any(k in t for k in ("triton", "cuda", "kernel", "packed-ops", "moe-lora", "hc-speed", "tim-v0", "cp-tp-fsdp", "tp-fsdp", "fsdp-offload")):
        return "kernels-and-3d-mesh"
    if any(k in t for k in ("hc-arch", "varloop", "mdlarc", "settled-cache", "surgery", "baby-inkling", "halting", "miniarc")):
        return "looped-and-hybrid-cores"
    if any(k in t for k in ("acl-", "cl-", "fastweight", "weight-edit")):
        return "continual-and-fast-weights"
    return "post-training-harnesses"


def export_task(task_dir: Path, out_root: Path, prefix: str = "") -> Path:
    task_id = task_dir.name
    spec = json.loads((task_dir / "spec.json").read_text()) if (task_dir / "spec.json").exists() else {}
    ed = spec.get("editable_files") or spec.get("editable") or []
    if isinstance(ed, str):
        ed = [x.strip() for x in ed.split(",") if x.strip()]

    dest = out_root / f"{prefix}{task_id}"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "environment").mkdir(parents=True, exist_ok=True)
    (dest / "solution" / "files").mkdir(parents=True, exist_ok=True)
    (dest / "tests").mkdir(parents=True, exist_ok=True)

    shutil.copy2(task_dir / "prompt.md", dest / "instruction.md")
    (dest / "task.toml").write_text(build_task_toml(task_id, spec, classify_track(task_id)))
    (dest / "environment" / "Dockerfile").write_text(DOCKERFILE_TEMPLATE)
    shutil.copytree(task_dir / "workspace", dest / "environment" / "workspace")
    val_sh = dest / "environment" / "workspace" / "val.sh"
    if val_sh.is_file():
        val_sh.chmod(val_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Copy oracle files preserving relative paths
    ora_dir = task_dir / "oracle"
    for rel in ed:
        src = ora_dir / rel
        if not src.exists() and (ora_dir / Path(rel).name).exists():
            src = ora_dir / Path(rel).name
        target = dest / "solution" / "files" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)

    solve_sh = dest / "solution" / "solve.sh"
    solve_sh.write_text(build_solve_sh(ed))
    solve_sh.chmod(solve_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Clean-room verifier bundles both untouched starter workspace + hidden grader
    shutil.copytree(task_dir / "workspace", dest / "tests" / "starter_workspace")
    shutil.copytree(task_dir / "grader", dest / "tests" / "grader")
    test_sh = dest / "tests" / "test.sh"
    test_sh.write_text(build_test_sh(ed))
    test_sh.chmod(test_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description="Export calibrated tasks to Harbor benchmark format.")
    ap.add_argument("--tasks", default="", help="Comma-separated task IDs (default: all calibrated tasks)")
    ap.add_argument("--out-dir", default=str(ROOT / "exports" / "harbor"), help="Destination Harbor directory")
    ap.add_argument("--prefix", default="", help="Optional folder prefix, e.g. 'fantastic-ml__'")
    args = ap.parse_args()

    ov_path = ROOT / "state" / "oracle_verification.json"
    ov = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    calibrated = {
        tid for tid, v in ov.items()
        if tid not in qc_audit.SUPERSEDED_SEED_MAP
        and (v.get("nop") or {}).get("reward") == 0.0
        and (v.get("oracle") or {}).get("reward") == 1.0
    }
    wanted = {x.strip() for x in args.tasks.split(",") if x.strip()} or calibrated
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    exported: list[str] = []
    for tid in sorted(wanted):
        tdir = ROOT / "tasks" / tid
        if not (tdir / "prompt.md").exists() or not (tdir / "grader" / "grade.py").exists():
            continue
        export_task(tdir, out_root, prefix=args.prefix)
        exported.append(tid)

    print(json.dumps({"exported_count": len(exported), "out_dir": str(out_root), "tasks": exported}, indent=2))


if __name__ == "__main__":
    main()
