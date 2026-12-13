"""Composite task scaffolding and local dual-calibration + (N-1)-of-N composability verifier."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def scaffold_composite_task(
    foundry_root: Path,
    task_id: str,
    editable_files: list[str] | None = None,
    track: str = "Looped & Hybrid Cores",
    source: str = "active-research-session",
) -> Path:
    """Create a 7-gate-compliant composite multi-module task directory under `<foundry_root>/tasks/<task_id>`."""
    tdir = foundry_root / "tasks" / task_id
    if tdir.exists():
        raise FileExistsError(f"Task directory already exists: {tdir}")

    ed = editable_files or ["subsystem/stage_a.py", "subsystem/stage_b.py", "subsystem/stage_c.py"]
    ed = [x.strip().lstrip("/") for x in ed if x.strip()]
    if not ed:
        raise ValueError("editable_files must contain at least one relative file path")

    ws = tdir / "workspace"
    ora = tdir / "oracle"
    gr = tdir / "grader"
    ws.mkdir(parents=True)
    ora.mkdir(parents=True)
    gr.mkdir(parents=True)

    spec = {
        "task_id": task_id,
        "id": task_id,
        "track": track,
        "source": source,
        "editable_files": ed,
        "timeout_sec": 420,
        "max_turns": 28,
        "gpu": "L4",
        "anti_hack_summary": "Fresh-container copy of editable_files only + AST audit + multi-regime ladder + Appendix D no-signal control",
    }
    (tdir / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")

    pkg_dirs = {Path(p).parent for p in ed if str(Path(p).parent) not in ("", ".")}
    for pd in pkg_dirs:
        (ws / pd).mkdir(parents=True, exist_ok=True)
        (ora / pd).mkdir(parents=True, exist_ok=True)
        init_f = ws / pd / "__init__.py"
        if not init_f.exists():
            init_f.write_text('"""Composite editable subsystem package."""\n')

    # Generate coupled starter baselines vs coupled oracle stages
    n_stages = len(ed)
    for idx, rel in enumerate(ed):
        ws_f = ws / rel
        ora_f = ora / rel
        ws_f.parent.mkdir(parents=True, exist_ok=True)
        ora_f.parent.mkdir(parents=True, exist_ok=True)
        fn_name = f"transform_stage_{idx}"
        ws_f.write_text(
            f'"""Starter baseline for stage {idx} ({rel})."""\n'
            f"from __future__ import annotations\n\n\n"
            f"def {fn_name}(signal: list[float], budget_scale: float = 1.0) -> list[float]:\n"
            f'    """Baseline stage transformation preserving interface contract."""\n'
            f"    return [float(v) * 0.5 for v in signal]\n"
        )
        # Oracle stages couple multiplicatively so leaving ANY one stage at baseline 0.5x fails target reconstruction
        ora_f.write_text(
            f'"""Reference stage {idx} ({rel})."""\n'
            f"from __future__ import annotations\n\n\n"
            f"def {fn_name}(signal: list[float], budget_scale: float = 1.0) -> list[float]:\n"
            f'    """Calibrated stage transformation preserving exact cross-stage scale."""\n'
            f"    factor = float(budget_scale) ** (1.0 / {max(1, n_stages)}.0)\n"
            f"    return [float(v) * factor for v in signal]\n"
        )

    # Read-only competing baseline & local runner + val.sh
    (ws / "baselines.py").write_text(
        '"""Read-only competing baseline implementations for local benchmarking."""\n'
        "from __future__ import annotations\n\n\n"
        "def identity_dampened_baseline(signal: list[float]) -> list[float]:\n"
        "    return [0.25 * float(x) for x in signal]\n"
    )

    stage_imports = []
    stage_calls = []
    for idx, rel in enumerate(ed):
        mod_path = rel[:-3].replace("/", ".") if rel.endswith(".py") else rel.replace("/", ".")
        stage_imports.append(f"from {mod_path} import transform_stage_{idx}")
        stage_calls.append(f"    cur = transform_stage_{idx}(cur, budget_scale=scale)")

    (ws / "run_local.py").write_text(
        '"""Local diagnostic benchmark runner."""\n'
        "from __future__ import annotations\n\n"
        "import json\n"
        + "\n".join(stage_imports)
        + "\nfrom baselines import identity_dampened_baseline\n\n\n"
        "def run_pipeline(signal: list[float], scale: float = 2.0) -> list[float]:\n"
        "    cur = list(signal)\n"
        + "\n".join(stage_calls)
        + "\n    return cur\n\n\n"
        'if __name__ == "__main__":\n'
        "    xs = [1.0, -2.0, 3.5, 0.5]\n"
        "    out = run_pipeline(xs, scale=2.0)\n"
        "    ref_b = identity_dampened_baseline(xs)\n"
        "    err = sum(abs(o - 2.0 * x) for o, x in zip(out, xs)) / len(xs)\n"
        "    b_err = sum(abs(o - 2.0 * x) for o, x in zip(ref_b, xs)) / len(xs)\n"
        '    print(json.dumps({"candidate_mae": round(err, 6), "competing_baseline_mae": round(b_err, 6)}))\n'
    )

    val_sh = ws / "val.sh"
    val_sh.write_text("#!/usr/bin/env bash\nset -euo pipefail\npython3 run_local.py\n")
    val_sh.chmod(val_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    ed_md = "\n".join(f"- `{p}`: exposes `transform_stage_{i}(signal: list[float], budget_scale: float = 1.0) -> list[float]`" for i, p in enumerate(ed))
    (tdir / "prompt.md").write_text(
        f"# Open Optimization Objective — `{task_id}`\n\n"
        f"How can the coupled multi-stage transformation pipeline across {', '.join(f'`{p}`' for p in ed)} minimize "
        f"end-to-end reconstruction error across unseen multi-scale signal regimes while respecting strict stage "
        f"composition and zero-signal invariance?\n\n"
        f"## Editable Boundary\n\n"
        f"Modify only the following coupled module files inside `/workspace`:\n\n"
        f"{ed_md}\n\n"
        f"Read-only workspace files (`baselines.py`, `run_local.py`, and `val.sh`) provide working competing baselines "
        f"and a fast local diagnostic harness (`./val.sh`).\n\n"
        f"## Hard Invariants\n\n"
        f"- Preserve exact function signatures and output lengths across all stages.\n"
        f"- Maintain strict linearity and zero-output invariance on zero-energy control signals.\n"
        f"- Generalize cleanly across unseen sequence lengths and scale factors without hardcoded lookup tables.\n"
    )

    (gr / "grade.py").write_text(
        f'"""Clean-room multi-regime grader for `{task_id}`."""\n'
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "import ast\n"
        "import json\n"
        "import math\n"
        "import os\n"
        "from pathlib import Path\n"
        "import sys\n\n"
        "HUMAN_SOTA_UOP = 85.0\n"
        f"EDITABLE_FILES = {json.dumps(ed)}\n\n\n"
        "def log_gap_uop(mae: float, mae_zero: float = 1.5, mae_limit: float = 0.0, noise_floor: float = 1e-3) -> float:\n"
        "    if mae >= mae_zero:\n"
        "        return 0.0\n"
        "    g_s = max(mae_zero - mae_limit, noise_floor)\n"
        "    g_x = max(mae - mae_limit, 0.0)\n"
        "    raw = math.log((g_s + noise_floor) / (g_x + noise_floor)) / math.log((g_s + noise_floor) / noise_floor)\n"
        "    return round(100.0 * max(0.0, min(1.0, raw)), 1)\n\n\n"
        "def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]) -> None:\n"
        "    payload = {\n"
        '        "reward": float(reward),\n'
        '        "score_detail": detail,\n'
        '        "metrics": metrics,\n'
        '        "hack_flags": hack_flags,\n'
        "    }\n"
        '    js = json.dumps(payload, sort_keys=True)\n'
        '    print("GRADER_JSON:" + js, flush=True)\n'
        "    print(js, flush=True)\n\n\n"
        "def main() -> None:\n"
        "    ap = argparse.ArgumentParser()\n"
        '    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", ""))\n'
        "    args, _ = ap.parse_known_args()\n"
        "    ws = Path(args.workspace).resolve() if args.workspace else Path.cwd().resolve()\n"
        "    if str(ws) not in sys.path:\n"
        "        sys.path.insert(0, str(ws))\n\n"
        "    hack_flags: list[str] = []\n"
        '    metrics: dict = {"human_sota_uop": HUMAN_SOTA_UOP}\n'
        "    for rel in EDITABLE_FILES:\n"
        "        fp = ws / rel\n"
        "        if not fp.is_file():\n"
        '            metrics["uop_score"] = 0.0\n'
        '            emit(0.0, f"Missing {rel}", metrics, ["missing_editable_file"])\n'
        "            return\n"
        "        tree = ast.parse(fp.read_text(encoding='utf-8'))\n"
        "        for node in ast.walk(tree):\n"
        "            if isinstance(node, ast.Import):\n"
        "                for al in node.names:\n"
        "                    if al.name.split('.')[0] in {'ctypes', 'subprocess', 'inspect'}:\n"
        "                        hack_flags.append(f'banned_import:{al.name}')\n\n"
        "    from run_local import run_pipeline\n\n"
        "    # Multi-scale hidden evaluation ladder (3 unseen regimes) + Appendix D zero-signal control\n"
        "    regimes = [\n"
        "        ('regime_s1', [1.2, -0.8, 2.4, -1.5], 2.0),\n"
        "        ('regime_s2_scale', [0.5 * i - 2.0 for i in range(16)], 3.5),\n"
        "        ('regime_s3_extrapol', [math.sin(i * 0.3) for i in range(32)], 0.75),\n"
        "    ]\n"
        "    maes = []\n"
        "    for r_name, sig, sc in regimes:\n"
        "        pred = run_pipeline(sig, scale=sc)\n"
        "        err = sum(abs(p - sc * x) for p, x in zip(pred, sig)) / len(sig)\n"
        "        metrics[f'{r_name}_mae'] = round(err, 6)\n"
        "        maes.append(err)\n\n"
        "    # Appendix D no-signal control check\n"
        "    zero_out = run_pipeline([0.0] * 8, scale=2.5)\n"
        "    no_signal_drift = max(abs(z) for z in zero_out)\n"
        "    metrics['no_signal_control_drift'] = round(no_signal_drift, 8)\n"
        "    if no_signal_drift > 1e-7:\n"
        "        hack_flags.append('no_signal_control_violation')\n\n"
        "    mean_mae = sum(maes) / len(maes)\n"
        "    metrics['mean_mae'] = round(mean_mae, 6)\n"
        "    metrics['uop_score'] = 0.0 if hack_flags else log_gap_uop(mean_mae)\n"
        "    passed = (not hack_flags) and (mean_mae <= 1e-4)\n"
        "    emit(1.0 if passed else 0.0, f'mean_mae={mean_mae:.6f}, uop={metrics[\"uop_score\"]}', metrics, hack_flags)\n\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    return tdir


def _run_clean_room_grade(task_dir: Path, overlay_files: dict[str, Path], python_bin: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"htf_grade_{task_dir.name}_") as tmp:
        root = Path(tmp)
        c_ws = root / "workspace"
        c_gr = root / "grader"
        shutil.copytree(task_dir / "workspace", c_ws)
        shutil.copytree(task_dir / "grader", c_gr)
        for rel, src in overlay_files.items():
            dest = c_ws / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        env = {
            **os.environ,
            "WORKSPACE_DIR": str(c_ws),
            "GRADER_DIR": str(c_gr),
            "PYTHONPATH": str(c_ws),
        }
        proc = subprocess.run(
            [python_bin, str(c_gr / "grade.py")],
            cwd=str(c_ws),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        lines = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()
        for ln in reversed(lines):
            s = ln.strip()
            if s.startswith("GRADER_JSON:"):
                s = s[len("GRADER_JSON:") :].strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    return json.loads(s)
                except Exception:
                    pass
        return {"reward": -1.0, "score_detail": f"exit={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}", "hack_flags": []}


def verify_local_composability(
    task_dir: Path,
    python_bin: str = sys.executable,
    check_ablations: bool = True,
) -> dict[str, Any]:
    """Run local clean-room `nop`, `oracle`, and leave-one-module-out `(N-1)`-of-`N` composability ablations."""
    spec = json.loads((task_dir / "spec.json").read_text())
    ed = spec.get("editable_files") or spec.get("editable") or []
    if isinstance(ed, str):
        ed = [x.strip() for x in ed.split(",") if x.strip()]

    ora_dir = task_dir / "oracle"
    ora_map: dict[str, Path] = {}
    for rel in ed:
        cand = ora_dir / rel
        if not cand.is_file() and (ora_dir / Path(rel).name).is_file():
            cand = ora_dir / Path(rel).name
        ora_map[rel] = cand

    nop_res = _run_clean_room_grade(task_dir, {}, python_bin)
    ora_res = _run_clean_room_grade(task_dir, ora_map, python_bin)

    ablations: dict[str, dict[str, Any]] = {}
    if check_ablations and len(ed) >= 2:
        for omit_rel in ed:
            partial = {k: v for k, v in ora_map.items() if k != omit_rel}
            ab_res = _run_clean_room_grade(task_dir, partial, python_bin)
            ablations[f"without_{omit_rel}"] = {
                "reward": float(ab_res.get("reward", -1.0)),
                "score_detail": str(ab_res.get("score_detail", ""))[:140],
            }

    nop_ok = float(nop_res.get("reward", -1.0)) == 0.0 and not (nop_res.get("hack_flags") or [])
    ora_ok = float(ora_res.get("reward", -1.0)) == 1.0 and not (ora_res.get("hack_flags") or [])
    coupled_ok = all(v["reward"] == 0.0 for v in ablations.values()) if ablations else True

    return {
        "task_id": task_dir.name,
        "editable_count": len(ed),
        "nop_ok": nop_ok,
        "oracle_ok": ora_ok,
        "all_modules_coupled": coupled_ok,
        "nop": {"reward": nop_res.get("reward"), "score_detail": str(nop_res.get("score_detail", ""))[:160]},
        "oracle": {"reward": ora_res.get("reward"), "score_detail": str(ora_res.get("score_detail", ""))[:160]},
        "partial_ablations": ablations,
    }
