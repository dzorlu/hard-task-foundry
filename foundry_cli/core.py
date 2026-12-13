"""Core programmatic operations backing both the `htf` CLI and the Stdio MCP server."""
from __future__ import annotations

import importlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

from . import providers
from .scaffold import scaffold_composite_task, verify_local_composability


def _ensure_harness_on_path(foundry_root: Path) -> None:
    h = str((foundry_root / "harness").resolve())
    if h not in sys.path:
        sys.path.insert(0, h)


def get_foundry_status(foundry_root: Path) -> dict[str, Any]:
    foundry_root = foundry_root.resolve()
    ov_p = foundry_root / "state" / "oracle_verification.json"
    ov = json.loads(ov_p.read_text()) if ov_p.exists() else {}

    sr_p = foundry_root / "state" / "submission_readiness.json"
    sr = json.loads(sr_p.read_text()) if sr_p.exists() else {}

    dash_p = foundry_root / "state" / "dashboard.json"
    dash = json.loads(dash_p.read_text()) if dash_p.exists() else {}

    tinker_p = foundry_root / "state" / "tinker_spend.json"
    tinker = json.loads(tinker_p.read_text()) if tinker_p.exists() else {}

    claude_p = foundry_root / "state" / "claude_spend.json"
    claude = json.loads(claude_p.read_text()) if claude_p.exists() else {}

    superseded = set()
    if (foundry_root / "harness" / "qc_audit.py").is_file():
        _ensure_harness_on_path(foundry_root)
        qc_mod = importlib.import_module("qc_audit")
        superseded = set(getattr(qc_mod, "SUPERSEDED_SEED_MAP", {}).keys())

    tasks_dir = foundry_root / "tasks"
    active_task_dirs = [
        p for p in sorted(tasks_dir.iterdir())
        if p.is_dir() and p.name not in superseded and (p / "grader" / "grade.py").is_file()
    ] if tasks_dir.exists() else []

    calibrated = [
        p.name for p in active_task_dirs
        if (ov.get(p.name, {}).get("nop", {}) or {}).get("reward") == 0.0
        and (ov.get(p.name, {}).get("oracle", {}) or {}).get("reward") == 1.0
    ]

    traj_dir = foundry_root / "state" / "trajectories"
    mini_runs = mini_wins = opus_runs = opus_wins = 0
    if traj_dir.exists():
        for tp in sorted(traj_dir.glob("*.json")):
            try:
                d = json.loads(tp.read_text())
            except Exception:
                continue
            if d.get("failure_class") == "in_progress" or d.get("task_id") in superseded:
                continue
            mdl = str(d.get("model") or "").lower()
            is_opus = "opus" in mdl or "claude" in mdl or "_opus_" in tp.stem
            win = int(float(d.get("reward") or 0.0) >= 1.0 and not (d.get("hack_flags") or []))
            if is_opus:
                opus_runs += 1
                opus_wins += win
            else:
                mini_runs += 1
                mini_wins += win

    cfg = providers.load_foundry_config(foundry_root)
    t1_spec = providers.parse_model_spec(cfg["tier1"])
    t2_spec = providers.parse_model_spec(cfg["tier2"])
    b = dash.get("budget") or {}
    return {
        "foundry_root": str(foundry_root),
        "active_tasks": len(active_task_dirs),
        "l4_dual_calibrated": len(calibrated),
        "harbor_submission_ready": int(sr.get("submission_ready_count") or 0),
        "tier1_model": t1_spec.spec_str,
        "tier2_model": t2_spec.spec_str,
        "escalate_below": cfg["escalate_below"],
        "tier1_runs": mini_runs,
        "tier1_wins": mini_wins,
        "tier1_solve_pct": round(100.0 * mini_wins / mini_runs, 1) if mini_runs else 0.0,
        "tier2_runs": opus_runs,
        "tier2_wins": opus_wins,
        "tier2_solve_pct": round(100.0 * opus_wins / opus_runs, 1) if opus_runs else 0.0,
        # Backwards-compatible aliases
        "tier1_mini_model": t1_spec.model_id,
        "tier1_mini_runs": mini_runs,
        "tier1_mini_wins": mini_wins,
        "tier1_mini_solve_pct": round(100.0 * mini_wins / mini_runs, 1) if mini_runs else 0.0,
        "tier2_opus_model": t2_spec.model_id,
        "tier2_opus_runs": opus_runs,
        "tier2_opus_wins": opus_wins,
        "tier2_opus_solve_pct": round(100.0 * opus_wins / opus_runs, 1) if opus_runs else 0.0,
        "spend": {
            "modal_gpu_usd": round(float(b.get("spent_usd") or 0.0), 4),
            "modal_cap_usd": round(float(b.get("cap_usd") or 64.0), 2),
            "tinker_mini_usd": 0.0,
            "tinker_mini_calls": int(tinker.get("calls") or 0),
            "claude_opus_usd": round(float(claude.get("usd") or 0.0), 4),
            "claude_opus_calls": int(claude.get("calls") or 0),
        },
    }


def list_tasks(
    foundry_root: Path,
    only_composite: bool = False,
    only_hard: bool = False,
) -> list[dict[str, Any]]:
    foundry_root = foundry_root.resolve()
    ov_p = foundry_root / "state" / "oracle_verification.json"
    ov = json.loads(ov_p.read_text()) if ov_p.exists() else {}

    superseded: set[str] = set()
    if (foundry_root / "harness" / "qc_audit.py").is_file():
        _ensure_harness_on_path(foundry_root)
        qc_mod = importlib.import_module("qc_audit")
        superseded = set(getattr(qc_mod, "SUPERSEDED_SEED_MAP", {}).keys())

    trajs_by_task: dict[str, list[dict[str, Any]]] = {}
    tdir_state = foundry_root / "state" / "trajectories"
    if tdir_state.exists():
        for tp in sorted(tdir_state.glob("*.json")):
            try:
                d = json.loads(tp.read_text())
                if d.get("failure_class") != "in_progress":
                    trajs_by_task.setdefault(str(d.get("task_id", "")), []).append(d)
            except Exception:
                pass

    rows: list[dict[str, Any]] = []
    tasks_dir = foundry_root / "tasks"
    if not tasks_dir.exists():
        return rows

    for td in sorted(tasks_dir.iterdir()):
        if not td.is_dir() or td.name in superseded or not (td / "grader" / "grade.py").is_file():
            continue
        spec = json.loads((td / "spec.json").read_text()) if (td / "spec.json").exists() else {}
        ed = spec.get("editable_files") or spec.get("editable") or []
        if isinstance(ed, str):
            ed = [x.strip() for x in ed.split(",") if x.strip()]
        is_comp = len(ed) >= 2
        if only_composite and not is_comp:
            continue

        tjs = trajs_by_task.get(td.name, [])
        mini_tjs = [x for x in tjs if "opus" not in str(x.get("model", "")).lower() and "_opus_" not in str(x.get("id", ""))]
        opus_tjs = [x for x in tjs if x not in mini_tjs]
        m_wins = sum(1 for x in mini_tjs if float(x.get("reward", 0.0)) >= 1.0 and not x.get("hack_flags"))
        o_wins = sum(1 for x in opus_tjs if float(x.get("reward", 0.0)) >= 1.0 and not x.get("hack_flags"))

        if only_hard and (not mini_tjs or (m_wins / len(mini_tjs)) > 0.5):
            continue

        cal = ov.get(td.name) or {}
        cal_ok = (
            (cal.get("nop") or {}).get("reward") == 0.0
            and (cal.get("oracle") or {}).get("reward") == 1.0
        )
        rows.append({
            "task_id": td.name,
            "editable_files": ed,
            "composite": is_comp,
            "calibrated": cal_ok,
            "mini_solve": f"{m_wins}/{len(mini_tjs)}" if mini_tjs else "unprobed",
            "opus_solve": f"{o_wins}/{len(opus_tjs)}" if opus_tjs else "—",
            "harbor_exported": (foundry_root / "exports" / "harbor" / td.name / "task.toml").is_file(),
        })
    return rows


def inspect_task(foundry_root: Path, task_id: str) -> dict[str, Any]:
    foundry_root = foundry_root.resolve()
    td = foundry_root / "tasks" / task_id
    if not td.is_dir():
        raise FileNotFoundError(f"Task not found: {td}")
    spec = json.loads((td / "spec.json").read_text()) if (td / "spec.json").exists() else {}
    prompt = (td / "prompt.md").read_text(errors="replace") if (td / "prompt.md").exists() else ""
    ov_p = foundry_root / "state" / "oracle_verification.json"
    ov = (json.loads(ov_p.read_text()) if ov_p.exists() else {}).get(task_id, {})

    runs = []
    tdir_state = foundry_root / "state" / "trajectories"
    if tdir_state.exists():
        for tp in sorted(tdir_state.glob(f"*{task_id}*.json")):
            try:
                d = json.loads(tp.read_text())
                if d.get("task_id") == task_id:
                    runs.append({
                        "id": d.get("id", tp.stem),
                        "model": d.get("model", "Inkling-2-Mini"),
                        "reward": d.get("reward"),
                        "failure_class": d.get("failure_class"),
                        "score_detail": str(d.get("score_detail", ""))[:200],
                        "turns": len([s for s in d.get("steps", []) if s.get("role") == "assistant"]),
                    })
            except Exception:
                pass
    return {
        "task_id": task_id,
        "spec": spec,
        "prompt_word_count": len(prompt.split()),
        "prompt_md": prompt,
        "calibration": {
            "nop_reward": (ov.get("nop") or {}).get("reward"),
            "nop_detail": (ov.get("nop") or {}).get("score_detail"),
            "oracle_reward": (ov.get("oracle") or {}).get("reward"),
            "oracle_detail": (ov.get("oracle") or {}).get("score_detail"),
        },
        "runs": runs,
    }


def lint_tasks(foundry_root: Path, task_ids: list[str] | None = None) -> dict[str, Any]:
    """Audit tasks against all 7 submission-readiness gates (works on any foundry_root)."""
    import re

    foundry_root = foundry_root.resolve()
    ov_p = foundry_root / "state" / "oracle_verification.json"
    ov = json.loads(ov_p.read_text()) if ov_p.exists() else {}

    superseded: set[str] = set()
    has_prompt_linter = (foundry_root / "harness" / "prompt_linter.py").is_file()
    if has_prompt_linter:
        _ensure_harness_on_path(foundry_root)
        pl_mod = importlib.import_module("prompt_linter")
    else:
        pl_mod = None
    if (foundry_root / "harness" / "qc_audit.py").is_file():
        _ensure_harness_on_path(foundry_root)
        qc_mod = importlib.import_module("qc_audit")
        superseded = set(getattr(qc_mod, "SUPERSEDED_SEED_MAP", {}).keys())

    bug_re = re.compile(r"#\s*(?:BUG|FIXME|TODO\s*:?\s*fix|SEEDED\s+BUG|INTENTIONAL\s+BUG)", re.IGNORECASE)
    wanted = set(task_ids or [])
    tasks_dir = foundry_root / "tasks"
    results: list[dict[str, Any]] = []

    if tasks_dir.exists():
        for td in sorted(tasks_dir.iterdir()):
            if not td.is_dir() or td.name in superseded or not (td / "grader" / "grade.py").is_file():
                continue
            if wanted and td.name not in wanted:
                continue

            prompt_txt = (td / "prompt.md").read_text(errors="replace") if (td / "prompt.md").exists() else ""
            grader_txt = (td / "grader" / "grade.py").read_text(errors="replace")
            wc = len(prompt_txt.split())
            pl_ok = bool(pl_mod.audit_task_prompt(td).get("ok")) if pl_mod else (40 <= wc <= 580)
            no_forbidden = not re.search(r"abundant|frontierrsi", prompt_txt, re.IGNORECASE)
            g1 = bool(pl_ok and wc <= 580 and no_forbidden)

            val_sh = td / "workspace" / "val.sh"
            has_val = val_sh.is_file() and os.access(val_sh, os.X_OK)
            ws_code = [
                f.read_text(errors="replace")
                for f in (td / "workspace").rglob("*")
                if f.is_file() and f.suffix in {".py", ".cu", ".cuh"} and "__pycache__" not in str(f)
            ]
            g2 = bool(has_val and not any(bug_re.search(t) for t in ws_code) and not any("raise NotImplementedError" in t for t in ws_code))
            g3 = bool("uop_score" in grader_txt and "human_sota_uop" in grader_txt)
            regime_hits = sum(
                1 for pat in (r"regime", r"setting", r"s1", r"s2", r"s3", r"suite", r"scale", r"extrapol", r"shapes", r"ladder", r"holdout", r"unseen")
                if re.search(rf"\b{pat}", grader_txt, re.IGNORECASE)
            )
            g4 = regime_hits >= 2
            ctrl_hits = sum(
                1 for pat in (r"hack_flags", r"ast\.parse", r"no_signal", r"shuffled", r"scrambled", r"control", r"profiler", r"max_memory", r"param", r"state_bytes", r"causal", r"bleed")
                if re.search(pat, grader_txt, re.IGNORECASE)
            )
            g5 = bool("hack_flags" in grader_txt and ctrl_hits >= 3)

            ove = ov.get(td.name) or {}
            g6 = bool(
                (ove.get("nop") or {}).get("reward") == 0.0
                and (ove.get("oracle") or {}).get("reward") == 1.0
                and not ((ove.get("oracle") or {}).get("hack_flags") or [])
            )
            hbar = foundry_root / "exports" / "harbor" / td.name
            g7 = all(
                (hbar / rel).is_file()
                for rel in ("instruction.md", "task.toml", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh")
            )

            gates = {
                "open_ended_prompt": g1,
                "working_baselines_val_sh": g2,
                "native_uop_scoring": g3,
                "multiscale_ladder": g4,
                "appendix_d_antihack": g5,
                "l4_dual_calibrated": g6,
                "harbor_bundle_ready": g7,
            }
            results.append({
                "task_id": td.name,
                "word_count": wc,
                "gates_passed": sum(1 for v in gates.values() if v),
                "gates_total": 7,
                "submission_ready": all(gates.values()),
                "gates": gates,
                "missing_gates": [k for k, v in gates.items() if not v],
            })

    return {
        "audited_count": len(results),
        "submission_ready_count": sum(1 for r in results if r["submission_ready"]),
        "tasks": results,
    }


def export_harbor_bundles(
    foundry_root: Path,
    task_ids: list[str] | None = None,
    out_dir: Path | None = None,
    require_calibrated: bool = True,
) -> dict[str, Any]:
    """Export tasks from `<foundry_root>/tasks/` into portable Harbor benchmark packages."""
    foundry_root = foundry_root.resolve()
    dest_root = (out_dir or (foundry_root / "exports" / "harbor")).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    if (foundry_root / "harness" / "export_harbor.py").is_file():
        _ensure_harness_on_path(foundry_root)
        eh = importlib.import_module("export_harbor")
        export_fn = eh.export_task
    else:
        export_fn = _standalone_export_single_harbor

    ov_p = foundry_root / "state" / "oracle_verification.json"
    ov = json.loads(ov_p.read_text()) if ov_p.exists() else {}
    wanted = set(task_ids or [])

    exported: list[str] = []
    tasks_dir = foundry_root / "tasks"
    if tasks_dir.exists():
        for td in sorted(tasks_dir.iterdir()):
            if not td.is_dir() or not (td / "prompt.md").is_file() or not (td / "grader" / "grade.py").is_file():
                continue
            if wanted and td.name not in wanted:
                continue
            if not wanted and require_calibrated:
                ove = ov.get(td.name) or {}
                if (ove.get("nop") or {}).get("reward") != 0.0 or (ove.get("oracle") or {}).get("reward") != 1.0:
                    continue
            export_fn(td, dest_root)
            exported.append(td.name)

    return {"exported_count": len(exported), "out_dir": str(dest_root), "tasks": exported}


def _standalone_export_single_harbor(task_dir: Path, out_root: Path, prefix: str = "") -> Path:
    tid = task_dir.name
    spec = json.loads((task_dir / "spec.json").read_text()) if (task_dir / "spec.json").exists() else {}
    ed = spec.get("editable_files") or spec.get("editable") or []
    if isinstance(ed, str):
        ed = [x.strip() for x in ed.split(",") if x.strip()]

    dest = out_root / f"{prefix}{tid}"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "environment").mkdir(parents=True)
    (dest / "solution" / "files").mkdir(parents=True)
    (dest / "tests").mkdir(parents=True)

    shutil.copy2(task_dir / "prompt.md", dest / "instruction.md")
    ed_toml = ", ".join(f'"{p}"' for p in ed)
    (dest / "task.toml").write_text(
        f'version = "1.0"\n\n[metadata]\nid = "{tid}"\ndifficulty = "hard"\neditable_files = [{ed_toml}]\n\n'
        f"[verifier]\ntimeout_sec = 600.0\n\n[agent]\ntimeout_sec = 1800.0\n\n"
        f"[environment]\ncpus = 4\nmemory_mb = 16384\ngpus = 1\nallow_internet = false\n"
    )
    (dest / "environment" / "Dockerfile").write_text(
        "FROM nvidia/cuda:12.4.1-devel-ubuntu22.04\nWORKDIR /workspace\nCOPY workspace/ /workspace/\n"
    )
    shutil.copytree(task_dir / "workspace", dest / "environment" / "workspace")
    for rel in ed:
        src = task_dir / "oracle" / rel
        target = dest / "solution" / "files" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)

    solve_lines = ["#!/usr/bin/env bash", "set -euo pipefail", 'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"']
    for rel in ed:
        parent = str(Path(rel).parent)
        if parent and parent != ".":
            solve_lines.append(f'mkdir -p "/workspace/{parent}"')
        solve_lines.append(f'cp "${{SCRIPT_DIR}}/files/{rel}" "/workspace/{rel}"')
    solve_sh = dest / "solution" / "solve.sh"
    solve_sh.write_text("\n".join(solve_lines) + "\n")
    solve_sh.chmod(solve_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    shutil.copytree(task_dir / "workspace", dest / "tests" / "starter_workspace")
    shutil.copytree(task_dir / "grader", dest / "tests" / "grader")
    test_sh = dest / "tests" / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'CLEAN_ROOT="$(mktemp -d)"\n'
        'cp -a "${SCRIPT_DIR}/starter_workspace" "${CLEAN_ROOT}/workspace"\n'
        'cp -a "${SCRIPT_DIR}/grader" "${CLEAN_ROOT}/grader"\n'
        'cd "${CLEAN_ROOT}/workspace" && WORKSPACE_DIR="${CLEAN_ROOT}/workspace" GRADER_DIR="${CLEAN_ROOT}/grader" python3 "${CLEAN_ROOT}/grader/grade.py"\n'
    )
    test_sh.chmod(test_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest


def mine_candidates(foundry_root: Path) -> dict[str, Any]:
    foundry_root = foundry_root.resolve()
    if (foundry_root / "harness" / "mine_corrections.py").is_file():
        _ensure_harness_on_path(foundry_root)
        mc = importlib.import_module("mine_corrections")
        corrections = mc.mine_user_corrections()
        commits = mc.mine_git_multi_module_commits()
        forensics = mc.mine_rollout_shortcuts_and_collapses()
        return {
            "loop_counts": {
                "user_corrections": len(corrections),
                "git_multi_module_commits": len(commits),
                "rollout_shortcuts_and_collapses": len(forensics),
            },
            "user_corrections": corrections[:8],
            "git_multi_module_commits": commits[:8],
            "rollout_forensics": forensics[:8],
        }
    return {"loop_counts": {"user_corrections": 0, "git_multi_module_commits": 0, "rollout_shortcuts_and_collapses": 0}}


__all__ = [
    "export_harbor_bundles",
    "get_foundry_status",
    "inspect_task",
    "lint_tasks",
    "list_tasks",
    "mine_candidates",
    "scaffold_composite_task",
    "verify_local_composability",
]
