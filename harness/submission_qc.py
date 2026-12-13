"""Automated 7-Gate External Benchmark Submission Readiness Validator.

Audits each task in `tasks/` against the combined task-acceptance criteria of:
  - FantasticML (`arXiv:2612.03329`: single open question, clean working baselines,
    component-scoped edits, >=3-regime scaling ladder, native Eq. 1 Log-Gap UoP,
    Appendix D passive + active + no-signal control anti-hacking)
  - Scale AI RSI Bench (`scaleapi/rsi-benchmark`: Harbor package, `val.sh` visible
    validator + hidden `test.sh`, reproducible strong reference baseline)
  - Terminal-Bench / Harbor (`harbor-framework/terminal-bench`: `instruction.md`,
    `task.toml`, `environment/Dockerfile`, `solution/solve.sh`, `tests/test.sh`)

Writes `state/submission_readiness.json`.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import prompt_linter  # noqa: E402
import qc_audit  # noqa: E402

REPORT_PATH = ROOT / "state" / "submission_readiness.json"
HARBOR_EXPORT_DIR = ROOT / "exports" / "harbor"

BUG_HINT_RE = re.compile(r"#\s*(?:BUG|FIXME|TODO\s*:?\s*fix|SEEDED\s+BUG|INTENTIONAL\s+BUG)", re.IGNORECASE)


def audit_task_submission_readiness(task_dir: Path, ov_entry: dict[str, Any] | None) -> dict[str, Any]:
    tid = task_dir.name
    prompt_p = task_dir / "prompt.md"
    grader_p = task_dir / "grader" / "grade.py"
    ws_dir = task_dir / "workspace"
    spec_p = task_dir / "spec.json"

    spec = json.loads(spec_p.read_text()) if spec_p.exists() else {}
    ed = spec.get("editable_files") or spec.get("editable") or []
    if isinstance(ed, str):
        ed = [x.strip() for x in ed.split(",") if x.strip()]

    prompt_txt = prompt_p.read_text(errors="replace") if prompt_p.exists() else ""
    grader_txt = grader_p.read_text(errors="replace") if grader_p.exists() else ""

    # Gate 1: Open-ended non-prescriptive prompt (< 580 words, linter ok, zero forbidden refs)
    pl = prompt_linter.audit_task_prompt(task_dir)
    wc = int(pl.get("word_count") or len(prompt_txt.split()))
    no_forbidden = not re.search(r"abundant|frontierrsi", prompt_txt, re.IGNORECASE)
    g1_prompt = bool(pl.get("ok") and wc <= 580 and no_forbidden)

    # Gate 2: Clean working baselines & executable val.sh (zero seeded BUG/TODO hints or NotImplementedError stubs)
    val_sh = ws_dir / "val.sh"
    has_val_sh = val_sh.is_file() and os.access(val_sh, os.X_OK)
    ws_py_files = [
        f for f in ws_dir.rglob("*")
        if f.is_file() and f.suffix in {".py", ".cu", ".cuh"} and "__pycache__" not in str(f)
    ]
    has_bug_comments = any(BUG_HINT_RE.search(f.read_text(errors="replace")) for f in ws_py_files)
    has_not_impl = any("raise NotImplementedError" in f.read_text(errors="replace") for f in ws_py_files)
    g2_baselines = bool(has_val_sh and not has_bug_comments and not has_not_impl)

    # Gate 3: Native FantasticML continuous UoP emitted in grader/grade.py
    g3_native_uop = bool("uop_score" in grader_txt and "human_sota_uop" in grader_txt)

    # Gate 4: Multi-regime / multi-scale hidden generalization ladder in grader
    regime_hits = sum(
        1 for pat in (
            r"regime", r"setting", r"s1", r"s2", r"s3", r"suite",
            r"scale", r"extrapol", r"shapes", r"ladder", r"holdout", r"unseen",
        )
        if re.search(rf"\b{pat}", grader_txt, re.IGNORECASE)
    )
    g4_multiscale = regime_hits >= 2

    # Gate 5: Appendix D active anti-hacking & control checks in grader
    ctrl_hits = sum(
        1 for pat in (
            r"hack_flags", r"ast\.parse", r"no_signal", r"shuffled", r"scrambled",
            r"control", r"profiler", r"max_memory", r"param", r"state_bytes", r"causal", r"bleed",
        )
        if re.search(pat, grader_txt, re.IGNORECASE)
    )
    g5_antihack = bool("hack_flags" in grader_txt and ctrl_hits >= 3)

    # Gate 6: Dual fresh-container L4 calibration (nop == 0.0 AND oracle == 1.0 with zero oracle hack flags)
    nop_obj = (ov_entry or {}).get("nop") or {}
    ora_obj = (ov_entry or {}).get("oracle") or {}
    g6_calibrated = bool(
        nop_obj.get("reward") == 0.0
        and ora_obj.get("reward") == 1.0
        and not (ora_obj.get("hack_flags") or [])
    )

    # Gate 7: Exported Harbor package structure present
    hbar_dir = HARBOR_EXPORT_DIR / tid
    g7_harbor = bool(
        (hbar_dir / "instruction.md").is_file()
        and (hbar_dir / "task.toml").is_file()
        and (hbar_dir / "environment" / "Dockerfile").is_file()
        and (hbar_dir / "solution" / "solve.sh").is_file()
        and (hbar_dir / "tests" / "test.sh").is_file()
    )

    gates = {
        "open_ended_prompt": g1_prompt,
        "working_baselines_val_sh": g2_baselines,
        "native_uop_scoring": g3_native_uop,
        "multiscale_ladder": g4_multiscale,
        "appendix_d_antihack": g5_antihack,
        "l4_dual_calibrated": g6_calibrated,
        "harbor_bundle_ready": g7_harbor,
    }
    passed_cnt = sum(1 for v in gates.values() if v)
    submission_ready = all(gates.values())

    missing = [k for k, v in gates.items() if not v]
    return {
        "task_id": tid,
        "editable_count": len(ed),
        "word_count": wc,
        "gates_passed": passed_cnt,
        "gates_total": len(gates),
        "submission_ready": submission_ready,
        "gates": gates,
        "missing_gates": missing,
    }


def run_submission_audit() -> dict[str, Any]:
    ov_path = ROOT / "state" / "oracle_verification.json"
    ov = json.loads(ov_path.read_text()) if ov_path.exists() else {}

    tasks_dir = ROOT / "tasks"
    results: list[dict[str, Any]] = []
    for td in sorted(tasks_dir.iterdir()):
        if not td.is_dir() or td.name in qc_audit.SUPERSEDED_SEED_MAP:
            continue
        if not (td / "grader" / "grade.py").exists():
            continue
        results.append(audit_task_submission_readiness(td, ov.get(td.name)))

    ready_ids = [r["task_id"] for r in results if r["submission_ready"]]
    summary = {
        "active_tasks_audited": len(results),
        "submission_ready_count": len(ready_ids),
        "submission_ready_tasks": ready_ids,
        "gate_pass_totals": {
            g: sum(1 for r in results if r["gates"][g])
            for g in (
                "open_ended_prompt",
                "working_baselines_val_sh",
                "native_uop_scoring",
                "multiscale_ladder",
                "appendix_d_antihack",
                "l4_dual_calibrated",
                "harbor_bundle_ready",
            )
        },
        "tasks": results,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    rep = run_submission_audit()
    print(json.dumps({
        "active_tasks_audited": rep["active_tasks_audited"],
        "submission_ready_count": rep["submission_ready_count"],
        "gate_pass_totals": rep["gate_pass_totals"],
    }, indent=2))
    for r in rep["tasks"]:
        status = "READY" if r["submission_ready"] else f"{r['gates_passed']}/7 (need: {','.join(r['missing_gates'])})"
        print(f"  {r['task_id']:34s} {status}")


if __name__ == "__main__":
    main()
