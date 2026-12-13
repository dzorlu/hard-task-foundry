"""Parallel Modal L4 verifier for nop (reward == 0.0) and oracle (reward == 1.0) across tasks."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import budget  # noqa: E402
import modal_l4  # noqa: E402

SKIP_NAMES = {"__pycache__", ".DS_Store", ".pytest_cache"}


def pack_dir_b64(src_dir: Path, extra_dir: Path | None = None) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for base in ([src_dir] + ([extra_dir] if extra_dir and extra_dir.exists() else [])):
            for p in sorted(base.rglob("*")):
                if any(part in SKIP_NAMES or part.endswith(".pyc") for part in p.parts):
                    continue
                rel = p.relative_to(base)
                tf.add(str(p), arcname=str(rel), recursive=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_task_spec(task_dir: Path) -> dict:
    spec_path = task_dir / "spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else {}
    task_id = spec.get("task_id") or spec.get("id") or task_dir.name
    editable = spec.get("editable_files") or spec.get("editable") or []
    if isinstance(editable, str):
        editable = [x.strip() for x in editable.split(",") if x.strip()]
    timeout_sec = int(spec.get("grader_timeout_sec") or spec.get("timeout_sec") or 600)
    return {
        "task_id": task_id,
        "dir": task_dir,
        "source": spec.get("source", "scraped"),
        "editable_files": editable,
        "timeout_sec": timeout_sec,
        "anti_hack": spec.get("anti_hack_summary") or spec.get("anti_hack") or "Fresh container + hidden checks",
        "raw_spec": spec,
    }


def collect_oracle_files(oracle_dir: Path, editable_files: list[str]) -> dict[str, str]:
    submitted: dict[str, str] = {}
    if not oracle_dir.exists():
        return submitted
    allowed = set(editable_files)
    for p in sorted(oracle_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_NAMES or part.endswith(".pyc") for part in p.parts):
            continue
        rel = os.path.normpath(str(p.relative_to(oracle_dir))).lstrip("/")
        if rel in allowed:
            submitted[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
    return submitted


def update_dashboard_with_oracles(results_by_task: dict[str, dict], specs_by_task: dict[str, dict]) -> None:
    d = budget.load_dashboard()
    existing = {t["id"]: t for t in d.get("tasks", [])}
    for tid, sp in specs_by_task.items():
        res = results_by_task[tid]
        nop_r = res["nop"]["reward"]
        ora_r = res["oracle"]["reward"]
        ok = (nop_r == 0.0 and ora_r == 1.0)
        row = existing.get(tid, {
            "id": tid,
            "source": sp["source"],
            "editable": ", ".join(sp["editable_files"]),
            "mini_solve": "—",
            "best_raw": "—",
            "anti_hack": sp["anti_hack"],
            "fixes": "Initial build",
        })
        row["source"] = sp["source"]
        row["editable"] = ", ".join(sp["editable_files"])
        row["anti_hack"] = sp["anti_hack"]
        row["nop"] = f"{nop_r:.1f}"
        row["oracle"] = f"{ora_r:.1f}"
        row["stage"] = "Oracle Verified" if ok else "Calibration Fix Needed"
        if row.get("mini_solve", "—") == "—":
            row["verdict"] = "Verified" if ok else "Needs Fix"
        existing[tid] = row

    d["tasks"] = list(existing.values())
    d["status"] = "Tasks Verified" if all(
        r["nop"]["reward"] == 0.0 and r["oracle"]["reward"] == 1.0 for r in results_by_task.values()
    ) else "Calibrating Oracles"
    budget.save_dashboard(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="", help="Comma-separated task IDs (default: all under tasks/)")
    args = ap.parse_args()

    tasks_root = ROOT / "tasks"
    selected = {x.strip() for x in args.tasks.split(",") if x.strip()}
    task_dirs = [
        p for p in sorted(tasks_root.iterdir())
        if p.is_dir() and (p / "grader" / "grade.py").exists() and (not selected or p.name in selected)
    ]
    if not task_dirs:
        raise SystemExit("No task directories with grader/grade.py found.")

    est_usd = round(0.08 * len(task_dirs), 2)
    budget.assert_budget_ok(estimated_next_usd=max(0.40, est_usd))
    budget.log_event(
        "CALIBRATE",
        f"Running parallel Modal L4 nop==0.0 & oracle==1.0 checks across {len(task_dirs)} tasks.",
        status="Verifying Nop & Oracle on L4",
        current_action=f"L4 nop/oracle verification ({len(task_dirs)} tasks)",
    )

    specs_by_task: dict[str, dict] = {}
    call_meta: list[tuple[str, str]] = []
    call_args: list[tuple] = []

    for td in task_dirs:
        sp = load_task_spec(td)
        tid = sp["task_id"]
        specs_by_task[tid] = sp
        ws_b64 = pack_dir_b64(td / "workspace")
        gr_b64 = pack_dir_b64(td / "grader")
        ora_files = collect_oracle_files(td / "oracle", sp["editable_files"])

        call_meta.append((tid, "nop"))
        call_args.append((tid, ws_b64, gr_b64, sp["editable_files"], {}, sp["timeout_sec"]))

        call_meta.append((tid, "oracle"))
        call_args.append((tid, ws_b64, gr_b64, sp["editable_files"], ora_files, sp["timeout_sec"]))

    results_by_task: dict[str, dict] = {tid: {} for tid in specs_by_task}
    with modal_l4.app.run():
        verdicts = []
        for v in modal_l4.grade_submission.starmap(call_args, return_exceptions=True):
            if isinstance(v, Exception):
                verdicts.append({
                    "reward": 0.0,
                    "score_detail": f"Exception: {type(v).__name__}: {v}",
                    "metrics": {},
                    "hack_flags": ["grader_exception"],
                    "elapsed_s": 0.0,
                })
            else:
                verdicts.append(v)

    for (tid, mode), v in zip(call_meta, verdicts):
        results_by_task[tid][mode] = v
        print(
            f"[{tid}] {mode:6s} -> reward={v.get('reward')} ({v.get('elapsed_s')}s) "
            f"detail={v.get('score_detail')} flags={v.get('hack_flags')}",
            flush=True,
        )

    out_file = ROOT / "state" / "oracle_verification.json"
    prev = json.loads(out_file.read_text()) if out_file.exists() else {}
    prev.update(results_by_task)
    out_file.write_text(json.dumps(prev, indent=2) + "\n")

    total_l4_s = sum(float(v.get("elapsed_s", 0.0)) + 6.0 for v in verdicts)
    budget.record_runtime_spend("L4", total_l4_s)
    update_dashboard_with_oracles(results_by_task, specs_by_task)
    snap = budget.sync_billing_to_dashboard(est_inflight_usd=0.0)

    n_ok = sum(
        1 for tid, r in results_by_task.items()
        if r["nop"]["reward"] == 0.0 and r["oracle"]["reward"] == 1.0
    )
    budget.log_event(
        "CALIBRATE",
        f"Oracle check finished: {n_ok}/{len(results_by_task)} tasks verified (spend=${snap['our_spend_usd']:.2f}).",
        current_action=f"Oracle check complete ({n_ok}/{len(results_by_task)} passed)",
    )
    if n_ok < len(results_by_task):
        sys.stdout.flush()
        os._exit(2)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
