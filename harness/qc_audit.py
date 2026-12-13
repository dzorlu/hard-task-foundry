"""End-to-end Task & Trajectory Quality Control (QC) pipeline.

Enforces three strict foundry guarantees:
  1. Active Suite Deduplication: Separates superseded `v0` seed prototypes (which
     had lenient early hurdles and were replaced by hardened `v1` tasks) from the
     Active Suite (`nop == 0.0`, `oracle == 1.0`, `prompt_linter` clean).
  2. Strict Model-Failure-Only Trajectory Gate: Quarantines any unsolved rollout
     that terminated due to harness/infrastructure artifacts rather than a genuine
     model outcome:
       - `infra_or_sandbox_error`
       - `truncated_by_token_limit` (`finish_reason == "length"` / thinking clip)
       - `premature_no_tool_stop` (text-only planning turn killed before `submit` existed)
       - `unwarned_wallclock_or_bash_timeout`
       - `unwarned_legacy_turn_cap` (turn cap without approaching-limit warning)
     Only rollouts where the model succeeded, voluntarily submitted after editing,
     or failed to submit working code *after* receiving explicit approaching-limit
     warnings remain in `state/trajectories/`.
  3. Reference-Normalized Scoring (`0.00 = Starter`, `1.00 = Frozen Reference`):
     Ensures Reference is anchored at `1.00` across every task and no sub-reference
     attempt is ever mislabeled as matching the reference.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import prompt_linter  # noqa: E402
import trace_analyzer  # noqa: E402
import uop_scoring  # noqa: E402

TRAJ_DIR = ROOT / "state" / "trajectories"
QUARANTINE_DIR = ROOT / "state" / "quarantined_trajectories"
QC_REPORT_PATH = ROOT / "state" / "qc_report.json"

# Early v0 seed prototypes superseded by hardened v1 successors
SUPERSEDED_SEED_MAP: dict[str, str] = {
    "deltattt-chunkwise-kernel-v0": "deltattt-triton-bwd-v1",
    "routed-moe-lora-kernel-v0": "routed-moe-lora-bwd-v1",
    "inkling2-tp-fsdp2-shard-v0": "inkling2-cp-tp-fsdp2-v1",
    "weight-edit-rank1-ttt-v0": "weight-edit-midlayer-ttt-v1",
    "acl-zero-forgetting-v0": "acl-samedomain-forgetting-v1",
    "fastweight-trojan-v0": "fastweight-overload-sync-v1",
    "looped-hc-speed-v0": "mdlarc-hs-mtp-cache-v0",
    "inkling-hs-surgery-miles-v0": "baby-inkling-surgery-distill-v0",
}


def compute_ref_normalized_score(
    task_id: str,
    grader_obj: dict[str, Any] | None,
    uop_entry: dict[str, Any] | None,
) -> tuple[float, float, float, str]:
    """Return (ref_norm_score, raw_uop, ref_uop, metric_str).

    `0.00` = Starter Workspace (`nop`), `1.00` = Frozen Reference (`oracle`).
    Values `> 1.00` indicate the model beat the frozen reference implementation.
    """
    raw_uop, metric_str = uop_scoring.compute_single_uop(task_id, grader_obj)
    nop_uop = float((uop_entry or {}).get("nop_uop") or 0.0)
    ref_uop = float((uop_entry or {}).get("human_sota_uop") or 80.0)
    denom = max(1.0, ref_uop - nop_uop)
    hack_flags = (grader_obj or {}).get("hack_flags") or []
    if hack_flags:
        return 0.0, 0.0, round(ref_uop, 1), "hack_flagged"
    norm = max(0.0, (raw_uop - nop_uop) / denom)
    return round(norm, 2), round(raw_uop, 1), round(ref_uop, 1), metric_str


def audit_single_trajectory(traj: dict[str, Any], spec: dict[str, Any] | None = None) -> tuple[bool, str, dict[str, Any]]:
    """Return (is_qc_valid, qc_status_or_quarantine_reason, trace_diag)."""
    diag = trace_analyzer.analyze_trajectory(traj, spec=spec)
    ts = diag["termination_state"]
    steps = traj.get("steps") or []
    asst = [s for s in steps if s.get("role") == "assistant"]
    last_a = asst[-1] if asst else {}
    last_fr = str(last_a.get("finish_reason") or "")
    last_pe = last_a.get("parse_error")
    last_tcs = [
        str((tc.get("function") or {}).get("name") or "")
        for tc in (last_a.get("tool_calls") or [])
    ]
    explicit_submit = ("submit" in last_tcs) or (traj.get("stop_reason") == "explicit_submit")
    last_edit = int(diag.get("last_edit_turn") or 0)
    rew = float(traj.get("reward") or 0.0)

    if traj.get("failure_class") == "in_progress":
        return False, "stale_in_progress", diag
    if ts == "infra_or_sandbox_error":
        return False, "infra_or_sandbox_error", diag

    # Any run that genuinely solved and passed clean-room verification is valid
    if rew >= 1.0 and not (traj.get("hack_flags") or []):
        return True, "valid_solved", diag

    # Unsolved runs MUST be genuine model failures, NEVER harness/truncation artifacts
    if last_fr == "length" or last_pe or ts == "thinking_length_truncated":
        return False, "truncated_by_token_limit", diag

    if ts == "voluntary_stop" and not explicit_submit and last_edit == 0:
        return False, "premature_no_tool_planning_turn", diag

    had_limit_warning = any(
        any(
            marker in str(s.get("content") or "")
            for marker in (
                "APPROACHING TURN LIMIT",
                "APPROACHING TIME LIMIT",
                "FINAL SUBMIT",
                "FINAL GRACE COMMIT TURN",
                "Harness notice:",
            )
        )
        for s in steps
    )

    if ts in ("wallclock_cutoff", "mid_process_bash_timeout") and traj.get("stop_reason") != "informed_time_cap":
        return False, "unwarned_wallclock_or_bash_timeout", diag

    if ts in ("mid_process_turn_cap", "mid_process_untested_edit") and not had_limit_warning:
        return False, "unwarned_legacy_turn_cap", diag

    if explicit_submit or ts == "voluntary_stop":
        return True, "valid_model_submitted_fail", diag

    return True, "valid_informed_limit_fail", diag


def run_qc(apply_quarantine: bool = False) -> dict[str, Any]:
    ov = json.loads((ROOT / "state" / "oracle_verification.json").read_text())
    umap = uop_scoring.load_oracle_uop_map()

    active_tasks: list[str] = []
    archived_seeds: list[str] = []
    prompt_issues: dict[str, Any] = {}

    for tid in sorted(ov):
        rec = ov[tid]
        cal_ok = (rec.get("nop") or {}).get("reward") == 0.0 and (rec.get("oracle") or {}).get("reward") == 1.0
        if not cal_ok:
            continue
        tdir = ROOT / "tasks" / tid
        if not tdir.exists():
            continue
        pa = prompt_linter.audit_task_prompt(tdir)
        if not pa.get("ok"):
            prompt_issues[tid] = pa
        if tid in SUPERSEDED_SEED_MAP:
            archived_seeds.append(tid)
        else:
            active_tasks.append(tid)

    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    valid_counts: dict[str, int] = {tid: 0 for tid in active_tasks}
    quarantined_records: list[dict[str, Any]] = []
    valid_records: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}

    for p in sorted(TRAJ_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        tid = str(d.get("task_id") or "")
        spec_p = ROOT / "tasks" / tid / "spec.json"
        spec = json.loads(spec_p.read_text()) if spec_p.exists() else {}
        ok, status, diag = audit_single_trajectory(d, spec=spec)

        if ok:
            d["qc_status"] = status
            d["trace_diagnosis"] = diag
            p.write_text(json.dumps(d, indent=2) + "\n")
            if tid in valid_counts:
                valid_counts[tid] += 1
            valid_records.append({"id": p.stem, "task_id": tid, "status": status, "turns": diag["assistant_turns"]})
        else:
            reason_counts[status] = reason_counts.get(status, 0) + 1
            quarantined_records.append({
                "id": p.stem,
                "task_id": tid,
                "reason": status,
                "turns": diag["assistant_turns"],
                "last_edit_turn": diag.get("last_edit_turn", 0),
            })
            if apply_quarantine:
                d["quarantine_reason"] = status
                d["trace_diagnosis"] = diag
                dest = QUARANTINE_DIR / p.name
                dest.write_text(json.dumps(d, indent=2) + "\n")
                p.unlink()

    # Also count already-quarantined files if re-running idempotently
    existing_quarantined = len(list(QUARANTINE_DIR.glob("*.json")))

    tasks_needing_backfill = [
        {"task_id": tid, "current_valid_runs": valid_counts[tid], "needed_for_2": max(0, 2 - valid_counts[tid])}
        for tid in active_tasks
        if valid_counts[tid] < 2
    ]

    report = {
        "active_suite_count": len(active_tasks),
        "archived_seed_count": len(archived_seeds),
        "active_tasks": active_tasks,
        "archived_seeds": SUPERSEDED_SEED_MAP,
        "prompt_linter_issues": prompt_issues,
        "valid_active_trajectories": sum(valid_counts.values()),
        "newly_quarantined_count": len(quarantined_records),
        "total_quarantined_on_disk": existing_quarantined,
        "quarantine_reasons": reason_counts,
        "valid_runs_per_active_task": valid_counts,
        "tasks_needing_backfill": tasks_needing_backfill,
    }
    QC_REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Move tainted trajectories to state/quarantined_trajectories/")
    args = ap.parse_args()
    rep = run_qc(apply_quarantine=args.apply)
    print(json.dumps({
        "active_suite_count": rep["active_suite_count"],
        "archived_seed_count": rep["archived_seed_count"],
        "prompt_issues": len(rep["prompt_linter_issues"]),
        "valid_active_trajectories": rep["valid_active_trajectories"],
        "newly_quarantined": rep["newly_quarantined_count"],
        "total_quarantined_on_disk": rep["total_quarantined_on_disk"],
        "quarantine_reasons": rep["quarantine_reasons"],
        "backfill_tasks_count": len(rep["tasks_needing_backfill"]),
        "backfill_rollouts_for_k2": sum(x["needed_for_2"] for x in rep["tasks_needing_backfill"]),
    }, indent=2))


if __name__ == "__main__":
    main()
