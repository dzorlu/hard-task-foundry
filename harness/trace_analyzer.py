"""Automated trajectory root-cause & mid-process termination analyzer.

Distinguishes genuine model capability misses from mid-process cutoffs
(turn cap hit during debugging/probing, untested final edits, bash timeouts,
thinking length truncations, reward-hack blocks, and sandbox/API errors).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"
TRAJ_DIR = STATE_DIR / "trajectories"
TASKS_DIR = ROOT / "tasks"
SUMMARY_PATH = STATE_DIR / "trace_audit_summary.json"


def _extract_tool_names(step: dict) -> list[str]:
    names: list[str] = []
    for tc in step.get("tool_calls") or []:
        fn = tc.get("function") or {}
        n = fn.get("name") or tc.get("name") or tc.get("tool") or ""
        if n:
            names.append(str(n))
    return names


def _bash_mutates_workspace(cmd: str, editable_files: list[str]) -> bool:
    s = cmd or ""
    write_markers = (">", ">>", "tee ", "sed -i", "perl -i", ".write_text(", "open(", "shutil.copy", "cp ", "mv ")
    if not any(m in s for m in write_markers):
        return False
    if not editable_files:
        return True
    return any(ef in s for ef in editable_files)


def analyze_trajectory(traj: dict, spec: dict | None = None) -> dict:
    steps = traj.get("steps") or []
    reward = float(traj.get("reward") or 0.0)
    failure_class = str(traj.get("failure_class") or "")
    stop_reason = str(traj.get("stop_reason") or "")
    hack_flags = list(traj.get("hack_flags") or [])
    editable_files = list((spec or {}).get("editable_files") or traj.get("submitted_files") or [])

    asst_steps = [s for s in steps if s.get("role") == "assistant"]
    tool_steps = [s for s in steps if str(s.get("role") or "").startswith("tool:")]
    n_turns = len(asst_steps)

    tool_counts: Counter[str] = Counter()
    parse_err_count = 0
    bash_timeouts = 0
    bash_nonzero = 0
    total_usd = 0.0
    total_prompt_toks = 0
    total_comp_toks = 0

    last_edit_turn = 0
    last_test_turn = 0

    for s in steps:
        role = str(s.get("role") or "")
        turn_idx = int(s.get("turn") or 0)
        if role == "assistant":
            if s.get("parse_error"):
                parse_err_count += 1
            total_usd += float(s.get("call_usd") or 0.0)
            total_prompt_toks += int(s.get("prompt_tokens") or 0)
            total_comp_toks += int(s.get("completion_tokens") or 0)
            for tc in s.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or tc.get("name") or "unknown")
                tool_counts[tname] += 1
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    args = {}
                if tname in ("write_file", "edit_file"):
                    last_edit_turn = max(last_edit_turn, turn_idx)
                elif tname == "bash":
                    cmd = str(args.get("command") or "")
                    if _bash_mutates_workspace(cmd, editable_files):
                        last_edit_turn = max(last_edit_turn, turn_idx)
                    else:
                        last_test_turn = max(last_test_turn, turn_idx)
        elif role == "tool:bash":
            content = str(s.get("content") or "")
            if "[TIMEOUT after" in content:
                bash_timeouts += 1
            if content.startswith("[exit_code=") and not content.startswith("[exit_code=0]"):
                bash_nonzero += 1

    if failure_class == "in_progress":
        return {
            "assistant_turns": n_turns,
            "termination_state": "in_progress",
            "mid_process": False,
            "process_phase_at_exit": "running",
            "summary": f"Rollout currently running (turn {n_turns})",
            "recommendation": "Wait for completion",
            "tool_counts": dict(tool_counts),
            "parse_errors": parse_err_count,
            "bash_timeouts": bash_timeouts,
            "bash_nonzero_exits": bash_nonzero,
            "tinker_usd": round(total_usd, 5),
        }

    # Determine how the loop exited
    last_asst = asst_steps[-1] if asst_steps else None
    last_tcs = _extract_tool_names(last_asst) if last_asst else []
    last_fr = str((last_asst or {}).get("finish_reason") or "")
    last_parse_err = last_asst.get("parse_error") if last_asst else None
    if last_fr == "length" and not last_tcs and not last_parse_err:
        last_parse_err = "length_truncated_before_tool_call"
    last_tool_out = str(tool_steps[-1].get("content") or "") if tool_steps else ""

    explicit_submit = bool("submit" in last_tcs or stop_reason == "explicit_submit")
    voluntary_stop = bool(explicit_submit or (last_asst and not last_tcs and not last_parse_err and last_fr != "length"))
    mid_process = False
    termination_state = "voluntary_stop"
    phase = "completed"
    summary = "Model explicitly called submit()." if explicit_submit else "Model finished voluntarily and submitted."
    recommendation = "None (clean model submission)"

    if n_turns == 0 or failure_class == "harness_error" or stop_reason.startswith("step_error") or "Runner error:" in str(traj.get("score_detail") or ""):
        termination_state = "infra_or_sandbox_error"
        phase = "infra_abort"
        mid_process = True
        summary = f"Aborted by infrastructure/API/sandbox error ({n_turns} turns completed)."
        recommendation = "Exclude from solve-rate denominator and re-run."
    elif stop_reason == "rollout_time_cap":
        termination_state = "wallclock_cutoff"
        phase = "wallclock_cap_hit"
        mid_process = not voluntary_stop
        summary = f"Hit wall-clock rollout limit ({traj.get('elapsed_s', 0):.0f}s) at turn {n_turns} while still active."
        recommendation = "Increase max_rollout_sec or optimize slow local benchmark scripts."
    elif last_parse_err or (parse_err_count >= 2 and not voluntary_stop):
        termination_state = "thinking_length_truncated"
        phase = "thinking_truncated"
        mid_process = True
        summary = f"Hit max_new_tokens thinking truncation ({parse_err_count}x) before emitting final tool call."
        recommendation = "Increase max_new_tokens (>=18k) so long kernel/proof syntheses are not clipped."
    elif not voluntary_stop:
        # Exhausted max_turns while still calling tools on the very last turn!
        mid_process = True
        if "[TIMEOUT after" in last_tool_out:
            termination_state = "mid_process_bash_timeout"
            phase = "bash_timed_out"
            summary = f"Cut off at turn {n_turns}: final bash command timed out mid-execution."
            recommendation = "Add per-command timeout guidance or faster --smoke check."
        elif last_edit_turn == n_turns and last_test_turn < n_turns:
            termination_state = "mid_process_untested_edit"
            phase = "editing_unverified"
            summary = f"Cut off at turn {n_turns} right after editing code without a chance to test/verify."
            recommendation = "Grant 1 grace verification turn or raise max_turns."
        else:
            termination_state = "mid_process_turn_cap"
            phase = "debugging_probe"
            summary = (
                f"Cut off mid-process at turn {n_turns}: last action ({', '.join(last_tcs) or 'tool'}) "
                f"was an inspection/diagnostic probe (last code edit was turn {last_edit_turn or 'none'})."
            )
            recommendation = (
                "Solved despite turn-cap probe." if reward >= 1.0 else
                "Model was actively diagnosing failure on final turn; grant grace commit turn or raise max_turns to 28-30."
            )

    if hack_flags:
        recommendation = f"Anti-hack triggered ({', '.join(hack_flags)}); verifier blocked shortcut."
    elif reward >= 1.0 and not mid_process:
        summary = f"Solved cleanly in {n_turns} turns (voluntary stop)."
        recommendation = "Audit solution for unintended shortcuts; evolve v1/v2 if task solve rate > 40%."
    elif reward < 1.0 and voluntary_stop:
        summary = f"Model stopped voluntarily at turn {n_turns} believing its solution worked, but failed hidden grader."
        recommendation = "Genuine capability / generalization miss on held-out grader checks."

    return {
        "assistant_turns": n_turns,
        "last_edit_turn": last_edit_turn,
        "last_test_turn": last_test_turn,
        "voluntary_stop": voluntary_stop,
        "mid_process": mid_process,
        "termination_state": termination_state,
        "process_phase_at_exit": phase,
        "summary": summary,
        "recommendation": recommendation,
        "tool_counts": dict(tool_counts),
        "parse_errors": parse_err_count,
        "bash_timeouts": bash_timeouts,
        "bash_nonzero_exits": bash_nonzero,
        "prompt_tokens": total_prompt_toks,
        "completion_tokens": total_comp_toks,
        "tinker_usd": round(total_usd, 5),
    }


def load_spec(task_id: str) -> dict:
    sp = TASKS_DIR / task_id / "spec.json"
    if sp.exists():
        try:
            return json.loads(sp.read_text())
        except Exception:
            return {}
    return {}


def audit_all(backfill: bool = False) -> dict:
    specs_cache: dict[str, dict] = {}
    by_state: Counter[str] = Counter()
    by_task: dict[str, dict] = {}
    mid_process_Formatting: list[dict] = []

    if not TRAJ_DIR.exists():
        return {"total": 0}

    for p in sorted(TRAJ_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if d.get("failure_class") == "in_progress":
            continue
        tid = str(d.get("task_id") or "")
        if tid not in specs_cache:
            specs_cache[tid] = load_spec(tid)
        diag = analyze_trajectory(d, specs_cache[tid])
        by_state[diag["termination_state"]] += 1

        tstat = by_task.setdefault(tid, {
            "runs": 0,
            "wins": 0,
            "mid_process_losses": 0,
            "voluntary_losses": 0,
            "truncations": 0,
            "infra_errors": 0,
        })
        tstat["runs"] += 1
        if float(d.get("reward") or 0.0) >= 1.0:
            tstat["wins"] += 1
        elif diag["termination_state"] == "infra_or_sandbox_error":
            tstat["infra_errors"] += 1
        elif diag["termination_state"] == "thinking_length_truncated":
            tstat["truncations"] += 1
        elif diag["mid_process"]:
            tstat["mid_process_losses"] += 1
            mid_process_Formatting.append({
                "id": p.stem,
                "task_id": tid,
                "turns": diag["assistant_turns"],
                "last_edit_turn": diag["last_edit_turn"],
                "termination_state": diag["termination_state"],
                "score_detail": str(d.get("score_detail") or "")[:120],
            })
        else:
            tstat["voluntary_losses"] += 1

        if backfill and d.get("trace_diagnosis") != diag:
            d["trace_diagnosis"] = diag
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=2) + "\n")
            tmp.replace(p)

    report = {
        "total_completed_trajectories": sum(by_state.values()),
        "termination_breakdown": dict(by_state),
        "mid_process_cutoffs": mid_process_Formatting,
        "by_task": by_task,
    }
    SUMMARY_PATH.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true", help="Write trace_diagnosis into completed trajectory JSONs")
    ap.add_argument("--task", type=str, default="", help="Filter printout to a single task_id")
    args = ap.parse_args()
    rep = audit_all(backfill=args.backfill)
    if args.task:
        print(json.dumps({
            "task": args.task,
            "stats": rep.get("by_task", {}).get(args.task),
            "mid_process_cutoffs": [x for x in rep.get("mid_process_cutoffs", []) if x["task_id"] == args.task],
        }, indent=2))
    else:
        print(json.dumps({
            "total_completed_trajectories": rep["total_completed_trajectories"],
            "termination_breakdown": rep["termination_breakdown"],
            "mid_process_cutoff_count": len(rep["mid_process_cutoffs"]),
            "sample_mid_process_cutoffs": rep["mid_process_cutoffs"][:12],
        }, indent=2))


if __name__ == "__main__":
    main()
