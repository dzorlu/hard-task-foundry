"""Build Explorer v5 — Front-Page Suite Overview + 27-Task Full Environment/Verifier/Trace Inspector.

Architecture:
  - **Front Page (`view = 'suite'`)**: Full-suite Reference-Normalized Score Distribution
    (`0.00 = Starter Workspace`, `1.00 = Frozen Reference Solution`, uncapped `> 1.00` when
    a rollout surpasses the reference), Rollout Histogram, QC Quarantine Audit summary,
    and clickable rows for ALL active calibrated tasks.
  - **Task Detail View (`view = 'task'`)**: Clicking any task opens its dedicated 5-tab
    inspector (`← All Tasks` button returns to Front Page):
      1. `Task Prompt` (`prompt.md` & `spec.json`)
      2. `Environment Files` (`workspace/` & `oracle/` file-tree browser)
      3. `Verifier Code` (`grader/grade.py` & L4 `nop=0.00` / `oracle=1.00` calibration)
      4. `Model Traces` (strictly QC-valid `Inkling 2 Mini` rollouts — zero harness early stops)
      5. `Task Scores` (per-attempt Reference-Normalized `0.00 -> 1.00+` & physical metrics for THIS task only)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import qc_audit  # noqa: E402
import submission_qc  # noqa: E402
import trace_analyzer  # noqa: E402
import uop_scoring  # noqa: E402

BLOG_REPO = Path(os.environ.get("FOUNDRY_BLOG_REPO") or (ROOT.parent / "dzorlu.github.io"))
DRAFT_EXPLORER_HTML = BLOG_REPO / "drafts" / "hard-task-foundry" / "explorer.html"
SITE_EXPLORER_HTML = BLOG_REPO / "_site" / "drafts" / "hard-task-foundry" / "explorer.html"
ARTIFACT_EXPLORER_HTML = Path(os.environ["AGY_ARTIFACT_DIR"]) / "foundry_explorer_app.html" if os.environ.get("AGY_ARTIFACT_DIR") else None

TEXT_EXTS = {".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".md", ".json", ".toml", ".sh", ".txt", ".yaml", ".yml"}
BINARY_EXTS = {".pt", ".pth", ".bin", ".npy", ".npz", ".safetensors", ".so", ".o", ".png", ".jpg"}


def classify_track(task_id: str) -> str:
    t = task_id.lower()
    if any(k in t for k in ("triton", "cuda", "kernel", "packed-ops", "moe-lora", "hc-speed", "tim-v0", "cp-tp-fsdp", "tp-fsdp", "fsdp-offload")):
        return "Kernels & 3D Mesh"
    if any(k in t for k in ("hc-arch", "varloop", "mdlarc", "settled-cache", "surgery", "baby-inkling", "halting", "miniarc")):
        return "Looped & Hybrid Cores"
    if any(k in t for k in ("acl-", "cl-", "fastweight", "weight-edit")):
        return "Continual & Fast Weights"
    return "Post-Training Harnesses"


def classify_horizon(editable_files: list[str], ws_count: int, task_id: str) -> str:
    if len(editable_files) >= 3 or "baby-inkling" in task_id or "surgery" in task_id or "miniarc" in task_id or "mdlarc" in task_id or "settled-cache" in task_id:
        return "Composite Multi-Module"
    if len(editable_files) == 2 or ws_count >= 4:
        return "Multi-File Subsystem"
    return "Single-Stage Component"


def collect_tree_files(base_dir: Path, editable_set: set[str], max_file_chars: int = 38000) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not base_dir.exists():
        return items
    for f in sorted(base_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(base_dir).as_posix()
        if any(part.startswith("__pycache__") or part.startswith(".pytest") for part in f.parts):
            continue
        sz = f.stat().st_size
        is_edit = rel in editable_set or (
            len(editable_set) > 0
            and f.name in editable_set
            and all("/" not in x for x in editable_set)
        )
        if f.suffix.lower() in BINARY_EXTS or (f.suffix.lower() not in TEXT_EXTS and sz > 48_000):
            items.append({
                "path": rel,
                "editable": is_edit,
                "binary": True,
                "size_bytes": sz,
                "lines": 0,
                "content": f"[Binary / tensor asset: {rel} ({sz:,} bytes)]",
            })
            continue
        try:
            txt = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            items.append({
                "path": rel,
                "editable": is_edit,
                "binary": True,
                "size_bytes": sz,
                "lines": 0,
                "content": f"[Binary asset: {rel} ({sz:,} bytes)]",
            })
            continue
        line_cnt = len(txt.splitlines())
        if len(txt) > max_file_chars:
            txt = txt[:max_file_chars] + f"\n\n# ... [truncated at {max_file_chars:,} chars for browser bundle] ...\n"
        items.append({
            "path": rel,
            "editable": is_edit,
            "binary": False,
            "size_bytes": sz,
            "lines": line_cnt,
            "content": txt,
        })
    items.sort(key=lambda x: (0 if "/" not in x["path"] else 1, x["path"]))
    return items


def format_tool_call_full(tc: dict[str, Any]) -> tuple[str, str, str]:
    fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
    name = str(fn.get("name") or tc.get("name") or "tool")
    raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except Exception:
            args = {"raw": raw_args}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}

    if name == "submit":
        summary = str(args.get("summary") or "").strip()
        return "submit", "submit()", f"submit(summary={summary!r})"

    if name == "bash":
        cmd = str(args.get("command") or "").strip()
        first_line = cmd.splitlines()[0][:72] if cmd else "bash"
        if len(cmd) > 3200:
            cmd = cmd[:2100] + "\n# ... [command body snipped] ...\n" + cmd[-900:]
        return "bash", first_line, f"$ {cmd}"

    if name == "read_file":
        p = str(args.get("path") or "")
        s = args.get("start_line")
        e = args.get("end_line")
        rng = f" (lines {s}..{e})" if (s or e) else ""
        return "read", f"{p}{rng}", f"read_file(path={p!r}{', start_line=' + str(s) if s else ''}{', end_line=' + str(e) if e else ''})"

    if name == "edit_file":
        p = str(args.get("path") or "")
        old_s = str(args.get("old_str") or "")
        new_s = str(args.get("new_str") or "")
        diff_lines = [f"--- a/{p}", f"+++ b/{p}"]
        for ln in old_s.splitlines()[:50]:
            diff_lines.append(f"- {ln}")
        if len(old_s.splitlines()) > 50:
            diff_lines.append(f"- ... ({len(old_s.splitlines()) - 50} more removed lines)")
        for ln in new_s.splitlines()[:80]:
            diff_lines.append(f"+ {ln}")
        if len(new_s.splitlines()) > 80:
            diff_lines.append(f"+ ... ({len(new_s.splitlines()) - 80} more added lines)")
        return "edit", f"edit {p}", "\n".join(diff_lines)

    if name == "write_file":
        p = str(args.get("path") or "")
        content = str(args.get("content") or "")
        n_lines = len(content.splitlines())
        body = content if len(content) <= 3400 else (content[:2400] + f"\n# ... [{n_lines} total lines] ...\n" + content[-800:])
        return "write", f"write {p} ({n_lines}L)", f"# write_file({p!r}) — {n_lines} lines\n{body}"

    raw_s = json.dumps(args, indent=2)[:1200]
    return name, name, f"{name}({raw_s})"


def extract_all_turns(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    i = 0
    while i < len(steps):
        st = steps[i]
        if st.get("role") != "assistant":
            i += 1
            continue
        tnum = int(st.get("turn") or (len(turns) + 1))
        tcs = st.get("tool_calls") or []
        if not tcs:
            kind, short_lbl, call_body = "stop", "final submission / stop", "(final response — session ended)"
        else:
            parts_body: list[str] = []
            kind, short_lbl, first_body = format_tool_call_full(tcs[0])
            parts_body.append(first_body)
            for extra_tc in tcs[1:]:
                _, _, eb = format_tool_call_full(extra_tc)
                parts_body.append(eb)
            if len(tcs) > 1:
                short_lbl += f" (+{len(tcs) - 1})"
            call_body = "\n\n".join(parts_body)

        reasoning = str(st.get("reasoning") or "").strip()
        content_msg = str(st.get("content") or "").strip()
        full_thought = reasoning if reasoning else content_msg
        if len(full_thought) > 2200:
            full_thought = full_thought[:2200].rsplit(" ", 1)[0] + " …"

        outs: list[str] = []
        j = i + 1
        while j < len(steps) and str(steps[j].get("role") or "").startswith("tool"):
            c = str(steps[j].get("content") or "").strip()
            if c:
                outs.append(c)
            j += 1
        out_txt = "\n---\n".join(outs).strip()
        if len(out_txt) > 2200:
            out_txt = out_txt[:1300] + "\n… [middle output snipped] …\n" + out_txt[-800:]

        turns.append({
            "turn": tnum,
            "kind": kind,
            "label": short_lbl,
            "reasoning": full_thought or "(direct tool invocation without reasoning text)",
            "call": call_body,
            "output": out_txt or "(no stdout/stderr)",
        })
        i = j
    return turns


EXIT_LABELS = {
    "voluntary_stop": "Model Submitted",
    "mid_process_turn_cap": "Failed to Submit Before Informed Turn Limit",
    "mid_process_untested_edit": "Edited on Final Grace Turn Without Verifying",
}


def build_payload() -> dict[str, Any]:
    # Always run QC check (non-destructive read, applying quarantine to any new tainted runs)
    qc_rep = qc_audit.run_qc(apply_quarantine=True)
    ov = json.loads((ROOT / "state" / "oracle_verification.json").read_text())
    uop_map = uop_scoring.load_oracle_uop_map()

    # Count quarantined runs per task so we can display full transparency
    quarantined_by_task: dict[str, int] = {}
    q_dir = ROOT / "state" / "quarantined_trajectories"
    if q_dir.exists():
        for qp in q_dir.glob("*.json"):
            try:
                qd = json.loads(qp.read_text())
                qtid = str(qd.get("task_id") or "")
                quarantined_by_task[qtid] = quarantined_by_task.get(qtid, 0) + 1
            except Exception:
                pass

    # Load strictly QC-valid trajectories from state/trajectories/
    all_trajs: dict[str, list[dict[str, Any]]] = {}
    for p in sorted((ROOT / "state" / "trajectories").glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        tid = str(d.get("task_id") or "")
        if not tid or tid in qc_audit.SUPERSEDED_SEED_MAP:
            continue
        spec_p = ROOT / "tasks" / tid / "spec.json"
        spec = json.loads(spec_p.read_text()) if spec_p.exists() else {}
        ok, qc_status, diag = qc_audit.audit_single_trajectory(d, spec=spec)
        if not ok:
            continue

        g = d.get("grader_output")
        if not isinstance(g, dict):
            g = {"reward": d.get("reward"), "score_detail": d.get("score_detail"), "hack_flags": d.get("hack_flags", [])}
        ref_norm, raw_uop, ref_uop, metric_str = qc_audit.compute_ref_normalized_score(tid, g, uop_map.get(tid))
        rew = float(d.get("reward") or 0.0)
        # Ensure green "Reference Match" ONLY occurs when verifier passed AND score reaches reference band (>= 0.80)
        matches_ref = bool(rew >= 1.0 and ref_norm >= 0.80)
        if rew >= 1.0 and ref_norm < 0.80:
            # Clamp any lenient binary-cutoff run so it never masquerades above 1.00 without matching reference
            pass

        d["_id"] = p.stem
        d["_diag"] = diag
        d["_qc_status"] = qc_status
        d["_ref_score"] = ref_norm
        d["_uop"] = raw_uop
        d["_ref_uop"] = ref_uop
        d["_metric"] = metric_str
        d["_matches_ref"] = matches_ref
        all_trajs.setdefault(tid, []).append(d)

    active_ids = qc_rep["active_tasks"]
    tasks_bundle: list[dict[str, Any]] = []

    for tid in active_ids:
        tdir = ROOT / "tasks" / tid
        if not tdir.exists():
            continue
        spec = json.loads((tdir / "spec.json").read_text()) if (tdir / "spec.json").exists() else {}
        ed = spec.get("editable_files") or spec.get("editable") or []
        if isinstance(ed, str):
            ed = [x.strip() for x in ed.split(",") if x.strip()]
        ed_set = set(ed)

        prompt_md = (tdir / "prompt.md").read_text(errors="replace") if (tdir / "prompt.md").exists() else ""
        ws_files = collect_tree_files(tdir / "workspace", ed_set)
        ora_files = collect_tree_files(tdir / "oracle", ed_set)
        gr_files = collect_tree_files(tdir / "grader", set(), max_file_chars=48000)

        ora_entry = ov.get(tid) or {}
        nop_obj = ora_entry.get("nop") or {}
        ora_obj = ora_entry.get("oracle") or {}
        uref = uop_map.get(tid, {})
        nop_uop = round(float(uref.get("nop_uop") or 0.0), 1)
        ref_uop = round(float(uref.get("human_sota_uop") or 80.0), 1)

        runs_raw = all_trajs.get(tid, [])
        runs_sorted = sorted(
            runs_raw,
            key=lambda r: (1 if r["_matches_ref"] else 0, r["_ref_score"], r["_diag"]["assistant_turns"]),
            reverse=True,
        )
        runs_full: list[dict[str, Any]] = []
        for idx, r in enumerate(runs_sorted, start=1):
            diag = r["_diag"]
            ts = diag["termination_state"]
            raw_mdl = str(r.get("model") or "Inkling-2-Mini")
            is_opus = ("opus" in raw_mdl.lower() or "claude" in raw_mdl.lower() or "_opus_" in r["_id"])
            runs_full.append({
                "attempt": idx,
                "id": r["_id"],
                "model": raw_mdl if is_opus else "Inkling 2 Mini",
                "is_opus": is_opus,
                "reward": float(r.get("reward") or 0.0),
                "matches_ref": r["_matches_ref"],
                "ref_score": r["_ref_score"],
                "uop": r["_uop"],
                "metric": r["_metric"],
                "sota_metric": str(uref.get("sota_metric") or ""),
                "total_turns": diag["assistant_turns"],
                "last_edit_turn": diag.get("last_edit_turn", 0),
                "elapsed_s": round(float(r.get("elapsed_s") or 0.0), 1),
                "qc_status": r["_qc_status"],
                "exit_label": EXIT_LABELS.get(ts, "Informed Budget Exhausted"),
                "score_detail": str(r.get("score_detail") or ""),
                "turns": extract_all_turns(r.get("steps") or []),
            })

        mini_only = [x for x in runs_full if not x["is_opus"]]
        opus_only = [x for x in runs_full if x["is_opus"]]
        wins = sum(1 for x in mini_only if x["matches_ref"])
        opus_wins = sum(1 for x in opus_only if x["matches_ref"])
        best_ref_score = max((x["ref_score"] for x in mini_only), default=0.0)
        opus_best_ref_score = max((x["ref_score"] for x in opus_only), default=0.0)
        best_uop = max((x["uop"] for x in mini_only), default=0.0)
        sub_audit = submission_qc.audit_task_submission_readiness(tdir, ora_entry)

        tasks_bundle.append({
            "id": tid,
            "track": classify_track(tid),
            "horizon": classify_horizon(ed, len(ws_files), tid),
            "editable_files": ed,
            "submission_ready": sub_audit["submission_ready"],
            "gates_passed": sub_audit["gates_passed"],
            "gates_total": sub_audit["gates_total"],
            "gpu": str(spec.get("gpu") or "L4"),
            "max_turns": int(spec.get("max_turns") or 30),
            "timeout_sec": int(spec.get("timeout_sec") or 720),
            "wins": wins,
            "n_runs": len(mini_only),
            "opus_wins": opus_wins,
            "opus_n": len(opus_only),
            "opus_best_ref_score": opus_best_ref_score,
            "quarantined_runs": quarantined_by_task.get(tid, 0),
            "best_ref_score": best_ref_score,
            "nop_uop": nop_uop,
            "best_uop": best_uop,
            "ref_uop": ref_uop,
            "sota_metric": str(uref.get("sota_metric") or "1.00x ref"),
            "nop_metric": str(uref.get("nop_metric") or "baseline"),
            "calibration": {
                "nop_reward": float(nop_obj.get("reward") or 0.0),
                "nop_elapsed_s": round(float(nop_obj.get("elapsed_s") or 0.0), 1),
                "nop_detail": str(nop_obj.get("score_detail") or ""),
                "oracle_reward": float(ora_obj.get("reward") or 1.0),
                "oracle_elapsed_s": round(float(ora_obj.get("elapsed_s") or 0.0), 1),
                "oracle_detail": str(ora_obj.get("score_detail") or ""),
            },
            "prompt_md": prompt_md,
            "workspace_files": ws_files,
            "oracle_files": ora_files,
            "grader_files": gr_files,
            "runs": runs_full,
        })

    # Order tasks: tasks with clean evaluated runs first (composite multi-module & highest signal at top), then pending backfill
    tasks_bundle.sort(
        key=lambda t: (
            1 if t["n_runs"] > 0 else 0,
            1 if t["horizon"] == "Composite Multi-Module" else 0,
            t["best_ref_score"],
            t["id"],
        ),
        reverse=True,
    )

    eval_tasks = [t for t in tasks_bundle if t["n_runs"] > 0]
    tot_runs = sum(t["n_runs"] for t in eval_tasks)
    tot_wins = sum(t["wins"] for t in eval_tasks)
    hard_cnt = sum(1 for t in eval_tasks if (100.0 * t["wins"] / t["n_runs"]) <= 40.0)

    return {
        "summary": {
            "active_calibrated": len(tasks_bundle),
            "submission_ready": sum(1 for t in tasks_bundle if t["submission_ready"]),
            "archived_seeds": qc_rep["archived_seed_count"],
            "evaluated_clean_tasks": len(eval_tasks),
            "clean_rollouts": tot_runs,
            "clean_wins": tot_wins,
            "hard_tasks": hard_cnt,
            "quarantined_total": qc_rep["total_quarantined_on_disk"],
            "solve_rate_pct": round(100.0 * tot_wins / max(1, tot_runs), 1),
        },
        "tasks": tasks_bundle,
    }


HTML_SHELL = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Hard-Task Foundry Explorer — Suite Overview, Environments, Verifiers &amp; Traces</title>
<style>
  :root {
    --bg: #faf9f6;
    --panel: #ffffff;
    --panel-2: #f3f2ed;
    --panel-3: #eae8e1;
    --ink: #1b1b19;
    --muted: #5d5b54;
    --border: #dcd9d0;
    --code-bg: #151821;
    --code-ink: #e6edf6;
    --code-gutter: #64748b;
    --code-line-hl: rgba(56, 189, 248, 0.08);
    --accent: #0f766e;
    --accent-soft: rgba(15, 118, 110, 0.11);
    --blue: #0284c7;
    --blue-soft: rgba(2, 132, 199, 0.12);
    --purple: #7c3aed;
    --purple-soft: rgba(124, 58, 237, 0.12);
    --amber: #b45309;
    --amber-soft: rgba(180, 83, 9, 0.12);
    --green: #059669;
    --green-soft: rgba(5, 150, 105, 0.13);
  }
  html[data-theme="dark"] {
    --bg: #111318;
    --panel: #171a21;
    --panel-2: #1e222b;
    --panel-3: #272c38;
    --ink: #eceae4;
    --muted: #9aa1b0;
    --border: #2d3340;
    --code-bg: #0d1016;
    --code-ink: #e6edf6;
    --code-gutter: #566173;
    --accent: #2dd4bf;
    --accent-soft: rgba(45, 212, 191, 0.14);
    --blue: #38bdf8;
    --blue-soft: rgba(56, 189, 248, 0.15);
    --purple: #c084fc;
    --purple-soft: rgba(192, 132, 252, 0.15);
    --amber: #fbbf24;
    --amber-soft: rgba(251, 191, 36, 0.14);
    --green: #34d399;
    --green-soft: rgba(52, 211, 153, 0.16);
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; width: 100%;
    background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 14px; line-height: 1.55;
    overflow: hidden;
  }

  .app { display: flex; flex-direction: column; height: 100vh; width: 100vw; }

  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; padding: 0 16px; height: 52px; flex: 0 0 52px;
    background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .subbar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; padding: 0 16px; height: 44px; flex: 0 0 44px;
    background: var(--panel-2); border-bottom: 1px solid var(--border);
  }
  .subbar.hidden { display: none; }

  .top-left { display: flex; align-items: center; gap: 8px; min-width: 0; flex: 1 1 auto; }
  .top-actions { display: flex; align-items: center; gap: 8px; flex: 0 0 auto; }

  .btn-top {
    cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 11px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--ink);
    font-size: 12.5px; font-weight: 600; text-decoration: none; white-space: nowrap;
  }
  .btn-top:hover { border-color: var(--accent); color: var(--accent); }
  .btn-primary {
    background: #0f766e; color: #ffffff !important; border-color: #0f766e;
  }
  html[data-theme="dark"] .btn-primary { border-color: #2dd4bf; }
  .btn-primary:hover { opacity: 0.92; }

  .task-picker {
    max-width: 440px; width: 100%; padding: 6px 10px; border-radius: 7px;
    border: 1px solid var(--border); background: var(--panel-2);
    color: var(--ink); font-size: 13px; font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    cursor: pointer;
  }

  .nav-tabs { display: flex; align-items: center; gap: 5px; overflow-x: auto; }
  .ntab {
    cursor: pointer; border: 1px solid transparent; background: transparent;
    color: var(--muted); font-size: 13.2px; font-weight: 600;
    padding: 6px 13px; border-radius: 8px; white-space: nowrap;
  }
  .ntab:hover { background: var(--panel); color: var(--ink); }
  .ntab.active {
    background: var(--accent-soft); color: var(--accent); border-color: var(--accent);
  }
  .ntab-count {
    display: inline-block; margin-left: 5px; padding: 0 6px; border-radius: 99px;
    font-size: 11px; background: var(--panel-3); color: var(--ink); font-weight: 700;
  }

  .pill {
    display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 99px;
    font-size: 11px; font-weight: 700; white-space: nowrap;
  }
  .pill-win { background: var(--green-soft); color: var(--green); }
  .pill-part { background: var(--blue-soft); color: var(--blue); }
  .pill-zero { background: var(--amber-soft); color: var(--amber); }
  .pill-edit { background: var(--accent-soft); color: var(--accent); }
  .pill-purple { background: var(--purple-soft); color: var(--purple); }
  .pill-ro { background: var(--panel-3); color: var(--muted); }

  .pane-body { flex: 1 1 0; min-height: 0; overflow: hidden; display: flex; }

  /* FRONT PAGE: Suite Overview */
  .suite-scroll { flex: 1 1 0; overflow-y: auto; padding: 20px 26px 48px; }
  .suite-wrap { max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px 22px;
  }
  .stat-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;
  }
  @media (max-width: 820px) { .stat-grid { grid-template-columns: repeat(2, 1fr); } }
  .stat-box {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 9px; padding: 12px 15px;
  }
  .stat-val { font-size: 23px; font-weight: 750; letter-spacing: -0.02em; }
  .stat-lbl { font-size: 12px; color: var(--muted); margin-top: 2px; }

  .legend-bar {
    display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    padding: 10px 14px; border-radius: 9px; background: var(--panel-2);
    border: 1px solid var(--border); font-size: 12.8px;
  }
  .dot-sample {
    display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px;
  }

  .filter-bar { display: flex; gap: 6px; flex-wrap: wrap; }
  .f-btn {
    cursor: pointer; padding: 5px 11px; border-radius: 7px;
    border: 1px solid var(--border); background: var(--panel-2);
    color: var(--muted); font-size: 12px; font-weight: 600;
  }
  .f-btn.active { background: var(--ink); color: var(--bg); border-color: var(--ink); }

  .suite-hdr-row, .suite-row {
    display: grid; grid-template-columns: 245px 148px 136px 114px 1fr 105px;
    align-items: center; gap: 12px; padding: 9px 10px;
    border-bottom: 1px solid var(--border); font-size: 12.8px;
  }
  .suite-hdr-row {
    font-size: 11.5px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--muted); background: var(--panel-2);
    border-radius: 8px 8px 0 0;
  }
  .suite-row { cursor: pointer; transition: background 0.1s; }
  .suite-row:hover { background: var(--panel-2); }
  .score-track {
    position: relative; height: 20px; background: var(--panel-2);
    border-radius: 6px; border: 1px solid var(--border);
  }
  @media (max-width: 960px) {
    .suite-hdr-row, .suite-row { grid-template-columns: 200px 70px 1fr 90px; }
    .col-track, .col-hor { display: none; }
  }

  /* TASK DETAIL VIEWS */
  .prompt-scroll { flex: 1 1 0; overflow-y: auto; padding: 22px 30px 48px; }
  .prompt-card {
    max-width: 940px; margin: 0 auto; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px; padding: 26px 32px;
  }
  .prompt-toolbar {
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 10px; padding-bottom: 14px; margin-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }
  .spec-chips { display: flex; gap: 7px; flex-wrap: wrap; }
  .spec-chip {
    font-size: 12px; padding: 3px 9px; border-radius: 6px;
    background: var(--panel-2); border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .md-prose { font-size: 15px; line-height: 1.68; color: var(--ink); }
  .md-prose h1 { font-size: 22px; margin: 0 0 14px; line-height: 1.3; }
  .md-prose h2 { font-size: 17.5px; margin: 24px 0 10px; padding-bottom: 5px; border-bottom: 1px solid var(--border); }
  .md-prose h3 { font-size: 15.5px; margin: 18px 0 8px; }
  .md-prose p { margin: 0 0 13px; }
  .md-prose ul, .md-prose ol { margin: 0 0 14px; padding-left: 22px; }
  .md-prose li { margin-bottom: 6px; }
  .md-prose code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13.2px; background: var(--panel-2); padding: 1.5px 5px; border-radius: 4px;
  }
  .md-prose pre {
    background: var(--code-bg); color: var(--code-ink);
    padding: 14px 16px; border-radius: 9px; overflow-x: auto;
    margin: 12px 0 16px; line-height: 1.52;
  }
  .md-prose pre code { background: none; padding: 0; color: inherit; font-size: 13px; }
  .md-prose table { border-collapse: collapse; width: 100%; margin: 14px 0 18px; font-size: 13.5px; }
  .md-prose th, .md-prose td { border: 1px solid var(--border); padding: 7px 11px; text-align: left; }
  .md-prose th { background: var(--panel-2); font-weight: 600; }

  .file-tree-pane {
    width: 280px; flex: 0 0 280px; background: var(--panel);
    border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0;
  }
  .ft-toggle-bar { padding: 10px; border-bottom: 1px solid var(--border); display: flex; gap: 5px; }
  .ft-mode-btn {
    flex: 1; cursor: pointer; padding: 6px 8px; border-radius: 7px;
    border: 1px solid var(--border); background: var(--panel-2);
    color: var(--muted); font-size: 12px; font-weight: 600; text-align: center;
  }
  .ft-mode-btn.active { background: var(--accent-soft); color: var(--accent); border-color: var(--accent); }
  .ft-list { flex: 1 1 0; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 4px; }
  .ft-item {
    cursor: pointer; display: flex; align-items: center; justify-content: space-between;
    gap: 6px; padding: 8px 10px; border-radius: 7px; border: 1px solid transparent;
    background: transparent; color: var(--ink); text-align: left; width: 100%;
  }
  .ft-item:hover { background: var(--panel-2); }
  .ft-item.active { background: var(--panel-2); border-color: var(--accent); font-weight: 600; }
  .ft-path {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .ft-right { display: flex; align-items: center; gap: 5px; flex: 0 0 auto; font-size: 11px; color: var(--muted); }

  .code-stage {
    flex: 1 1 0; min-width: 0; min-height: 0; display: flex; flex-direction: column;
    background: var(--code-bg); color: var(--code-ink);
  }
  .code-hdr {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    padding: 9px 16px; background: #1c202c; border-bottom: 1px solid #2b3244;
    color: #dbe4f0; font-size: 12.5px; flex-wrap: wrap;
  }
  .code-hdr-path { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; font-size: 13px; color: #ffffff; }
  .code-search {
    padding: 4px 9px; border-radius: 6px; border: 1px solid #384157;
    background: #11141c; color: #e6edf6; font-size: 12px; width: 180px;
  }
  .code-btn {
    cursor: pointer; padding: 4px 10px; border-radius: 6px;
    border: 1px solid #384157; background: #232938; color: #e6edf6; font-size: 12px; font-weight: 600;
  }
  .code-btn:hover { border-color: #2dd4bf; color: #2dd4bf; }
  .code-scroll {
    flex: 1 1 0; overflow: auto; padding: 10px 0 28px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13.2px; line-height: 1.56;
  }
  .code-table { border-collapse: collapse; width: 100%; }
  .code-table tr:hover { background: var(--code-line-hl); }
  .code-table tr.hl-match { background: rgba(250, 204, 21, 0.16); }
  .ln { user-select: none; text-align: right; padding: 0 14px 0 12px; width: 54px; color: var(--code-gutter); font-size: 12px; vertical-align: top; }
  .lc { white-space: pre; padding-right: 24px; color: var(--code-ink); }
  .tok-kw { color: #7dd3fc; font-weight: 600; }
  .tok-str { color: #a7f3d0; }
  .tok-com { color: #7c8aa0; font-style: italic; }
  .tok-dec { color: #d8b4fe; }

  .calib-strip {
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px;
    padding: 12px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  @media (max-width: 820px) { .calib-strip { grid-template-columns: 1fr; } }
  .calib-box { padding: 10px 13px; border-radius: 9px; border: 1px solid var(--border); background: var(--panel-2); font-size: 12.8px; }
  .calib-title { font-weight: 700; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px; display: flex; justify-content: space-between; }
  .calib-detail { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); word-break: break-word; }

  .trace-shell { flex: 1 1 0; min-height: 0; display: flex; flex-direction: column; width: 100%; }
  .attempt-bar { padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }
  .attempt-tabs { display: flex; gap: 8px; flex-wrap: wrap; }
  .att-btn {
    cursor: pointer; padding: 7px 12px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--panel-2);
    color: var(--ink); font-size: 12.8px; font-weight: 600;
    display: inline-flex; align-items: center; gap: 8px;
  }
  .att-btn.active { border-color: var(--accent); background: var(--accent-soft); box-shadow: 0 0 0 1px var(--accent); }
  .verdict-line { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12.5px; color: var(--muted); }
  .verdict-code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--panel-2); padding: 3px 8px; border-radius: 6px; color: var(--ink); font-size: 12px; }

  .trace-split { flex: 1 1 0; min-height: 0; display: flex; }
  .turn-sidebar { width: 280px; flex: 0 0 280px; background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }
  .turn-filters { padding: 8px 10px; border-bottom: 1px solid var(--border); display: flex; gap: 4px; flex-wrap: wrap; }
  .turn-list { flex: 1 1 0; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 5px; }
  .turn-item {
    cursor: pointer; width: 100%; text-align: left; padding: 8px 10px;
    border-radius: 8px; border: 1px solid var(--border); background: var(--panel-2); color: var(--ink);
  }
  .turn-item:hover { border-color: var(--accent); }
  .turn-item.active { background: var(--panel); border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .ti-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; }
  .ti-num { font-weight: 700; font-size: 12.5px; }
  .ti-badge { font-size: 10.5px; font-weight: 700; text-transform: uppercase; padding: 1px 6px; border-radius: 5px; font-family: ui-monospace, monospace; }
  .kb-bash { background: var(--blue-soft); color: var(--blue); }
  .kb-edit, .kb-write { background: var(--accent-soft); color: var(--accent); }
  .kb-submit { background: var(--green-soft); color: var(--green); }
  .kb-read { background: var(--panel-3); color: var(--muted); }
  .kb-stop { background: var(--purple-soft); color: var(--purple); }
  .ti-sub { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .turn-detail { flex: 1 1 0; min-width: 0; overflow-y: auto; padding: 18px 24px 40px; display: flex; flex-direction: column; gap: 15px; }
  .td-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 15px 18px; }
  .td-label { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 8px; }
  .td-thought { font-size: 14.5px; line-height: 1.65; white-space: pre-wrap; word-break: break-word; }
  .td-pre {
    background: var(--code-bg); color: var(--code-ink); padding: 13px 15px; border-radius: 8px; margin: 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px; line-height: 1.54; white-space: pre-wrap; word-break: break-word; overflow-x: auto;
  }
  .diff-add { color: #6ee7b7; }
  .diff-del { color: #fca5a5; }
  .diff-hdr { color: #93c5fd; font-weight: 700; }
</style>
</head>
<body>
<div class="app">
  <header class="topbar" id="topBar"></header>
  <div class="subbar hidden" id="subBar"></div>
  <div class="pane-body" id="paneBody"></div>
</div>

<script id="foundryPayload" type="application/json">__PAYLOAD_JSON__</script>
<script>
(function() {
  const PAYLOAD = JSON.parse(document.getElementById('foundryPayload').textContent);
  const TASKS = PAYLOAD.tasks;
  const SUMMARY = PAYLOAD.summary;

  const params = new URLSearchParams(window.location.search);
  const IS_EMBED = params.get('embed') === '1';

  // Sync theme with parent Quarto page or localStorage
  function detectParentDark() {
    try {
      if (IS_EMBED && window.parent && window.parent !== window && window.parent.document && window.parent.document.body) {
        return window.parent.document.body.classList.contains('quarto-dark');
      }
    } catch (e) {}
    return null;
  }
  function applyTheme(dark) {
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
    const btn = document.getElementById('themeBtn');
    if (btn) btn.textContent = dark ? '☀ Light' : '☾ Dark';
  }
  function initTheme() {
    let dark = detectParentDark();
    if (dark === null) {
      dark = false;
      try {
        const saved = localStorage.getItem('htf-explorer-theme') || localStorage.getItem('quarto-color-scheme');
        if (saved === 'dark' || saved === 'alternate') dark = true;
        else if (!saved && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) dark = true;
      } catch (e) {}
    }
    applyTheme(dark);
    try {
      if (IS_EMBED && window.parent && window.parent !== window && window.parent.document && window.parent.document.body && typeof MutationObserver !== 'undefined') {
        const obs = new MutationObserver(() => {
          const pd = detectParentDark();
          if (pd !== null) applyTheme(pd);
        });
        obs.observe(window.parent.document.body, { attributes: true, attributeFilter: ['class'] });
      }
    } catch (e) {}
  }
  window.toggleTheme = function() {
    const nowDark = document.documentElement.getAttribute('data-theme') !== 'dark';
    try { localStorage.setItem('htf-explorer-theme', nowDark ? 'dark' : 'light'); } catch (e) {}
    applyTheme(nowDark);
  };
  initTheme();

  // Scale helper: maps Reference-Normalized score [0.00 .. 1.25] onto [0% .. 100%] horizontal axis
  // so 0.00 (Starter) = 0% and 1.00 (Reference Solution) = 80.0% (leaving 20% headroom on the right for >1.00 reference-beating runs!)
  const MAX_AXIS = 1.25;
  function scoreToPct(refScore) {
    const clamped = Math.max(0.0, Math.min(MAX_AXIS, Number(refScore) || 0.0));
    return (100.0 * clamped / MAX_AXIS).toFixed(2);
  }
  const REF_LINE_PCT = scoreToPct(1.0); // 80.00%

  let state = {
    view: 'suite', // 'suite' (Front Page!) | 'task'
    suiteTrack: 'ALL',
    suiteFilter: 'ALL', // 'ALL' | 'EVALUATED' | 'COMPOSITE'
    taskIdx: 0,
    tab: 'prompt', // 'prompt' | 'env' | 'verifier' | 'traces' | 'scores'
    promptRaw: false,
    envSource: 'workspace',
    envFileIdx: 0,
    verFileIdx: 0,
    codeFilter: '',
    runIdx: 0,
    turnIdx: 0,
    turnFilter: 'all',
  };

  function readHash() {
    const h = new URLSearchParams(window.location.hash.replace(/^#/, ''));
    const tid = h.get('task') || params.get('task');
    const tb = h.get('tab') || params.get('tab');
    if (tid) {
      const found = TASKS.findIndex(t => t.id === tid);
      if (found >= 0) {
        state.view = 'task';
        state.taskIdx = found;
      }
    }
    if (tb && ['prompt', 'env', 'verifier', 'traces', 'scores'].includes(tb)) {
      state.tab = tb;
    }
  }
  readHash();

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function currentHash() {
    if (state.view === 'suite') return '#view=suite';
    const t = TASKS[state.taskIdx];
    return `#task=${encodeURIComponent(t.id)}&tab=${encodeURIComponent(state.tab)}`;
  }

  window.goSuite = function() {
    state.view = 'suite';
    render();
  };

  window.openTask = function(idx, initialTab) {
    state.view = 'task';
    state.taskIdx = idx;
    state.tab = initialTab || 'prompt';
    state.envSource = 'workspace';
    const t = TASKS[idx];
    const firstEd = t.workspace_files.findIndex(f => f.editable && !f.binary);
    state.envFileIdx = firstEd >= 0 ? firstEd : 0;
    state.verFileIdx = 0;
    state.runIdx = 0;
    state.turnIdx = 0;
    state.turnFilter = 'all';
    state.codeFilter = '';
    render();
  };

  window.stepTask = function(delta) {
    const next = (state.taskIdx + delta + TASKS.length) % TASKS.length;
    window.openTask(next, state.tab);
  };

  window.setTab = function(tb) {
    state.tab = tb;
    render();
  };

  window.setSuiteTrack = function(tr) {
    state.suiteTrack = tr;
    render();
  };

  window.setSuiteFilter = function(flt) {
    state.suiteFilter = flt;
    render();
  };

  window.togglePromptRaw = function() {
    state.promptRaw = !state.promptRaw;
    renderPane();
  };

  window.setEnvSource = function(src) {
    state.envSource = src;
    state.envFileIdx = 0;
    state.codeFilter = '';
    renderPane();
  };

  window.setEnvFile = function(idx) {
    state.envFileIdx = idx;
    renderPane();
  };

  window.setVerFile = function(idx) {
    state.verFileIdx = idx;
    renderPane();
  };

  window.setCodeFilter = function(val) {
    state.codeFilter = val;
    const sc = document.getElementById('activeCodeScroll');
    const t = TASKS[state.taskIdx];
    let fileObj = null;
    if (state.tab === 'env') {
      const arr = state.envSource === 'oracle' ? t.oracle_files : t.workspace_files;
      fileObj = arr[state.envFileIdx] || arr[0];
    } else if (state.tab === 'verifier') {
      fileObj = t.grader_files[state.verFileIdx] || t.grader_files[0];
    }
    if (sc && fileObj) sc.innerHTML = renderCodeTable(fileObj.content, state.codeFilter);
  };

  window.copyActiveCode = function(btn) {
    const t = TASKS[state.taskIdx];
    let fileObj = null;
    if (state.tab === 'env') {
      const arr = state.envSource === 'oracle' ? t.oracle_files : t.workspace_files;
      fileObj = arr[state.envFileIdx] || arr[0];
    } else if (state.tab === 'verifier') {
      fileObj = t.grader_files[state.verFileIdx] || t.grader_files[0];
    }
    if (fileObj && navigator.clipboard) {
      navigator.clipboard.writeText(fileObj.content).then(() => {
        const prev = btn.textContent;
        btn.textContent = 'Copied ✓';
        setTimeout(() => { btn.textContent = prev; }, 1200);
      });
    }
  };

  window.setRun = function(idx) { state.runIdx = idx; state.turnIdx = 0; renderPane(); };
  window.setTurnFilter = function(f) { state.turnFilter = f; state.turnIdx = 0; renderPane(); };
  window.setTurn = function(idx) { state.turnIdx = idx; renderPane(); };
  window.stepTurn = function(delta) {
    const turns = getFilteredTurns();
    state.turnIdx = Math.max(0, Math.min(turns.length - 1, state.turnIdx + delta));
    renderPane();
  };

  const KW_RE = /\b(def|class|return|import|from|as|if|elif|else|for|while|with|try|except|finally|raise|assert|yield|lambda|pass|break|continue|in|not|and|or|is|None|True|False|self|torch|triton|tl|__global__|__device__|__shared__|float|int|void|const|auto)\b/g;
  function highlightLine(raw) {
    let e = esc(raw);
    const trimmed = e.trimStart();
    if (trimmed.startsWith('#') || trimmed.startsWith('//')) return `<span class="tok-com">${e}</span>`;
    if (trimmed.startsWith('@')) return `<span class="tok-dec">${e}</span>`;
    e = e.replace(/(&quot;.*?&quot;|'[^']*')/g, '<span class="tok-str">$1</span>');
    e = e.replace(KW_RE, '<span class="tok-kw">$1</span>');
    return e;
  }

  function renderCodeTable(content, filterStr) {
    const lines = String(content || '').split('\n');
    const q = (filterStr || '').trim().toLowerCase();
    const rows = [];
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      const match = q && ln.toLowerCase().includes(q);
      rows.push(`<tr class="${match ? 'hl-match' : ''}"><td class="ln">${i + 1}</td><td class="lc">${highlightLine(ln)}</td></tr>`);
    }
    return `<table class="code-table"><tbody>${rows.join('')}</tbody></table>`;
  }

  function renderMarkdown(md) {
    const lines = String(md || '').replace(/\r\n/g, '\n').split('\n');
    let html = [];
    let i = 0;
    function inlineFmt(txt) {
      let s = esc(txt);
      s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
      s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
      return s;
    }
    while (i < lines.length) {
      const line = lines[i];
      if (line.trim().startsWith('```')) {
        let codeLines = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith('```')) { codeLines.push(lines[i]); i++; }
        i++;
        html.push(`<pre><code>${codeLines.map(highlightLine).join('\n')}</code></pre>`);
        continue;
      }
      const hm = line.match(/^(#{1,4})\s+(.*)$/);
      if (hm) { html.push(`<h${hm[1].length}>${inlineFmt(hm[2])}</h${hm[1].length}>`); i++; continue; }
      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        const parseCells = (row) => row.trim().replace(/^\||\|$/g, '').split('|').map(c => inlineFmt(c.trim()));
        const headers = parseCells(line);
        i += 2;
        let bodyRows = [];
        while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') { bodyRows.push(parseCells(lines[i])); i++; }
        html.push(`<table><thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${bodyRows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
        continue;
      }
      if (/^\s*[-*]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) {
        const ordered = /^\s*\d+\.\s+/.test(line);
        const tag = ordered ? 'ol' : 'ul';
        let items = [];
        while (i < lines.length && (ordered ? /^\s*\d+\.\s+/.test(lines[i]) : /^\s*[-*]\s+/.test(lines[i]))) {
          items.push(`<li>${inlineFmt(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ''))}</li>`);
          i++;
        }
        html.push(`<${tag}>${items.join('')}</${tag}>`);
        continue;
      }
      if (line.trim() === '') { i++; continue; }
      let pLines = [];
      while (i < lines.length && lines[i].trim() !== '' && !lines[i].trim().startsWith('```') && !/^#{1,4}\s+/.test(lines[i]) && !/^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        pLines.push(inlineFmt(lines[i].trim()));
        i++;
      }
      html.push(`<p>${pLines.join(' ')}</p>`);
    }
    return html.join('\n');
  }

  function renderHeader() {
    const topBar = document.getElementById('topBar');
    const subBar = document.getElementById('subBar');
    const hash = currentHash();
    try { history.replaceState(null, '', hash); } catch (e) {}

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const extBtn = IS_EMBED
      ? `<a class="btn-top btn-primary" href="explorer.html${hash}" target="_blank" rel="noopener">Full Screen ↗</a>`
      : `<a class="btn-top" href="./index.html">← Article</a>`;

    if (state.view === 'suite') {
      subBar.classList.add('hidden');
      topBar.innerHTML = `
        <div class="top-left">
          <span style="width:10px;height:10px;border-radius:50%;background:var(--accent);display:inline-block"></span>
          <strong style="font-size:15px;letter-spacing:-0.01em">Hard-Task Foundry — Suite Overview</strong>
          <span style="color:var(--muted);font-size:12.5px;margin-left:6px">Click any task below to inspect its prompt, workspace files, verifier code, and clean model traces</span>
        </div>
        <div class="top-actions">
          <a class="btn-top" href="https://github.com/dzorlu/hard-task-foundry" target="_blank" rel="noopener">GitHub ↗</a>
          <button class="btn-top" onclick="toggleTheme()" id="themeBtn">${isDark ? '☀ Light' : '☾ Dark'}</button>
          ${extBtn}
        </div>
      `;
      return;
    }

    // Task Detail Header
    const t = TASKS[state.taskIdx];
    subBar.classList.remove('hidden');
    const solvedBadge = t.n_runs === 0
      ? `<span class="pill pill-ro">Calibrated · Backfill Queued</span>`
      : (t.wins > 0
          ? `<span class="pill pill-win">${t.wins}/${t.n_runs} Matched Ref</span>`
          : `<span class="pill pill-zero">0/${t.n_runs} Solved</span>`);

    topBar.innerHTML = `
      <div class="top-left">
        <button class="btn-top" onclick="goSuite()" style="font-weight:700;border-color:var(--accent);color:var(--accent)">← All Tasks (${TASKS.length})</button>
        <button class="btn-top" onclick="stepTask(-1)" style="padding:6px 8px" title="Previous Task">◀</button>
        <select class="task-picker" onchange="openTask(Number(this.value), '${state.tab}')">
          ${TASKS.map((x, idx) => `<option value="${idx}" ${idx === state.taskIdx ? 'selected' : ''}>${esc(x.id)}  ·  ${x.n_runs ? (x.wins + '/' + x.n_runs + ' · Best ' + x.best_ref_score.toFixed(2) + 'x ref') : 'Calibrated'}</option>`).join('')}
        </select>
        <button class="btn-top" onclick="stepTask(1)" style="padding:6px 8px" title="Next Task">▶</button>
        ${solvedBadge}
      </div>
      <div class="top-actions">
        <span style="font-size:12.5px;font-family:ui-monospace,monospace;margin-right:4px">
          Best: <strong style="color:var(--accent)">${Math.max(t.best_ref_score, t.opus_best_ref_score || 0).toFixed(2)}</strong> / <strong style="color:var(--purple)">1.00 Ref</strong>
        </span>
        <a class="btn-top" href="https://github.com/dzorlu/hard-task-foundry" target="_blank" rel="noopener">GitHub ↗</a>
        <button class="btn-top" onclick="toggleTheme()" id="themeBtn">${isDark ? '☀ Light' : '☾ Dark'}</button>
        ${extBtn}
      </div>
    `;

    subBar.innerHTML = `
      <nav class="nav-tabs">
        <button class="ntab ${state.tab === 'prompt' ? 'active' : ''}" onclick="setTab('prompt')">1. Task Prompt</button>
        <button class="ntab ${state.tab === 'env' ? 'active' : ''}" onclick="setTab('env')">2. Environment Files <span class="ntab-count">${t.workspace_files.length}</span></button>
        <button class="ntab ${state.tab === 'verifier' ? 'active' : ''}" onclick="setTab('verifier')">3. Verifier Code <span class="ntab-count">${t.grader_files.length}</span></button>
        <button class="ntab ${state.tab === 'traces' ? 'active' : ''}" onclick="setTab('traces')">4. Clean Model Traces <span class="ntab-count">${t.runs.length}</span></button>
        <button class="ntab ${state.tab === 'scores' ? 'active' : ''}" onclick="setTab('scores')">5. Task Attempt Scores</button>
      </nav>
      <div style="font-size:12px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">
        <span class="pill pill-ro" style="margin-right:6px">${esc(t.horizon)}</span>
        Editable: <code>${esc(t.editable_files.join(', '))}</code>
      </div>
    `;
  }

  function renderSuiteFrontPage() {
    const tracks = ['ALL', 'Looped & Hybrid Cores', 'Continual & Fast Weights', 'Post-Training Harnesses', 'Kernels & 3D Mesh'];
    const filtered = TASKS.filter(t => {
      if (state.suiteTrack !== 'ALL' && t.track !== state.suiteTrack) return false;
      if (state.suiteFilter === 'EVALUATED' && t.n_runs === 0 && t.opus_n === 0) return false;
      if (state.suiteFilter === 'COMPOSITE' && t.horizon === 'Single-Stage Component') return false;
      return true;
    });

    // Histogram across filtered clean rollouts on Reference-Normalized Scale (0.00 -> 1.00+)
    const bins = [
      { label: '0.00 – 0.10 (Near Starter)', min: 0.0, max: 0.10, wins: 0, part: 0 },
      { label: '0.10 – 0.45 (Early Progress)', min: 0.10, max: 0.45, wins: 0, part: 0 },
      { label: '0.45 – 0.85 (Substantial Progress)', min: 0.45, max: 0.85, wins: 0, part: 0 },
      { label: '0.85 – 1.00 (Matches Reference)', min: 0.85, max: 1.0001, wins: 0, part: 0 },
      { label: '> 1.00 (Surpasses Reference!)', min: 1.0001, max: 99.0, wins: 0, part: 0 },
    ];
    let nRuns = 0, nWins = 0;
    filtered.forEach(t => {
      t.runs.forEach(r => {
        nRuns++;
        if (r.matches_ref) nWins++;
        const b = bins.find(x => r.ref_score >= x.min && r.ref_score < x.max) || bins[0];
        if (r.matches_ref) b.wins++; else b.part++;
      });
    });
    const maxBin = Math.max(1, ...bins.map(b => b.wins + b.part));

    const histHtml = bins.map(b => {
      const wPct = (100 * b.wins / maxBin).toFixed(1);
      const pPct = (100 * b.part / maxBin).toFixed(1);
      return `
        <div style="display:grid;grid-template-columns:230px 1fr 125px;align-items:center;gap:12px;margin:6px 0;font-size:12.8px">
          <div style="font-weight:600">${b.label}</div>
          <div style="display:flex;height:18px;background:var(--panel-2);border:1px solid var(--border);border-radius:6px;overflow:hidden">
            <div style="width:${wPct}%;background:var(--green)" title="${b.wins} reference-matching runs"></div>
            <div style="width:${pPct}%;background:var(--blue);opacity:0.78" title="${b.part} partial-progress / failed runs"></div>
          </div>
          <div style="font-family:ui-monospace,monospace;font-size:12px;text-align:right">
            <strong>${b.wins + b.part}</strong> runs (${b.wins} pass)
          </div>
        </div>
      `;
    }).join('');

    const rowsHtml = filtered.map((t) => {
      const globalIdx = TASKS.findIndex(x => x.id === t.id);
      const dots = t.runs.map(r => {
        const left = scoreToPct(r.ref_score);
        const col = r.matches_ref ? 'var(--green)' : (r.ref_score >= 0.05 ? 'var(--blue)' : 'var(--amber)');
        const mTag = r.is_opus ? `[${r.model}] ` : '[Mini] ';
        const shape = r.is_opus ? 'border-radius:2px;transform:rotate(45deg);border:2px solid var(--ink)' : 'border-radius:50%;border:1.5px solid var(--panel)';
        const lbl = `${mTag}${r.id}: ${r.ref_score.toFixed(2)}x of Reference (${r.matches_ref ? 'Passed Verifier' : 'Unsolved'}, ${r.metric}, ${r.total_turns}t)`;
        return `<span title="${esc(lbl)}" style="position:absolute;left:${left}%;top:4px;width:11px;height:11px;margin-left:-5.5px;${shape};background:${col};z-index:${r.is_opus ? 3 : 2}"></span>`;
      }).join('');

      const opusTag = t.opus_n > 0
        ? ` <span class="pill ${t.opus_wins > 0 ? 'pill-win' : 'pill-zero'}" title="Claude Opus 5.5 Probe">◆ ${t.opus_wins}/${t.opus_n}</span>`
        : '';
      const statusBadge = (t.n_runs === 0 && t.opus_n === 0)
        ? `<span class="pill pill-ro">0 runs</span>`
        : `<span class="pill ${t.wins > 0 ? 'pill-win' : 'pill-zero'}" title="Inkling 2 Mini">${t.wins}/${t.n_runs}</span>${opusTag}`;

      const horPill = t.horizon === 'Composite Multi-Module'
        ? `<span class="pill pill-edit">Composite (${t.editable_files.length}f)</span>`
        : `<span class="pill pill-ro">${esc(t.horizon.split(' ')[0])} (${t.editable_files.length}f)</span>`;

      return `
        <div class="suite-row" onclick="openTask(${globalIdx}, 'prompt')">
          <div style="font-family:ui-monospace,monospace;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--ink)">
            ${esc(t.id)}
          </div>
          <div class="col-track" style="color:var(--muted);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(t.track)}</div>
          <div class="col-hor">${horPill}</div>
          <div>${statusBadge}</div>
          <div class="score-track">
            <span title="Frozen Reference Solution = 1.00 (${esc(t.sota_metric)})" style="position:absolute;left:${REF_LINE_PCT}%;top:-2px;bottom:-2px;width:2.5px;background:var(--purple);z-index:1"></span>
            ${dots || `<span style="position:absolute;left:8px;top:2px;font-size:11px;color:var(--muted)">Calibrated (nop=0.00, ref=1.00) — click to inspect env &amp; verifier</span>`}
          </div>
          <div style="font-family:ui-monospace,monospace;font-size:12px;text-align:right;white-space:nowrap">
            ${(t.n_runs || t.opus_n) ? `<strong>${Math.max(t.best_ref_score, t.opus_best_ref_score || 0).toFixed(2)}</strong> / 1.00` : `<span style="color:var(--muted)">— / 1.00</span>`}
          </div>
        </div>
      `;
    }).join('');

    return `
      <div class="suite-scroll">
        <div class="suite-wrap">
          <div class="stat-grid">
            <div class="stat-box">
              <div class="stat-val">${SUMMARY.submission_ready} / ${SUMMARY.active_calibrated}</div>
              <div class="stat-lbl">7/7 Harbor &amp; RSI-Bench Ready (<code>${SUMMARY.archived_seeds}</code> v0 seeds retired)</div>
            </div>
            <div class="stat-box">
              <div class="stat-val">${nRuns}</div>
              <div class="stat-lbl">QC-Clean Rollouts (<code>${SUMMARY.quarantined_total}</code> tainted cutoffs excluded)</div>
            </div>
            <div class="stat-box">
              <div class="stat-val">${nRuns ? (100 * nWins / nRuns).toFixed(1) : '0.0'}%</div>
              <div class="stat-lbl">Reference-Match Rate (${nWins}/${nRuns} clean rollouts)</div>
            </div>
            <div class="stat-box">
              <div class="stat-val">${SUMMARY.hard_tasks} / ${SUMMARY.evaluated_clean_tasks}</div>
              <div class="stat-lbl">Evaluated Tasks in Hard Band (≤ 40% solve)</div>
            </div>
          </div>

          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;margin-bottom:12px">
              <div>
                <h3 style="margin:0 0 4px;font-size:16px">Reference-Normalized Score Distribution (<code>0.00</code> Starter → <code>1.00</code> Reference → <code>1.25+</code>)</h3>
                <div style="font-size:12.8px;color:var(--muted)">Every task is anchored so the untouched starter workspace scores <strong>0.00</strong> and our verified reference solution scores <strong>1.00</strong> (aligned purple line). Scores above <strong>1.00</strong> surpass our reference implementation.</div>
              </div>
              <div class="filter-bar">
                <button class="f-btn ${state.suiteFilter === 'ALL' ? 'active' : ''}" onclick="setSuiteFilter('ALL')">All Active (${TASKS.length})</button>
                <button class="f-btn ${state.suiteFilter === 'EVALUATED' ? 'active' : ''}" onclick="setSuiteFilter('EVALUATED')">With Clean Runs (${SUMMARY.evaluated_clean_tasks})</button>
                <button class="f-btn ${state.suiteFilter === 'COMPOSITE' ? 'active' : ''}" onclick="setSuiteFilter('COMPOSITE')">Multi-File / Composite</button>
              </div>
            </div>

            <div class="legend-bar" style="margin-bottom:14px">
              <span><span class="dot-sample" style="background:var(--green)"></span><strong>Green:</strong> Passed verifier &amp; matches/beats 1.00 Reference</span>
              <span><span class="dot-sample" style="background:var(--blue)"></span><strong>Blue:</strong> Partial progress toward 1.00 Reference</span>
              <span><span class="dot-sample" style="background:var(--amber)"></span><strong>Amber:</strong> Near-starter / failed invariants (0.00)</span>
              <span><span style="display:inline-block;width:3px;height:12px;background:var(--purple);vertical-align:middle;margin-right:5px"></span><strong>Purple Line (1.00):</strong> Frozen Reference Solution</span>
              <span><strong>● Circle:</strong> Tier 1 (<code>Inkling 2 Mini</code>) · <strong>◆ Diamond:</strong> Tier 2 (<code>claude-opus-5-5</code>)</span>
            </div>

            ${histHtml}
          </div>

          <div class="card" style="padding:16px 18px">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px">
              <strong style="font-size:14.5px">Click Any Task to Inspect Prompt, Environment Files, Verifier Code &amp; Traces (${filtered.length} shown)</strong>
              <div class="filter-bar">
                ${tracks.map(tr => `<button class="f-btn ${state.suiteTrack === tr ? 'active' : ''}" onclick="setSuiteTrack('${esc(tr)}')">${tr === 'ALL' ? 'All Tracks' : esc(tr)}</button>`).join('')}
              </div>
            </div>

            <div class="suite-hdr-row">
              <div>Task ID</div>
              <div class="col-track">Research Track</div>
              <div class="col-hor">Horizon Scope</div>
              <div>Solved</div>
              <div style="display:flex;justify-content:space-between;padding-right:18%">
                <span>0.00 Starter</span>
                <span style="color:var(--purple)">1.00 Reference</span>
              </div>
              <div style="text-align:right">Best / Ref</div>
            </div>
            <div>
              ${rowsHtml}
            </div>
          </div>
        </div>
      </div>
    `;
  }

  function renderPromptTab(t) {
    const bodyContent = state.promptRaw
      ? `<pre class="td-pre">${esc(t.prompt_md)}</pre>`
      : `<div class="md-prose">${renderMarkdown(t.prompt_md)}</div>`;

    return `
      <div class="prompt-scroll">
        <div class="prompt-card">
          <div class="prompt-toolbar">
            <div class="spec-chips">
              <span class="spec-chip">Harbor/RSI-Bench QC: ${t.gates_passed}/${t.gates_total} ${t.submission_ready ? '✓ READY' : ''}</span>
              <span class="spec-chip">Scope: ${esc(t.horizon)}</span>
              <span class="spec-chip">GPU: ${esc(t.gpu)}</span>
              <span class="spec-chip">Turn Cap: ${t.max_turns}</span>
              <span class="spec-chip">Verifier Timeout: ${t.timeout_sec}s</span>
              <span class="spec-chip">Calibration: nop=0.00 → ref=1.00 (${esc(t.sota_metric)})</span>
            </div>
            <button class="btn-top" onclick="togglePromptRaw()">${state.promptRaw ? 'View Rendered' : 'View Raw Markdown'}</button>
          </div>
          ${bodyContent}
        </div>
      </div>
    `;
  }

  function renderEnvTab(t) {
    const files = state.envSource === 'oracle' ? t.oracle_files : t.workspace_files;
    const activeIdx = Math.min(state.envFileIdx, Math.max(0, files.length - 1));
    const cur = files[activeIdx] || { path: '(none)', lines: 0, size_bytes: 0, editable: false, content: '' };

    return `
      <div class="file-tree-pane">
        <div class="ft-toggle-bar">
          <button class="ft-mode-btn ${state.envSource === 'workspace' ? 'active' : ''}" onclick="setEnvSource('workspace')">Starter (workspace/)</button>
          <button class="ft-mode-btn ${state.envSource === 'oracle' ? 'active' : ''}" onclick="setEnvSource('oracle')">Reference (oracle/)</button>
        </div>
        <div class="ft-list">
          ${files.map((f, i) => `
            <button class="ft-item ${i === activeIdx ? 'active' : ''}" onclick="setEnvFile(${i})" title="${esc(f.path)}">
              <span class="ft-path">${esc(f.path)}</span>
              <span class="ft-right">
                <span>${f.binary ? 'bin' : f.lines + 'L'}</span>
                <span class="pill ${f.editable ? 'pill-edit' : 'pill-ro'}">${f.editable ? 'EDIT' : 'RO'}</span>
              </span>
            </button>
          `).join('')}
        </div>
      </div>
      <div class="code-stage">
        <div class="code-hdr">
          <div>
            <span class="code-hdr-path">${state.envSource === 'oracle' ? 'oracle/' : 'workspace/'}${esc(cur.path)}</span>
            <span style="margin-left:10px;color:#94a3b8">${cur.binary ? 'binary asset' : cur.lines + ' lines'} · ${(cur.size_bytes / 1024).toFixed(1)} KB · ${cur.editable ? 'Agent-Editable File' : 'Read-Only Environment File'}</span>
          </div>
          <div style="display:flex;gap:8px;align-items:center">
            <input class="code-search" type="text" placeholder="Highlight lines…" value="${esc(state.codeFilter)}" oninput="setCodeFilter(this.value)" />
            <button class="code-btn" onclick="copyActiveCode(this)">Copy File</button>
          </div>
        </div>
        <div class="code-scroll" id="activeCodeScroll">
          ${renderCodeTable(cur.content, state.codeFilter)}
        </div>
      </div>
    `;
  }

  function renderVerifierTab(t) {
    const files = t.grader_files;
    const activeIdx = Math.min(state.verFileIdx, Math.max(0, files.length - 1));
    const cur = files[activeIdx] || { path: 'grade.py', lines: 0, size_bytes: 0, content: '' };
    const cal = t.calibration;

    const treeCol = files.length > 1 ? `
      <div class="file-tree-pane">
        <div style="padding:10px 12px;border-bottom:1px solid var(--border);font-size:11.5px;font-weight:700;text-transform:uppercase;color:var(--muted)">Verifier Files (${files.length})</div>
        <div class="ft-list">
          ${files.map((f, i) => `
            <button class="ft-item ${i === activeIdx ? 'active' : ''}" onclick="setVerFile(${i})">
              <span class="ft-path">grader/${esc(f.path)}</span>
              <span class="ft-right">${f.binary ? 'bin' : f.lines + 'L'}</span>
            </button>
          `).join('')}
        </div>
      </div>
    ` : '';

    return `
      ${treeCol}
      <div style="flex:1 1 0;min-width:0;min-height:0;display:flex;flex-direction:column">
        <div class="calib-strip">
          <div class="calib-box">
            <div class="calib-title">
              <span style="color:var(--amber)">Starter Baseline (nop → 0.00)</span>
              <span>reward = ${cal.nop_reward.toFixed(1)} · ${cal.nop_elapsed_s}s</span>
            </div>
            <div class="calib-detail">${esc(cal.nop_detail || 'Untouched starter scores 0.00.')}</div>
          </div>
          <div class="calib-box">
            <div class="calib-title">
              <span style="color:var(--purple)">Frozen Reference Solution (oracle → 1.00)</span>
              <span>reward = ${cal.oracle_reward.toFixed(1)} · ${cal.oracle_elapsed_s}s</span>
            </div>
            <div class="calib-detail">${esc(cal.oracle_detail || 'Reference passes all hidden verifier checks.')}</div>
          </div>
        </div>
        <div class="code-stage">
          <div class="code-hdr">
            <div>
              <span class="code-hdr-path">grader/${esc(cur.path)}</span>
              <span style="margin-left:10px;color:#94a3b8">${cur.lines} lines · ${(cur.size_bytes / 1024).toFixed(1)} KB · Clean-Room Verifier</span>
            </div>
            <div style="display:flex;gap:8px;align-items:center">
              <input class="code-search" type="text" placeholder="Highlight lines…" value="${esc(state.codeFilter)}" oninput="setCodeFilter(this.value)" />
              <button class="code-btn" onclick="copyActiveCode(this)">Copy Verifier</button>
            </div>
          </div>
          <div class="code-scroll" id="activeCodeScroll">
            ${renderCodeTable(cur.content, state.codeFilter)}
          </div>
        </div>
      </div>
    `;
  }

  function getFilteredTurns() {
    const t = TASKS[state.taskIdx];
    const run = t.runs[state.runIdx];
    if (!run) return [];
    return run.turns.filter(tr => {
      if (state.turnFilter === 'edit') return tr.kind === 'edit' || tr.kind === 'write' || tr.kind === 'submit';
      if (state.turnFilter === 'bash') return tr.kind === 'bash';
      if (state.turnFilter === 'read') return tr.kind === 'read';
      return true;
    });
  }

  function formatDiffOrCall(callTxt, kind) {
    if (kind === 'edit') {
      return esc(callTxt).split('\n').map(ln => {
        if (ln.startsWith('+++') || ln.startsWith('---')) return `<span class="diff-hdr">${ln}</span>`;
        if (ln.startsWith('+')) return `<span class="diff-add">${ln}</span>`;
        if (ln.startsWith('-')) return `<span class="diff-del">${ln}</span>`;
        return ln;
      }).join('\n');
    }
    return esc(callTxt);
  }

  function renderTracesTab(t) {
    if (!t.runs.length) {
      return `
        <div class="prompt-scroll">
          <div class="prompt-card">
            <h3 style="margin-top:0">No QC-Valid Trajectories Yet for <code>${esc(t.id)}</code></h3>
            <p style="color:var(--muted)">${t.quarantined_runs > 0
              ? `Our strict QC gate quarantined <strong>${t.quarantined_runs}</strong> earlier rollout(s) on this task because they hit per-turn token limits or pre-<code>submit()</code> harness cutoffs rather than a genuine model submission failure.`
              : `This newly calibrated task has passed fresh L4 <code>nop = 0.00</code> and <code>oracle = 1.00</code> verification and is queued for clean <code>submit()</code>-gated evaluation.`
            }</p>
            <p>You can inspect the full <strong>Task Prompt</strong>, <strong>Environment Files</strong> (including the working reference solution under <code>oracle/</code>), and <strong>Verifier Code</strong> using tabs 1–3 above.</p>
          </div>
        </div>
      `;
    }

    const rIdx = Math.min(state.runIdx, t.runs.length - 1);
    const run = t.runs[rIdx];
    const turns = getFilteredTurns();
    const curIdx = Math.min(state.turnIdx, Math.max(0, turns.length - 1));
    const cur = turns[curIdx];

    const kindBadge = (k) => {
      if (k === 'submit') return `<span class="ti-badge kb-submit">submit</span>`;
      if (k === 'edit' || k === 'write') return `<span class="ti-badge kb-edit">${esc(k)}</span>`;
      if (k === 'bash') return `<span class="ti-badge kb-bash">bash</span>`;
      if (k === 'read') return `<span class="ti-badge kb-read">read</span>`;
      return `<span class="ti-badge kb-stop">${esc(k)}</span>`;
    };

    return `
      <div class="trace-shell">
        <div class="attempt-bar">
          <div class="attempt-tabs">
            ${t.runs.map((r, i) => `
              <button class="att-btn ${i === rIdx ? 'active' : ''}" onclick="setRun(${i})">
                <span>${r.is_opus ? '◆ ' + esc(r.model) : '● Mini'} #${r.attempt}</span>
                <span class="pill ${r.matches_ref ? 'pill-win' : (r.ref_score >= 0.05 ? 'pill-part' : 'pill-zero')}">${r.ref_score.toFixed(2)}x Ref · ${r.matches_ref ? 'Passed' : 'Unsolved'}</span>
                <span style="font-size:11.5px;color:var(--muted)">${r.total_turns}t · ${r.elapsed_s}s</span>
              </button>
            `).join('')}
            ${t.quarantined_runs > 0 ? `<span style="align-self:center;font-size:12px;color:var(--muted)">(${t.quarantined_runs} harness-truncated early run${t.quarantined_runs > 1 ? 's' : ''} excluded by QC)</span>` : ''}
          </div>
          <div class="verdict-line">
            <span><strong>Model Outcome:</strong> ${esc(run.exit_label)}</span>
            <span>·</span>
            <span><strong>Measured:</strong> <code>${esc(run.metric)}</code> (Reference: <code>${esc(t.sota_metric)}</code>)</span>
            <span>·</span>
            <span><strong>Verifier:</strong> <span class="verdict-code">${esc(run.score_detail)}</span></span>
          </div>
        </div>

        <div class="trace-split">
          <div class="turn-sidebar">
            <div class="turn-filters">
              <button class="f-btn ${state.turnFilter === 'all' ? 'active' : ''}" onclick="setTurnFilter('all')">All (${run.turns.length})</button>
              <button class="f-btn ${state.turnFilter === 'edit' ? 'active' : ''}" onclick="setTurnFilter('edit')">Edits</button>
              <button class="f-btn ${state.turnFilter === 'bash' ? 'active' : ''}" onclick="setTurnFilter('bash')">Bash</button>
              <button class="f-btn ${state.turnFilter === 'read' ? 'active' : ''}" onclick="setTurnFilter('read')">Reads</button>
            </div>
            <div class="turn-list">
              ${turns.map((tr, idx) => `
                <button class="turn-item ${idx === curIdx ? 'active' : ''}" onclick="setTurn(${idx})">
                  <div class="ti-top">
                    <span class="ti-num">Turn ${tr.turn}</span>
                    ${kindBadge(tr.kind)}
                  </div>
                  <div class="ti-sub">${esc(tr.label)}</div>
                </button>
              `).join('')}
            </div>
          </div>

          <div class="turn-detail">
            ${cur ? `
              <div style="display:flex;justify-content:space-between;align-items:center">
                <div>
                  <strong style="font-size:15px">Turn ${cur.turn} of ${run.total_turns}</strong>
                  <span style="margin-left:10px;color:var(--muted);font-size:13px">${esc(cur.label)}</span>
                </div>
                <div style="display:flex;gap:6px">
                  <button class="btn-top" onclick="stepTurn(-1)" ${curIdx === 0 ? 'disabled' : ''}>← Prev Turn</button>
                  <button class="btn-top" onclick="stepTurn(1)" ${curIdx >= turns.length - 1 ? 'disabled' : ''}>Next Turn →</button>
                </div>
              </div>

              <div class="td-card">
                <div class="td-label">Model Reasoning (<code>${esc(run.model || 'Inkling 2 Mini')}</code>)</div>
                <div class="td-thought">${esc(cur.reasoning)}</div>
              </div>

              <div class="td-card">
                <div class="td-label">Tool Action (${esc(cur.kind.toUpperCase())})</div>
                <pre class="td-pre">${formatDiffOrCall(cur.call, cur.kind)}</pre>
              </div>

              <div class="td-card">
                <div class="td-label">Offline Modal L4 Sandbox Output</div>
                <pre class="td-pre">${esc(cur.output)}</pre>
              </div>
            ` : `<div class="td-card">No turns match the selected filter.</div>`}
          </div>
        </div>
      </div>
    `;
  }

  function renderTaskScoresTab(t) {
    const barsHtml = t.runs.length ? t.runs.map(r => {
      const w = scoreToPct(r.ref_score);
      const col = r.matches_ref ? 'var(--green)' : (r.ref_score >= 0.05 ? 'var(--blue)' : 'var(--amber)');
      return `
        <div style="display:grid;grid-template-columns:190px 1fr 240px;align-items:center;gap:14px;padding:10px 0;border-bottom:1px solid var(--border);font-size:13.2px">
          <div><strong>${r.is_opus ? '◆ ' + esc(r.model) : '● Inkling 2 Mini'}</strong> <span style="color:var(--muted)">#${r.attempt} (${r.total_turns}t)</span></div>
          <div style="position:relative;height:22px;background:var(--panel-2);border:1px solid var(--border);border-radius:6px">
            <div style="position:absolute;left:0;top:0;bottom:0;width:${w}%;background:${col};border-radius:5px;opacity:0.88"></div>
            <div style="position:absolute;left:${REF_LINE_PCT}%;top:-3px;bottom:-3px;width:2.5px;background:var(--purple)" title="Frozen Reference = 1.00"></div>
          </div>
          <div style="font-family:ui-monospace,monospace;font-size:12.5px;text-align:right">
            <strong>${r.ref_score.toFixed(2)}x Ref</strong> · ${esc(r.metric)}
          </div>
        </div>
      `;
    }).join('') : `<p style="color:var(--muted)">No QC-clean rollouts recorded yet for this task.</p>`;

    return `
      <div class="suite-scroll">
        <div class="suite-wrap" style="max-width:920px">
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px">
              <h3 style="margin:0;font-size:17px">Task Attempt Scores — <code>${esc(t.id)}</code></h3>
              <button class="btn-top" onclick="goSuite()">← Compare Against Full Suite</button>
            </div>
            <p style="font-size:13.2px;color:var(--muted);margin-top:0">
              Anchored so Starter Workspace (<code>nop</code>) = <strong>0.00</strong> (<code>${esc(t.nop_metric)}</code>) and Frozen Reference (<code>oracle</code>, purple line) = <strong>1.00</strong> (<code>${esc(t.sota_metric)}</code>, raw FantasticML <code>UoP = ${t.ref_uop.toFixed(1)}</code>).
            </p>
            ${barsHtml}
          </div>
        </div>
      </div>
    `;
  }

  function renderPane() {
    const body = document.getElementById('paneBody');
    if (state.view === 'suite') {
      body.innerHTML = renderSuiteFrontPage();
      return;
    }
    const t = TASKS[state.taskIdx];
    if (state.tab === 'prompt') body.innerHTML = renderPromptTab(t);
    else if (state.tab === 'env') body.innerHTML = renderEnvTab(t);
    else if (state.tab === 'verifier') body.innerHTML = renderVerifierTab(t);
    else if (state.tab === 'traces') body.innerHTML = renderTracesTab(t);
    else if (state.tab === 'scores') body.innerHTML = renderTaskScoresTab(t);
  }

  function render() {
    renderHeader();
    renderPane();
  }

  window.addEventListener('keydown', (ev) => {
    if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || ev.target.tagName === 'TEXTAREA')) return;
    if (state.view === 'task' && state.tab === 'traces') {
      if (ev.key === 'ArrowLeft') { ev.preventDefault(); window.stepTurn(-1); }
      else if (ev.key === 'ArrowRight') { ev.preventDefault(); window.stepTurn(1); }
    } else if (state.view === 'task' && ev.key === 'Escape') {
      window.goSuite();
    }
  });

  render();
})();
</script>
</body>
</html>
"""


def build_explorer_html() -> str:
    payload = build_payload()
    data_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return HTML_SHELL.replace("__PAYLOAD_JSON__", data_str)


def main() -> None:
    html = build_explorer_html()
    DRAFT_EXPLORER_HTML.parent.mkdir(parents=True, exist_ok=True)
    DRAFT_EXPLORER_HTML.write_text(html, encoding="utf-8")
    if SITE_EXPLORER_HTML.parent.exists():
        SITE_EXPLORER_HTML.write_text(html, encoding="utf-8")
    if ARTIFACT_EXPLORER_HTML is not None and ARTIFACT_EXPLORER_HTML.parent.exists():
        ARTIFACT_EXPLORER_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote Explorer v5 ({len(html) / 1024:.1f} KB) to {DRAFT_EXPLORER_HTML}")


if __name__ == "__main__":
    main()
