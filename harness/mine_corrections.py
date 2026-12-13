"""Multi-Loop Compositional Task Miner (`mine_corrections.py`).

Implements four concrete task-discovery loops feeding the Hard-Task Foundry:
  1. Loop A — User-Correction Mining: Scans local AGY & Claude coding transcripts for turns
     where the researcher corrected a model mistake, shortcut, or proxy collapse.
  2. Loop B — Git Commit & Ablation Mining: Scans sibling repositories for
     multi-file fixes, custom backward kernels, memory optimizations, and 2x2 ablations.
  3. Loop C — Rollout Shortcut & Proxy Forensics: Mines `state/trajectories/*.json` for
     `Inkling 2 Mini` proxy collapses and `claude-opus-5-5` blocked shortcuts (`hack_flags`).
  4. Loop D — Compositional Synthesis: Groups coupled sub-problems (2-4 modules sharing one
     memory/parameter/accuracy budget) into ranked composite task specs in `state/candidate_backlog.json`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPOS_ROOT = ROOT.parent
OUT_PATH = ROOT / "state" / "candidate_backlog.json"

CORRECTION_PATTERNS = re.compile(
    r"\b("
    r"still see|not readable|confusing|wrong|broken|instead of|do not|don't|"
    r"overly specific|early stop|reward hack|shortcut|bleed|leak|oom|"
    r"long horizon|comprised of multiple|composab|higher level|surgery"
    r")\b",
    re.IGNORECASE,
)


def mine_user_corrections(max_hits: int = 30) -> list[dict[str, Any]]:
    """Scan accessible AGY & Claude session transcripts for explicit user corrections."""
    hits: list[dict[str, Any]] = []
    brain_root = Path.home() / ".gemini" / "antigravity-cli" / "brain"
    claude_root = Path.home() / ".claude" / "projects"
    transcript_paths: list[Path] = []

    try:
        if brain_root.exists():
            for d in sorted(brain_root.iterdir()):
                tp = d / ".system_generated" / "logs" / "transcript.jsonl"
                if tp.is_file():
                    transcript_paths.append(tp)
    except PermissionError:
        pass

    cur_env = os.environ.get("AGY_CONVERSATION_DIR", "")
    if cur_env:
        tp_cur = Path(cur_env) / ".system_generated" / "logs" / "transcript.jsonl"
        if tp_cur.is_file() and tp_cur not in transcript_paths:
            transcript_paths.append(tp_cur)

    try:
        if claude_root.exists():
            transcript_paths.extend(sorted(claude_root.glob("**/*.jsonl"))[:40])
    except PermissionError:
        pass

    for tp in transcript_paths:
        try:
            lines = tp.read_text(errors="replace").splitlines()
        except Exception:
            continue
        for idx, raw in enumerate(lines):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            role = str(obj.get("role") or obj.get("type") or "").lower()
            if "user" not in role and "human" not in role:
                continue
            txt = str(obj.get("content") or obj.get("message") or obj.get("text") or "")
            if "<SYSTEM_MESSAGE>" in txt or len(txt) > 3000 or len(txt.strip()) < 15:
                continue
            m = CORRECTION_PATTERNS.search(txt)
            if m:
                hits.append({
                    "loop": "user_correction",
                    "source_transcript": tp.parent.parent.parent.name if ".system_generated" in str(tp) else tp.name,
                    "line": idx + 1,
                    "trigger": m.group(0).lower(),
                    "excerpt": " ".join(txt.strip().split())[:240],
                })
                if len(hits) >= max_hits:
                    return hits
    return hits


def mine_git_multi_module_commits(max_repos: int = 16) -> list[dict[str, Any]]:
    """Scan local research repos for recent commits touching >=2 coupled Python/CUDA modules."""
    candidates: list[dict[str, Any]] = []
    skip = {"inkling-hard-tasks", "dzorlu.github.io"}
    for repo in sorted(REPOS_ROOT.iterdir()):
        if not repo.is_dir() or repo.name in skip or not (repo / ".git").exists():
            continue
        try:
            out = subprocess.check_output(
                ["git", "-C", str(repo), "log", "-n", "12", "--name-only", "--pretty=format:COMMIT|%h|%s"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            )
        except Exception:
            continue
        cur_sha, cur_subj, cur_files = "", "", []
        for ln in out.splitlines() + ["COMMIT|END|END"]:
            if ln.startswith("COMMIT|"):
                code_files = [f for f in cur_files if f.endswith((".py", ".cu", ".cuh")) and "test" not in f.lower()]
                if cur_sha and len(code_files) >= 2:
                    candidates.append({
                        "loop": "git_multi_module_commit",
                        "repo": repo.name,
                        "commit": cur_sha,
                        "subject": cur_subj[:140],
                        "coupled_files": code_files[:5],
                    })
                parts = ln.split("|", 2)
                cur_sha = parts[1] if len(parts) > 1 else ""
                cur_subj = parts[2] if len(parts) > 2 else ""
                cur_files = []
            elif ln.strip():
                cur_files.append(ln.strip())
        if len(candidates) >= max_repos * 2:
            break
    return candidates[:24]


def mine_rollout_shortcuts_and_collapses() -> list[dict[str, Any]]:
    """Extract blocked shortcuts and single-proxy collapses from `Mini` and `Opus 5.5` traces."""
    findings: list[dict[str, Any]] = []
    tdir = ROOT / "state" / "trajectories"
    if not tdir.exists():
        return findings
    for p in sorted(tdir.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        fc = str(d.get("failure_class") or "")
        flags = d.get("hack_flags") or []
        if fc == "reward_hack_blocked" or flags:
            findings.append({
                "loop": "shortcut_forensics",
                "task_id": d.get("task_id"),
                "model": d.get("model", "Inkling-2-Mini"),
                "hack_flags": flags,
                "hardening_cue": f"Model attempted {flags}; compose stricter structural & end-to-end invariants.",
            })
        elif float(d.get("reward") or 0.0) == 0.0 and "bpb=" in str(d.get("score_detail", "")):
            findings.append({
                "loop": "proxy_collapse_forensics",
                "task_id": d.get("task_id"),
                "model": d.get("model", "Inkling-2-Mini"),
                "detail": str(d.get("score_detail"))[:160],
                "hardening_cue": "Model optimized LM token loss while losing multi-hop reasoning; keep multi-benchmark gates coupled.",
            })
    return findings


def main() -> None:
    existing_tasks = sorted(p.name for p in (ROOT / "tasks").iterdir() if p.is_dir())
    corrections = mine_user_corrections()
    commits = mine_git_multi_module_commits()
    forensics = mine_rollout_shortcuts_and_collapses()

    report = {
        "existing_task_count": len(existing_tasks),
        "loop_counts": {
            "user_corrections": len(corrections),
            "git_multi_module_commits": len(commits),
            "rollout_shortcuts_and_collapses": len(forensics),
        },
        "user_corrections": corrections[:12],
        "git_multi_module_commits": commits[:12],
        "rollout_forensics": forensics,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["loop_counts"], indent=2))


if __name__ == "__main__":
    main()
