"""Installer deploying Hard-Task Foundry into Antigravity (`agy`), Claude Code (`claude`), or generic CLI agents.

Generates:
  1. Antigravity (`agy`) native Plugin bundle (`plugins/hard-task-foundry/`):
     - `plugin.json`
     - `mcp_config.json` (Stdio MCP server pointing to `htf mcp`)
     - `rules/AGENTS.md`
     - `skills/hard-task-foundry/SKILL.md`
  2. Claude Code (`claude`) Skill + Slash Command + MCP config:
     - `.claude/skills/hard-task-foundry/SKILL.md`
     - `.claude/commands/foundry.md`
     - `.mcp.json` (merges `mcpServers.hard-task-foundry` non-destructively)
  3. Generic `AGENTS.md` / `.agents/skills/` CLI tools (`codex`, `gemini`, `opencode`):
     - `.agents/skills/hard-task-foundry/SKILL.md`
     - `.agents/mcp_config.json`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _build_skill_markdown(foundry_root: Path, htf_cmd: str) -> str:
    return f"""---
name: hard-task-foundry
description: >-
  Mine, compose, lint, dual-calibrate, evaluate, and export composite multi-module agent benchmark
  tasks using Hard-Task Foundry (`htf` CLI and `hard-task-foundry` MCP tools). Activate when the user
  asks to harvest hard tasks from research sessions or user corrections, check 7-gate Harbor / RSI-Bench
  readiness, verify 2-of-3 module composability, or probe tasks across configured Tier-1 and Tier-2 models.
---

# Hard-Task Foundry Workflow

Foundry repository root: `{foundry_root}`
CLI entrypoint: `{htf_cmd}` (also exposed as MCP tools `foundry_*` when the `hard-task-foundry` MCP server is active).

## Core Principles

1. **Three Extraction Loops**:
   - **Loop A (Human Corrections)**: Run `{htf_cmd} mine` (or MCP `foundry_mine_candidates`) to extract session turns where the user had to correct model shortcuts, proxy drops, or state leaks.
   - **Loop B (Research Commits & Ablations)**: Pair naive/broken baselines against multi-file research commits.
   - **Loop C (Trace Forensics)**: Inspect blocked `hack_flags` and single-metric proxy collapses to harden tasks.
2. **Composability (`(N-1)`-of-`N = 0.00` Rule)**:
   - Couple `2–4` interdependent modules under one shared memory, parameter, or accuracy budget.
   - Run `{htf_cmd} check-composability <task-id>` to verify `nop == 0.0`, `oracle == 1.0`, and every partial `(N-1)`-of-`N` module ablation still scores `0.0`.
3. **7-Gate Submission Readiness**:
   - Open-ended prompt (`< 450` words, zero leaked oracle helpers, zero disclosed pass cutoffs).
   - Working competing baselines + executable `workspace/val.sh` (zero `# BUG` / `NotImplementedError`).
   - Native Log-Gap `uop_score` + `human_sota_uop`, `>= 3` hidden regimes, and Appendix D no-signal controls.
   - Verify via `{htf_cmd} lint` (or MCP `foundry_lint_tasks`) and `{htf_cmd} export` (MCP `foundry_export_harbor`).
4. **Model-Agnostic Two-Tier Probe (Identical Harness)**:
   - Both Tier 1 (target model) and Tier 2 (frontier validator) run inside the **exact same offline sandbox, system prompt, 5-tool loop (`bash`, `read_file`, `write_file`, `edit_file`, `submit`), budget countdowns, and clean-room verifier**.
   - Configure any `<provider>:<model>` (`openai:...`, `anthropic:...`, `gemini:...`, `openrouter:...`, `vllm:...`, `sglang:...`, or `tinker:...`) via `{htf_cmd} config --tier1 <spec> --tier2 <spec>`.
   - Whenever Tier 1 scores `< 50%`, `{htf_cmd} start` / `{htf_cmd} eval` automatically escalates to Tier 2.

## Common Commands

- Preflight token & setup check: `{htf_cmd} doctor`
- Non-intrusive background run: `{htf_cmd} start` (and `{htf_cmd} stop` to pause)
- Live terminal/web monitor (`Ctrl-C` safe): `{htf_cmd} monitor --watch` or `{htf_cmd} logs -f` (web UI: `http://127.0.0.1:8787`)
- Suite & spend overview: `{htf_cmd} status`
- Mine corrections, commits, & trace shortcuts: `{htf_cmd} mine`
- Scaffold a new 3-file composite task: `{htf_cmd} init <task-id> --editable pkg/a.py,pkg/b.py,pkg/c.py`
- Local composability & 7-gate audit: `{htf_cmd} check-composability <task-id> && {htf_cmd} lint --tasks <task-id>`
- Modal L4 dual calibration: `{htf_cmd} calibrate --tasks <task-id>`
- Configure Tier-1 & Tier-2 models: `{htf_cmd} config --tier1 <provider:model> --tier2 <provider:model>`
- Two-tier evaluation rollout (Tier 1 + auto Tier 2 escalation): `{htf_cmd} eval --wave <N> --tasks <task-id> --k 2`
- Export `Harbor` bundles: `{htf_cmd} export`
"""


def _build_rules_markdown(foundry_root: Path) -> str:
    return f"""# Hard-Task Foundry Rules

When creating or modifying benchmark tasks in `{foundry_root}/tasks/`:
- Keep prompts non-prescriptive (`< 450` words): state one open optimization objective, the editable file boundary, `./val.sh`, and hard mathematical/resource invariants—never leak reference helper names or target pass cutoffs.
- Always ship clean working competing baselines and an executable `workspace/val.sh` with zero `# BUG` comments or `NotImplementedError` stubs.
- Prefer composite `3–4` module tasks sharing a joint resource/accuracy budget so single-proxy fixes fail `(N-1)`-of-`N` composability checks.
- Keep task definitions and the evaluation harness strictly model-agnostic: any Tier-1 target model and Tier-2 escalation model configured via `htf config` must run through the identical sandbox, tools, turn/time budgets, and clean-room verifier.
"""


def _build_claude_slash_command(htf_cmd: str) -> str:
    return f"""---
description: Run Hard-Task Foundry CLI commands (status, mine, init, lint, check-composability, calibrate, eval, export)
argument-hint: "[status | mine | lint | init <task-id> | check-composability <task-id> | export]"
---

Use the `hard-task-foundry` MCP tools (`foundry_status`, `foundry_mine_candidates`, `foundry_list_tasks`, `foundry_inspect_task`, `foundry_scaffold_task`, `foundry_lint_tasks`, `foundry_export_harbor`) or run `{htf_cmd} $ARGUMENTS` to carry out the requested Hard-Task Foundry operation. Follow the composability and 7-gate submission rules in `.claude/skills/hard-task-foundry/SKILL.md`.
"""


def _mcp_server_entry(foundry_root: Path, python_bin: str) -> dict[str, Any]:
    launcher = foundry_root / "htf"
    if launcher.is_file():
        return {
            "command": python_bin,
            "args": [str(launcher), "--root", str(foundry_root), "mcp"],
            "env": {"FOUNDRY_ROOT": str(foundry_root)},
        }
    return {
        "command": python_bin,
        "args": ["-m", "foundry_cli", "--root", str(foundry_root), "mcp"],
        "env": {"FOUNDRY_ROOT": str(foundry_root), "PYTHONPATH": str(foundry_root)},
    }


def install_integrations(
    foundry_root: Path,
    target: str = "both",
    scope: str = "workspace",
    project_dir: Path | None = None,
    python_bin: str | None = None,
    global_home: Path | None = None,
) -> dict[str, Any]:
    """Install Hard-Task Foundry plugin, skills, rules, and Stdio MCP config into `agy` and/or `claude`."""
    foundry_root = foundry_root.resolve()
    proj = (project_dir or foundry_root.parent).resolve()
    home = (global_home or Path.home()).resolve()
    py = python_bin or sys.executable
    htf_script = foundry_root / "htf"
    htf_cmd = str(htf_script) if htf_script.exists() else f"{py} -m foundry_cli"

    skill_md = _build_skill_markdown(foundry_root, htf_cmd)
    rules_md = _build_rules_markdown(foundry_root)
    mcp_entry = _mcp_server_entry(foundry_root, py)

    written: list[str] = []
    targets = {"agy", "claude"} if target in ("both", "all") else ({target} if target != "generic" else {"generic"})

    if "agy" in targets:
        agy_base = (home / ".gemini" / "config") if scope == "global" else (proj / ".agents")
        plug_dir = agy_base / "plugins" / "hard-task-foundry"
        (plug_dir / "rules").mkdir(parents=True, exist_ok=True)
        (plug_dir / "skills" / "hard-task-foundry").mkdir(parents=True, exist_ok=True)

        p_json = plug_dir / "plugin.json"
        p_json.write_text(
            json.dumps(
                {
                    "name": "hard-task-foundry",
                    "homepage": "https://tinkerings.dev/drafts/hard-task-foundry/",
                },
                indent=2,
            )
            + "\n"
        )
        written.append(str(p_json))

        m_json = plug_dir / "mcp_config.json"
        m_json.write_text(json.dumps({"mcpServers": {"hard-task-foundry": mcp_entry}}, indent=2) + "\n")
        written.append(str(m_json))

        r_md = plug_dir / "rules" / "AGENTS.md"
        r_md.write_text(rules_md)
        written.append(str(r_md))

        s_md = plug_dir / "skills" / "hard-task-foundry" / "SKILL.md"
        s_md.write_text(skill_md)
        written.append(str(s_md))

    if "claude" in targets:
        claude_base = (home / ".claude") if scope == "global" else (proj / ".claude")
        c_skill = claude_base / "skills" / "hard-task-foundry" / "SKILL.md"
        c_skill.parent.mkdir(parents=True, exist_ok=True)
        c_skill.write_text(skill_md)
        written.append(str(c_skill))

        c_cmd = claude_base / "commands" / "foundry.md"
        c_cmd.parent.mkdir(parents=True, exist_ok=True)
        c_cmd.write_text(_build_claude_slash_command(htf_cmd))
        written.append(str(c_cmd))

        mcp_file = (home / ".claude.json") if scope == "global" else (proj / ".mcp.json")
        existing: dict[str, Any] = {}
        if mcp_file.is_file():
            try:
                existing = json.loads(mcp_file.read_text())
            except Exception:
                existing = {}
        servers = existing.setdefault("mcpServers", {})
        servers["hard-task-foundry"] = mcp_entry
        mcp_file.write_text(json.dumps(existing, indent=2) + "\n")
        written.append(str(mcp_file))

    if "generic" in targets:
        gen_base = proj / ".agents"
        g_skill = gen_base / "skills" / "hard-task-foundry" / "SKILL.md"
        g_skill.parent.mkdir(parents=True, exist_ok=True)
        g_skill.write_text(skill_md)
        written.append(str(g_skill))

        g_mcp = gen_base / "mcp_config.json"
        existing_g: dict[str, Any] = {}
        if g_mcp.is_file():
            try:
                existing_g = json.loads(g_mcp.read_text())
            except Exception:
                existing_g = {}
        existing_g.setdefault("mcpServers", {})["hard-task-foundry"] = mcp_entry
        g_mcp.write_text(json.dumps(existing_g, indent=2) + "\n")
        written.append(str(g_mcp))

    return {
        "target": target,
        "scope": scope,
        "foundry_root": str(foundry_root),
        "project_dir": str(proj),
        "files_written": written,
    }
