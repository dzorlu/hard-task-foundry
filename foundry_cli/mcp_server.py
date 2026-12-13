"""Zero-dependency Model Context Protocol (MCP) Stdio Server for Hard-Task Foundry.

Compatible with:
  - Antigravity CLI (`agy`) via `mcp_config.json`
  - Claude Code CLI (`claude`) via `.mcp.json` / `claude mcp add`
  - Any JSON-RPC 2.0 MCP host speaking newline-delimited JSON (MCP 2024-11-05 / 2025-03-26)
    or `Content-Length` framed JSON-RPC over stdio.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any, BinaryIO

from . import __version__
from . import core


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "foundry_status",
        "description": "Return live Hard-Task Foundry suite status, Harbor readiness counts, free Inkling 2 Mini vs Claude Opus 5.5 solve rates, and spend.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "foundry_list_tasks",
        "description": "List active benchmark tasks in the foundry with editable file scopes, composability flags, and Mini/Opus solve counts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "only_composite": {"type": "boolean", "description": "Filter to multi-file composite tasks (>=2 editable files)."},
                "only_hard": {"type": "boolean", "description": "Filter to tasks where Inkling 2 Mini solve rate is <= 50%."},
            },
        },
    },
    {
        "name": "foundry_inspect_task",
        "description": "Inspect a specific task's spec.json, open-ended prompt.md, L4 nop/oracle calibration details, and recorded Mini/Opus rollout outcomes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Task identifier under tasks/<task_id>."},
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "foundry_mine_candidates",
        "description": "Run the 3-loop task discovery miner across user session corrections (Loop A), multi-module git commits (Loop B), and rollout shortcuts/proxy drops (Loop C).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "foundry_scaffold_task",
        "description": "Scaffold a new 7-gate-compliant composite multi-module task directory (`spec.json`, `prompt.md`, `workspace/` + `val.sh`, `oracle/`, `grader/grade.py`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Hyphenated task ID, e.g. 'my-composite-task-v0'."},
                "editable_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Relative editable module paths inside workspace/, e.g. ['pkg/a.py', 'pkg/b.py', 'pkg/c.py'].",
                },
                "track": {"type": "string", "description": "Research track name."},
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "foundry_lint_tasks",
        "description": "Run the 7-gate FantasticML / RSI-Bench / Harbor submission validator (and optional local composability check) on one or all tasks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of task IDs to audit (omit to audit all active tasks).",
                },
                "verify_composability": {
                    "type": "boolean",
                    "description": "Also run local clean-room nop, oracle, and (N-1)-of-N partial module ablations on the requested task_ids.",
                },
            },
        },
    },
    {
        "name": "foundry_export_harbor",
        "description": "Export calibrated tasks into standard Harbor benchmark packages (`instruction.md`, `task.toml`, `Dockerfile`, `solve.sh`, `test.sh`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of task IDs to export (omit to export all calibrated tasks).",
                },
            },
        },
    },
]


def handle_tool_call(foundry_root: Path, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = arguments or {}
    if name == "foundry_status":
        return core.get_foundry_status(foundry_root)
    if name == "foundry_list_tasks":
        return {
            "tasks": core.list_tasks(
                foundry_root,
                only_composite=bool(args.get("only_composite", False)),
                only_hard=bool(args.get("only_hard", False)),
            )
        }
    if name == "foundry_inspect_task":
        return core.inspect_task(foundry_root, str(args["task_id"]))
    if name == "foundry_mine_candidates":
        return core.mine_candidates(foundry_root)
    if name == "foundry_scaffold_task":
        tdir = core.scaffold_composite_task(
            foundry_root,
            task_id=str(args["task_id"]),
            editable_files=args.get("editable_files"),
            track=str(args.get("track") or "Looped & Hybrid Cores"),
        )
        return {"created_task_dir": str(tdir), "task_id": tdir.name}
    if name == "foundry_lint_tasks":
        tids = args.get("task_ids") or None
        rep = core.lint_tasks(foundry_root, task_ids=tids)
        if args.get("verify_composability") and tids:
            rep["composability"] = [
                core.verify_local_composability(foundry_root / "tasks" / tid)
                for tid in tids
                if (foundry_root / "tasks" / tid).is_dir()
            ]
        return rep
    if name == "foundry_export_harbor":
        tids = args.get("task_ids") or None
        return core.export_harbor_bundles(
            foundry_root,
            task_ids=tids,
            require_calibrated=not bool(tids),
        )
    raise KeyError(f"Unknown tool: {name}")


def dispatch_jsonrpc(foundry_root: Path, req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method", "")
    msg_id = req.get("id")
    params = req.get("params") or {}

    # Notifications have no `id` and expect no response
    if msg_id is None:
        return None

    if method == "initialize":
        client_proto = str(params.get("protocolVersion") or "2024-11-05")
        supported = client_proto if client_proto in ("2024-11-05", "2025-03-26") else "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": supported,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "hard-task-foundry", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        t_name = str(params.get("name") or "")
        t_args = params.get("arguments") or {}
        try:
            payload = handle_tool_call(foundry_root, t_name, t_args)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            err_txt = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-600:]}"
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": err_txt}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_next_message(stdin: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read either a newline-delimited JSON-RPC message (MCP Stdio standard) or Content-Length framed message."""
    while True:
        line = stdin.readline()
        if not line:
            return None, "newline"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin.read(length)
            return json.loads(body.decode("utf-8")), "framed"
        return json.loads(stripped.decode("utf-8")), "newline"


def _write_message(stdout: BinaryIO, obj: dict[str, Any], framing: str) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if framing == "framed":
        stdout.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stdout.write(raw + b"\n")
    stdout.flush()


def serve_stdio(foundry_root: Path, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> int:
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_next_message(in_stream)
        except Exception as exc:
            sys.stderr.write(f"[htf-mcp] parse error: {exc}\n")
            sys.stderr.flush()
            continue
        if msg is None:
            return 0
        resp = dispatch_jsonrpc(foundry_root, msg)
        if resp is not None:
            _write_message(out_stream, resp, framing)
