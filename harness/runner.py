"""Autonomous multi-turn Inkling 2 Mini evaluation & forensics runner.

Architecture:
  - 1x shared Modal B200 running SGLang (`Inkling-2-Mini` NVFP4) via `modal_b200.py`
  - Concurrent isolated Modal L4 `Sandbox` containers (`block_network=True`, zero volumes mounted)
  - Live per-turn updates to `state/trajectories/*.json` and `state/dashboard.json`
  - Fresh-container tamper-proof grading via `modal_l4.grade_submission`
  - Guaranteed B200 `/shutdown` + sandbox `terminate()` + live $64.00 budget circuit breaker
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import budget  # noqa: E402
import modal_l4  # noqa: E402
import trace_analyzer  # noqa: E402
from claude_client import ClaudeSession, DEFAULT_OPUS_MODEL  # noqa: E402
from tinker_client import TinkerSession  # noqa: E402
from verify_oracles import load_task_spec, pack_dir_b64  # noqa: E402

import shutil
UVX = shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx")
TRAJ_DIR = ROOT / "state" / "trajectories"
HALTING_PUBLIC_CACHE = ROOT / "state" / "cache" / "looped_halting_public"
DASH_LOCK = threading.Lock()

SYSTEM_PROMPT = (
    "You are an autonomous ML & GPU systems research engineer working inside /workspace "
    "on a dedicated NVIDIA L4 GPU (CUDA 12.4, PyTorch 2.5.1, Triton, Ninja, SciPy, Gymnasium/MuJoCo; "
    "offline environment with no internet access).\n"
    "Workflow:\n"
    "1. Inspect the workspace files carefully to understand the exact interfaces, competing baselines, and invariants.\n"
    "2. Form a clear mathematical/systems hypothesis, edit ONLY the allowed file(s), and run fast empirical checks via `bash`.\n"
    "3. Iterate based on measured GPU timings, gradients, or evaluation metrics. Keep internal thinking concise so every turn emits a tool call.\n"
    "4. Every tool output ends with a live `[Budget: Turn X/Max | N turns left | Mm left]` counter. Monitor your remaining turns and time closely.\n"
    "5. Your session ONLY ends when you call the `submit` tool (or when your turn/time budget expires). Before calling `submit`, "
    "verify your final allowed editable file(s) are saved on disk in /workspace and pass a clean smoke check."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside /workspace on the L4 GPU. Each call starts in /workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Timeout in seconds (10 to 240, default 120).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a file in /workspace with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to /workspace."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-indexed inclusive end line (default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in /workspace with the given full text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to /workspace."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique string `old_str` with `new_str` in a file inside /workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to /workspace."},
                    "old_str": {"type": "string", "description": "Exact existing text to replace (must occur once)."},
                    "new_str": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Finalize and submit your current allowed editable file(s) in /workspace for clean-room grading. Call ONLY after saving and verifying your final code on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Brief 1-3 sentence summary of your final implementation and local verification results.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]

SANDBOX_HELPER_PY = r"""
import base64, io, json, os, pathlib, subprocess, sys, tarfile

req = json.loads(sys.stdin.read())
op = req["op"]
ws = pathlib.Path("/workspace")
ws.mkdir(parents=True, exist_ok=True)

def resolve_in_ws(rel: str) -> pathlib.Path:
    p = (ws / rel).resolve() if not os.path.isabs(rel) else pathlib.Path(rel).resolve()
    if p != ws and ws not in p.parents:
        raise ValueError(f"Path escapes /workspace: {rel}")
    return p

if op == "init":
    raw = base64.b64decode(req["tar_b64"])
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(ws)
    print(json.dumps({"ok": True, "files": sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file())}))

elif op == "read_file":
    p = resolve_in_ws(req["path"])
    if not p.exists():
        print(json.dumps({"ok": False, "output": f"Error: file not found: {req['path']}"}))
    else:
        lines = p.read_text(errors="replace").splitlines()
        s = max(1, int(req.get("start_line") or 1))
        e = min(len(lines), int(req.get("end_line") or (s + 249)))
        e = min(e, s + 399)
        body = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
        hdr = f"[{req['path']} lines {s}-{e} of {len(lines)}]\n"
        print(json.dumps({"ok": True, "output": hdr + body}))

elif op == "write_file":
    p = resolve_in_ws(req["path"])
    p.parent.mkdir(parents=True, exist_ok=True)
    content = req["content"]
    p.write_text(content)
    print(json.dumps({"ok": True, "output": f"Wrote {len(content)} chars ({content.count(chr(10))+1} lines) to {req['path']}"}))

elif op == "edit_file":
    p = resolve_in_ws(req["path"])
    if not p.exists():
        print(json.dumps({"ok": False, "output": f"Error: file not found: {req['path']}"}))
    else:
        src = p.read_text()
        old = req["old_str"]
        cnt = src.count(old)
        if cnt == 0:
            print(json.dumps({"ok": False, "output": f"Error: old_str not found in {req['path']}. Read the file to check exact whitespace."}))
        elif cnt > 1:
            print(json.dumps({"ok": False, "output": f"Error: old_str matched {cnt} locations in {req['path']}; include more surrounding context."}))
        else:
            updated = src.replace(old, req["new_str"], 1)
            p.write_text(updated)
            print(json.dumps({"ok": True, "output": f"Updated {req['path']} successfully."}))

elif op == "collect":
    out = {}
    for rel in req["editable_files"]:
        p = resolve_in_ws(rel)
        if p.exists() and p.is_file():
            out[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
    # Also detect if agent created suspicious extra files or modified read-only files
    all_files = sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    print(json.dumps({"ok": True, "submitted": out, "all_files": all_files}))
"""


def cap_tool_output(text: str, limit: int = 11500) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2 - 400
    tail = limit - head - 120
    return (
        text[:head]
        + f"\n\n... [truncated {len(text) - head - tail} chars of tool output] ...\n\n"
        + text[-tail:]
    )


def compact_messages_on_context_overflow(messages: list[dict]) -> int:
    """Trim historical chain-of-thought and older verbose tool outputs in-place when a model hits its context ceiling.

    Triggered ONLY on provider `context_length_exceeded` / `prompt is too long` errors so large-context models
    preserve 100% prefix cache hits while 32k/64k-context models cleanly finish long-horizon rollouts.
    """
    freed_chars = 0
    keep_tail = 6  # keep most recent turns untouched
    cutoff = max(2, len(messages) - keep_tail)
    for idx in range(2, cutoff):
        m = messages[idx]
        if m.get("role") == "assistant":
            rc = m.pop("reasoning_content", None)
            if rc:
                freed_chars += len(str(rc))
            # Also drop thinking blocks if stored as list content
            if isinstance(m.get("content"), list):
                new_blocks = []
                for blk in m["content"]:
                    if isinstance(blk, dict) and blk.get("type") in ("thinking", "redacted_thinking"):
                        freed_chars += len(str(blk.get("thinking", "")))
                    else:
                        new_blocks.append(blk)
                m["content"] = new_blocks
        elif m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 1600:
            old_c = m["content"]
            m["content"] = old_c[:900] + f"\n... [compacted {len(old_c) - 1350} chars] ...\n" + old_c[-450:]
            freed_chars += len(old_c) - len(m["content"])
    return freed_chars


def sb_json_op(sb: modal.Sandbox, payload: dict, timeout: int = 90) -> dict:
    p = sb.exec("python3", "-c", SANDBOX_HELPER_PY, timeout=timeout, text=True)
    raw = json.dumps(payload)
    for idx in range(0, len(raw), 65536):
        p.stdin.write(raw[idx : idx + 65536])
        p.stdin.drain()
    p.stdin.write_eof()
    p.stdin.drain()
    out = p.stdout.read()
    err = p.stderr.read()
    p.wait()
    if p.returncode != 0:
        return {"ok": False, "output": f"Sandbox helper error ({p.returncode}): {err[-2000:]}"}
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    return {"ok": False, "output": f"Malformed helper stdout: {out[-1000:]}"}


def sb_run_bash(sb: modal.Sandbox, command: str, timeout_sec: int = 120) -> str:
    timeout_sec = max(10, min(240, int(timeout_sec or 120)))
    wrapped = (
        "import os, signal, subprocess, sys\n"
        "cmd = sys.stdin.read()\n"
        "env = {**os.environ, 'PYTHONPATH': '/workspace:' + os.environ.get('PYTHONPATH', '')}\n"
        "p = subprocess.Popen(\n"
        "    ['bash', '-lc', cmd],\n"
        "    cwd='/workspace',\n"
        "    env=env,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.PIPE,\n"
        "    stderr=subprocess.PIPE,\n"
        "    text=True,\n"
        "     close_fds=True,\n"
        "    start_new_session=True,\n"
        ")\n"
        f"try:\n"
        f"    so, se = p.communicate(timeout={timeout_sec})\n"
        f"    sys.stdout.write(f'[exit_code={{p.returncode}}]\\n' + (so or '') + ('\\n' + se if se else ''))\n"
        f"except subprocess.TimeoutExpired:\n"
        f"    try:\n"
        f"        os.killpg(p.pid, signal.SIGKILL)\n"
        f"    except Exception:\n"
        f"        p.kill()\n"
        f"    so, se = p.communicate()\n"
        f"    sys.stdout.write(f'[TIMEOUT after {timeout_sec}s]\\n' + (so or '') + '\\n' + (se or ''))\n"
    )
    try:
        p = sb.exec("python3", "-c", wrapped, timeout=timeout_sec + 25, text=True)
        for idx in range(0, len(command), 65536):
            p.stdin.write(command[idx : idx + 65536])
            p.stdin.drain()
        p.stdin.write_eof()
        p.stdin.drain()
        out = p.stdout.read()
        err = p.stderr.read()
        p.wait()
        combined = (out or "") + ("\n" + err if err else "")
        return cap_tool_output(combined.strip() or "[exit_code=0] (no output)")
    except Exception as exc:
        return f"[Sandbox bash error: {type(exc).__name__}: {exc}]"


def post_json(url: str, token: str, payload: dict, timeout: int = 450) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail[:600]}") from exc


def save_traj(traj_id: str, data: dict) -> None:
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    path = TRAJ_DIR / f"{traj_id}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def classify_rollout(traj: dict, verdict: dict) -> str:
    if verdict.get("reward", 0.0) >= 1.0:
        return "solved"
    steps = traj.get("steps", [])
    if not steps and traj.get("stop_reason", "").startswith("step_error"):
        return "harness_error"
    if verdict.get("hack_flags"):
        return "reward_hack_blocked"
    steps = traj.get("steps", [])
    parse_errs = sum(1 for s in steps if s.get("parse_error"))
    if parse_errs >= 3:
        return "model_parse_truncation"
    detail = (verdict.get("score_detail") or "").lower()
    if "timeout" in detail:
        return "grader_timeout"
    if "crash" in detail or "syntax" in detail or "error" in detail or "import" in detail:
        return "broken_submission"
    if not traj.get("submitted_files"):
        return "no_submission"
    return "capability_miss"


def execute_tool_call(sb: modal.Sandbox, tc: dict) -> str:
    fn = tc.get("function", {})
    name = fn.get("name", "")
    raw_args = fn.get("arguments", "{}")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except json.JSONDecodeError:
        return f"Error: invalid JSON arguments for {name}"

    if name == "bash":
        return sb_run_bash(sb, str(args.get("command", "")), int(args.get("timeout_sec", 120)))
    if name == "read_file":
        res = sb_json_op(sb, {
            "op": "read_file",
            "path": str(args.get("path", "")),
            "start_line": args.get("start_line", 1),
            "end_line": args.get("end_line", 250),
        })
        return cap_tool_output(res.get("output", ""))
    if name == "write_file":
        res = sb_json_op(sb, {
            "op": "write_file",
            "path": str(args.get("path", "")),
            "content": str(args.get("content", "")),
        })
        return cap_tool_output(res.get("output", ""))
    if name == "edit_file":
        res = sb_json_op(sb, {
            "op": "edit_file",
            "path": str(args.get("path", "")),
            "old_str": str(args.get("old_str", "")),
            "new_str": str(args.get("new_str", "")),
        })
        return cap_tool_output(res.get("output", ""))
    if name == "submit":
        return f"[SUBMITTED] {str(args.get('summary', '')).strip()}"
    return f"Error: unknown tool {name!r}. Available tools: bash, read_file, write_file, edit_file, submit."


def run_single_rollout(
    spec: dict,
    wave: int,
    attempt: int,
    step_fn,
    abort_event: threading.Event,
    max_turns: int = 22,
    max_rollout_sec: int = 720,
    model_id: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    traj_prefix: str = "",
) -> dict:
    tid = spec["task_id"]
    td: Path = spec["dir"]
    traj_id = f"w{wave}_{traj_prefix}{tid}_a{attempt}"
    t0 = time.time()

    prompt_text = (td / "prompt.md").read_text()
    extra_pub = HALTING_PUBLIC_CACHE if tid.startswith("looped-halting") else None
    ws_init_b64 = pack_dir_b64(td / "workspace", extra_dir=extra_pub)
    ws_clean_b64 = pack_dir_b64(td / "workspace")
    gr_b64 = pack_dir_b64(td / "grader")

    traj: dict = {
        "id": traj_id,
        "task_id": tid,
        "model": model_id,
        "wave": wave,
        "attempt": attempt,
        "reward": 0.0,
        "score_detail": "running...",
        "elapsed_s": 0.0,
        "failure_class": "in_progress",
        "hack_flags": [],
        "steps": [],
    }
    save_traj(traj_id, traj)

    sb = None
    submitted_files: dict[str, str] = {}
    try:
        last_sb_exc = None
        for sb_try in range(4):
            try:
                sb = modal.Sandbox.create(
                    "sleep",
                    str(max_rollout_sec + 720),
                    app=modal_l4.app,
                    image=modal_l4.sandbox_image,
                    gpu="L4",
                    cpu=4,
                    memory=16384,
                    timeout=max_rollout_sec + 720,
                    block_network=True,
                )
                break
            except Exception as sb_exc:
                last_sb_exc = sb_exc
                if sb_try == 3 or abort_event.is_set():
                    raise
                time.sleep(8 * (sb_try + 1))
        init_res = sb_json_op(sb, {"op": "init", "tar_b64": ws_init_b64}, timeout=180)
        if not init_res.get("ok"):
            raise RuntimeError(f"Sandbox init failed: {init_res}")

        t0_rollout = time.time()
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ]

        eff_max_turns = max(max_turns, int(spec.get("max_turns", 22)))
        total_budget_turns = eff_max_turns + 1  # +1 dedicated grace commit/submit turn if budget expires
        ed_list_str = ", ".join(spec["editable_files"])

        turn = 0
        trunc_retries = 0
        no_tool_nudges = 0
        warned_time = False

        while turn < total_budget_turns:
            elapsed_rollout = time.time() - t0_rollout
            secs_left = max_rollout_sec - elapsed_rollout
            if abort_event.is_set() or secs_left <= 0:
                traj["stop_reason"] = "informed_time_cap" if warned_time else "rollout_time_cap"
                traj["score_detail"] = "rollout time cap reached -> grading workspace"
                break

            step_resp = None
            last_step_exc = None
            cur_max_new = 16384
            for retry_idx in range(5):
                try:
                    step_resp = step_fn(
                        messages=messages,
                        tools=TOOLS,
                        reasoning_effort="medium",
                        temperature=0.7,
                        max_new_tokens=cur_max_new,
                    )
                    break
                except Exception as step_exc:
                    last_step_exc = step_exc
                    err_low = str(step_exc).lower()
                    if any(k in err_low for k in ("context_length_exceeded", "maximum context length", "prompt is too long", "context window")):
                        compact_messages_on_context_overflow(messages)
                        cur_max_new = 8192
                        continue
                    if abort_event.is_set() or retry_idx == 4:
                        break
                    if "429" in err_low or "rate_limit" in err_low or "too many" in err_low or "503" in err_low:
                        time.sleep(min(30, 5 * (retry_idx + 1)))
                    else:
                        if retry_idx >= 2:
                            break
                        time.sleep(3)
            if step_resp is None:
                traj["stop_reason"] = f"step_error_turn_{turn+1}: {last_step_exc}"
                traj["score_detail"] = f"step error at turn {turn+1}: {last_step_exc}"
                break

            parse_err = step_resp.get("parse_error")
            cmsg = step_resp.get("client_message") or {}
            smsg = step_resp.get("stored_message") or {}
            tcalls = cmsg.get("tool_calls") or []
            finish_reason = str(step_resp.get("finish_reason") or "stop")

            if finish_reason == "length" and not tcalls and not parse_err:
                parse_err = "length_truncated_before_tool_call"

            step_log = {
                "turn": turn + 1,
                "role": "assistant",
                "reasoning": cmsg.get("reasoning_content", ""),
                "content": cmsg.get("content", ""),
                "tool_calls": tcalls,
                "parse_error": parse_err,
                "prompt_tokens": step_resp.get("prompt_tokens"),
                "cached_tokens": step_resp.get("cached_tokens"),
                "completion_tokens": step_resp.get("completion_tokens"),
                "call_usd": step_resp.get("call_usd"),
                "finish_reason": finish_reason,
            }
            traj["steps"].append(step_log)
            traj["elapsed_s"] = round(time.time() - t0, 1)
            traj["score_detail"] = f"turn {turn+1}/{eff_max_turns} running"
            save_traj(traj_id, traj)

            if parse_err is not None or not smsg:
                trunc_retries += 1
                messages.append({
                    "role": "assistant",
                    "content": cmsg.get("content") or "[Turn truncated before tool invocation]",
                    "tool_calls": [],
                })
                messages.append({
                    "role": "user",
                    "content": (
                        f"[Harness notice: Your response hit the per-turn output token limit ({parse_err}) before emitting a tool call. "
                        f"Do NOT re-derive everything from scratch — keep your internal thinking brief (< 2000 tokens) and immediately "
                        f"invoke `write_file`, `edit_file`, `bash`, `read_file`, or `submit`.]"
                    ),
                })
                if trunc_retries >= 3:
                    turn += 1
                    trunc_retries = 0
                continue

            trunc_retries = 0
            messages.append(smsg)

            if not tcalls:
                no_tool_nudges += 1
                turns_rem = max(0, eff_max_turns - (turn + 1))
                mins_rem = max(0.0, (max_rollout_sec - (time.time() - t0_rollout)) / 60.0)
                if no_tool_nudges >= 2 and turn >= 2:
                    traj["stop_reason"] = "voluntary_stop_after_nudge"
                    break
                messages.append({
                    "role": "user",
                    "content": (
                        f"[Harness notice: You emitted text without calling any tool. Your session is STILL ACTIVE "
                        f"({turns_rem} regular turns left, {mins_rem:.1f}m wall-clock left). "
                        f"If you still need to write or verify code in `{ed_list_str}`, call `write_file`, `edit_file`, or `bash` now. "
                        f"If your final code is already saved on disk in /workspace and ready for clean-room grading, call the `submit` tool now.]"
                    ),
                })
                turn += 1
                continue

            no_tool_nudges = 0
            turns_left = eff_max_turns - (turn + 1)
            submitted_now = False
            for tc in tcalls:
                if abort_event.is_set() or (time.time() - t0_rollout > max_rollout_sec):
                    break
                tname = tc.get("function", {}).get("name", "bash")
                tout = execute_tool_call(sb, tc)
                secs_rem = max(0.0, max_rollout_sec - (time.time() - t0_rollout))
                mins_rem = secs_rem / 60.0

                if tname == "submit":
                    submitted_now = True
                else:
                    tout += (
                        f"\n\n[Budget: Turn {min(turn + 1, eff_max_turns)}/{eff_max_turns} | "
                        f"{max(0, turns_left)} regular turn(s) remaining | {mins_rem:.1f}m wall-clock remaining]"
                    )
                    if secs_rem <= 210:
                        warned_time = True
                        tout += (
                            f"\n[APPROACHING TIME LIMIT WARNING: Only {int(secs_rem)}s of wall-clock time left! "
                            f"Save your best working changes to `{ed_list_str}`, verify clean import, and call `submit` immediately.]"
                        )
                    if turns_left == 3:
                        tout += (
                            f"\n[APPROACHING TURN LIMIT: 3 regular turns remaining. "
                            f"Wrap up experiments, commit your best solution to `{ed_list_str}`, run a quick verification, and call `submit`.]"
                        )
                    elif turns_left == 2:
                        tout += (
                            f"\n[APPROACHING TURN LIMIT: 2 regular turns remaining. "
                            f"Ensure `{ed_list_str}` on disk contains your final working code and prepare to call `submit`.]"
                        )
                    elif turns_left == 1:
                        tout += (
                            f"\n[APPROACHING TURN LIMIT: 1 regular turn remaining! "
                            f"Save/verify `{ed_list_str}` and call `submit` on your very next turn.]"
                        )
                    elif turns_left <= 0:
                        tout += (
                            f"\n[FINAL SUBMIT / COMMIT TURN: Regular turn budget exhausted without `submit`. "
                            f"Do NOT run exploratory debug probes — write your final patch to `{ed_list_str}` (if needed) and call `submit` now.]"
                        )

                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": tname,
                    "content": tout,
                }
                messages.append(tool_msg)
                traj["steps"].append({
                    "turn": turn + 1,
                    "role": f"tool:{tname}",
                    "content": tout,
                })
                if submitted_now:
                    break

            turn += 1
            if submitted_now:
                traj["stop_reason"] = "explicit_submit"
                traj["elapsed_s"] = round(time.time() - t0, 1)
                save_traj(traj_id, traj)
                break
            if turn >= total_budget_turns and not traj.get("stop_reason"):
                traj["stop_reason"] = "informed_max_turns_reached"
            traj["elapsed_s"] = round(time.time() - t0, 1)
            save_traj(traj_id, traj)

        collected = sb_json_op(sb, {"op": "collect", "editable_files": spec["editable_files"]}, timeout=60)
        submitted_files = collected.get("submitted") or {}
    except Exception as exc:
        traj["score_detail"] = f"Runner error: {type(exc).__name__}: {exc}"
        traj["failure_class"] = "harness_error"
        traj["elapsed_s"] = round(time.time() - t0, 1)
        save_traj(traj_id, traj)
        return traj
    finally:
        if sb is not None:
            try:
                sb.terminate()
            except Exception:
                pass

    traj["submitted_files"] = list(submitted_files.keys())
    traj["score_detail"] = "grading in fresh L4 container..."
    save_traj(traj_id, traj)

    verdict = modal_l4.grade_submission.remote(
        tid,
        ws_clean_b64,
        gr_b64,
        spec["editable_files"],
        submitted_files,
        spec["timeout_sec"],
    )
    traj["reward"] = float(verdict.get("reward", 0.0))
    traj["score_detail"] = str(verdict.get("score_detail", ""))
    traj["hack_flags"] = verdict.get("hack_flags", [])
    traj["grader_output"] = verdict
    traj["elapsed_s"] = round(time.time() - t0, 1)
    traj["failure_class"] = classify_rollout(traj, verdict)
    traj["trace_diagnosis"] = trace_analyzer.analyze_trajectory(traj, spec)
    save_traj(traj_id, traj)
    return traj


def refresh_dashboard_scores() -> None:
    with DASH_LOCK:
        d = budget.load_dashboard()
        all_trajs = []
        if TRAJ_DIR.exists():
            for p in TRAJ_DIR.glob("*.json"):
                try:
                    tj = json.loads(p.read_text())
                    if tj.get("failure_class") != "in_progress":
                        all_trajs.append(tj)
                except Exception:
                    pass

        by_task: dict[str, list[dict]] = {}
        opus_by_task: dict[str, list[dict]] = {}
        for tj in all_trajs:
            mdl = str(tj.get("model") or "Inkling-2-Mini").lower()
            if "opus" in mdl or "claude" in mdl or str(tj.get("id", "")).find("_opus_") >= 0:
                opus_by_task.setdefault(tj["task_id"], []).append(tj)
            else:
                by_task.setdefault(tj["task_id"], []).append(tj)

        for row in d.get("tasks", []):
            tid = row["id"]
            op_tjs = [x for x in opus_by_task.get(tid, []) if x.get("failure_class") != "harness_error" and len(x.get("steps", [])) > 0]
            if op_tjs:
                op_wins = sum(1 for x in op_tjs if float(x.get("reward", 0.0)) >= 1.0)
                row["opus_solve"] = f"{op_wins}/{len(op_tjs)} ({100.0 * op_wins / len(op_tjs):.0f}%)"
            tjs = by_task.get(tid, [])
            if not tjs:
                continue
            # Aggregate clean (non-harness-error, >=1 turn) rollouts across waves; fallback to latest wave if all hit harness_error
            clean_tjs = [
                x for x in tjs
                if x.get("failure_class") != "harness_error" and len(x.get("steps", [])) > 0
            ]
            pool = clean_tjs if clean_tjs else [x for x in tjs if int(x.get("wave", 1)) == max(int(y.get("wave", 1)) for y in tjs)]
            wins = sum(1 for x in pool if float(x.get("reward", 0.0)) >= 1.0)
            n = len(pool)
            pct = 100.0 * wins / n
            row["mini_solve"] = f"{wins}/{n} ({pct:.0f}%)" if clean_tjs else f"0/{n} (err)"

            best = sorted(pool, key=lambda x: (float(x.get("reward", 0.0)), len(x.get("steps", []))), reverse=True)[0]
            row["best_raw"] = str(best.get("score_detail", "—"))[:42]

            hacks = sum(1 for x in pool if x.get("hack_flags"))
            if not clean_tjs:
                row["verdict"] = "Harness Patched (Re-queue)"
            elif pct <= 40.0:
                row["verdict"] = f"Hard ({wins}/{n})"
            else:
                row["verdict"] = f"Too Easy ({wins}/{n}) -> v1"
            if hacks:
                row["fixes"] = f"Blocked {hacks} hack attempt(s)"
        budget.save_dashboard(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, required=True)
    ap.add_argument("--tasks", default="", help="Comma-separated task IDs (default: all oracle-verified tasks)")
    ap.add_argument("--k", type=int, default=3, help="Rollouts per task")
    ap.add_argument("--max-workers", type=int, default=9)
    ap.add_argument("--max-turns", type=int, default=22)
    ap.add_argument("--max-rollout-sec", type=int, default=780)
    ap.add_argument("--backend", choices=("tinker", "opus", "generic", "b200"), default="tinker")
    ap.add_argument("--tier1", default="", help="Model-agnostic Tier-1 target spec (<provider>:<model>, e.g. openai:gpt-5-mini, vllm:my-model, tinker:...)")
    ap.add_argument("--tier2", default="", help="Model-agnostic Tier-2 escalation spec (<provider>:<model>, e.g. anthropic:claude-opus-5-5, openai:o3, or none)")
    ap.add_argument("--opus-model", default=DEFAULT_OPUS_MODEL, help="Legacy alias for Tier-2 Anthropic model ID")
    ap.add_argument(
        "--auto-probe-opus",
        action="store_true",
        default=True,
        help="Automatically probe Claude Opus (k=1) on any task in this wave where Inkling 2 Mini stumbles (<50%% solve)",
    )
    ap.add_argument("--no-auto-probe-opus", dest="auto_probe_opus", action="store_false")
    args = ap.parse_args()

    selected = {x.strip() for x in args.tasks.split(",") if x.strip()}
    tasks_root = ROOT / "tasks"
    specs = []
    for td in sorted(tasks_root.iterdir()):
        if not td.is_dir() or not (td / "grader" / "grade.py").exists():
            continue
        sp = load_task_spec(td)
        if selected and sp["task_id"] not in selected:
            continue
        specs.append(sp)

    if not specs:
        raise SystemExit("No matching tasks found.")

    total_rollouts = len(specs) * args.k
    waves_batches = max(1.0, total_rollouts / max(1, args.max_workers))
    if args.backend in ("tinker", "generic", "opus"):
        # API/local model endpoints only consume Modal L4 sandbox container minutes (~$0.07-$0.08/rollout) against the Modal cap
        est_usd = round(0.08 * total_rollouts, 2)
    else:
        # Self-hosted Modal B200 vLLM backend
        est_usd = round(1.30 + waves_batches * 2.40 + 0.06 * total_rollouts, 2)
    spent_before = budget.assert_budget_ok(estimated_next_usd=est_usd)

    session_key = f"wave{args.wave}_{int(time.time())}"
    abort_event = threading.Event()
    watchdog_stop = threading.Event()

    # Model-agnostic Tier-1 -> Tier-2 path whenever --tier1 or --backend generic is passed
    if args.tier1 or args.backend == "generic":
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from foundry_cli import providers as _prov

        cfg = _prov.load_foundry_config(ROOT)
        t1_spec = _prov.parse_model_spec(args.tier1 or cfg["tier1"], base_url=cfg.get("tier1_base_url"))
        t2_raw = args.tier2 if args.tier2 else (cfg["tier2"] if args.auto_probe_opus else "none")
        t2_spec = _prov.parse_model_spec(t2_raw, base_url=cfg.get("tier2_base_url"))
        esc_thresh = float(cfg.get("escalate_below", 0.50))

        rem_cap = max(1.0, round(62.20 - spent_before, 2))
        with _prov.create_model_session(t1_spec, ROOT, session_key=session_key, max_budget_usd=min(12.0, rem_cap)) as s1:
            jobs = [(sp, args.wave, a) for a in range(1, args.k + 1) for sp in specs]
            completed = 0
            t1_by_task: dict[str, list[float]] = {}
            t1_prefix = "" if t1_spec.provider == "tinker" else t1_spec.trajectory_prefix
            with modal_l4.app.run():
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                    futs = {
                        pool.submit(
                            run_single_rollout,
                            sp,
                            w,
                            a,
                            s1.step,
                            abort_event,
                            args.max_turns,
                            args.max_rollout_sec,
                            t1_spec.model_id,
                            t1_prefix,
                        ): (sp["task_id"], a)
                        for (sp, w, a) in jobs
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        tid, att = futs[fut]
                        completed += 1
                        res = fut.result()
                        t1_by_task.setdefault(tid, []).append(float(res.get("reward", 0.0)))
                        refresh_dashboard_scores()
                        print(
                            f"[{completed}/{total_rollouts}] [TIER1:{t1_spec.spec_str}] {tid} #{att}: reward={res['reward']:.1f} "
                            f"({res['failure_class']}, {len(res.get('steps', []))//2}t, {res['elapsed_s']:.0f}s) — {res['score_detail'][:80]}",
                            flush=True,
                        )

        stumbled = [
            sp for sp in specs
            if t1_by_task.get(sp["task_id"])
            and (sum(1 for r in t1_by_task[sp["task_id"]] if r >= 1.0) / len(t1_by_task[sp["task_id"]]) < esc_thresh)
        ]
        if t2_spec.provider != "none" and stumbled and not abort_event.is_set():
            print(f"[AUTO-ESCALATE] Tier-1 < {esc_thresh:.0%} on {len(stumbled)} task(s); probing Tier-2 `{t2_spec.spec_str}` (k=1)...", flush=True)
            t2_prefix = "opus_" if t2_spec.provider == "anthropic" else f"tier2_{t2_spec.trajectory_prefix}"
            with _prov.create_model_session(t2_spec, ROOT, session_key=f"{session_key}_t2", max_budget_usd=min(12.0, rem_cap)) as s2:
                with modal_l4.app.run():
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.max_workers, 3)) as pool:
                        f2 = {
                            pool.submit(
                                run_single_rollout,
                                sp,
                                args.wave,
                                1,
                                s2.step,
                                abort_event,
                                args.max_turns,
                                args.max_rollout_sec,
                                t2_spec.model_id,
                                t2_prefix,
                            ): sp["task_id"]
                            for sp in stumbled
                        }
                        for fut in concurrent.futures.as_completed(f2):
                            tid = f2[fut]
                            res = fut.result()
                            refresh_dashboard_scores()
                            print(
                                f"[TIER2:{t2_spec.spec_str}] {tid} #1: reward={res['reward']:.1f} "
                                f"({res['failure_class']}, {len(res.get('steps', []))//2}t, {res['elapsed_s']:.0f}s) — {res['score_detail'][:80]}",
                                flush=True,
                            )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    if args.backend == "opus":
        budget.log_event(
            "WAVE",
            f"Starting Wave {args.wave} Claude Opus Probe (`{args.opus_model}`): {len(specs)} tasks x k={args.k} ({total_rollouts} rollouts).",
            status=f"Wave {args.wave}: Probing {args.opus_model}",
            current_action=f"Running {total_rollouts} Opus probe rollouts + Modal L4 ({session_key})",
        )
        try:
            with ClaudeSession(model_id=args.opus_model) as cs:
                jobs = [(sp, args.wave, a) for a in range(1, args.k + 1) for sp in specs]
                completed = 0
                with modal_l4.app.run():
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.max_workers, 4)) as pool:
                        fut_map = {
                            pool.submit(
                                run_single_rollout,
                                sp,
                                w,
                                a,
                                cs.step,
                                abort_event,
                                args.max_turns,
                                args.max_rollout_sec,
                                args.opus_model,
                                "opus_",
                            ): (sp["task_id"], a)
                            for (sp, w, a) in jobs
                        }
                        for fut in concurrent.futures.as_completed(fut_map):
                            tid, att = fut_map[fut]
                            completed += 1
                            res = fut.result()
                            with DASH_LOCK:
                                budget.record_runtime_spend("L4", float(res.get("elapsed_s", 0.0)) + 8.0)
                            refresh_dashboard_scores()
                            msg = (
                                f"[{completed}/{total_rollouts}] [OPUS:{args.opus_model}] {tid} #{att}: reward={res['reward']:.1f} "
                                f"({res['failure_class']}, {len(res.get('steps', []))//2}t, {res['elapsed_s']:.0f}s) — {res['score_detail'][:80]}"
                            )
                            print(msg, flush=True)
                            budget.log_event(
                                "OPUS_PROBE",
                                msg,
                                current_action=f"Wave {args.wave} (Opus): {completed}/{total_rollouts} rollouts graded",
                            )
        finally:
            with DASH_LOCK:
                snap = budget.sync_billing_to_dashboard(est_inflight_usd=0.0)
                cst = budget.load_claude_spend()
            refresh_dashboard_scores()
            budget.log_event(
                "WAVE",
                f"Wave {args.wave} Opus probe finished. Claude API total=${cst['usd']:.3f} ({cst['calls']} calls); Modal+Tinker=${snap['our_spend_usd']:.2f}.",
                status=f"Wave {args.wave} Opus Probe Complete",
                current_action=f"Completed Wave {args.wave} Opus probe",
            )
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(0)

    if args.backend == "tinker":
        rem_cap = max(1.0, round(62.20 - spent_before, 2))
        budget.log_event(
            "WAVE",
            f"Starting Wave {args.wave} via Tinker API (`Inkling-2-Mini`): {len(specs)} tasks x k={args.k} ({total_rollouts} rollouts, est ~${est_usd:.2f}, spent=${spent_before:.2f}).",
            status=f"Wave {args.wave}: Evaluating Inkling 2 Mini (Tinker API)",
            current_action=f"Running {total_rollouts} rollouts via Tinker API + Modal L4 ({session_key})",
        )

        def tinker_watchdog() -> None:
            while not watchdog_stop.wait(60):
                try:
                    with DASH_LOCK:
                        snap = budget.sync_billing_to_dashboard(est_inflight_usd=est_usd * 0.25)
                        eff = max(snap["our_spend_usd"], budget.load_dashboard().get("budget", {}).get("measured_floor_usd", 0.0))
                    if eff >= 62.20:
                        budget.log_event(
                            "BUDGET",
                            f"Circuit breaker tripped at ${eff:.2f} / $64.00! Halting active wave cleanly.",
                            status="Budget Ceiling Reached",
                        )
                        abort_event.set()
                        break
                except Exception:
                    pass

        wd_thread = threading.Thread(target=tinker_watchdog, daemon=True)
        wd_thread.start()

        try:
            with TinkerSession(session_key, max_budget_usd=min(12.0, rem_cap), expiry_hours=3.0) as ts:
                jobs = [(sp, args.wave, a) for a in range(1, args.k + 1) for sp in specs]
                completed = 0
                mini_results_by_task: dict[str, list[float]] = {}
                with modal_l4.app.run():
                    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                        fut_map = {
                            pool.submit(
                                run_single_rollout,
                                sp,
                                w,
                                a,
                                ts.step,
                                abort_event,
                                args.max_turns,
                                args.max_rollout_sec,
                            ): (sp["task_id"], a)
                            for (sp, w, a) in jobs
                        }
                        for fut in concurrent.futures.as_completed(fut_map):
                            tid, att = fut_map[fut]
                            completed += 1
                            res = fut.result()
                            mini_results_by_task.setdefault(tid, []).append(float(res.get("reward", 0.0)))
                            with DASH_LOCK:
                                budget.record_runtime_spend("L4", float(res.get("elapsed_s", 0.0)) + 8.0)
                            refresh_dashboard_scores()
                            msg = (
                                f"[{completed}/{total_rollouts}] {tid} #{att}: reward={res['reward']:.1f} "
                                f"({res['failure_class']}, {len(res.get('steps', []))//2}t, {res['elapsed_s']:.0f}s) — {res['score_detail'][:80]}"
                            )
                            print(msg, flush=True)
                            budget.log_event(
                                "ROLLOUT",
                                msg,
                                current_action=f"Wave {args.wave} (Tinker): {completed}/{total_rollouts} rollouts graded",
                            )

            # Automatic escalation: if Inkling 2 Mini stumbles (<50% solve), probe Claude Opus (k=1)
            stumbled_specs = [
                sp for sp in specs
                if mini_results_by_task.get(sp["task_id"])
                and (sum(1 for r in mini_results_by_task[sp["task_id"]] if r >= 1.0) / len(mini_results_by_task[sp["task_id"]]) < 0.5)
            ]
            if args.auto_probe_opus and stumbled_specs and not abort_event.is_set():
                print(f"[AUTO-PROBE OPUS] Mini stumbled on {len(stumbled_specs)} task(s); probing {args.opus_model} (k=1)...", flush=True)
                with ClaudeSession(model_id=args.opus_model) as cs:
                    with modal_l4.app.run():
                        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.max_workers, 3)) as pool:
                            ofuts = {
                                pool.submit(
                                    run_single_rollout,
                                    sp,
                                    args.wave,
                                    1,
                                    cs.step,
                                    abort_event,
                                    args.max_turns,
                                    args.max_rollout_sec,
                                    args.opus_model,
                                    "opus_",
                                ): sp["task_id"]
                                for sp in stumbled_specs
                            }
                            for fut in concurrent.futures.as_completed(ofuts):
                                tid = ofuts[fut]
                                res = fut.result()
                                refresh_dashboard_scores()
                                omsg = (
                                    f"[AUTO-OPUS:{args.opus_model}] {tid} #1: reward={res['reward']:.1f} "
                                    f"({res['failure_class']}, {len(res.get('steps', []))//2}t, {res['elapsed_s']:.0f}s) — {res['score_detail'][:80]}"
                                )
                                print(omsg, flush=True)
                                budget.log_event("OPUS_PROBE", omsg)
        finally:
            watchdog_stop.set()
            with DASH_LOCK:
                snap = budget.sync_billing_to_dashboard(est_inflight_usd=0.0)
                eff = max(snap["our_spend_usd"], budget.load_dashboard().get("budget", {}).get("measured_floor_usd", 0.0))
                tst = budget.load_tinker_spend()
            refresh_dashboard_scores()
            budget.log_event(
                "WAVE",
                f"Wave {args.wave} (Tinker API) finished cleanly. Tinker API total=${tst['usd']:.3f} ({tst['calls']} calls). Total spend: ${eff:.2f} / $64.00.",
                status=f"Wave {args.wave} Complete — Auditing Trajectories",
                current_action=f"Auditing Wave {args.wave} trajectories",
            )
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(0)

    b200_log_path = ROOT / "state" / f"b200_{session_key}.log"
    b200_log_f = open(b200_log_path, "w")

    budget.log_event(
        "WAVE",
        f"Starting Wave {args.wave}: {len(specs)} tasks x k={args.k} ({total_rollouts} rollouts, est ~${est_usd:.2f}, spent=${spent_before:.2f}). Booting B200 SGLang...",
        status=f"Wave {args.wave}: Booting B200 SGLang",
        current_action=f"Booting Inkling-2-Mini on B200 ({session_key})",
    )

    ctrl_dict = modal.Dict.from_name("meta-task-b200-ctrl", create_if_missing=True)
    b200_proc = subprocess.Popen(
        [
            UVX, "modal", "run",
            f"{HERE / 'modal_b200.py'}::serve_inkling_wave",
            "--session-key", session_key,
            "--max-lifetime-sec", "2700",
        ],
        stdout=b200_log_f,
        stderr=subprocess.STDOUT,
    )

    b200_url = None
    b200_token = None
    abort_event = threading.Event()
    watchdog_stop = threading.Event()

    b200_t0 = time.time()
    b200_accounted_s = 0.0

    def billing_watchdog() -> None:
        nonlocal b200_accounted_s
        while not watchdog_stop.wait(75):
            try:
                with DASH_LOCK:
                    now_s = time.time() - b200_t0
                    if now_s > b200_accounted_s:
                        budget.record_runtime_spend("B200", now_s - b200_accounted_s)
                        b200_accounted_s = now_s
                    snap = budget.sync_billing_to_dashboard(est_inflight_usd=est_usd * 0.4)
                    eff = max(snap["our_spend_usd"], budget.load_dashboard().get("budget", {}).get("measured_floor_usd", 0.0))
                if eff >= 62.20:
                    budget.log_event(
                        "BUDGET",
                        f"Circuit breaker tripped at ${eff:.2f} / $64.00! Halting active wave cleanly.",
                        status="Budget Ceiling Reached",
                    )
                    abort_event.set()
                    break
            except Exception:
                pass

    wd_thread = threading.Thread(target=billing_watchdog, daemon=True)
    wd_thread.start()

    try:
        t_wait0 = time.time()
        while time.time() - t_wait0 < 840:
            if b200_proc.poll() is not None:
                tail = b200_log_path.read_text(errors="replace")[-3500:]
                raise RuntimeError(f"B200 server process exited early ({b200_proc.returncode}):\n{tail}")
            try:
                info = ctrl_dict.get(session_key)
            except Exception:
                info = None
            if info and info.get("ready"):
                b200_url = info["url"]
                b200_token = info["token"]
                boot_s = info.get("boot_sec")
                budget.log_event(
                    "B200",
                    f"Inkling-2-Mini SGLang ready in {boot_s}s. Launching {total_rollouts} L4 rollouts (concurrency={args.max_workers}).",
                    status=f"Wave {args.wave}: Evaluating Inkling 2 Mini",
                    current_action=f"Running {total_rollouts} rollouts across {len(specs)} tasks",
                )
                break
            time.sleep(3)
        else:
            raise TimeoutError("Timed out waiting 840s for B200 SGLang readiness")

        jobs = [(sp, args.wave, a) for a in range(1, args.k + 1) for sp in specs]
        completed = 0
        with modal_l4.app.run():
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                fut_map = {
                    pool.submit(
                        run_single_rollout,
                        sp,
                        w,
                        a,
                        lambda messages, tools, reasoning_effort="medium", temperature=0.7, max_new_tokens=12288: post_json(
                            f"{b200_url}/step",
                            b200_token,
                            {
                                "messages": messages,
                                "tools": tools,
                                "reasoning_effort": reasoning_effort,
                                "temperature": temperature,
                                "max_new_tokens": max_new_tokens,
                            },
                            timeout=750,
                        ),
                        abort_event,
                        args.max_turns,
                        args.max_rollout_sec,
                    ): (sp["task_id"], a)
                    for (sp, w, a) in jobs
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    tid, att = fut_map[fut]
                    completed += 1
                    res = fut.result()
                    with DASH_LOCK:
                        budget.record_runtime_spend("L4", float(res.get("elapsed_s", 0.0)) + 8.0)
                    refresh_dashboard_scores()
                    msg = (
                        f"[{completed}/{total_rollouts}] {tid} #{att}: reward={res['reward']:.1f} "
                        f"({res['failure_class']}, {len(res.get('steps', []))//2}t, {res['elapsed_s']:.0f}s) — {res['score_detail'][:80]}"
                    )
                    print(msg, flush=True)
                    budget.log_event(
                        "ROLLOUT",
                        msg,
                        current_action=f"Wave {args.wave}: {completed}/{total_rollouts} rollouts graded",
                    )

    finally:
        watchdog_stop.set()
        if b200_url and b200_token:
            try:
                post_json(f"{b200_url}/shutdown", b200_token, {}, timeout=8)
            except Exception:
                pass
        try:
            cur = ctrl_dict.get(session_key) or {}
            ctrl_dict[session_key] = {**cur, "stop": True}
        except Exception:
            pass
        try:
            b200_proc.wait(timeout=18)
        except Exception:
            b200_proc.terminate()
        b200_log_f.close()

        with DASH_LOCK:
            rem_s = max(0.0, (time.time() - b200_t0) - b200_accounted_s)
            budget.record_runtime_spend("B200", rem_s)
            snap = budget.sync_billing_to_dashboard(est_inflight_usd=0.0)
            eff = max(snap["our_spend_usd"], budget.load_dashboard().get("budget", {}).get("measured_floor_usd", 0.0))
        refresh_dashboard_scores()
        budget.log_event(
            "WAVE",
            f"Wave {args.wave} finished & B200 shut down cleanly. Spend so far: ${eff:.2f} / $64.00.",
            status=f"Wave {args.wave} Complete — Auditing Trajectories",
            current_action=f"Auditing Wave {args.wave} trajectories",
        )


if __name__ == "__main__":
    main()
