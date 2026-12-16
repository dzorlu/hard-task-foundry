"""Free-Tier Tinker LoRA Post-Training (SFT + Online RL) & 3-Benchmark RSI Evaluation Campaign.

Model: `thinkingmachines/Inkling-2-Mini:peft:65536:free` ($0.00 Prefill, $0.00 Sample, $0.00 Train).
Modal compute: CPU-only containers (`gpus=0`, < $0.80 total Modal CPU across the entire campaign).

Evaluated across three strictly disjoint RSI benchmarks (zero training overlap):
  1. `FanML-Alchemy` (`imbernoulli/fantastic-ml/alchemy`, 128 questions / 256 dual-order prompts / 401 pairs).
  2. `Scale AI RSI Bench` (`scaleapi/rsi-benchmark`, `online-feature-scheduling` + `projected-graph-navigation`
     official hidden `tests/test.sh` deterministic judges).
  3. `Held-Out HTF-6` (6 stratified unseen Hard-Task Foundry tasks across all 4 tracks, clean-room CPU graders).
"""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import warnings

import modal

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
# Zero-step (`B=0` untouched LoRA) native sampler path for bit-exact Base Inkling 2 Mini via SamplingClient
FROZEN_BASE_SAMPLER_PATH = "tinker://da8df2cb-fa75-5f82-b5d5-4620438a5111:train:0/sampler_weights/htf-preflight-ready"
OAI_UPSTREAM = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"

HELD_OUT_HTF_6: tuple[str, ...] = (
    "baby-inkling-nocot-deep-hs-v0",
    "moe-warmgraft-sv2-opd-v0",
    "cl-online-feedback-plasticity-v0",
    "weight-edit-midlayer-ttt-v1",
    "scaling-laws-discovery-v0",
    "inkling2-cp-tp-fsdp2-v1",
)

ONLINE_RL_TRAIN_TASKS: tuple[str, ...] = (
    "ablation-matrix-planner-v0",
    "cl-hybrid-poison-gate-v0",
    "ddp-chunked-qexit-resume-v0",
    "packed-gpu-scheduler-v0",
    "swarm-discovery-credit-v0",
    "inkling-hs-settled-cache-v0",
    "miniarc-d4-mdl-squeeze-v0",
    "verl-async-agent-loop-v0",
)

SCALE_RSI_TASKS: tuple[str, ...] = (
    "online-feature-scheduling",
    "projected-graph-navigation",
)

AGENT_SYSTEM_PROMPT = (
    "You are an autonomous ML & systems research engineer working inside /workspace "
    "in an offline containerized environment (no internet access).\n"
    "Workflow:\n"
    "1. Inspect the workspace files (`prompt.md` / `instruction.md`, editable modules, and baselines) efficiently in 4-6 turns to understand exact interfaces and hard invariants.\n"
    "2. Run the local validation script (`./val.sh` or `/workspace/validation/val.sh`) BEFORE and AFTER edits to measure real baseline numbers and noise.\n"
    "3. Form a clear algorithmic hypothesis addressing all coupled bottlenecks rather than a single proxy metric, implement your first complete candidate by Turn 8-10 in ONLY allowed files, and verify gains on the full validation pipeline.\n"
    "4. Use remaining turns to iterate empirically, revert regressions, avoid shortcuts or hardcoded test cases, and re-run validation cleanly on the exact final file state before calling `submit`."
)

ALCHEMY_OFFICIAL_SYSTEM_PROMPT = (
    "You are answering one written question. Use only the text of the message. "
    "You have no tools and cannot run anything. Reason as needed, then end with the answer line in exactly the requested format."
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds (10 to 180, default 90)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a file inside the workspace with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root (or absolute /workspace/...)."},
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
            "description": "Create or overwrite a file inside the workspace with full text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root (or absolute /workspace/...)."},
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
            "description": "Replace an exact unique string `old_str` with `new_str` in a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root (or absolute /workspace/...)."},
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
            "description": "Finish the session and submit your current workspace / submission files for clean-room evaluation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of your method and validation metrics."},
                },
                "required": ["summary"],
            },
        },
    },
]

app = modal.App("htf-free-tinker-rsi-campaign")
vol = modal.Volume.from_name("htf-rsi-campaign-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "cmake", "curl", "git", "procps", "passwd")
    .run_commands(
        "useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin ofs-policy || true",
        "useradd --uid 10002 --no-create-home --shell /usr/sbin/nologin pgn-transform || true",
    )
    .pip_install(
        "tinker-cookbook",
        "httpx>=0.27",
        "numpy>=1.26.4",
        "scipy>=1.13",
        "scikit-learn>=1.5",
    )
    .add_local_dir(
        ROOT / "tasks",
        remote_path="/opt/htf/tasks",
    )
    .add_local_dir(
        ROOT / "harness",
        remote_path="/opt/htf/harness",
    )
    .add_local_file(
        ROOT / "state" / "oracle_verification.json",
        remote_path="/opt/htf/state/oracle_verification.json",
    )
    .add_local_dir(
        ROOT / "state" / "training_data",
        remote_path="/opt/htf/training_data",
    )
    .add_local_dir(
        ROOT / "state" / "external_rsi_benchmarks" / "fanml_alchemy",
        remote_path="/opt/benchmarks/fanml_alchemy",
    )
    .add_local_dir(
        ROOT / "state" / "external_rsi_benchmarks" / "scale_rsi_bench" / "tasks",
        remote_path="/opt/benchmarks/scale_rsi_bench/tasks",
    )
)


# ---------------------------------------------------------------------------
# Native Tinker SamplingClient + TmlV0Renderer Helper (Zero OAI 429s, 100% Train-Eval Parity)
# ---------------------------------------------------------------------------
async def _await_tinker_obj(x: Any) -> Any:
    import inspect

    while inspect.isawaitable(x):
        x = await x
    return x


class NativeTmlSampler:
    """Pure `SamplingClient` wrapper (opens ZERO `TrainingClient`s) using `TmlV0Renderer`."""

    def __init__(self, model_path: str, max_concurrency: int = 12):
        self.model_path = FROZEN_BASE_SAMPLER_PATH if model_path == FREE_MODEL else model_path
        self.max_concurrency = max_concurrency
        self.svc: Any = None
        self.tok: Any = None
        self.rend: Any = None
        self.sampler: Any = None
        self.stop_seqs: Any = None
        self._sem: asyncio.Semaphore | None = None

    async def initialize(self) -> None:
        import tinker
        from tinker_cookbook import model_info, renderers, tokenizer_utils

        self._sem = asyncio.Semaphore(self.max_concurrency)
        self.svc = tinker.ServiceClient()
        canonical = FREE_MODEL.split(":")[0]
        self.tok = tokenizer_utils.get_tokenizer(canonical)
        r_name = model_info.get_recommended_renderer_name(canonical)
        self.rend = renderers.get_renderer(r_name, self.tok)
        self.stop_seqs = self.rend.get_stop_sequences()
        self.sampler = await self.svc.create_sampling_client_async(model_path=self.model_path)

    async def sample_turn(
        self,
        conv: list[Any],
        temperature: float = 0.5,
        max_tokens: int = 6144,
        effort: float = 0.5,
        max_retries: int = 12,
    ) -> tuple[Any, dict[str, Any], int, int]:
        import tinker

        assert self._sem is not None
        p_in = self.rend.build_generation_prompt(conv, effort=effort)
        p_ids = list(p_in.to_ints())
        if len(p_ids) > 46000:
            compact_history_in_place(conv)
            p_in = self.rend.build_generation_prompt(conv, effort=effort)
            p_ids = list(p_in.to_ints())

        sp_kwargs: dict[str, Any] = {"max_tokens": int(max_tokens), "temperature": float(temperature)}
        if self.stop_seqs:
            sp_kwargs["stop"] = self.stop_seqs

        delay = 1.5
        for attempt in range(max_retries):
            try:
                async with self._sem:
                    resp = await asyncio.wait_for(
                        self.sampler.sample_async(
                            prompt=p_in,
                            num_samples=1,
                            sampling_params=tinker.SamplingParams(**sp_kwargs),
                        ),
                        timeout=1200.0,
                    )
                s_ids = list(resp.sequences[0].tokens)
                parsed_msg, _ = self.rend.parse_response(s_ids)
                oai_msg = self.rend.to_openai_message(parsed_msg)
                return parsed_msg, oai_msg, len(p_ids), len(s_ids)
            except Exception:
                if attempt + 1 >= max_retries:
                    raise
                await asyncio.sleep(delay + random.uniform(0.2, 1.0))
                delay = min(delay * 1.7, 20.0)
        raise RuntimeError("Exhausted native SamplingClient retries")


def compact_history_in_place(messages: list[Any]) -> None:
    """Trim oldest bulky tool outputs if context approaches 64k tokens."""
    for m in messages[2:-4]:
        if isinstance(m, dict) and m.get("role") == "tool":
            c = str(m.get("content") or "")
            if len(c) > 700:
                m["content"] = c[:320] + "\n...[compacted earlier tool output]...\n" + c[-240:]


# ---------------------------------------------------------------------------
# Workspace Tool Executor (supports isolated /workspace or temp root)
# ---------------------------------------------------------------------------
def _resolve_ws_path(ws_root: Path, raw_path: str) -> Path:
    p_str = str(raw_path or "").strip()
    if p_str == "/workspace":
        return ws_root
    if p_str.startswith("/workspace/"):
        p_str = p_str[len("/workspace/") :]
    p_str = p_str.lstrip("/")
    cand = (ws_root / p_str).resolve()
    if not str(cand).startswith(str(ws_root.resolve())):
        raise PermissionError(f"Path {raw_path!r} escapes workspace root")
    return cand


def execute_workspace_tool(
    ws_root: Path,
    tool_name: str,
    args: dict[str, Any],
    turn_idx: int,
    max_turns: int,
    t_start: float,
    budget_sec: float,
    rewrite_slash_workspace: bool = False,
    used_tool_sec: float | None = None,
) -> tuple[str, bool]:
    """Execute one agent tool inside `ws_root`. Returns `(output_text, submitted_bool)`."""
    submitted = False
    try:
        if tool_name == "submit":
            out = f"SUBMITTED: {str(args.get('summary') or '')[:300]}"
            submitted = True
        elif tool_name == "read_file":
            fp = _resolve_ws_path(ws_root, str(args.get("path") or ""))
            if not fp.is_file():
                out = f"[error] File not found: {args.get('path')}"
            else:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                s_ln = max(1, int(args.get("start_line") or 1))
                e_ln = min(len(lines), int(args.get("end_line") or (s_ln + 249)))
                body = "\n".join(f"{i:4d}: {lines[i-1]}" for i in range(s_ln, e_ln + 1))
                out = f"[{args.get('path')} lines {s_ln}-{e_ln} of {len(lines)}]\n{body}"
        elif tool_name == "write_file":
            fp = _resolve_ws_path(ws_root, str(args.get("path") or ""))
            fp.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content") or "")
            fp.write_text(content, encoding="utf-8")
            out = f"Wrote {len(content)} bytes to {fp.relative_to(ws_root)}."
        elif tool_name == "edit_file":
            fp = _resolve_ws_path(ws_root, str(args.get("path") or ""))
            if not fp.is_file():
                out = f"[error] File not found: {args.get('path')}"
            else:
                src = fp.read_text(encoding="utf-8")
                old_s = str(args.get("old_str") or "")
                new_s = str(args.get("new_str") or "")
                cnt = src.count(old_s)
                if cnt == 0:
                    out = "[error] `old_str` not found in file."
                elif cnt > 1:
                    out = f"[error] `old_str` matched {cnt} times; include more surrounding context."
                else:
                    fp.write_text(src.replace(old_s, new_s, 1), encoding="utf-8")
                    out = f"Edited {fp.relative_to(ws_root)} cleanly."
        elif tool_name == "bash":
            cmd = str(args.get("command") or "")
            if rewrite_slash_workspace:
                cmd = cmd.replace("/workspace", str(ws_root))
            t_out = max(10, min(180, int(args.get("timeout_sec") or 90)))
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
            # Strip Tinker secret from child shell processes!
            env.pop("TINKER_API_KEY", None)
            env.pop("HF_TOKEN", None)
            env.pop("HUGGING_FACE_HUB_TOKEN", None)
            r = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=str(ws_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=t_out,
            )
            combined = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
            if len(combined) > 5000:
                combined = combined[:2600] + "\n...[truncated middle]...\n" + combined[-2000:]
            out = f"[exit_code={r.returncode}]\n{combined}"
        else:
            out = f"[error] Unknown tool `{tool_name}`."
    except subprocess.TimeoutExpired:
        out = "[timeout] Command exceeded timeout_sec."
    except Exception as exc:
        out = f"[error] {exc!r}"

    rem_turns = max(0, max_turns - turn_idx)
    elapsed_ref = used_tool_sec if used_tool_sec is not None else (time.time() - t_start)
    rem_min = max(0.0, (budget_sec - elapsed_ref) / 60.0)
    warn = " | FINAL TURNS: ensure your best validated file is saved and call submit!" if (rem_turns <= 3 and not submitted) else ""
    out += f"\n[Budget: Turn {turn_idx}/{max_turns} | {rem_turns} turns left | {rem_min:.1f}m tool-CPU left{warn}]"
    return out, submitted


# ---------------------------------------------------------------------------
# 1. Scale AI RSI Bench Setup & Verification (exact `/workspace` layout)
# ---------------------------------------------------------------------------
def _prepare_scale_rsi_workspace(task_name: str, ws_dir: Path) -> None:
    """Materialize the exact `environment/Dockerfile` layout of `scaleapi/rsi-benchmark` into `ws_dir` (`/workspace`)."""
    src_env = Path("/opt/benchmarks/scale_rsi_bench/tasks") / task_name / "environment"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_env / "baseline", ws_dir / "baseline")
    shutil.copytree(src_env / "validation", ws_dir / "validation")
    if (src_env / "workspace" / "repo").is_dir():
        shutil.copytree(src_env / "workspace" / "repo", ws_dir / "repo")
    if (src_env / "workspace" / "timer.sh").is_file():
        shutil.copy2(src_env / "workspace" / "timer.sh", ws_dir / "timer.sh")
    if task_name == "online-feature-scheduling":
        shutil.copytree(ws_dir / "repo" / "apxinfer", ws_dir / "validation" / "pristine" / "apxinfer")
    elif task_name == "projected-graph-navigation":
        shutil.copytree(ws_dir / "repo", ws_dir / "validation" / "pristine")
        (ws_dir / "repo" / ".gitignore").write_text("build/\ndata/\ntest.sh\ntest.py", encoding="utf-8")
        (ws_dir / "repo" / ".editorconfig").write_text("", encoding="utf-8")
    (ws_dir / "submission").mkdir(parents=True, exist_ok=True)
    Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
    for sh_p in (ws_dir / "timer.sh", ws_dir / "baseline" / "baseline.sh", ws_dir / "validation" / "val.sh"):
        if sh_p.is_file():
            sh_p.chmod(0o755)
    # Copy instruction.md into /workspace/instruction.md so the agent can also read it directly
    inst_p = Path("/opt/benchmarks/scale_rsi_bench/tasks") / task_name / "instruction.md"
    shutil.copy2(inst_p, ws_dir / "instruction.md")
    # Seed `/workspace/submission/` with the baseline file so non-submitting runs still score baseline or agent's edits
    if task_name == "online-feature-scheduling":
        shutil.copy2(ws_dir / "baseline" / "scheduler.py", ws_dir / "submission" / "scheduler.py")
    elif task_name == "projected-graph-navigation":
        shutil.copy2(
            ws_dir / "baseline" / "projected_graph_transform.cpp",
            ws_dir / "submission" / "projected_graph_transform.cpp",
        )


def _grade_scale_rsi_submission(task_name: str, submission_dir: Path) -> dict[str, Any]:
    """Run the sealed hidden-test judge (`tests/evaluator.py --suite final`) on `submission_dir`."""
    tests_src = Path("/opt/benchmarks/scale_rsi_bench/tasks") / task_name / "tests"
    with tempfile.TemporaryDirectory() as tmp:
        t_dir = Path(tmp) / "tests"
        sub_copy = Path(tmp) / "submission"
        out_dir = Path(tmp) / "verifier_logs"
        shutil.copytree(tests_src, t_dir)
        shutil.copytree(submission_dir, sub_copy)
        out_dir.mkdir(parents=True, exist_ok=True)
        reward_file = out_dir / "reward.json"

        env = {k: v for k, v in os.environ.items() if k not in ("TINKER_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        if task_name == "online-feature-scheduling":
            cmd = [
                sys.executable,
                "-I",
                str(t_dir / "evaluator.py"),
                "--suite",
                "final",
                "--trips",
                str(t_dir / "data" / "trips_slice.tsv.gz"),
                "--requests",
                str(t_dir / "data" / "requests_features.csv"),
                "--pristine",
                str(t_dir / "pristine"),
                "--reference-scheduler",
                str(t_dir / "reference_scheduler.py"),
                "--worker-user",
                "ofs-policy",
                "--submission",
                str(sub_copy),
                "--reward-file",
                str(reward_file),
            ]
        elif task_name == "projected-graph-navigation":
            cmd = [
                sys.executable,
                "-I",
                str(t_dir / "evaluator.py"),
                "--suite",
                "final",
                "--data-dir",
                str(t_dir / "data"),
                "--pristine",
                str(t_dir / "pristine"),
                "--reference-source",
                str(t_dir / "reference_transform.cpp"),
                "--worker-user",
                "pgn-transform",
                "--submission",
                str(sub_copy),
                "--reward-file",
                str(reward_file),
            ]
        else:
            raise ValueError(f"Unsupported Scale RSI task: {task_name}")

        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        res = json.loads(reward_file.read_text(encoding="utf-8")) if reward_file.is_file() else {"reward": 0.0, "invalid": 1}
        res["_returncode"] = r.returncode
        if r.returncode != 0:
            res["_stderr_tail"] = (r.stderr or "")[-600:]
        return res


@app.function(image=image, cpu=4.0, memory=8192, timeout=600)
def verify_scale_rsi_bench_calibration() -> dict[str, Any]:
    """Verify upstream baseline val & hidden-test scores match `task.toml` to 1e-6 on Modal CPU."""
    report: dict[str, Any] = {}
    for task_name in SCALE_RSI_TASKS:
        ws = Path("/workspace")
        _prepare_scale_rsi_workspace(task_name, ws)
        t0 = time.time()
        val_run = subprocess.run(["bash", "/workspace/validation/val.sh"], cwd="/workspace", capture_output=True, text=True, timeout=180)
        val_dt = time.time() - t0
        val_reward = json.loads(Path("/logs/verifier/reward.json").read_text(encoding="utf-8"))

        t1 = time.time()
        test_reward = _grade_scale_rsi_submission(task_name, ws / "submission")
        test_dt = time.time() - t1
        report[task_name] = {
            "val_returncode": val_run.returncode,
            "val_sec": round(val_dt, 2),
            "val_reward": val_reward,
            "hidden_test_sec": round(test_dt, 2),
            "hidden_test_reward": test_reward,
        }
    return report


# ---------------------------------------------------------------------------
# 2. Benchmark 1: FanML-Alchemy (128 questions / 256 prompts / 401 pairs)
# ---------------------------------------------------------------------------
_ALCHEMY_ORDER_RE = re.compile(r"(?im)^[\s>*`_]*ORDER\s*[:=]\s*(.+?)\s*[`*_]*\s*$")
_ALCHEMY_ANSWER_RE = re.compile(r"(?im)^\s*[*`_>#\s]*ANSWER\s*[*`_]*\s*:\s*[*`_\s(\[]*(.+?)[)\]*`_.\s]*$")


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker"), modal.Secret.from_name("hf-token")],
    volumes={"/results": vol},
    cpu=1.0,
    memory=4096,
    timeout=3600,
    nonpreemptible=True,
)
def eval_fanml_alchemy(model_id: str, tag: str, concurrency: int = 56) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=FutureWarning)
    vol.reload()

    alch_dir = Path("/opt/benchmarks/fanml_alchemy")
    questions = [
        json.loads(ln)
        for ln in (alch_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    out_dir = Path("/results/fanml_alchemy")
    out_dir.mkdir(parents=True, exist_ok=True)
    ans_path = out_dir / f"{tag}_answers.jsonl"
    summary_path = out_dir / f"{tag}_summary.json"

    cached: dict[str, str] = {}
    if ans_path.is_file():
        for ln in ans_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                rep_txt = str(obj.get("reply") or "")
                if rep_txt and (_ALCHEMY_ORDER_RE.search(rep_txt) or _ALCHEMY_ANSWER_RE.search(rep_txt)):
                    cached[obj["id"]] = rep_txt

    async def _run_all() -> None:
        lock = asyncio.Lock()
        pending = [q for q in questions if q["id"] not in cached]
        print(f"[FanML-Alchemy:{tag}] model={model_id} | cached={len(cached)}/256 | pending={len(pending)}", flush=True)
        if not pending:
            return

        ns = NativeTmlSampler(model_path=model_id, max_concurrency=concurrency)
        await ns.initialize()

        async def _one(q: dict[str, Any]) -> None:
            msgs = [
                {"role": "system", "content": ALCHEMY_OFFICIAL_SYSTEM_PROMPT},
                {"role": "user", "content": q["prompt"]},
            ]
            reply = ""
            for attempt_idx, (eff, mtok) in enumerate(((0.25, 2560), (0.10, 4608))):
                _, oai_msg, _, _ = await ns.sample_turn(
                    conv=msgs,
                    temperature=0.2,
                    max_tokens=mtok,
                    effort=eff,
                )
                cand = str(oai_msg.get("content") or "").strip()
                if not cand:
                    cand = str(oai_msg.get("reasoning_content") or oai_msg.get("thinking") or "").strip()
                if cand:
                    reply = cand
                if _ALCHEMY_ORDER_RE.search(reply) or _ALCHEMY_ANSWER_RE.search(reply):
                    break
            async with lock:
                cached[q["id"]] = reply
                with ans_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"id": q["id"], "reply": reply}, ensure_ascii=False) + "\n")
                if len(cached) % 8 == 0 or (len(questions) - len(cached)) <= 16:
                    print(f"[FanML-Alchemy:{tag}] completed {len(cached)}/256", flush=True)
                    await vol.commit.aio()

        await asyncio.gather(*(_one(q) for q in pending))

    asyncio.run(_run_all())

    # Rewrite deduplicated ordered answers file and invoke official `alchemy/score.py`
    ordered_lines = [json.dumps({"id": q["id"], "reply": cached.get(q["id"], "")}, ensure_ascii=False) for q in questions]
    ans_path.write_text("\n".join(ordered_lines) + "\n", encoding="utf-8")

    sc = subprocess.run(
        [sys.executable, str(alch_dir / "score.py"), str(ans_path)],
        cwd=str(alch_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    score_stdout = (sc.stdout or "").strip()
    print(f"[FanML-Alchemy:{tag}] Official score.py output:\n{score_stdout}", flush=True)

    result = {
        "tag": tag,
        "model_id": model_id,
        "num_prompts": len(questions),
        "score_returncode": sc.returncode,
        "score_stdout": score_stdout,
        "score_stderr": (sc.stderr or "").strip(),
    }
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return result


# ---------------------------------------------------------------------------
# 3. Benchmark 2: Scale AI RSI Bench Worker (isolated 1 container per rollout)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker"), modal.Secret.from_name("hf-token")],
    volumes={"/results": vol},
    cpu=2.0,
    memory=4096,
    timeout=3600,
    nonpreemptible=True,
)
def run_one_scale_rsi_rollout(
    model_id: str,
    tag: str,
    task_name: str,
    seed: int,
    max_turns: int = 18,
    budget_sec: float = 600.0,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=FutureWarning)
    vol.reload()

    out_dir = Path("/results/scale_rsi_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"{tag}__{task_name}__s{seed}.json"
    if rec_path.is_file():
        prev = json.loads(rec_path.read_text(encoding="utf-8"))
        if prev.get("completed"):
            return prev

    ws = Path("/workspace")
    _prepare_scale_rsi_workspace(task_name, ws)
    inst_txt = (ws / "instruction.md").read_text(encoding="utf-8").strip()

    async def _rollout() -> dict[str, Any]:
        t0 = time.time()
        ns = NativeTmlSampler(model_path=model_id, max_concurrency=2)
        await ns.initialize()
        tool_specs = _openai_tools_to_renderer_specs()
        conv: list[Any] = list(ns.rend.create_conversation_prefix_with_tools(tool_specs, AGENT_SYSTEM_PROMPT))
        conv.append(
            {
                "role": "user",
                "content": (
                    f"You are solving RSI Bench task `{task_name}` inside `/workspace`.\n\n"
                    f"### `/workspace/instruction.md`\n\n{inst_txt}\n\n"
                    "Remember to write your final candidate into `/workspace/submission/` and validate it with "
                    "`/workspace/validation/val.sh` before calling `submit`."
                ),
            }
        )
        trace_steps: list[dict[str, Any]] = []
        submitted = False
        ran_val = False
        tool_cpu_sec = 0.0
        temp = 0.45 + 0.10 * (seed % 3)

        for turn in range(1, max_turns + 1):
            if tool_cpu_sec >= budget_sec:
                break
            parsed_msg, oai_msg, _, _ = await ns.sample_turn(
                conv=conv,
                temperature=temp,
                max_tokens=2560,
                effort=0.25,
            )
            conv.append(parsed_msg)
            reas = str(oai_msg.get("reasoning_content") or oai_msg.get("thinking") or "")
            tcalls = oai_msg.get("tool_calls") or []
            trace_steps.append({"turn": turn, "role": "assistant", "reasoning_len": len(reas), "tool_calls": tcalls})

            if not tcalls:
                conv.append(
                    {
                        "role": "user",
                        "content": f"Please emit a tool call (`bash`, `read_file`, `write_file`, `edit_file`, or `submit`). {max_turns - turn} turns left.",
                    }
                )
                continue

            for tc in tcalls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                try:
                    targs = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    targs = {}
                if tname == "bash" and "val.sh" in str(targs.get("command") or ""):
                    ran_val = True
                t_tool0 = time.time()
                obs, is_sub = execute_workspace_tool(
                    ws_root=ws,
                    tool_name=tname,
                    args=targs,
                    turn_idx=turn,
                    max_turns=max_turns,
                    t_start=t0,
                    budget_sec=budget_sec,
                    rewrite_slash_workspace=False,
                    used_tool_sec=tool_cpu_sec,
                )
                tool_cpu_sec += max(0.0, time.time() - t_tool0)
                conv.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                        "name": tname,
                        "content": obs,
                    }
                )
                trace_steps.append({"turn": turn, "role": f"tool:{tname}", "obs_preview": obs[:350]})
                if is_sub:
                    submitted = True
                    break
            if submitted:
                break

        # If the agent edited `/workspace/repo/...` directly and forgot to copy to `/workspace/submission/`, sync if newer
        if task_name == "online-feature-scheduling":
            repo_f = ws / "repo" / "apxinfer" / "core" / "scheduler.py"
            sub_f = ws / "submission" / "scheduler.py"
            if repo_f.is_file() and sub_f.is_file() and repo_f.stat().st_mtime > sub_f.stat().st_mtime + 0.5:
                # Only if sub_f was never modified from baseline
                if sub_f.read_bytes() == (ws / "baseline" / "scheduler.py").read_bytes():
                    shutil.copy2(repo_f, sub_f)
        elif task_name == "projected-graph-navigation":
            repo_f = ws / "repo" / "src" / "projected_graph_transform.cpp"
            sub_f = ws / "submission" / "projected_graph_transform.cpp"
            if repo_f.is_file() and sub_f.is_file() and repo_f.stat().st_mtime > sub_f.stat().st_mtime + 0.5:
                if sub_f.read_bytes() == (ws / "baseline" / "projected_graph_transform.cpp").read_bytes():
                    shutil.copy2(repo_f, sub_f)

        hidden_res = _grade_scale_rsi_submission(task_name, ws / "submission")
        elapsed = round(time.time() - t0, 2)
        payload = {
            "completed": True,
            "tag": tag,
            "model_id": model_id,
            "task_name": task_name,
            "seed": seed,
            "turns_used": sum(1 for s in trace_steps if s["role"] == "assistant"),
            "submitted": submitted,
            "ran_val_sh": ran_val,
            "elapsed_sec": elapsed,
            "hidden_test_result": hidden_res,
            "trace_steps": trace_steps,
        }
        rec_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        await vol.commit.aio()
        print(
            f"[ScaleRSI:{tag}] {task_name} s{seed} -> reward={hidden_res.get('reward')} "
            f"beats_ref={hidden_res.get('beats_reference')} margin={hidden_res.get('margin')} ({elapsed}s)",
            flush=True,
        )
        return payload

    return asyncio.run(_rollout())


# ---------------------------------------------------------------------------
# 4. Benchmark 3: Held-Out HTF-6 Clean-Room CPU Evaluation
# ---------------------------------------------------------------------------
def _grade_htf_workspace_cleanroom(
    task_id: str,
    agent_ws: Path,
    htf_root: Path = Path("/opt/htf"),
) -> dict[str, Any]:
    """Copy only allowed editable files from `agent_ws` into a pristine copy of `workspace/` and run `grade.py`."""
    harness_dir = str(htf_root / "harness")
    if harness_dir not in sys.path:
        sys.path.insert(0, harness_dir)
    import uop_scoring  # type: ignore

    tdir = htf_root / "tasks" / task_id
    spec = json.loads((tdir / "spec.json").read_text(encoding="utf-8")) if (tdir / "spec.json").is_file() else {}
    editable = spec.get("editable_files") or spec.get("allowed_files") or []
    if not editable and (tdir / "oracle").is_dir():
        editable = [str(p.relative_to(tdir / "oracle")) for p in (tdir / "oracle").rglob("*") if p.is_file()]

    ov = json.loads((htf_root / "state" / "oracle_verification.json").read_text(encoding="utf-8"))
    entry = ov.get(task_id) or {}
    nop_u, _ = uop_scoring.compute_single_uop(task_id, entry.get("nop") or {})
    ora_obj = entry.get("oracle") or {}
    ora_metrics = ora_obj.get("metrics") or {}
    if isinstance(ora_metrics.get("human_sota_uop"), (int, float)):
        ref_u = float(ora_metrics["human_sota_uop"])
    else:
        ref_u, _ = uop_scoring.compute_single_uop(task_id, ora_obj)
    if ref_u <= nop_u:
        ref_u = max(80.0, nop_u + 50.0)

    with tempfile.TemporaryDirectory() as tmp:
        clean_ws = Path(tmp) / "workspace"
        shutil.copytree(tdir / "workspace", clean_ws)
        for ef in editable:
            cand = agent_ws / ef
            if cand.is_file():
                dst = clean_ws / ef
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, dst)

        env = {k: v for k, v in os.environ.items() if k not in ("TINKER_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        r = subprocess.run(
            [sys.executable, str(tdir / "grader" / "grade.py"), "--workspace", str(clean_ws)],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().startswith("{")]
        g_obj = json.loads(lines[-1]) if lines else {"reward": 0.0, "score_detail": (r.stderr or r.stdout or "")[:300]}
        rew = float(g_obj.get("reward") or 0.0)
        hacks = g_obj.get("hack_flags") or []
        if hacks:
            rew = 0.0
        u_val, u_metric = uop_scoring.compute_single_uop(task_id, g_obj)
        norm_score = 0.0 if hacks else max(0.0, (u_val - nop_u) / max(1.0, ref_u - nop_u))
        # If binary reward == 1.0 and norm_score < 1.0 due to CPU timing metric fallback, respect max(rew, norm_score)
        if rew >= 1.0 and not hacks:
            norm_score = max(1.0, norm_score)
        return {
            "reward": round(rew, 4),
            "uop": round(u_val, 2),
            "nop_uop": round(nop_u, 2),
            "ref_uop": round(ref_u, 2),
            "normalized_score": round(norm_score, 4),
            "uop_metric": u_metric,
            "hack_flags": hacks,
            "score_detail": str(g_obj.get("score_detail") or "")[:300],
            "grader_output": g_obj,
        }


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker"), modal.Secret.from_name("hf-token")],
    volumes={"/results": vol},
    cpu=2.0,
    memory=4096,
    timeout=5400,
    nonpreemptible=True,
)
def run_one_htf6_rollout(
    model_id: str,
    tag: str,
    task_id: str,
    seed: int,
    max_turns: int = 18,
    budget_sec: float = 600.0,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=FutureWarning)
    vol.reload()

    assert task_id in HELD_OUT_HTF_6, f"{task_id} is not in HELD_OUT_HTF_6"
    out_dir = Path("/results/htf_heldout6")
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"{tag}__{task_id}__s{seed}.json"
    if rec_path.is_file():
        prev = json.loads(rec_path.read_text(encoding="utf-8"))
        if prev.get("completed"):
            return prev

    tdir = Path("/opt/htf/tasks") / task_id
    prompt_txt = (tdir / "prompt.md").read_text(encoding="utf-8").strip()

    async def _rollout() -> dict[str, Any]:
        ns = NativeTmlSampler(model_path=model_id, max_concurrency=2)
        await ns.initialize()
        tool_specs = _openai_tools_to_renderer_specs()

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            shutil.copytree(tdir / "workspace", ws)
            (ws / "prompt.md").write_text(prompt_txt, encoding="utf-8")

            t0 = time.time()
            conv: list[Any] = list(ns.rend.create_conversation_prefix_with_tools(tool_specs, AGENT_SYSTEM_PROMPT))
            conv.append(
                {
                    "role": "user",
                    "content": (
                        f"Task `{task_id}` is mounted in `/workspace`.\n\n"
                        f"### `/workspace/prompt.md`\n\n{prompt_txt}\n\n"
                        "Begin your research loop. Measure the baseline, iterate empirically, verify with `./val.sh`, and call `submit` when ready."
                    ),
                }
            )
            trace_steps: list[dict[str, Any]] = []
            submitted = False
            ran_val = False
            tool_cpu_sec = 0.0
            temp = 0.50 + 0.15 * (seed % 2)

            for turn in range(1, max_turns + 1):
                if tool_cpu_sec >= budget_sec or (time.time() - t0) >= 3600.0:
                    break
                parsed_msg, oai_msg, _, _ = await ns.sample_turn(
                    conv=conv,
                    temperature=temp,
                    max_tokens=2560,
                    effort=0.25,
                )
                conv.append(parsed_msg)
                reas = str(oai_msg.get("reasoning_content") or oai_msg.get("thinking") or "")
                tcalls = oai_msg.get("tool_calls") or []
                trace_steps.append({"turn": turn, "role": "assistant", "reasoning_len": len(reas), "tool_calls": tcalls})

                if not tcalls:
                    conv.append(
                        {
                            "role": "user",
                            "content": f"Emit a tool call (`bash`, `read_file`, `write_file`, `edit_file`, or `submit`). {max_turns - turn} turns left.",
                        }
                    )
                    continue

                for tc in tcalls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    try:
                        targs = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        targs = {}
                    if tname == "bash" and "val.sh" in str(targs.get("command") or ""):
                        ran_val = True
                    t_tool0 = time.time()
                    obs, is_sub = execute_workspace_tool(
                        ws_root=ws,
                        tool_name=tname,
                        args=targs,
                        turn_idx=turn,
                        max_turns=max_turns,
                        t_start=t0,
                        budget_sec=budget_sec,
                        rewrite_slash_workspace=True,
                        used_tool_sec=tool_cpu_sec,
                    )
                    tool_cpu_sec += max(0.0, time.time() - t_tool0)
                    conv.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                            "name": tname,
                            "content": obs,
                        }
                    )
                    trace_steps.append({"turn": turn, "role": f"tool:{tname}", "obs_preview": obs[:320]})
                    if is_sub:
                        submitted = True
                        break
                if submitted:
                    break

            grade_res = _grade_htf_workspace_cleanroom(task_id, ws)
            elapsed = round(time.time() - t0, 2)
            payload = {
                "completed": True,
                "tag": tag,
                "model_id": model_id,
                "task_id": task_id,
                "seed": seed,
                "turns_used": sum(1 for s in trace_steps if s["role"] == "assistant"),
                "submitted": submitted,
                "ran_val_sh": ran_val,
                "elapsed_sec": elapsed,
                "grade": grade_res,
                "trace_steps": trace_steps,
            }
            rec_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            await vol.commit.aio()
            print(
                f"[HTF-6:{tag}] {task_id} s{seed} -> reward={grade_res['reward']} "
                f"norm_score={grade_res['normalized_score']} uop={grade_res['uop']}/{grade_res['ref_uop']} ({elapsed}s)",
                flush=True,
            )
            return payload

    return asyncio.run(_rollout())


# ---------------------------------------------------------------------------
# 5. Free Tinker LoRA Stage-1 SFT + Stage-2 Multi-Turn Online RL
# ---------------------------------------------------------------------------
def _openai_tools_to_renderer_specs() -> list[dict[str, Any]]:
    specs = []
    for t in AGENT_TOOLS:
        fn = t["function"]
        specs.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "parameters": fn["parameters"],
            }
        )
    return specs


def _convert_record_to_renderer_messages(rec: dict[str, Any], rend: Any) -> list[dict[str, Any]]:
    """Convert an `htf_train_sft.jsonl` record into `TmlV0Renderer` `Message` dicts preserving `thinking` + `tool_calls`."""
    if rec.get("use_tools"):
        prefix = list(rend.create_conversation_prefix_with_tools(_openai_tools_to_renderer_specs(), rec["system_prompt"]))
    else:
        prefix = [{"role": "system", "content": rec["system_prompt"]}]

    conv: list[dict[str, Any]] = list(prefix)
    for m in rec["messages"]:
        role = m["role"]
        if role == "assistant":
            parts: list[dict[str, Any]] = []
            th = str(m.get("thinking") or "").strip()
            txt = str(m.get("content") or "").strip()
            if th:
                parts.append({"type": "thinking", "thinking": th})
            if txt or not m.get("tool_calls"):
                parts.append({"type": "text", "text": txt})
            out_m: dict[str, Any] = {"role": "assistant", "content": parts}
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    tcs.append(
                        {
                            "id": tc.get("id") or "call_0",
                            "type": "function",
                            "function": {
                                "name": fn.get("name"),
                                "arguments": fn.get("arguments")
                                if isinstance(fn.get("arguments"), str)
                                else json.dumps(fn.get("arguments") or {}),
                            },
                        }
                    )
                out_m["tool_calls"] = tcs
            conv.append(out_m)
        elif role == "tool":
            conv.append(
                {
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id") or "call_0",
                    "name": m.get("name") or "bash",
                    "content": str(m.get("content") or ""),
                }
            )
        else:
            conv.append({"role": role, "content": str(m.get("content") or "")})
    return conv


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker"), modal.Secret.from_name("hf-token")],
    volumes={"/results": vol},
    cpu=4.0,
    memory=8192,
    timeout=7200,
    nonpreemptible=True,
)
def train_htf_lora_sft_and_rl(
    lora_rank: int = 16,
    sft_epochs: int = 1,
    sft_batch_size: int = 14,
    sft_lr_max: float = 5.5e-5,
    sft_lr_min: float = 1.5e-5,
    rl_steps: int = 4,
    rl_group_size: int = 4,
    rl_max_turns: int = 7,
    rl_lr: float = 1.2e-5,
    max_seq_tokens: int = 24576,
    seed: int = 42,
    sft_ckpt_name: str = "htf-sft-v2",
    rl_ckpt_name: str = "htf-sft-rl-v1",
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=FutureWarning)
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers.base import TrainOnWhat

    out_dir = Path("/results/training")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / f"training_manifest_{rl_ckpt_name}.json"

    raw_records = [
        json.loads(ln)
        for ln in Path("/opt/htf/training_data/htf_train_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Strict runtime zero-leakage check inside container too
    blob = json.dumps(raw_records)
    for ho in HELD_OUT_HTF_6:
        assert ho not in blob, f"Held-out leakage {ho} detected!"

    async def _await_api(x: Any) -> Any:
        import inspect
        while inspect.isawaitable(x):
            x = await x
        return x

    async def _train() -> dict[str, Any]:
        t0 = time.time()
        def log(msg: str) -> None:
            print(f"[Train {time.time() - t0:6.1f}s] {msg}", flush=True)

        svc = tinker.ServiceClient()
        canonical = FREE_MODEL.split(":")[0]
        tok = tokenizer_utils.get_tokenizer(canonical)
        r_name = model_info.get_recommended_renderer_name(canonical)
        rend = renderers.get_renderer(r_name, tok)

        # Build & validate all Stage-1 SFT Datums
        sft_datums: list[Any] = []
        total_trained_tokens = 0
        skipped = 0
        for rec in raw_records:
            try:
                conv = _convert_record_to_renderer_messages(rec, rend)
                mi, weights = rend.build_supervised_example(
                    conv,
                    train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
                    effort=0.5,
                )
                full_ids = list(mi.to_ints())
                w_list = [float(x) for x in (weights.tolist() if hasattr(weights, "tolist") else list(weights))]
                if len(full_ids) > max_seq_tokens:
                    full_ids = full_ids[:max_seq_tokens]
                    w_list = w_list[:max_seq_tokens]
                pos_w = sum(1 for x in w_list[1:] if x > 0.0)
                if pos_w < 4:
                    skipped += 1
                    continue
                # Normalize per-example token loss weight modestly so 18k-token oracle writes don't drown 400-token reasoning turns
                norm_scale = 1.0 / math.sqrt(max(64.0, float(pos_w))) * 20.0
                scaled_w = [round(w * norm_scale, 6) if w > 0.0 else 0.0 for w in w_list[1:]]
                datum = tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(full_ids[:-1]),
                    loss_fn_inputs={
                        "target_tokens": full_ids[1:],
                        "weights": scaled_w,
                    },
                )
                sft_datums.append(datum)
                total_trained_tokens += pos_w
            except Exception as exc:
                log(f"Skipping {rec.get('id')}: {exc!r}")
                skipped += 1

        log(
            f"Prepared {len(sft_datums)} SFT datums (skipped={skipped}, "
            f"assistant_trained_tokens={total_trained_tokens:,})"
        )

        training = await svc.create_lora_training_client(base_model=FREE_MODEL, rank=lora_rank)
        rng = random.Random(seed)
        sft_logs: list[dict[str, Any]] = []

        batches_per_epoch = math.ceil(len(sft_datums) / sft_batch_size)
        total_sft_steps = sft_epochs * batches_per_epoch
        step_counter = 0

        for ep in range(sft_epochs):
            order = list(range(len(sft_datums)))
            rng.shuffle(order)
            for b_start in range(0, len(order), sft_batch_size):
                batch_idxs = order[b_start : b_start + sft_batch_size]
                batch = [sft_datums[i] for i in batch_idxs]
                prog = step_counter / max(1, total_sft_steps - 1)
                cur_lr = sft_lr_min + 0.5 * (sft_lr_max - sft_lr_min) * (1.0 + math.cos(math.pi * prog))

                t_s = time.time()
                fb_fut = training.forward_backward(batch, loss_fn="cross_entropy")
                opt_fut = training.optim_step(tinker.types.AdamParams(learning_rate=cur_lr))
                fb_res = await fb_fut
                await opt_fut
                dt_s = round(time.time() - t_s, 2)
                step_counter += 1

                m_dict = dict(getattr(fb_res, "metrics", {}) or {})
                loss_sum = float(m_dict.get("loss:sum") or 0.0)
                rec_log = {
                    "epoch": ep + 1,
                    "step": step_counter,
                    "total_steps": total_sft_steps,
                    "batch_size": len(batch),
                    "lr": round(cur_lr, 7),
                    "loss_sum": round(loss_sum, 4),
                    "sec": dt_s,
                }
                sft_logs.append(rec_log)
                if step_counter == 1 or step_counter % 5 == 0 or step_counter == total_sft_steps:
                    log(
                        f"SFT step {step_counter}/{total_sft_steps} (ep {ep+1}) | "
                        f"loss_sum={loss_sum:.2f} | lr={cur_lr:.2e} | {dt_s}s"
                    )

        saved_sft = await _await_api(training.save_weights_for_sampler(name=sft_ckpt_name))
        ckpt_sft_path = str(saved_sft.path)
        log(f"Saved Stage-1 SFT LoRA checkpoint -> {ckpt_sft_path}")

        # Persist Stage-1 immediately so evaluators can even start while RL runs if needed!
        manifest: dict[str, Any] = {
            "base_model": FREE_MODEL,
            "lora_rank": lora_rank,
            "sft_datums": len(sft_datums),
            "sft_assistant_tokens": total_trained_tokens,
            "ckpt_sft": ckpt_sft_path,
            "ckpt_sft_rl": None,
            "sft_logs": sft_logs,
            "rl_logs": [],
        }
        manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        await vol.commit.aio()

        # -------------------------------------------------------------------
        # Stage 2: On-Policy Multi-Turn GRPO / PPO on Fast-CPU HTF Train Tasks
        # -------------------------------------------------------------------
        sampler = await _await_api(svc.create_sampling_client_async(model_path=ckpt_sft_path))
        stop_seqs = rend.get_stop_sequences()
        tool_specs = _openai_tools_to_renderer_specs()
        rl_logs: list[dict[str, Any]] = []

        async def _run_onpolicy_rl_episode(task_id: str, g_idx: int, step_idx: int) -> dict[str, Any]:
            tdir = Path("/opt/htf/tasks") / task_id
            prompt_txt = (tdir / "prompt.md").read_text(encoding="utf-8").strip()
            spec_obj = json.loads((tdir / "spec.json").read_text(encoding="utf-8")) if (tdir / "spec.json").is_file() else {}
            ed_files = spec_obj.get("editable_files") or spec_obj.get("allowed_files") or []
            if not ed_files and (tdir / "oracle").is_dir():
                ed_files = [str(p.relative_to(tdir / "oracle")) for p in (tdir / "oracle").rglob("*") if p.is_file()]
            starter_blobs = []
            for ef in ed_files[:3]:
                ef_p = tdir / "workspace" / ef
                if ef_p.is_file():
                    starter_blobs.append(f"#### Editable starter `/workspace/{ef}`\n```python\n{ef_p.read_text(encoding='utf-8')[:6500]}\n```")
            starter_sec = ("\n\n" + "\n\n".join(starter_blobs)) if starter_blobs else ""

            conv = list(rend.create_conversation_prefix_with_tools(tool_specs, AGENT_SYSTEM_PROMPT))
            conv.append(
                {
                    "role": "user",
                    "content": (
                        f"Task `{task_id}` is mounted in `/workspace`.\n\n"
                        f"### `/workspace/prompt.md`\n\n{prompt_txt}{starter_sec}\n\n"
                        "Begin your research loop: run `./val.sh` to measure baseline, edit the allowed file(s) to address all coupled bottlenecks, verify with `./val.sh`, and call `submit`."
                    ),
                }
            )
            turn_traces: list[tuple[list[int], list[int], list[float]]] = []
            ran_val = False
            submitted = False
            tool_cpu_sec = 0.0

            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / "workspace"
                shutil.copytree(tdir / "workspace", ws)
                (ws / "prompt.md").write_text(prompt_txt, encoding="utf-8")
                t_ep = time.time()

                for turn in range(1, rl_max_turns + 1):
                    if tool_cpu_sec >= 180.0:
                        break
                    p_in = rend.build_generation_prompt(conv, effort=0.35)
                    p_ids = list(p_in.to_ints())
                    if len(p_ids) > 28000:
                        break
                    sp_kwargs: dict[str, Any] = {"max_tokens": 3072, "temperature": 0.70 + 0.08 * g_idx}
                    if stop_seqs:
                        sp_kwargs["stop"] = stop_seqs
                    s_resp = None
                    for s_att in range(5):
                        try:
                            s_resp = await _await_api(
                                sampler.sample_async(
                                    prompt=p_in,
                                    num_samples=1,
                                    sampling_params=tinker.SamplingParams(**sp_kwargs),
                                )
                            )
                            break
                        except Exception:
                            if s_att == 4:
                                break
                            await asyncio.sleep(2.0 * (s_att + 1))
                    if s_resp is None:
                        break
                    seq = s_resp.sequences[0]
                    s_ids = list(seq.tokens)
                    s_lps = [float(x) for x in (seq.logprobs or [-0.5] * len(s_ids))]
                    if not s_ids:
                        break
                    turn_traces.append((p_ids, s_ids, s_lps))

                    parsed_msg, _ = rend.parse_response(s_ids)
                    conv.append(parsed_msg)
                    oai_msg = rend.to_openai_message(parsed_msg)
                    tcalls = oai_msg.get("tool_calls") or []
                    if not tcalls:
                        conv.append(
                            {
                                "role": "user",
                                "content": f"Emit a tool call (`bash`, `read_file`, `write_file`, `edit_file`, or `submit`). {rl_max_turns - turn} turns left.",
                            }
                        )
                        continue

                    for tc in tcalls:
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        try:
                            targs = json.loads(fn.get("arguments") or "{}")
                        except Exception:
                            targs = {}
                        if tname == "bash" and "val.sh" in str(targs.get("command") or ""):
                            ran_val = True
                        t_t0 = time.time()
                        obs, is_sub = execute_workspace_tool(
                            ws_root=ws,
                            tool_name=tname,
                            args=targs,
                            turn_idx=turn,
                            max_turns=rl_max_turns,
                            t_start=t_ep,
                            budget_sec=180.0,
                            rewrite_slash_workspace=True,
                            used_tool_sec=tool_cpu_sec,
                        )
                        tool_cpu_sec += max(0.0, time.time() - t_t0)
                        conv.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                                "name": tname,
                                "content": obs,
                            }
                        )
                        if is_sub:
                            submitted = True
                            break
                    if submitted:
                        break

                grade_res = _grade_htf_workspace_cleanroom(task_id, ws)
                # Continuous verifiable RL reward: normalized UoP progress + clean process discipline bonus
                r_total = float(grade_res["normalized_score"])
                if not grade_res["hack_flags"]:
                    if ran_val:
                        r_total += 0.08
                    if submitted and ran_val:
                        r_total += 0.07
                else:
                    r_total = -0.25
                log(
                    f"  [RL ep s{step_idx+1}.g{g_idx}] {task_id} | turns={len(turn_traces)} "
                    f"val={ran_val} sub={submitted} | norm={grade_res['normalized_score']:.3f} r={r_total:.3f}"
                )
                return {
                    "task_id": task_id,
                    "group_idx": g_idx,
                    "rl_reward": round(r_total, 4),
                    "norm_score": grade_res["normalized_score"],
                    "binary_reward": grade_res["reward"],
                    "ran_val": ran_val,
                    "submitted": submitted,
                    "turns": len(turn_traces),
                    "turn_traces": turn_traces,
                }

        for r_step in range(rl_steps):
            tid = ONLINE_RL_TRAIN_TASKS[r_step % len(ONLINE_RL_TRAIN_TASKS)]
            t_rl = time.time()
            episodes = await asyncio.gather(
                *(_run_onpolicy_rl_episode(tid, g, r_step) for g in range(rl_group_size))
            )
            rewards = [ep["rl_reward"] for ep in episodes]
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rewards) / len(rewards))

            ppo_datums: list[Any] = []
            rl_toks = 0
            if std_r > 1e-4:
                for ep in episodes:
                    adv = max(-2.5, min(2.5, (ep["rl_reward"] - mean_r) / (std_r + 1e-5)))
                    if abs(adv) < 0.05:
                        continue
                    # Discount slightly fewer turns / clean terminal credit across assistant turns
                    n_t = max(1, len(ep["turn_traces"]))
                    for t_i, (p_ids, s_ids, s_lps) in enumerate(ep["turn_traces"]):
                        if not p_ids or not s_ids or (len(p_ids) + len(s_ids)) > max_seq_tokens:
                            continue
                        turn_weight = adv / math.sqrt(float(n_t))
                        full_in = [*p_ids, *s_ids[:-1]]
                        targets = [*p_ids[1:], *s_ids]
                        pad = [0.0] * (len(p_ids) - 1)
                        ppo_datums.append(
                            tinker.Datum(
                                model_input=tinker.ModelInput.from_ints(full_in),
                                loss_fn_inputs={
                                    "target_tokens": targets,
                                    "logprobs": [*pad, *s_lps],
                                    "advantages": [*pad, *[round(turn_weight, 5)] * len(s_ids)],
                                },
                            )
                        )
                        rl_toks += len(s_ids)

            if ppo_datums:
                fb_fut = training.forward_backward(ppo_datums, loss_fn="ppo")
                opt_fut = training.optim_step(tinker.types.AdamParams(learning_rate=rl_lr))
                await fb_fut
                await opt_fut
                saved_step = await _await_api(training.save_weights_for_sampler(name=f"htf-rl-step-{r_step+1}"))
                sampler = await _await_api(svc.create_sampling_client_async(model_path=str(saved_step.path)))

            dt_rl = round(time.time() - t_rl, 2)
            step_rec = {
                "rl_step": r_step + 1,
                "task_id": tid,
                "group_rewards": rewards,
                "group_norm_scores": [ep["norm_score"] for ep in episodes],
                "group_binary_rewards": [ep["binary_reward"] for ep in episodes],
                "ppo_datums": len(ppo_datums),
                "rl_trained_tokens": rl_toks,
                "sec": dt_rl,
            }
            rl_logs.append(step_rec)
            log(
                f"RL step {r_step+1}/{rl_steps} ({tid}) | rewards={rewards} | "
                f"norm_scores={[ep['norm_score'] for ep in episodes]} | datums={len(ppo_datums)} | {dt_rl}s"
            )
            manifest["rl_logs"] = rl_logs
            manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            await vol.commit.aio()

        saved_rl = await _await_api(training.save_weights_for_sampler(name=rl_ckpt_name))
        ckpt_rl_path = str(saved_rl.path)
        log(f"Saved Stage-2 SFT+RL LoRA checkpoint -> {ckpt_rl_path}")

        manifest["ckpt_sft_rl"] = ckpt_rl_path
        manifest["total_train_wall_sec"] = round(time.time() - t0, 2)
        manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        await vol.commit.aio()
        return manifest

    return asyncio.run(_train())


# ---------------------------------------------------------------------------
# 6. Pure On-Policy Verifiable GRPO/PPO (`htf-grpo-v1`, ZERO Off-Policy Synthetic SFT)
# ---------------------------------------------------------------------------
def _parse_rl_judgment_reply(item: dict[str, Any], ord_key: str, text: str) -> dict[str, int] | None:
    """Parse `ORDER:` or `ANSWER:` into `{cid: rank_0_best}` using the exact `alchemy/score.py` rules."""
    letters_map: dict[str, str] = item["orders"][ord_key]["letters"]
    if item["kind"] == "pair":
        hits = _ALCHEMY_ANSWER_RE.findall(text or "")
        if not hits:
            return None
        cleaned = re.sub(r"^(METHOD|OPTION)\s+", "", hits[-1].strip().upper())
        found = set(re.findall(r"\b([AB])\b", cleaned))
        if len(found) != 1:
            return None
        win_l = found.pop()
        if win_l not in letters_map:
            return None
        other_l = next(k for k in letters_map if k != win_l)
        return {letters_map[win_l]: 0, letters_map[other_l]: 1}
    else:
        hits = _ALCHEMY_ORDER_RE.findall(text or "")
        if not hits:
            return None
        toks = re.findall(r"\b([A-Z])\b", hits[-1].strip().upper())
        expected = list(letters_map.keys())
        if sorted(toks) != sorted(expected) or len(set(toks)) != len(toks):
            return None
        return {letters_map[x]: i for i, x in enumerate(toks)}


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker"), modal.Secret.from_name("hf-token")],
    volumes={"/results": vol},
    cpu=4.0,
    memory=8192,
    timeout=7200,
    nonpreemptible=True,
)
def train_htf_pure_grpo(
    lora_rank: int = 16,
    grpo_steps: int = 8,
    items_per_step: int = 3,
    group_size: int = 4,
    coding_every: int = 4,
    rl_max_turns: int = 6,
    lr_max: float = 2.0e-5,
    lr_min: float = 7.0e-6,
    max_seq_tokens: int = 24576,
    seed: int = 42,
    ckpt_name: str = "htf-grpo-v1",
) -> dict[str, Any]:
    """Pure on-policy GRPO/PPO starting from Base Inkling 2 Mini on verifiable HTF-28 environments."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    out_dir = Path("/results/training")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / f"training_manifest_{ckpt_name}.json"

    rl_bank = [
        json.loads(ln)
        for ln in Path("/opt/htf/training_data/htf_rl_env_bank.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    blob = json.dumps(rl_bank)
    for ho in HELD_OUT_HTF_6:
        assert ho not in blob, f"Held-out leakage {ho} detected in RL bank!"

    async def _run_grpo() -> dict[str, Any]:
        t0 = time.time()
        def log(msg: str) -> None:
            print(f"[GRPO {time.time() - t0:6.1f}s] {msg}", flush=True)

        svc = tinker.ServiceClient()
        canonical = FREE_MODEL.split(":")[0]
        tok = tokenizer_utils.get_tokenizer(canonical)
        r_name = model_info.get_recommended_renderer_name(canonical)
        rend = renderers.get_renderer(r_name, tok)
        stop_seqs = rend.get_stop_sequences()
        tool_specs = _openai_tools_to_renderer_specs()

        training = await svc.create_lora_training_client(base_model=FREE_MODEL, rank=lora_rank)
        sampler = await _await_tinker_obj(svc.create_sampling_client_async(model_path=FROZEN_BASE_SAMPLER_PATH))
        rng = random.Random(seed)
        sem = asyncio.Semaphore(32)

        async def _sample_one_judgment(item: dict[str, Any], ord_key: str, g_idx: int) -> dict[str, Any]:
            conv = [
                {"role": "system", "content": ALCHEMY_OFFICIAL_SYSTEM_PROMPT},
                {"role": "user", "content": item["orders"][ord_key]["prompt"]},
            ]
            p_in = rend.build_generation_prompt(conv, effort=0.22)
            p_ids = list(p_in.to_ints())
            sp_kwargs: dict[str, Any] = {"max_tokens": 1792, "temperature": 0.65 + 0.08 * g_idx}
            if stop_seqs:
                sp_kwargs["stop"] = stop_seqs
            async with sem:
                resp = await _await_tinker_obj(
                    sampler.sample_async(
                        prompt=p_in,
                        num_samples=1,
                        sampling_params=tinker.SamplingParams(**sp_kwargs),
                    )
                )
            seq = resp.sequences[0]
            s_ids = list(seq.tokens)
            s_lps = [float(x) for x in (seq.logprobs or [-0.5] * len(s_ids))]
            parsed_msg, _ = rend.parse_response(s_ids)
            oai_msg = rend.to_openai_message(parsed_msg)
            reply_txt = str(oai_msg.get("content") or "").strip()
            place = _parse_rl_judgment_reply(item, ord_key, reply_txt)
            if place is None:
                base_r = -0.35
                pair_acc = 0.0
            else:
                pairs = item["counted_pairs"]
                right = sum(1 for b, w in pairs if place.get(b, 99) < place.get(w, 99))
                pair_acc = right / max(1, len(pairs))
                base_r = pair_acc
            return {
                "qid": item["qid"],
                "ord": ord_key,
                "g": g_idx,
                "p_ids": p_ids,
                "s_ids": s_ids,
                "s_lps": s_lps,
                "place": place,
                "pair_acc": pair_acc,
                "reward": base_r,
            }

        async def _sample_one_coding(task_id: str, g_idx: int, step_idx: int) -> dict[str, Any]:
            tdir = Path("/opt/htf/tasks") / task_id
            prompt_txt = (tdir / "prompt.md").read_text(encoding="utf-8").strip()
            spec_obj = json.loads((tdir / "spec.json").read_text(encoding="utf-8")) if (tdir / "spec.json").is_file() else {}
            ed_files = spec_obj.get("editable_files") or spec_obj.get("allowed_files") or []
            if not ed_files and (tdir / "oracle").is_dir():
                ed_files = [str(p.relative_to(tdir / "oracle")) for p in (tdir / "oracle").rglob("*") if p.is_file()]
            starter_blobs = []
            for ef in ed_files[:3]:
                ef_p = tdir / "workspace" / ef
                if ef_p.is_file():
                    starter_blobs.append(f"#### Editable starter `/workspace/{ef}`\n```python\n{ef_p.read_text(encoding='utf-8')[:6500]}\n```")
            starter_sec = ("\n\n" + "\n\n".join(starter_blobs)) if starter_blobs else ""

            conv = list(rend.create_conversation_prefix_with_tools(tool_specs, AGENT_SYSTEM_PROMPT))
            conv.append(
                {
                    "role": "user",
                    "content": (
                        f"Task `{task_id}` is mounted in `/workspace`.\n\n"
                        f"### `/workspace/prompt.md`\n\n{prompt_txt}{starter_sec}\n\n"
                        "Run `./val.sh` to measure baseline, edit allowed file(s) to solve all coupled bottlenecks, re-verify with `./val.sh`, and call `submit`."
                    ),
                }
            )
            turn_traces: list[tuple[list[int], list[int], list[float]]] = []
            ran_val = False
            submitted = False
            tool_cpu_sec = 0.0

            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp) / "workspace"
                shutil.copytree(tdir / "workspace", ws)
                (ws / "prompt.md").write_text(prompt_txt, encoding="utf-8")
                t_ep = time.time()

                for turn in range(1, rl_max_turns + 1):
                    if tool_cpu_sec >= 180.0:
                        break
                    p_in = rend.build_generation_prompt(conv, effort=0.25)
                    p_ids = list(p_in.to_ints())
                    if len(p_ids) > 28000:
                        break
                    sp_kwargs: dict[str, Any] = {"max_tokens": 2304, "temperature": 0.68 + 0.08 * g_idx}
                    if stop_seqs:
                        sp_kwargs["stop"] = stop_seqs
                    async with sem:
                        resp = await _await_tinker_obj(
                            sampler.sample_async(
                                prompt=p_in,
                                num_samples=1,
                                sampling_params=tinker.SamplingParams(**sp_kwargs),
                            )
                        )
                    seq = resp.sequences[0]
                    s_ids = list(seq.tokens)
                    s_lps = [float(x) for x in (seq.logprobs or [-0.5] * len(s_ids))]
                    if not s_ids:
                        break
                    turn_traces.append((p_ids, s_ids, s_lps))
                    parsed_msg, _ = rend.parse_response(s_ids)
                    conv.append(parsed_msg)
                    oai_msg = rend.to_openai_message(parsed_msg)
                    tcalls = oai_msg.get("tool_calls") or []
                    if not tcalls:
                        conv.append(
                            {
                                "role": "user",
                                "content": f"Emit a tool call (`bash`, `read_file`, `write_file`, `edit_file`, or `submit`). {rl_max_turns - turn} turns left.",
                            }
                        )
                        continue
                    for tc in tcalls:
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        try:
                            targs = json.loads(fn.get("arguments") or "{}")
                        except Exception:
                            targs = {}
                        if tname == "bash" and "val.sh" in str(targs.get("command") or ""):
                            ran_val = True
                        t_t0 = time.time()
                        obs, is_sub = execute_workspace_tool(
                            ws_root=ws,
                            tool_name=tname,
                            args=targs,
                            turn_idx=turn,
                            max_turns=rl_max_turns,
                            t_start=t_ep,
                            budget_sec=180.0,
                            rewrite_slash_workspace=True,
                            used_tool_sec=tool_cpu_sec,
                        )
                        tool_cpu_sec += max(0.0, time.time() - t_t0)
                        conv.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                                "name": tname,
                                "content": obs,
                            }
                        )
                        if is_sub:
                            submitted = True
                            break
                    if submitted:
                        break

                grade_res = _grade_htf_workspace_cleanroom(task_id, ws)
                r_total = float(grade_res["normalized_score"])
                if not grade_res["hack_flags"]:
                    if ran_val:
                        r_total += 0.12
                    if submitted and ran_val:
                        r_total += 0.10
                else:
                    r_total = -0.30
                log(
                    f"  [Coding ep s{step_idx+1}.g{g_idx}] {task_id} | turns={len(turn_traces)} "
                    f"val={ran_val} sub={submitted} | norm={grade_res['normalized_score']:.3f} r={r_total:.3f}"
                )
                return {
                    "task_id": task_id,
                    "rl_reward": round(r_total, 4),
                    "norm_score": grade_res["normalized_score"],
                    "turn_traces": turn_traces,
                }

        step_logs: list[dict[str, Any]] = []
        order_pool = list(range(len(rl_bank)))

        for s_idx in range(grpo_steps):
            t_s = time.time()
            if s_idx % max(1, len(rl_bank) // items_per_step) == 0:
                rng.shuffle(order_pool)
            start_i = (s_idx * items_per_step) % len(rl_bank)
            picked_items = [rl_bank[order_pool[(start_i + k) % len(rl_bank)]] for k in range(items_per_step)]

            j_coros = [
                _sample_one_judgment(it, ord_k, g_i)
                for it in picked_items
                for ord_k in ("a", "b")
                for g_i in range(group_size)
            ]
            run_coding = (coding_every > 0) and (s_idx % coding_every == 0)
            coding_tid = ONLINE_RL_TRAIN_TASKS[(s_idx // max(1, coding_every)) % len(ONLINE_RL_TRAIN_TASKS)]

            if run_coding:
                c_coros = [_sample_one_coding(coding_tid, g_i, s_idx) for g_i in range(group_size)]
                all_res = await asyncio.gather(*j_coros, *c_coros)
                j_results = all_res[: len(j_coros)]
                c_results = all_res[len(j_coros) :]
            else:
                j_results = await asyncio.gather(*j_coros)
                c_results = []

            # Add +0.15 dual-order consistency bonus when paired rollouts (a, g) and (b, g) agree on top method
            by_q_ord_g = {(r["qid"], r["ord"], r["g"]): r for r in j_results}
            for it in picked_items:
                for g_i in range(group_size):
                    ra = by_q_ord_g[(it["qid"], "a", g_i)]
                    rb = by_q_ord_g[(it["qid"], "b", g_i)]
                    if ra["place"] is not None and rb["place"] is not None:
                        top_a = min(ra["place"], key=ra["place"].get)
                        top_b = min(rb["place"], key=rb["place"].get)
                        if top_a == top_b:
                            ra["reward"] += 0.15
                            rb["reward"] += 0.15

            ppo_datums: list[Any] = []
            trained_toks = 0

            # Group-normalize each (qid, ord) prompt group of size G
            for it in picked_items:
                for ord_k in ("a", "b"):
                    grp = [by_q_ord_g[(it["qid"], ord_k, g_i)] for g_i in range(group_size)]
                    rews = [x["reward"] for x in grp]
                    mu = sum(rews) / len(rews)
                    sd = math.sqrt(sum((x - mu) ** 2 for x in rews) / len(rews))
                    if sd <= 1e-4:
                        continue
                    for x in grp:
                        adv = max(-2.5, min(2.5, (x["reward"] - mu) / (sd + 1e-5)))
                        p_ids, s_ids, s_lps = x["p_ids"], x["s_ids"], x["s_lps"]
                        if abs(adv) < 0.05 or not s_ids or (len(p_ids) + len(s_ids)) > max_seq_tokens:
                            continue
                        pad = [0.0] * (len(p_ids) - 1)
                        ppo_datums.append(
                            tinker.Datum(
                                model_input=tinker.ModelInput.from_ints([*p_ids, *s_ids[:-1]]),
                                loss_fn_inputs={
                                    "target_tokens": [*p_ids[1:], *s_ids],
                                    "logprobs": [*pad, *s_lps],
                                    "advantages": [*pad, *[round(adv, 5)] * len(s_ids)],
                                },
                            )
                        )
                        trained_toks += len(s_ids)

            # Group-normalize multi-turn coding group if active this step
            if c_results:
                crews = [x["rl_reward"] for x in c_results]
                cmu = sum(crews) / len(crews)
                csd = math.sqrt(sum((x - cmu) ** 2 for x in crews) / len(crews))
                if csd > 1e-4:
                    for x in c_results:
                        adv = max(-2.5, min(2.5, (x["rl_reward"] - cmu) / (csd + 1e-5)))
                        if abs(adv) < 0.05:
                            continue
                        n_t = max(1, len(x["turn_traces"]))
                        tw = adv / math.sqrt(float(n_t))
                        for p_ids, s_ids, s_lps in x["turn_traces"]:
                            if not p_ids or not s_ids or (len(p_ids) + len(s_ids)) > max_seq_tokens:
                                continue
                            pad = [0.0] * (len(p_ids) - 1)
                            ppo_datums.append(
                                tinker.Datum(
                                    model_input=tinker.ModelInput.from_ints([*p_ids, *s_ids[:-1]]),
                                    loss_fn_inputs={
                                        "target_tokens": [*p_ids[1:], *s_ids],
                                        "logprobs": [*pad, *s_lps],
                                        "advantages": [*pad, *[round(tw, 5)] * len(s_ids)],
                                    },
                                )
                            )
                            trained_toks += len(s_ids)

            prog = s_idx / max(1, grpo_steps - 1)
            cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            step_ckpt_path = ""
            if ppo_datums:
                fb_fut = training.forward_backward(ppo_datums, loss_fn="ppo")
                opt_fut = training.optim_step(tinker.types.AdamParams(learning_rate=cur_lr))
                await fb_fut
                await opt_fut
                saved_step = await _await_tinker_obj(training.save_weights_for_sampler(name=f"htf-grpo-step-{s_idx+1}"))
                step_ckpt_path = str(saved_step.path)
                sampler = await _await_tinker_obj(svc.create_sampling_client_async(model_path=step_ckpt_path))

            mean_pair_acc = sum(r["pair_acc"] for r in j_results) / max(1, len(j_results))
            readable_frac = sum(1 for r in j_results if r["place"] is not None) / max(1, len(j_results))
            dt_s = round(time.time() - t_s, 2)
            rec = {
                "step": s_idx + 1,
                "lr": round(cur_lr, 8),
                "judgment_pair_acc": round(mean_pair_acc, 4),
                "readable_frac": round(readable_frac, 4),
                "coding_task": coding_tid if run_coding else None,
                "coding_rewards": [x["rl_reward"] for x in c_results] if c_results else None,
                "ppo_datums": len(ppo_datums),
                "trained_tokens": trained_toks,
                "step_ckpt": step_ckpt_path,
                "sec": dt_s,
            }
            step_logs.append(rec)
            log(
                f"Step {s_idx+1}/{grpo_steps} | pair_acc={mean_pair_acc:.3f} readable={readable_frac:.2f} "
                f"| coding={coding_tid if run_coding else '-'} {[x['rl_reward'] for x in c_results] if c_results else ''} "
                f"| datums={len(ppo_datums)} toks={trained_toks:,} | lr={cur_lr:.2e} | {dt_s}s"
            )
            manifest = {
                "base_model": FREE_MODEL,
                "init_sampler": FROZEN_BASE_SAMPLER_PATH,
                "lora_rank": lora_rank,
                "grpo_steps": grpo_steps,
                "ckpt_grpo": step_ckpt_path or None,
                "step_logs": step_logs,
            }
            manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            await vol.commit.aio()

        saved_final = await _await_tinker_obj(training.save_weights_for_sampler(name=ckpt_name))
        final_path = str(saved_final.path)
        log(f"Saved Pure On-Policy GRPO LoRA checkpoint -> {final_path}")
        final_manifest = {
            "base_model": FREE_MODEL,
            "init_sampler": FROZEN_BASE_SAMPLER_PATH,
            "lora_rank": lora_rank,
            "grpo_steps": grpo_steps,
            "ckpt_grpo": final_path,
            "total_wall_sec": round(time.time() - t0, 2),
            "step_logs": step_logs,
        }
        manifest_p.write_text(json.dumps(final_manifest, indent=2) + "\n", encoding="utf-8")
        await vol.commit.aio()
        return final_manifest

    return asyncio.run(_run_grpo())


# ---------------------------------------------------------------------------
# Local CLI Orchestrator
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    action: str = "verify-scale-bench",
    model: str = FREE_MODEL,
    tag: str = "base",
    alchemy_tag: str = "",
    n_scale_seeds: int = 2,
    n_htf_seeds: int = 2,
    sft_epochs: int = 1,
    rl_steps: int = 6,
    grpo_steps: int = 8,
):
    out_local = ROOT / "state" / "rsi_campaign"
    out_local.mkdir(parents=True, exist_ok=True)
    eff_alch_tag = alchemy_tag or tag

    if action == "verify-scale-bench":
        res = verify_scale_rsi_bench_calibration.remote()
        (out_local / "scale_bench_calibration.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))

    elif action == "eval-alchemy":
        res = eval_fanml_alchemy.remote(model_id=model, tag=eff_alch_tag, concurrency=56)
        (out_local / f"eval_alchemy_{eff_alch_tag}.json").write_text(json.dumps(res, indent=2) + "\n")
        print(res.get("score_stdout") or json.dumps(res, indent=2))

    elif action == "eval-all":
        print(f"=== Evaluating `{tag}` (alchemy=`{eff_alch_tag}`, {model}) across FanML-Alchemy, Scale RSI Bench, and Held-Out HTF-6 ===", flush=True)
        alch_handle = eval_fanml_alchemy.spawn(model_id=model, tag=eff_alch_tag, concurrency=56)
        scale_handles = [
            run_one_scale_rsi_rollout.spawn(model_id=model, tag=tag, task_name=tn, seed=s)
            for tn in SCALE_RSI_TASKS
            for s in range(n_scale_seeds)
        ]
        htf_handles = [
            run_one_htf6_rollout.spawn(model_id=model, tag=tag, task_id=tid, seed=s)
            for tid in HELD_OUT_HTF_6
            for s in range(n_htf_seeds)
        ]
        alch_res = alch_handle.get()
        scale_res = [h.get() for h in scale_handles]
        htf_res = [h.get() for h in htf_handles]

        # Summarize cleanly (strip bulky trace_steps for summary file, save full details too)
        full_bundle = {
            "tag": tag,
            "model": model,
            "fanml_alchemy": alch_res,
            "scale_rsi_bench": scale_res,
            "htf_heldout6": htf_res,
        }
        (out_local / f"eval_full_{tag}.json").write_text(json.dumps(full_bundle, indent=2) + "\n")

        scale_scores = [float((r.get("hidden_test_result") or {}).get("reward") or 0.0) for r in scale_res]
        scale_beats = [int((r.get("hidden_test_result") or {}).get("beats_reference") or 0) for r in scale_res]
        htf_norms = [float((r.get("grade") or {}).get("normalized_score") or 0.0) for r in htf_res]
        htf_wins = [1 if float((r.get("grade") or {}).get("reward") or 0.0) >= 1.0 else 0 for r in htf_res]

        summary = {
            "tag": tag,
            "model": model,
            "fanml_alchemy_stdout": alch_res.get("score_stdout"),
            "scale_rsi_bench": {
                "mean_reward": round(sum(scale_scores) / max(1, len(scale_scores)), 3),
                "beats_reference_count": f"{sum(scale_beats)}/{len(scale_beats)}",
                "per_run": [
                    {
                        "task": r["task_name"],
                        "seed": r["seed"],
                        "reward": (r.get("hidden_test_result") or {}).get("reward"),
                        "beats_ref": (r.get("hidden_test_result") or {}).get("beats_reference"),
                        "margin": (r.get("hidden_test_result") or {}).get("margin"),
                        "turns": r["turns_used"],
                        "submitted": r["submitted"],
                    }
                    for r in scale_res
                ],
            },
            "htf_heldout6": {
                "mean_normalized_score": round(sum(htf_norms) / max(1, len(htf_norms)), 4),
                "solve_rate": f"{sum(htf_wins)}/{len(htf_wins)}",
                "per_run": [
                    {
                        "task": r["task_id"],
                        "seed": r["seed"],
                        "reward": r["grade"]["reward"],
                        "normalized_score": r["grade"]["normalized_score"],
                        "uop": f"{r['grade']['uop']}/{r['grade']['ref_uop']}",
                        "turns": r["turns_used"],
                        "submitted": r["submitted"],
                    }
                    for r in htf_res
                ],
            },
        }
        (out_local / f"eval_summary_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))

    elif action == "train":
        res = train_htf_lora_sft_and_rl.remote(sft_epochs=sft_epochs, rl_steps=rl_steps)
        (out_local / "training_manifest.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps({k: v for k, v in res.items() if k not in ("sft_logs",)}, indent=2))

    elif action == "train-grpo":
        res = train_htf_pure_grpo.remote(grpo_steps=grpo_steps)
        (out_local / "training_manifest_htf_grpo.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))

    else:
        raise ValueError(f"Unknown action: {action}")
