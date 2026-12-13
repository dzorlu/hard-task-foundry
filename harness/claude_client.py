"""Anthropic Messages API client for Claude Opus evaluation probes.

Reads the API key from `~/claude.txt`, `./claude.txt`, `CLAUDE_KEY_FILE`, or `ANTHROPIC_API_KEY`
without ever logging or persisting the key. Translates `runner.py` OpenAI-style messages
and tool definitions into Anthropic `/v1/messages` calls with ephemeral prompt caching
and exact multi-turn thinking + tool_use block preservation.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import budget

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_KEY_PATH = Path.home() / "claude.txt"
DEFAULT_OPUS_MODEL = "claude-opus-5-5"


def load_anthropic_key(key_path: Path | None = None) -> str:
    env_key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if env_key and not key_path:
        return env_key
    candidates = (
        [Path(key_path)]
        if key_path
        else [
            Path(os.environ["CLAUDE_KEY_FILE"]) if os.environ.get("CLAUDE_KEY_FILE") else DEFAULT_KEY_PATH,
            ROOT / "claude.txt",
            ROOT.parent / "claude.txt",
            DEFAULT_KEY_PATH,
        ]
    )
    for p in candidates:
        if p.is_file():
            key = p.read_text(encoding="utf-8").strip()
            if key:
                return key
    raise FileNotFoundError(f"claude.txt key file not found in {[str(c) for c in candidates]}")


def _convert_tools(oai_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in oai_tools:
        fn = t.get("function") or t
        out.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    if out:
        out[-1] = {**out[-1], "cache_control": {"type": "ephemeral"}}
    return out


def _convert_messages(oai_messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system_blocks: list[dict[str, Any]] = []
    anth_msgs: list[dict[str, Any]] = []

    for msg in oai_messages:
        role = msg.get("role", "")
        if role == "system":
            txt = str(msg.get("content") or "").strip()
            if txt:
                system_blocks.append({"type": "text", "text": txt})
            continue

        if role == "user":
            txt = str(msg.get("content") or "")
            block = {"type": "text", "text": txt or "Continue."}
            if anth_msgs and anth_msgs[-1]["role"] == "user":
                anth_msgs[-1]["content"].append(block)
            else:
                anth_msgs.append({"role": "user", "content": [block]})
            continue

        if role == "assistant":
            raw_blocks = msg.get("_anthropic_content")
            if isinstance(raw_blocks, list) and raw_blocks:
                blocks = [dict(b) for b in raw_blocks]
            else:
                blocks = []
                txt = str(msg.get("content") or "")
                if txt:
                    blocks.append({"type": "text", "text": txt})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_in = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except Exception:
                        parsed_in = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id") or f"toolu_{len(blocks)}",
                        "name": fn.get("name", "bash"),
                        "input": parsed_in,
                    })
                if not blocks:
                    blocks.append({"type": "text", "text": "(empty)"})
            anth_msgs.append({"role": "assistant", "content": blocks})
            continue

        if role == "tool":
            tr_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id") or "",
                "content": str(msg.get("content") or ""),
            }
            if anth_msgs and anth_msgs[-1]["role"] == "user":
                anth_msgs[-1]["content"].append(tr_block)
            else:
                anth_msgs.append({"role": "user", "content": [tr_block]})

    if system_blocks:
        system_blocks[-1] = {**system_blocks[-1], "cache_control": {"type": "ephemeral"}}

    # Place ephemeral cache breakpoint on the latest user/tool_result turn
    for m in reversed(anth_msgs):
        if m["role"] == "user" and m["content"]:
            last_blk = dict(m["content"][-1])
            last_blk["cache_control"] = {"type": "ephemeral"}
            m["content"][-1] = last_blk
            break

    return system_blocks, anth_msgs


class ClaudeSession:
    def __init__(
        self,
        model_id: str = DEFAULT_OPUS_MODEL,
        key_path: Path | None = None,
        enable_thinking: bool = True,
        thinking_budget_tokens: int = 8192,
    ):
        self.model_id = model_id
        self._api_key = load_anthropic_key(key_path)
        self.enable_thinking = enable_thinking
        self.thinking_budget_tokens = thinking_budget_tokens

    def __enter__(self) -> "ClaudeSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def step(
        self,
        messages: list[dict],
        tools: list[dict],
        reasoning_effort: str = "medium",
        temperature: float = 0.7,
        max_new_tokens: int = 16384,
        timeout: int = 600,
    ) -> dict:
        sys_blocks, anth_msgs = _convert_messages(messages)
        anth_tools = _convert_tools(tools)

        max_toks = max(4096, min(int(max_new_tokens), 24576))
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": max_toks,
            "messages": anth_msgs,
            "tools": anth_tools,
        }
        if sys_blocks:
            payload["system"] = sys_blocks

        if self.enable_thinking and max_toks >= self.thinking_budget_tokens + 2048:
            if any(tag in self.model_id for tag in ("opus-5", "opus-4-8", "opus-4-7")):
                payload["thinking"] = {"type": "adaptive"}
            else:
                payload["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": self.thinking_budget_tokens,
                }

        raw = self._post(payload, timeout=timeout)

        usage = raw.get("usage") or {}
        in_toks = int(usage.get("input_tokens") or 0)
        cache_write_toks = int(usage.get("cache_creation_input_tokens") or 0)
        cache_read_toks = int(usage.get("cache_read_input_tokens") or 0)
        out_toks = int(usage.get("output_tokens") or 0)
        call_usd = budget.record_claude_usage(
            model_id=self.model_id,
            input_tokens=in_toks,
            cache_creation_tokens=cache_write_toks,
            cache_read_tokens=cache_read_toks,
            output_tokens=out_toks,
        )

        content_blocks = raw.get("content") or []
        stop_reason = str(raw.get("stop_reason") or "end_turn")
        finish_reason = "length" if stop_reason == "max_tokens" else ("tool_calls" if stop_reason == "tool_use" else "stop")

        reasoning_parts: list[str] = []
        text_parts: list[str] = []
        tcalls: list[dict[str, Any]] = []

        for blk in content_blocks:
            btype = blk.get("type")
            if btype == "thinking":
                t = blk.get("thinking") or ""
                if t:
                    reasoning_parts.append(t)
            elif btype == "text":
                t = blk.get("text") or ""
                if t:
                    text_parts.append(t)
            elif btype == "tool_use":
                tcalls.append({
                    "id": blk.get("id") or f"toolu_{len(tcalls)}",
                    "type": "function",
                    "function": {
                        "name": blk.get("name", ""),
                        "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                    },
                })

        reasoning = "\n".join(reasoning_parts).strip()
        content = "\n".join(text_parts).strip()

        stored_msg: dict[str, Any] = {
            "role": "assistant",
            "content": content,
            "_anthropic_content": content_blocks,
        }
        if reasoning:
            stored_msg["reasoning_content"] = reasoning
        if tcalls:
            stored_msg["tool_calls"] = tcalls

        parse_err = None
        if finish_reason == "length" and not tcalls:
            parse_err = "length_truncated_before_tool_call"

        total_prompt = in_toks + cache_write_toks + cache_read_toks
        return {
            "client_message": {
                "role": "assistant",
                "reasoning_content": reasoning,
                "content": content,
                "tool_calls": tcalls,
            },
            "stored_message": stored_msg,
            "parse_error": parse_err,
            "prompt_tokens": total_prompt,
            "cached_tokens": cache_read_toks,
            "completion_tokens": out_toks,
            "call_usd": round(call_usd, 6),
            "finish_reason": finish_reason,
        }

    def _post(self, payload: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            ANTHROPIC_API_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "User-Agent": "inkling-hard-tasks-runner/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            # Retry once without extended thinking if a model rejects thinking config
            if exc.code == 400 and "thinking" in payload:
                fallback = {k: v for k, v in payload.items() if k not in ("thinking", "temperature")}
                return self._post(fallback, timeout=timeout)
            raise RuntimeError(f"HTTP {exc.code} from Anthropic Messages API: {detail[:600]}") from exc
