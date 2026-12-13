"""Generic OpenAI-compatible `/v1/chat/completions` agent client (`OpenAIChatSession`).

Supports any OpenAI-compatible provider out of the box using the exact same `step(...)`
contract as `ClaudeSession` and `TinkerSession`:
  - OpenAI (`https://api.openai.com/v1`, key in `~/openai.txt`, `./openai.txt`, or `OPENAI_API_KEY`)
  - OpenRouter (`https://openrouter.ai/api/v1`, key in `~/openrouter.txt` or `OPENROUTER_API_KEY`)
  - Gemini OpenAI-compat (`https://generativelanguage.googleapis.com/v1beta/openai`, `~/gemini.txt` or `GEMINI_API_KEY`)
  - Local / self-hosted vLLM, SGLang, Ollama, LiteLLM (`http://localhost:8000/v1`, optional key)
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PROVIDER_DEFAULTS: dict[str, tuple[str, str, str]] = {
    # provider -> (base_url, key_filename, env_var)
    "openai": ("https://api.openai.com/v1", "openai.txt", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "openrouter.txt", "OPENROUTER_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini.txt", "GEMINI_API_KEY"),
    "local": ("http://127.0.0.1:8000/v1", "local_key.txt", "LOCAL_LLM_API_KEY"),
    "vllm": ("http://127.0.0.1:8000/v1", "local_key.txt", "VLLM_API_KEY"),
    "sglang": ("http://127.0.0.1:30000/v1", "local_key.txt", "SGLANG_API_KEY"),
}


def resolve_api_key(key_filename: str, env_var: str, search_roots: list[Path] | None = None, required: bool = True) -> str:
    roots = list(search_roots or [Path.cwd(), Path.cwd().parent, Path.home()])
    if Path.home() not in roots:
        roots.append(Path.home())
    for r in roots:
        cand = r / key_filename
        try:
            if cand.is_file():
                val = cand.read_text(encoding="utf-8").strip()
                if val:
                    return val
        except PermissionError:
            continue
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val
    if not required:
        return "EMPTY"
    raise FileNotFoundError(f"Missing API key: place key in ~/{key_filename} (or ./{key_filename}) or set ${env_var}")


class OpenAIChatSession:
    """Model-agnostic OpenAI `/v1/chat/completions` multi-turn tool-calling session."""

    def __init__(
        self,
        model_id: str,
        provider: str = "openai",
        base_url: str | None = None,
        api_key: str | None = None,
        search_roots: list[Path] | None = None,
    ):
        self.provider = provider.lower()
        self.model_id = model_id
        def_url, key_file, env_var = PROVIDER_DEFAULTS.get(
            self.provider,
            (os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"), f"{self.provider}.txt", "OPENAI_API_KEY"),
        )
        self.base_url = (base_url or os.environ.get("HTF_BASE_URL") or def_url).rstrip("/")
        needs_key = self.provider not in ("local", "vllm", "sglang")
        self._api_key = api_key or resolve_api_key(key_file, env_var, search_roots=search_roots, required=needs_key)

    def __enter__(self) -> "OpenAIChatSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        reasoning_effort: str = "medium",
        temperature: float = 0.7,
        max_new_tokens: int = 16384,
        timeout: int = 600,
    ) -> dict[str, Any]:
        clean_msgs = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": clean_msgs,
            "tools": tools,
            "max_tokens": int(max_new_tokens),
            "stream": False,
        }
        # Reasoning models (o1/o3/o4/gpt-5) often use max_completion_tokens without temperature
        is_o_series = any(self.model_id.startswith(pref) for pref in ("o1", "o3", "o4", "gpt-5"))
        if is_o_series and self.provider == "openai":
            payload.pop("max_tokens", None)
            payload["max_completion_tokens"] = int(max_new_tokens)
        else:
            payload["temperature"] = float(temperature)

        raw = self._post(payload, timeout=timeout)
        usage = raw.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        comp_toks = int(usage.get("completion_tokens") or 0)
        cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "stop")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        tcalls = msg.get("tool_calls") or []

        stored_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            stored_msg["reasoning_content"] = reasoning
        if tcalls:
            stored_msg["tool_calls"] = tcalls

        parse_err = "length_truncated_before_tool_call" if (finish_reason == "length" and not tcalls) else None
        return {
            "client_message": {
                "role": "assistant",
                "reasoning_content": reasoning,
                "content": content,
                "tool_calls": tcalls,
            },
            "stored_message": stored_msg,
            "parse_error": parse_err,
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "completion_tokens": comp_toks,
            "call_usd": 0.0,
            "finish_reason": finish_reason,
        }

    def _post(self, payload: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "hard-task-foundry/0.2",
        }
        if self._api_key and self._api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from {self.base_url}: {detail[:600]}") from exc
