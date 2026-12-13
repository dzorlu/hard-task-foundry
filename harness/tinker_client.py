"""Tinker API client for Inkling-2-Mini via Modal `tinker-proxy` (zero local secret exposure).

Mints a short-lived, dollar-capped job token in Modal Dict `tinker-proxy-tokens`,
calls `<TINKER_PROXY_BASE_URL>/chat/completions`,
tracks exact per-call input/cached/output token USD in `budget.py`, and revokes the token on exit.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

import budget


def _resolve_proxy_base_url() -> str:
    env_url = (os.environ.get("TINKER_PROXY_BASE_URL") or "").strip()
    if env_url:
        return env_url.rstrip("/")
    for p in (Path.home() / "tinker_proxy_url.txt", Path(__file__).resolve().parent.parent / "tinker_proxy_url.txt"):
        try:
            if p.is_file():
                u = p.read_text(encoding="utf-8").strip()
                if u:
                    return u.rstrip("/")
        except PermissionError:
            pass
    # Auto-detect active Modal workspace profile from ~/.modal.toml without hardcoding any username
    modal_toml = Path.home() / ".modal.toml"
    try:
        if modal_toml.is_file():
            raw = modal_toml.read_text(encoding="utf-8", errors="ignore")
            active = None
            for m in re.finditer(r"^\[([^\]]+)\](.*?)(?=^\[|\Z)", raw, flags=re.M | re.S):
                prof, body = m.group(1).strip(), m.group(2)
                if re.search(r"^\s*active\s*=\s*true\b", body, flags=re.M):
                    active = prof
                    break
                if active is None:
                    active = prof
            if active:
                return f"https://{active}--tinker-proxy-web.us-east.modal.run/v1"
    except PermissionError:
        pass
    ws = os.environ.get("MODAL_WORKSPACE") or os.environ.get("USER") or "modal-workspace"
    return f"https://{ws}--tinker-proxy-web.us-east.modal.run/v1"


PROXY_BASE_URL = _resolve_proxy_base_url()
TOKENS_DICT = "tinker-proxy-tokens"
SPEND_DICT = "tinker-proxy-spend"
MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _attempt_key(job_token: str) -> str:
    return hashlib.sha256(f"attempt-key:{job_token}".encode("utf-8")).hexdigest()


class TinkerSession:
    def __init__(self, job_name: str, max_budget_usd: float = 12.0, expiry_hours: float = 3.0, model_id: str = MODEL_ID):
        self.job_name = job_name
        self.max_budget_usd = max(0.25, float(max_budget_usd))
        self.expiry_hours = expiry_hours
        self.model_id = model_id
        self.token: str = ""
        self.token_hash: str = ""
        self._tokens_dict = None
        self._spend_dict = None

    def __enter__(self) -> "TinkerSession":
        self._tokens_dict = modal.Dict.from_name(TOKENS_DICT, create_if_missing=True)
        self._spend_dict = modal.Dict.from_name(SPEND_DICT, create_if_missing=True)
        now = time.time()
        self.token = secrets.token_urlsafe(32)
        self.token_hash = _sha256_hex(self.token)
        self._tokens_dict[self.token_hash] = {
            "job": self.job_name[:180],
            "created": now,
            "exp": now + self.expiry_hours * 3600.0,
            "attempt_key": _attempt_key(self.token),
            "models": [self.model_id],
            "judge_models": [self.model_id],
            "attempt_budget_usd": min(2.00, self.max_budget_usd),
            "attempt_budget_tokens": 30_000_000,
            "budget_usd": self.max_budget_usd,
            "budget_tokens": int(max(30_000_000, self.max_budget_usd * 25_000_000)),
            "max_output_tokens": 32768,
            "attempts": 400,
        }
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tokens_dict is not None and self.token_hash:
            try:
                self._tokens_dict.pop(self.token_hash, None)
            except Exception:
                pass
        if self._spend_dict is not None and self.token_hash:
            try:
                for k in list(self._spend_dict.keys()):
                    if k.startswith(self.token_hash):
                        self._spend_dict.pop(k, None)
            except Exception:
                pass

    def step(
        self,
        messages: list[dict],
        tools: list[dict],
        reasoning_effort: str = "medium",
        temperature: float = 0.7,
        max_new_tokens: int = 12288,
        timeout: int = 600,
    ) -> dict:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "tools": tools,
            "reasoning_effort": reasoning_effort,
            "temperature": float(temperature),
            "max_tokens": int(max_new_tokens),
            "stream": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{PROXY_BASE_URL}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
                "User-Agent": "inkling-hard-tasks-runner/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from Tinker proxy: {detail[:600]}") from exc

        usage = raw.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        comp_toks = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_toks = int(details.get("cached_tokens") or 0)
        call_usd = budget.record_tinker_usage(prompt_toks, cached_toks, comp_toks)

        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "stop")

        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        tcalls = msg.get("tool_calls") or []

        # Build stored_message in standard OpenAI chat format (preserving reasoning_content if returned)
        stored_msg: dict = {
            "role": "assistant",
            "content": content,
        }
        if reasoning:
            stored_msg["reasoning_content"] = reasoning
        if tcalls:
            stored_msg["tool_calls"] = tcalls

        parse_err = None
        if finish_reason == "length" and not tcalls:
            parse_err = "length_truncated_before_tool_call"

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
            "call_usd": round(call_usd, 6),
            "finish_reason": finish_reason,
        }
