"""Model-agnostic Two-Tier provider configuration (`tier1` target model -> `tier2` escalation model).

Syntax for any model spec (`<provider>:<model_id>`):
  - `anthropic:claude-opus-5-5`
  - `openai:gpt-5` / `openai:o3`
  - `gemini:gemini-2.5-pro`
  - `openrouter:qwen/qwen3-coder`
  - `vllm:Qwen/Qwen3-32B` (or custom `--base-url http://host:port/v1`)
  - `tinker:thinkingmachines/Inkling-2-Mini:peft:65536:free`
  - `none` (disables Tier-2 escalation)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any


DEFAULT_TIER1_SPEC = "tinker:thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TIER2_SPEC = "anthropic:claude-opus-5-5"


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str
    base_url: str | None = None

    @property
    def spec_str(self) -> str:
        return "none" if self.provider == "none" else f"{self.provider}:{self.model_id}"

    @property
    def trajectory_prefix(self) -> str:
        slug = self.model_id.split("/")[-1].split(":")[0].lower()
        clean = "".join(c if (c.isalnum() or c in "-_") else "-" for c in slug).strip("-")
        return f"{self.provider}_{clean}_"


def parse_model_spec(raw: str, base_url: str | None = None) -> ModelSpec:
    s = (raw or "").strip()
    if not s or s.lower() in ("none", "off", "disabled"):
        return ModelSpec(provider="none", model_id="")
    if ":" in s:
        prov, mid = s.split(":", 1)
        prov_l = prov.lower()
        if prov_l in ("anthropic", "claude"):
            return ModelSpec(provider="anthropic", model_id=mid, base_url=base_url)
        if prov_l in ("openai", "openrouter", "gemini", "local", "vllm", "sglang", "tinker"):
            return ModelSpec(provider=prov_l, model_id=mid, base_url=base_url)
    # Infer provider if user passed bare model ID
    sl = s.lower()
    if sl.startswith("claude-"):
        return ModelSpec(provider="anthropic", model_id=s, base_url=base_url)
    if sl.startswith("thinkingmachines/") or "inkling" in sl or sl.startswith("tinker://"):
        return ModelSpec(provider="tinker", model_id=s, base_url=base_url)
    if sl.startswith("gemini-"):
        return ModelSpec(provider="gemini", model_id=s, base_url=base_url)
    return ModelSpec(provider="openai", model_id=s, base_url=base_url)


def config_path(foundry_root: Path) -> Path:
    return foundry_root.resolve() / "state" / "foundry_config.json"


def load_foundry_config(foundry_root: Path) -> dict[str, Any]:
    p = config_path(foundry_root)
    saved: dict[str, Any] = {}
    if p.is_file():
        try:
            saved = json.loads(p.read_text())
        except Exception:
            saved = {}
    return {
        "tier1": os.environ.get("HTF_TIER1_MODEL") or saved.get("tier1") or DEFAULT_TIER1_SPEC,
        "tier2": os.environ.get("HTF_TIER2_MODEL") or saved.get("tier2") or DEFAULT_TIER2_SPEC,
        "tier1_base_url": os.environ.get("HTF_TIER1_BASE_URL") or saved.get("tier1_base_url"),
        "tier2_base_url": os.environ.get("HTF_TIER2_BASE_URL") or saved.get("tier2_base_url"),
        "escalate_below": float(saved.get("escalate_below", 0.50)),
    }


def save_foundry_config(foundry_root: Path, updates: dict[str, Any]) -> dict[str, Any]:
    cfg = load_foundry_config(foundry_root)
    for k, v in updates.items():
        if v is not None:
            cfg[k] = v
    p = config_path(foundry_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def create_model_session(spec: ModelSpec, foundry_root: Path, session_key: str = "htf_session", max_budget_usd: float = 4.0):
    """Instantiate a unified `step(...)`-compatible client session for ANY configured ModelSpec."""
    h_dir = str((foundry_root / "harness").resolve())
    if h_dir not in sys.path:
        sys.path.insert(0, h_dir)

    if spec.provider == "anthropic":
        import claude_client
        return claude_client.ClaudeSession(model_id=spec.model_id)

    if spec.provider == "tinker":
        import tinker_client
        sess = tinker_client.TinkerSession(session_key, max_budget_usd=max_budget_usd)
        sess.model_id = spec.model_id
        return sess

    import openai_client
    return openai_client.OpenAIChatSession(
        model_id=spec.model_id,
        provider=spec.provider,
        base_url=spec.base_url,
        search_roots=[foundry_root, foundry_root.parent, Path.home()],
    )
