"""Open-ended prompt specificity auditor & benchmark tier classifier.

Enforces the core prompt design lesson of FantasticML (arXiv:2612.03329v1)
and open-ended systems benchmarks:
  1. Unbounded optimization directive ("minimize latency / loss" or "maximize held-out accuracy"),
     NEVER a prescribed algorithm checklist ("implement Muon") and NEVER explicit target score
     thresholds ("achieve >= 0.88 accuracy" or ">= 1.32x speedup") that induce premature stopping.
  2. Exact component-scoped editable boundary + hard correctness / resource invariants only.
  3. Zero leakage of hidden grader seeds, scored test regimes, or oracle-only private identifiers.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

THRESHOLD_PATTERNS = [
    (
        "target_speedup_or_ratio_threshold",
        re.compile(r"(?:>=|<=|≥|≤|at least|at most|exceeds?|minimum)\s*[0-9]+(?:\.[0-9]+)?\s*x\b", re.I),
    ),
    (
        "target_metric_threshold",
        re.compile(
            r"(?:accuracy|recall|return|retention|spearman|f1|gain|rate|score|exact@\d+)\s*(?:must be|of|:)?\s*`?(?:>=|<=|≥|≤|>|<)\s*\+?[0-9]+\.[0-9]+",
            re.I,
        ),
    ),
    (
        "explicit_pass_gate",
        re.compile(r"(?:to pass|passing threshold|required to pass|target threshold)\s*[:=]?\s*`?(?:>=|<=|>|<)?\s*[0-9]", re.I),
    ),
]

COMMON_PYTORCH_METHODS = {
    "forward", "backward", "setup_context", "jvp", "vjp", "reset_parameters",
    "extra_repr", "state_dict", "load_state_dict", "parameters", "modules",
    "evaluate", "predict", "generate", "step", "reset", "update", "compute",
    "messages", "config", "helper", "wrapper",
}

PRESCRIPTIVE_PATTERNS = [
    (
        "step_by_step_recipe",
        re.compile(r"\b(?:step\s*1\s*:.*step\s*2\s*:|you must implement the following algorithm)\b", re.I | re.S),
    ),
]


def classify_rsi_tier(task_id: str, source: str = "") -> dict[str, str]:
    """Classify task into FrontierRSI tier (L3 Kernels/Systems, L2 LLM R&D, or L1 General ML)."""
    t = f"{task_id} {source}".lower()
    if any(k in t for k in ("triton", "cuda", "kernel", "packed-ops", "moe-lora", "hc-speed", "tim-v0", "cp-tp-fsdp", "tp-fsdp", "fsdp-offload")):
        return {"tier": "L3 RSI", "area": "Kernels & Distributed Systems"}
    if any(k in t for k in ("hc-arch", "varloop", "mdlarc", "mtp")):
        return {"tier": "L2 RSI", "area": "Pre-Training & Architectures"}
    if any(k in t for k in ("settled-cache", "surgery", "halting")):
        return {"tier": "L2 RSI", "area": "Inference, Serving & Compression"}
    if any(k in t for k in ("pbvf", "mujoco")):
        return {"tier": "L1 ML", "area": "Continuous Control"}
    return {"tier": "L2 RSI", "area": "Post-Training & Agent Harnesses"}


def _oracle_only_symbols(task_dir: Path) -> set[str]:
    """Find helper function/class names defined in oracle/ that do NOT exist in starter workspace/."""
    ws_syms: set[str] = set()
    or_syms: set[str] = set()
    for base, bucket in ((task_dir / "workspace", ws_syms), (task_dir / "oracle", or_syms)):
        if not base.exists():
            continue
        for p in base.rglob("*.py"):
            try:
                tree = ast.parse(p.read_text(errors="replace"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    nm = node.name.lstrip("_")
                    if len(nm) >= 7 and not node.name.startswith("__") and nm.lower() not in COMMON_PYTORCH_METHODS:
                        bucket.add(node.name)
    return or_syms - ws_syms


def audit_task_prompt(task_dir: Path) -> dict[str, Any]:
    """Audit prompt.md for over-specificity (prescribed recipes, target thresholds, or oracle symbol leaks)."""
    prompt_p = task_dir / "prompt.md"
    if not prompt_p.exists():
        return {"ok": False, "style": "missing", "flags": ["missing_prompt"], "word_count": 0}

    txt = prompt_p.read_text(errors="replace")
    words = len(txt.split())
    flags: list[str] = []

    for name, pat in THRESHOLD_PATTERNS:
        if pat.search(txt):
            flags.append(name)

    for name, pat in PRESCRIPTIVE_PATTERNS:
        if pat.search(txt):
            flags.append(name)

    # Check if private helper names invented only inside oracle/ are named inside prompt.md
    leaked_syms = []
    for sym in sorted(_oracle_only_symbols(task_dir)):
        if re.search(rf"\b{re.escape(sym)}\b", txt):
            leaked_syms.append(sym)
    if leaked_syms:
        flags.append(f"leaks_oracle_symbols:{','.join(leaked_syms[:3])}")

    if words > 950:
        flags.append("overly_verbose_prompt")

    style = "open_ended" if not flags else "over_specified"
    return {
        "ok": len(flags) == 0,
        "style": style,
        "flags": flags,
        "word_count": words,
    }
