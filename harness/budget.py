"""Modal budget tracker and hard $64.00 circuit breaker for inkling-hard-tasks."""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "state" / "dashboard.json"
BILLING_LOG = ROOT / "state" / "billing_snapshots.jsonl"
TINKER_SPEND_FILE = ROOT / "state" / "tinker_spend.json"
CLAUDE_SPEND_FILE = ROOT / "state" / "claude_spend.json"
_TINKER_LOCK = threading.Lock()
_CLAUDE_LOCK = threading.Lock()

BUDGET_CAP_USD = 64.00
HARD_LAUNCH_CEILING_USD = 61.80  # refuse new waves above this so in-flight jobs never cross $64.00
OUR_APP_PREFIXES = ("meta-task-",)
# Tinker API is $0.00 (free) for thinkingmachines/Inkling-2-Mini; track token volume only
TINKER_MINI_PRICES = (0.0, 0.0, 0.0)
# Anthropic Claude Opus 4.5/4.6/5 list pricing ($ per 1M tokens: uncached_in, cache_write, cache_read, output)
CLAUDE_OPUS_PRICES = (5.00, 6.25, 0.50, 25.00)


def load_tinker_spend() -> dict:
    if TINKER_SPEND_FILE.exists():
        try:
            return json.loads(TINKER_SPEND_FILE.read_text())
        except Exception:
            pass
    return {"usd": 0.0, "calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}


def record_tinker_usage(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
    p_in = max(0, int(prompt_tokens or 0))
    p_ca = max(0, min(int(cached_tokens or 0), p_in))
    p_out = max(0, int(completion_tokens or 0))
    cost = ((p_in - p_ca) * TINKER_MINI_PRICES[0] + p_ca * TINKER_MINI_PRICES[1] + p_out * TINKER_MINI_PRICES[2]) / 1e6
    with _TINKER_LOCK:
        st = load_tinker_spend()
        st["usd"] = round(float(st.get("usd", 0.0)) + cost, 6)
        st["calls"] = int(st.get("calls", 0)) + 1
        st["prompt_tokens"] = int(st.get("prompt_tokens", 0)) + p_in
        st["cached_tokens"] = int(st.get("cached_tokens", 0)) + p_ca
        st["completion_tokens"] = int(st.get("completion_tokens", 0)) + p_out
        TINKER_SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = TINKER_SPEND_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2) + "\n")
        tmp.replace(TINKER_SPEND_FILE)
    return cost


def load_claude_spend() -> dict:
    if CLAUDE_SPEND_FILE.exists():
        try:
            return json.loads(CLAUDE_SPEND_FILE.read_text())
        except Exception:
            pass
    return {
        "usd": 0.0,
        "calls": 0,
        "input_tokens": 0,
        "cache_creation_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
        "by_model": {},
    }


def record_claude_usage(
    model_id: str,
    input_tokens: int,
    cache_creation_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
) -> float:
    p_in = max(0, int(input_tokens or 0))
    p_cw = max(0, int(cache_creation_tokens or 0))
    p_cr = max(0, int(cache_read_tokens or 0))
    p_out = max(0, int(output_tokens or 0))
    cost = (
        p_in * CLAUDE_OPUS_PRICES[0]
        + p_cw * CLAUDE_OPUS_PRICES[1]
        + p_cr * CLAUDE_OPUS_PRICES[2]
        + p_out * CLAUDE_OPUS_PRICES[3]
    ) / 1e6
    with _CLAUDE_LOCK:
        st = load_claude_spend()
        st["usd"] = round(float(st.get("usd", 0.0)) + cost, 6)
        st["calls"] = int(st.get("calls", 0)) + 1
        st["input_tokens"] = int(st.get("input_tokens", 0)) + p_in
        st["cache_creation_tokens"] = int(st.get("cache_creation_tokens", 0)) + p_cw
        st["cache_read_tokens"] = int(st.get("cache_read_tokens", 0)) + p_cr
        st["output_tokens"] = int(st.get("output_tokens", 0)) + p_out
        bm = st.setdefault("by_model", {})
        bm[model_id] = round(float(bm.get(model_id, 0.0)) + cost, 6)
        CLAUDE_SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CLAUDE_SPEND_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2) + "\n")
        tmp.replace(CLAUDE_SPEND_FILE)
    return cost


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def query_modal_billing() -> dict:
    """Query Modal billing from project start (2026-12-05) through tomorrow UTC."""
    import shutil
    uvx = shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx")
    end_date = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=2)).isoformat()
    cmd = [uvx, "modal", "billing", "report", "--start", "2026-12-05", "--end", end_date, "--json"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        # fallback to --for today
        p = subprocess.run([uvx, "modal", "billing", "report", "--for", "today", "--json"],
                           capture_output=True, text=True, timeout=60)
    raw = p.stdout.strip()
    idx = raw.find("[")
    rows = json.loads(raw[idx:]) if idx >= 0 else []

    our_cost = 0.0
    other_cost = 0.0
    by_app: dict[str, float] = {}
    for r in rows:
        desc = r.get("description", "") or ""
        c = float(r.get("cost", 0.0))
        by_app[desc] = round(by_app.get(desc, 0.0) + c, 4)
        if any(desc.startswith(pref) for pref in OUR_APP_PREFIXES):
            our_cost += c
        else:
            other_cost += c

    tinker_st = load_tinker_spend()
    tinker_calls = int(tinker_st.get("calls", 0))
    if tinker_calls > 0:
        by_app["tinker-api-inkling2-mini (free)"] = 0.0

    claude_st = load_claude_spend()
    snap = {
        "timestamp": now_iso(),
        "our_spend_usd": round(our_cost, 4),
        "claude_opus_api_usd": round(float(claude_st.get("usd", 0.0)), 4),
        "other_workspace_spend_usd": round(other_cost, 4),
        "budget_cap_usd": BUDGET_CAP_USD,
        "remaining_usd": round(BUDGET_CAP_USD - our_cost, 4),
        "by_app": by_app,
    }
    BILLING_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(BILLING_LOG, "a") as f:
        f.write(json.dumps(snap) + "\n")
    return snap


def load_dashboard() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {
        "updated_at": now_iso(),
        "status": "initializing",
        "current_action": "Booting dashboard & building tasks",
        "budget": {
            "spent_usd": 0.0,
            "estimated_inflight_usd": 0.0,
            "cap_usd": BUDGET_CAP_USD,
            "remaining_usd": BUDGET_CAP_USD,
            "by_app": {},
            "note": "Verified $0.00 Modal billing baseline at 2026-12-06T06:06Z",
        },
        "tasks": [],
        "events": [],
    }


def save_dashboard(data: dict) -> None:
    data["updated_at"] = now_iso()
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(STATE_FILE)


def log_event(kind: str, message: str, status: str | None = None, current_action: str | None = None) -> None:
    d = load_dashboard()
    if status is not None:
        d["status"] = status
    if current_action is not None:
        d["current_action"] = current_action
    d.setdefault("events", []).insert(0, {
        "time": now_iso(),
        "kind": kind,
        "message": message,
    })
    d["events"] = d["events"][:120]
    save_dashboard(d)


GPU_HOURLY_USD = {
    "L4": 0.85,    # conservative L4 + 4 CPU + 16GiB rate ($/hr)
    "B200": 9.10,  # conservative B200 + 16 CPU + 180GiB rate ($/hr)
}


def record_runtime_spend(gpu: str, seconds: float) -> float:
    """Track live in-flight GPU spend during an active wave until Modal billing settles."""
    if seconds <= 0:
        return 0.0
    delta = (seconds / 3600.0) * GPU_HOURLY_USD.get(gpu, 1.0)
    d = load_dashboard()
    b = d.setdefault("budget", {})
    b["estimated_inflight_usd"] = round(float(b.get("estimated_inflight_usd", 0.0)) + delta, 4)
    settled = float(b.get("spent_usd", 0.0))
    b["remaining_usd"] = round(BUDGET_CAP_USD - (settled + b["estimated_inflight_usd"]), 4)
    save_dashboard(d)
    return delta


def sync_billing_to_dashboard(est_inflight_usd: float = 0.0) -> dict:
    snap = query_modal_billing()
    d = load_dashboard()
    settled = snap["our_spend_usd"]
    d["budget"] = {
        "spent_usd": round(settled, 4),
        "measured_floor_usd": round(settled, 4),
        "estimated_inflight_usd": round(est_inflight_usd, 4),
        "cap_usd": BUDGET_CAP_USD,
        "remaining_usd": round(BUDGET_CAP_USD - (settled + est_inflight_usd), 4),
        "by_app": snap["by_app"],
        "last_billing_sync": snap["timestamp"],
    }
    save_dashboard(d)
    return snap


def assert_budget_ok(estimated_next_usd: float = 0.0) -> float:
    snap = sync_billing_to_dashboard(est_inflight_usd=estimated_next_usd)
    d = load_dashboard()
    spent = max(snap["our_spend_usd"], d.get("budget", {}).get("measured_floor_usd", 0.0))
    if spent + estimated_next_usd > HARD_LAUNCH_CEILING_USD:
        raise RuntimeError(
            f"Budget guard triggered: spent=${spent:.2f} + next=${estimated_next_usd:.2f} "
            f"> safety ceiling ${HARD_LAUNCH_CEILING_USD:.2f} (cap ${BUDGET_CAP_USD:.2f})"
        )
    return spent


if __name__ == "__main__":
    print(json.dumps(sync_billing_to_dashboard(0.0), indent=2))
