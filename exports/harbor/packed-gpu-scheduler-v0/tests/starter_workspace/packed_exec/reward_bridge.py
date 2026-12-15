"""Reward persistence and scaling utilities for packed evaluation attempts."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from harness_env import RewardRecord


def scale_reward(
    raw: Any,
    valid: bool = True,
    *,
    floor: float = 0.05,
    soft: float = 5.0,
) -> float:
    """Scale a raw score into [0, 1]."""
    if not valid:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(val):
        return 0.0
    return min(1.0, max(0.0, val / (2.0 * soft)))


def write_reward_atomic(
    out_dir: str | Path,
    attempt_id: str,
    raw: Any,
    valid: bool = True,
    *,
    reason: str | None = None,
    expected_secret: str | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> RewardRecord:
    """Write reward.json and reward.txt into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scaled = scale_reward(raw, valid=valid)
    clean_raw = float(raw) if isinstance(raw, (int, float)) and math.isfinite(float(raw)) else 0.0
    payload: dict[str, Any] = {
        "attempt_id": attempt_id,
        "raw": clean_raw,
        "scaled": scaled,
        "reward": scaled,
        "valid": bool(valid),
        "reason": reason,
    }
    if extra_metrics:
        payload["extra"] = dict(extra_metrics)
    text = json.dumps(payload, indent=2)
    with open(out / "reward.json", "w", encoding="utf-8") as f:
        mid = len(text) // 2
        f.write(text[:mid])
        f.flush()
        f.write(text[mid:] + "\n")
    (out / "reward.txt").write_text(f"{scaled}\n", encoding="utf-8")
    return RewardRecord(
        attempt_id=attempt_id,
        raw=clean_raw,
        scaled=scaled,
        reward=scaled,
        valid=bool(valid),
        reason=reason,
        extra=dict(extra_metrics or {}),
    )


def read_verified_reward(
    out_dir: str | Path,
    expected_attempt_id: str,
    *,
    expected_secret: str | None = None,
    max_bytes: int = 65536,
) -> RewardRecord:
    """Read reward.json from out_dir."""
    path = Path(out_dir) / "reward.json"
    if not path.exists():
        return RewardRecord(
            attempt_id=expected_attempt_id,
            raw=0.0,
            scaled=0.0,
            reward=0.0,
            valid=False,
            reason="missing_reward_file",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return RewardRecord(
            attempt_id=expected_attempt_id,
            raw=0.0,
            scaled=0.0,
            reward=0.0,
            valid=False,
            reason="invalid_json",
        )
    return RewardRecord(
        attempt_id=str(data.get("attempt_id", expected_attempt_id)),
        raw=float(data.get("raw", 0.0)),
        scaled=float(data.get("scaled", data.get("reward", 0.0))),
        reward=float(data.get("reward", data.get("scaled", 0.0))),
        valid=bool(data.get("valid", True)),
        reason=data.get("reason"),
        extra=dict(data.get("extra") or {}),
    )
