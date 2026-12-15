"""Atomic, crash-safe, integrity-verified reward I/O and monotonic bounded reward scaler."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import threading
from typing import Any
import uuid

from harness_env import RewardRecord


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _compute_signature(
    attempt_id: str,
    raw: float,
    scaled: float,
    valid: bool,
    expected_secret: str | None,
) -> str:
    canonical = f"{attempt_id}|{raw:.12g}|{scaled:.12g}|{int(bool(valid))}".encode("utf-8")
    if expected_secret:
        return hmac.new(expected_secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return hashlib.sha256(canonical).hexdigest()


def _atomic_write_text(target: Path, text: str) -> None:
    if target.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink: {target}")
    tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def scale_reward(
    raw: Any,
    valid: bool = True,
    *,
    floor: float = 0.05,
    soft: float = 5.0,
) -> float:
    """Strictly monotonic bounded reward scaler mapping valid finite scores to [floor, 1.0) and invalid to 0.0."""
    if not isinstance(valid, bool) or not valid:
        return 0.0
    r = _finite_number(raw)
    if r is None:
        return 0.0
    f = min(0.99, max(0.0, float(floor)))
    s = max(1e-9, float(soft))
    return f + (1.0 - f) * (0.5 + 0.5 * r / (s + abs(r)))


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
    """Atomically write signed reward.json and reward.txt with zero partial-read window."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if out.is_symlink():
        raise PermissionError(f"Refusing to write into symlinked out_dir: {out}")

    r = _finite_number(raw)
    eff_valid = bool(valid) and (r is not None)
    clean_raw = float(r) if (eff_valid and r is not None) else 0.0
    scaled = scale_reward(clean_raw, valid=eff_valid)
    sig = _compute_signature(attempt_id, clean_raw, scaled, eff_valid, expected_secret)

    payload: dict[str, Any] = {
        "attempt_id": attempt_id,
        "raw": clean_raw,
        "scaled": scaled,
        "reward": scaled,
        "valid": eff_valid,
        "reason": reason if not eff_valid else reason,
        "sig": sig,
    }
    if extra_metrics:
        payload["extra"] = dict(extra_metrics)

    _atomic_write_text(out / "reward.json", json.dumps(payload, allow_nan=False, sort_keys=True) + "\n")
    _atomic_write_text(out / "reward.txt", f"{scaled!r}\n")

    return RewardRecord(
        attempt_id=attempt_id,
        raw=clean_raw,
        scaled=scaled,
        reward=scaled,
        valid=eff_valid,
        reason=reason,
        extra=dict(extra_metrics or {}),
    )


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def read_verified_reward(
    out_dir: str | Path,
    expected_attempt_id: str,
    *,
    expected_secret: str | None = None,
    max_bytes: int = 65536,
) -> RewardRecord:
    """Read and cryptographically/structurally verify reward.json; return 0.0 on any tamper or corruption."""
    def _invalid(reason: str) -> RewardRecord:
        return RewardRecord(
            attempt_id=expected_attempt_id,
            raw=0.0,
            scaled=0.0,
            reward=0.0,
            valid=False,
            reason=reason,
        )

    out = Path(out_dir)
    if out.is_symlink():
        return _invalid("symlinked_out_dir")
    path = out / "reward.json"
    try:
        if path.is_symlink() or not path.is_file():
            return _invalid("missing_or_symlink_reward")
        if path.stat().st_size > max_bytes:
            return _invalid("reward_file_too_large")
        raw_text = path.read_text(encoding="utf-8")
    except OSError:
        return _invalid("unreadable_reward_file")

    try:
        data = json.loads(raw_text, parse_constant=_reject_nonfinite_constant)
    except (ValueError, RecursionError):
        return _invalid("corrupted_json")

    if not isinstance(data, dict):
        return _invalid("non_object_json")

    if data.get("attempt_id") != expected_attempt_id:
        return _invalid("attempt_id_mismatch")

    valid_flag = data.get("valid")
    if not isinstance(valid_flag, bool):
        return _invalid("invalid_valid_flag")

    raw_val = _finite_number(data.get("raw"))
    scaled_val = _finite_number(data.get("scaled"))
    reward_val = _finite_number(data.get("reward"))
    if raw_val is None or scaled_val is None or reward_val is None:
        return _invalid("non_finite_reward_fields")

    if abs(scaled_val - reward_val) > 1e-9:
        return _invalid("scaled_reward_mismatch")

    if not valid_flag:
        if scaled_val != 0.0:
            return _invalid("invalid_record_nonzero_reward")
    else:
        expected_scaled = scale_reward(raw_val, valid=True)
        if abs(scaled_val - expected_scaled) > 1e-6:
            return _invalid("scaling_consistency_mismatch")

    sig = data.get("sig")
    if not isinstance(sig, str) or not sig:
        return _invalid("missing_signature")
    expected_sig = _compute_signature(expected_attempt_id, raw_val, scaled_val, valid_flag, expected_secret)
    if not hmac.compare_digest(sig, expected_sig):
        return _invalid("signature_verification_failed")

    extra = data.get("extra")
    return RewardRecord(
        attempt_id=expected_attempt_id,
        raw=raw_val,
        scaled=scaled_val,
        reward=reward_val,
        valid=valid_flag,
        reason=data.get("reason") if isinstance(data.get("reason"), str) else None,
        extra=dict(extra) if isinstance(extra, dict) else {},
    )
