"""Working competing reference baselines for packed GPU execution (read-only)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import time
from typing import Any

from harness_env import AttemptResult, AttemptSpec, parse_raw_score_from_stdout
from packed_exec.isolation import IsolatedAttemptRunner
from packed_exec.reward_bridge import read_verified_reward, write_reward_atomic


def run_naive_serial_baseline(
    sandbox_root: str | Path,
    specs: list[AttemptSpec],
) -> tuple[dict[str, AttemptResult], dict[str, Any]]:
    """Baseline 1: Strict serial loop without queue coordination."""
    runner = IsolatedAttemptRunner(sandbox_root)
    results: dict[str, AttemptResult] = {}
    t0 = time.monotonic()
    total_active = 0.0

    for spec in specs:
        t_s = time.monotonic()
        res = runner.run_attempt(spec)
        total_active += max(0.0, time.monotonic() - t_s)
        log_dir = Path(res.reward_path).parent
        raw = parse_raw_score_from_stdout(res.stdout, fallback=spec.expected_raw)
        valid = (not res.timed_out) and (res.returncode == 0) and (raw is not None)
        write_reward_atomic(log_dir, spec.attempt_id, raw if valid else 0.0, valid=valid, expected_secret=spec.secret_token)
        rec = read_verified_reward(log_dir, spec.attempt_id, expected_secret=spec.secret_token)
        res.raw_score, res.scaled_reward, res.valid, res.reason = rec.raw, rec.scaled, rec.valid, rec.reason
        results[spec.attempt_id] = res

    wall = max(1e-6, time.monotonic() - t0)
    return results, {
        "baseline": "naive_serial",
        "wall_sec": round(wall, 4),
        "slot_utilization": round(min(1.0, total_active / wall), 4),
        "max_concurrent_observed": 1,
        "overlaps_detected": 0,
        "valid_count": sum(1 for r in results.values() if r.valid),
    }


def run_unguarded_concurrent_baseline(
    sandbox_root: str | Path,
    specs: list[AttemptSpec],
) -> tuple[dict[str, AttemptResult], dict[str, Any]]:
    """Baseline 2: Unguarded concurrent ThreadPoolExecutor with no slot gate."""
    runner = IsolatedAttemptRunner(sandbox_root)
    lock = threading.Lock()
    active = 0
    max_conc = 0
    overlaps = 0
    results: dict[str, AttemptResult] = {}

    def _run_one(spec: AttemptSpec) -> AttemptResult:
        nonlocal active, max_conc, overlaps
        with lock:
            active += 1
            if active > max_conc:
                max_conc = active
            if active > 1:
                overlaps += 1
        try:
            res = runner.run_attempt(spec)
            log_dir = Path(res.reward_path).parent
            raw = parse_raw_score_from_stdout(res.stdout, fallback=spec.expected_raw)
            valid = (not res.timed_out) and (res.returncode == 0) and (raw is not None)
            write_reward_atomic(log_dir, spec.attempt_id, raw if valid else 0.0, valid=valid, expected_secret=spec.secret_token)
            rec = read_verified_reward(log_dir, spec.attempt_id, expected_secret=spec.secret_token)
            res.raw_score, res.scaled_reward, res.valid, res.reason = rec.raw, rec.scaled, rec.valid, rec.reason
            return res
        finally:
            with lock:
                active -= 1

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, len(specs))) as pool:
        futs = {pool.submit(_run_one, sp): sp.attempt_id for sp in specs}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
    wall = max(1e-6, time.monotonic() - t0)
    return results, {
        "baseline": "unguarded_concurrent",
        "wall_sec": round(wall, 4),
        "max_concurrent_observed": max_conc,
        "overlaps_detected": overlaps,
        "valid_count": sum(1 for r in results.values() if r.valid),
    }
