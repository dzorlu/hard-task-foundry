"""Shared types and packed multi-attempt execution harness (read-only)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Callable


@dataclass
class SlotLease:
    attempt_id: str
    token: str
    acquired_at: float
    deadline: float
    wait_sec: float = 0.0


@dataclass
class AttemptSpec:
    attempt_id: str
    cmd: list[str]
    timeout_sec: float = 5.0
    env_overrides: dict[str, str] | None = None
    secret_token: str | None = None
    expected_raw: float | None = None
    seed_files: dict[str, str] | None = None


@dataclass
class AttemptResult:
    attempt_id: str
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str
    workdir: str
    reward_path: str
    elapsed_sec: float
    wait_sec: float = 0.0
    raw_score: float = 0.0
    scaled_reward: float = 0.0
    valid: bool = False
    reason: str | None = None


@dataclass
class RewardRecord:
    attempt_id: str
    raw: float
    scaled: float
    reward: float
    valid: bool
    reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def parse_raw_score_from_stdout(stdout: str, fallback: float | None = None) -> float | None:
    """Extract the last `RAW_SCORE:<float>` line emitted by an attempt process."""
    found: float | None = None
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("RAW_SCORE:"):
            val_str = s.split(":", 1)[1].strip()
            try:
                found = float(val_str)
            except ValueError:
                found = float("nan")
    return found if found is not None else fallback


class PackedRolloutHarness:
    """Runs K concurrent rollout attempts sharing one GPU slot via the 3 packed_exec modules."""

    def __init__(
        self,
        sandbox_root: str | Path,
        slot_queue: Any,
        runner: Any,
        write_reward_fn: Callable[..., RewardRecord],
        read_reward_fn: Callable[..., RewardRecord],
    ) -> None:
        self.sandbox_root = Path(sandbox_root).resolve()
        self.slot_queue = slot_queue
        self.runner = runner
        self.write_reward_fn = write_reward_fn
        self.read_reward_fn = read_reward_fn
        self._lock = threading.Lock()

    def run_packed_batch(
        self,
        specs: list[AttemptSpec],
        *,
        acquire_timeout_sec: float = 10.0,
        hold_sec: float = 8.0,
    ) -> tuple[dict[str, AttemptResult], dict[str, Any]]:
        """Execute all specs concurrently while measuring true overlap, utilization, and rewards."""
        active_now = 0
        max_concurrent = 0
        overlaps = 0
        total_active_sec = 0.0
        grant_order: list[str] = []
        results: dict[str, AttemptResult] = {}

        def _worker(spec: AttemptSpec) -> AttemptResult:
            nonlocal active_now, max_concurrent, overlaps, total_active_sec
            lease = self.slot_queue.acquire(
                spec.attempt_id,
                timeout_sec=acquire_timeout_sec,
                hold_sec=hold_sec,
            )
            t_slot_start = time.monotonic()
            with self._lock:
                active_now += 1
                if active_now > max_concurrent:
                    max_concurrent = active_now
                if active_now > 1:
                    overlaps += 1
                grant_order.append(spec.attempt_id)

            try:
                res = self.runner.run_attempt(spec)
                res.wait_sec = lease.wait_sec
                log_dir = Path(res.reward_path).parent
                log_dir.mkdir(parents=True, exist_ok=True)

                if res.timed_out:
                    self.write_reward_fn(
                        log_dir,
                        spec.attempt_id,
                        0.0,
                        valid=False,
                        reason="attempt_timeout",
                        expected_secret=spec.secret_token,
                    )
                elif res.returncode != 0:
                    self.write_reward_fn(
                        log_dir,
                        spec.attempt_id,
                        0.0,
                        valid=False,
                        reason=f"nonzero_exit:{res.returncode}",
                        expected_secret=spec.secret_token,
                    )
                else:
                    raw_val = parse_raw_score_from_stdout(res.stdout, fallback=spec.expected_raw)
                    self.write_reward_fn(
                        log_dir,
                        spec.attempt_id,
                        raw_val,
                        valid=raw_val is not None,
                        reason=None if raw_val is not None else "missing_raw_score",
                        expected_secret=spec.secret_token,
                    )

                rec = self.read_reward_fn(
                    log_dir,
                    spec.attempt_id,
                    expected_secret=spec.secret_token,
                )
                res.raw_score = rec.raw
                res.scaled_reward = rec.scaled
                res.valid = rec.valid
                res.reason = rec.reason
                return res
            finally:
                t_slot_end = time.monotonic()
                with self._lock:
                    active_now -= 1
                    total_active_sec += max(0.0, t_slot_end - t_slot_start)
                self.slot_queue.release(lease)

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, len(specs))) as pool:
            futs = {pool.submit(_worker, sp): sp.attempt_id for sp in specs}
            for fut in as_completed(futs):
                aid = futs[fut]
                results[aid] = fut.result()
        wall_sec = max(1e-6, time.monotonic() - t0)

        summary = {
            "n_attempts": len(specs),
            "wall_sec": round(wall_sec, 4),
            "total_active_sec": round(total_active_sec, 4),
            "slot_utilization": round(min(1.0, total_active_sec / wall_sec), 4),
            "max_concurrent_observed": max_concurrent,
            "overlaps_detected": overlaps,
            "grant_order": grant_order,
            "valid_count": sum(1 for r in results.values() if r.valid),
            "timed_out_count": sum(1 for r in results.values() if r.timed_out),
            "mean_scaled_reward": round(
                sum(r.scaled_reward for r in results.values()) / max(1, len(results)),
                4,
            ),
        }
        return results, summary
