"""File-backed GPU slot queue for packed evaluation attempts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any
import uuid

from harness_env import SlotLease


class PackedSlotQueue:
    """Basic file-backed GPU slot queue."""

    def __init__(
        self,
        state_dir: str | Path,
        max_slots: int = 1,
        max_hold_sec: float = 30.0,
        poll_interval_sec: float = 0.005,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.max_slots = max(1, int(max_slots))
        self.max_hold_sec = float(max_hold_sec)
        self.poll_interval_sec = max(0.001, float(poll_interval_sec))
        self._lease_file = self.state_dir / "active_leases.json"
        self._total_grants = 0
        self._reclaimed_stale = 0
        self._max_concurrent_observed = 0
        self._waiting = 0

    def _read_leases(self) -> dict[str, dict[str, Any]]:
        if not self._lease_file.exists():
            return {}
        try:
            data = json.loads(self._lease_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _write_leases(self, leases: dict[str, dict[str, Any]]) -> None:
        self._lease_file.write_text(json.dumps(leases), encoding="utf-8")

    def acquire(
        self,
        attempt_id: str,
        timeout_sec: float | None = None,
        hold_sec: float | None = None,
    ) -> SlotLease:
        start_wait = time.monotonic()
        effective_hold = self.max_hold_sec if hold_sec is None else float(hold_sec)
        self._waiting += 1
        try:
            while True:
                leases = self._read_leases()
                if len(leases) < self.max_slots:
                    now = time.time()
                    token = uuid.uuid4().hex
                    lease = SlotLease(
                        attempt_id=attempt_id,
                        token=token,
                        acquired_at=now,
                        deadline=now + effective_hold,
                        wait_sec=time.monotonic() - start_wait,
                    )
                    leases[attempt_id] = {
                        "token": token,
                        "pid": os.getpid(),
                        "acquired_at": lease.acquired_at,
                        "deadline": lease.deadline,
                    }
                    self._write_leases(leases)
                    self._total_grants += 1
                    self._max_concurrent_observed = max(self._max_concurrent_observed, len(leases))
                    return lease

                if timeout_sec is not None and (time.monotonic() - start_wait) >= timeout_sec:
                    raise TimeoutError(f"Timed out waiting for GPU slot for {attempt_id}")
                time.sleep(self.poll_interval_sec)
        finally:
            self._waiting = max(0, self._waiting - 1)

    def release(self, lease: SlotLease) -> bool:
        leases = self._read_leases()
        if lease.attempt_id in leases:
            leases.pop(lease.attempt_id, None)
            self._write_leases(leases)
            return True
        if leases:
            leases.clear()
            self._write_leases(leases)
            return True
        return False

    def heartbeat(self, lease: SlotLease, extend_sec: float) -> bool:
        leases = self._read_leases()
        entry = leases.get(lease.attempt_id)
        if entry is None:
            return False
        new_deadline = time.time() + float(extend_sec)
        entry["deadline"] = new_deadline
        lease.deadline = new_deadline
        self._write_leases(leases)
        return True

    def stats(self) -> dict[str, Any]:
        leases = self._read_leases()
        return {
            "active_holders": len(leases),
            "waiting": self._waiting,
            "total_grants": self._total_grants,
            "reclaimed_stale": self._reclaimed_stale,
            "max_concurrent_observed": self._max_concurrent_observed,
        }
