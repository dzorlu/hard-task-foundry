"""Starvation-free FIFO single-slot GPU queue with stale-lock recovery."""
from __future__ import annotations

from collections import deque
import fcntl
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from harness_env import SlotLease


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class PackedSlotQueue:
    """FIFO, starvation-free, mutually exclusive GPU slot queue with stale-lease recovery."""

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
        self.max_hold_sec = max(0.05, float(max_hold_sec))
        self.poll_interval_sec = max(0.001, float(poll_interval_sec))
        self._lease_file = self.state_dir / "active_leases.json"
        self._lock_file = self.state_dir / ".queue.lock"
        self._cond = threading.Condition()
        self._waiters: deque[tuple[int, str]] = deque()
        self._next_ticket = 0
        self._total_grants = 0
        self._reclaimed_stale = 0
        self._max_concurrent_observed = 0

    def _read_leases_locked(self) -> dict[str, dict[str, Any]]:
        if not self._lease_file.exists():
            return {}
        try:
            data = json.loads(self._lease_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _write_leases_locked(self, leases: dict[str, dict[str, Any]]) -> None:
        tmp = self.state_dir / f".leases.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        tmp.write_text(json.dumps(leases), encoding="utf-8")
        os.replace(tmp, self._lease_file)

    def _reap_stale_locked(self, leases: dict[str, dict[str, Any]], now: float) -> int:
        reclaimed = 0
        for aid in list(leases.keys()):
            entry = leases.get(aid)
            if not isinstance(entry, dict):
                leases.pop(aid, None)
                reclaimed += 1
                continue
            deadline = float(entry.get("deadline", 0.0))
            owner_pid = int(entry.get("pid", 0))
            if deadline <= now or not _pid_alive(owner_pid):
                leases.pop(aid, None)
                reclaimed += 1
        if reclaimed > 0:
            self._reclaimed_stale += reclaimed
            self._write_leases_locked(leases)
        return reclaimed

    def _with_file_lock(self, fn):
        with open(self._lock_file, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def acquire(
        self,
        attempt_id: str,
        timeout_sec: float | None = None,
        hold_sec: float | None = None,
    ) -> SlotLease:
        start_wait = time.monotonic()
        effective_hold = self.max_hold_sec if hold_sec is None else max(0.02, float(hold_sec))

        with self._cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            entry_key = (ticket, attempt_id)
            self._waiters.append(entry_key)
            try:
                while True:
                    is_front = bool(self._waiters) and self._waiters[0] == entry_key
                    now = time.time()
                    lease_out: list[SlotLease] = []
                    earliest_deadline: list[float] = []

                    def _try_claim() -> None:
                        leases = self._read_leases_locked()
                        self._reap_stale_locked(leases, now)
                        if is_front and len(leases) < self.max_slots:
                            token = uuid.uuid4().hex
                            acquired_at = time.time()
                            deadline = acquired_at + effective_hold
                            leases[attempt_id] = {
                                "token": token,
                                "pid": os.getpid(),
                                "acquired_at": acquired_at,
                                "deadline": deadline,
                            }
                            self._write_leases_locked(leases)
                            self._total_grants += 1
                            self._max_concurrent_observed = max(self._max_concurrent_observed, len(leases))
                            lease_out.append(
                                SlotLease(
                                    attempt_id=attempt_id,
                                    token=token,
                                    acquired_at=acquired_at,
                                    deadline=deadline,
                                    wait_sec=time.monotonic() - start_wait,
                                )
                            )
                        elif leases:
                            earliest_deadline.append(min(float(v.get("deadline", now + self.poll_interval_sec)) for v in leases.values()))

                    self._with_file_lock(_try_claim)

                    if lease_out:
                        self._waiters.popleft()
                        if self._waiters:
                            self._cond.notify_all()
                        return lease_out[0]

                    wait_for = self.poll_interval_sec
                    if earliest_deadline:
                        until_exp = max(0.001, earliest_deadline[0] - time.time())
                        wait_for = min(wait_for, until_exp)
                    if timeout_sec is not None:
                        remaining = timeout_sec - (time.monotonic() - start_wait)
                        if remaining <= 0.0:
                            raise TimeoutError(f"Timed out waiting for GPU slot for {attempt_id}")
                        wait_for = min(wait_for, remaining)

                    self._cond.wait(timeout=wait_for)
            except BaseException:
                if entry_key in self._waiters:
                    self._waiters.remove(entry_key)
                    self._cond.notify_all()
                raise

    def release(self, lease: SlotLease) -> bool:
        with self._cond:
            def _do_release() -> bool:
                leases = self._read_leases_locked()
                entry = leases.get(lease.attempt_id)
                if not isinstance(entry, dict) or entry.get("token") != lease.token:
                    return False
                leases.pop(lease.attempt_id, None)
                self._write_leases_locked(leases)
                return True

            released = self._with_file_lock(_do_release)
            if released:
                self._cond.notify_all()
            return released

    def heartbeat(self, lease: SlotLease, extend_sec: float) -> bool:
        with self._cond:
            def _do_hb() -> bool:
                leases = self._read_leases_locked()
                now = time.time()
                self._reap_stale_locked(leases, now)
                entry = leases.get(lease.attempt_id)
                if not isinstance(entry, dict) or entry.get("token") != lease.token:
                    return False
                new_deadline = now + max(0.02, float(extend_sec))
                entry["deadline"] = new_deadline
                lease.deadline = new_deadline
                self._write_leases_locked(leases)
                return True

            return self._with_file_lock(_do_hb)

    def stats(self) -> dict[str, Any]:
        with self._cond:
            def _do_stats() -> int:
                leases = self._read_leases_locked()
                self._reap_stale_locked(leases, time.time())
                return len(leases)

            active = self._with_file_lock(_do_stats)
            return {
                "active_holders": active,
                "waiting": len(self._waiters),
                "total_grants": self._total_grants,
                "reclaimed_stale": self._reclaimed_stale,
                "max_concurrent_observed": self._max_concurrent_observed,
            }
