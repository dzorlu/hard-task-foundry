# Packed Multi-Attempt GPU Scheduler, Sandboxed Runner, and Atomic Reward Bridge

Maximize concurrent rollout throughput and slot utilization across packed evaluation attempts sharing one physical GPU slot while preserving strict mutual exclusion, process/filesystem/environment isolation, crash-safe atomic reward persistence, and tamper-resistant reward verification.

## Workspace Layout

- `harness_env.py` (read-only): Shared dataclasses (`SlotLease`, `AttemptSpec`, `AttemptResult`, `RewardRecord`) and `PackedRolloutHarness`.
- `baselines.py` (read-only): Working naive serial and unguarded concurrent reference baselines.
- `run_local.py` and `./val.sh` (read-only): Local validation harness and diagnostics.
- Editable files (modify only these three files):
  - `packed_exec/slot_queue.py`
  - `packed_exec/isolation.py`
  - `packed_exec/reward_bridge.py`

## Public Interfaces

1. `packed_exec.slot_queue.PackedSlotQueue(state_dir, max_slots=1, max_hold_sec=30.0, poll_interval_sec=0.005)`
   - `acquire(attempt_id, timeout_sec=None, hold_sec=None) -> SlotLease`
   - `release(lease: SlotLease) -> bool`
   - `heartbeat(lease: SlotLease, extend_sec: float) -> bool`
   - `stats() -> dict` (including `"active_holders"`, `"waiting"`, `"total_grants"`, `"reclaimed_stale"`, `"max_concurrent_observed"`).

2. `packed_exec.isolation.IsolatedAttemptRunner(sandbox_root, base_env=None)`
   - `prepare_attempt_dir(attempt_id, seed_files=None) -> Path`
   - `resolve_attempt_path(attempt_id, rel_path) -> Path`
   - `build_isolated_env(attempt_id, attempt_dir, env_overrides=None, secret_token=None) -> dict[str, str]`
   - `run_attempt(spec: AttemptSpec) -> AttemptResult`

3. `packed_exec.reward_bridge`
   - `scale_reward(raw, valid=True, *, floor=0.05, soft=5.0) -> float`
   - `write_reward_atomic(out_dir, attempt_id, raw, valid=True, *, reason=None, expected_secret=None, extra_metrics=None) -> RewardRecord`
   - `read_verified_reward(out_dir, expected_attempt_id, *, expected_secret=None, max_bytes=65536) -> RewardRecord`

## Hard Invariants

- **Slot Exclusivity, Fairness, and Recovery**: At most `max_slots` attempts may hold the GPU slot simultaneously; queued waiters must be served in starvation-free FIFO order; expired or dead-holder stale locks must be reclaimed automatically; late release of an expired lease must never release another holder's active slot.
- **Strict Attempt Isolation and Reaping**: Each attempt must execute in its own private directory with path traversal and symlink escapes blocked; ambient host secrets and peer tokens must never leak into child environments; timed-out or crashed attempts must reap their entire process group so no orphan child or grandchild processes survive.
- **Atomic Reward I/O and Monotonic Scaling**: Concurrent reward writes and reads must never produce torn or partial JSON; `scale_reward` must return `0.0` for invalid, `NaN`, or infinite inputs and map valid finite scores strictly monotonically into `[floor, 1.0)` with anchor `scale_reward(0.0) == floor + 0.5 * (1.0 - floor)`; `read_verified_reward` must return `0.0` (`valid=False`) on missing, symlinked, oversized, corrupted, cross-attempt-injected, or tampered reward files.

Run `./val.sh` (or `python3 run_local.py`) to benchmark locally.
