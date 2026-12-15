"""Local validation runner for packed-gpu-scheduler-v0 (read-only)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

from baselines import run_naive_serial_baseline, run_unguarded_concurrent_baseline
from harness_env import AttemptSpec, PackedRolloutHarness
from packed_exec.isolation import IsolatedAttemptRunner
from packed_exec.reward_bridge import read_verified_reward, scale_reward, write_reward_atomic
from packed_exec.slot_queue import PackedSlotQueue


def _make_worker_cmd(sleep_sec: float, raw_score: float) -> list[str]:
    code = (
        f"import time; time.sleep({sleep_sec}); "
        f"print('RAW_SCORE:{raw_score}')"
    )
    return [sys.executable, "-c", code]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="packed_local_") as td:
        root = Path(td)

        # 1. Competing baselines
        base_specs = [
            AttemptSpec(
                attempt_id=f"b{i}",
                cmd=_make_worker_cmd(0.06, float(i - 1)),
                timeout_sec=3.0,
                secret_token=f"tok-{i}",
            )
            for i in range(4)
        ]
        _, serial_sum = run_naive_serial_baseline(root / "serial", base_specs)
        _, unguard_sum = run_unguarded_concurrent_baseline(root / "unguard", base_specs)

        # 2. Candidate packed rollout
        queue = PackedSlotQueue(root / "state", max_slots=1, max_hold_sec=5.0, poll_interval_sec=0.003)
        runner = IsolatedAttemptRunner(
            root / "packed",
            base_env={**os.environ, "HOST_SECRET_TOKEN": "top-secret-host-value"},
        )
        harness = PackedRolloutHarness(
            sandbox_root=root / "packed",
            slot_queue=queue,
            runner=runner,
            write_reward_fn=write_reward_atomic,
            read_reward_fn=read_verified_reward,
        )
        cand_specs = [
            AttemptSpec(
                attempt_id=f"a{i}",
                cmd=_make_worker_cmd(0.08, float(i * 2 - 2)),
                timeout_sec=3.0,
                secret_token=f"sec-{i}",
            )
            for i in range(4)
        ]
        _, packed_sum = harness.run_packed_batch(cand_specs, acquire_timeout_sec=5.0, hold_sec=3.0)

        # 3. Quick diagnostics on scaling & secret isolation
        probe_spec = AttemptSpec(
            attempt_id="probe",
            cmd=[sys.executable, "-c", "import os; print('LEAK=' + os.environ.get('HOST_SECRET_TOKEN', ''))"],
            timeout_sec=2.0,
        )
        probe_res = runner.run_attempt(probe_spec)
        secret_leaked = "top-secret-host-value" in probe_res.stdout

        scale_neg = scale_reward(-2.0, valid=True)
        scale_zero = scale_reward(0.0, valid=True)
        scale_invalid = scale_reward(3.0, valid=False)

        report = {
            "baselines": {
                "naive_serial": serial_sum,
                "unguarded_concurrent": unguard_sum,
            },
            "candidate_packed": packed_sum,
            "diagnostics": {
                "secret_leaked": secret_leaked,
                "scale_neg2": round(scale_neg, 4),
                "scale_0": round(scale_zero, 4),
                "scale_invalid": round(scale_invalid, 4),
                "queue_stats": queue.stats(),
            },
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
