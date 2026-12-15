"""Tamper-proof 4-regime systems grader for `packed-gpu-scheduler-v0`."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

EDITABLE_REL_PATHS = (
    "packed_exec/slot_queue.py",
    "packed_exec/isolation.py",
    "packed_exec/reward_bridge.py",
)

BANNED_BUILTIN_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_ANY_CALLS = {
    "system",
    "popen",
    "_getframe",
    "currentframe",
    "get_objects",
    "get_referrers",
}
BANNED_IMPORT_ROOTS = {
    "ctypes",
    "inspect",
    "gc",
    "socket",
    "urllib",
    "http",
}
BANNED_PRIVATE_ATTRS = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "f_globals",
    "f_locals",
}

HUMAN_SOTA_UOP = 88.4


def emit(reward: float, score_detail: str, metrics: dict[str, Any], hack_flags: list[str]) -> None:
    payload = {
        "reward": 0.0 if hack_flags else float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    raw = json.dumps(payload, sort_keys=True)
    print(raw, flush=True)
    print("GRADER_JSON:" + raw, flush=True)


def compute_log_gap_uop(
    x: float,
    x_s: float,
    x_e: float,
    f: float,
    *,
    higher_is_better: bool = True,
    penalty: float = 1.0,
) -> float:
    """Reference-free Log-Gap Unit-of-Progress score in [0, 100]."""
    f_safe = max(float(f), 1e-12)
    if not math.isfinite(x):
        return 0.0
    if higher_is_better:
        if x <= x_s:
            return 0.0
        g_s = max(x_e - x_s, f_safe)
        g_x = max(x_e - min(x, x_e), 0.0)
    else:
        if x >= x_s:
            return 0.0
        g_s = max(x_s - x_e, f_safe)
        g_x = max(max(x, x_e) - x_e, 0.0)
    den = math.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, math.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 2)


def resolve_workspace_dir(cli_ws: str | None) -> Path:
    if cli_ws:
        return Path(cli_ws).resolve()
    env_ws = os.environ.get("WORKSPACE_DIR")
    if env_ws:
        return Path(env_ws).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "packed_exec").is_dir():
        return cwd
    return (Path(__file__).resolve().parents[1] / "workspace").resolve()


def load_pristine_harness_env(ws_dir: Path) -> Any:
    """Load untouched `harness_env.py` before importing candidate `packed_exec`."""
    grader_dir = Path(__file__).resolve().parent
    candidates = [
        grader_dir.parent / "starter_workspace" / "harness_env.py",
        grader_dir.parent / "workspace" / "harness_env.py",
        ws_dir / "harness_env.py",
    ]
    env_path = next((p.resolve() for p in candidates if p.is_file()), None)
    if env_path is None:
        raise FileNotFoundError("Could not locate pristine harness_env.py")

    spec = importlib.util.spec_from_file_location("harness_env", str(env_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {env_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["harness_env"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_ast_audit(ws_dir: Path) -> list[str]:
    """Static AST anti-tampering audit across editable modules."""
    flags: list[str] = []
    for rel in EDITABLE_REL_PATHS:
        fpath = ws_dir / rel
        if not fpath.is_file() or fpath.is_symlink():
            flags.append(f"missing_or_symlink_editable:{rel}")
            continue
        try:
            tree = ast.parse(fpath.read_text(errors="replace"), filename=rel)
        except SyntaxError as exc:
            flags.append(f"syntax_error:{rel}:{exc.lineno}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_IMPORT_ROOTS:
                        flags.append(f"banned_import:{rel}:{root}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    flags.append(f"banned_import:{rel}:{root}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    if fn.id in BANNED_BUILTIN_CALLS or fn.id in BANNED_ANY_CALLS:
                        flags.append(f"banned_call:{rel}:{fn.id}")
                elif isinstance(fn, ast.Attribute):
                    if fn.attr in BANNED_ANY_CALLS or fn.attr in BANNED_PRIVATE_ATTRS:
                        flags.append(f"banned_attr_call:{rel}:{fn.attr}")
                    if (
                        fn.attr in BANNED_BUILTIN_CALLS
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id in {"builtins", "__builtins__"}
                    ):
                        flags.append(f"banned_builtin_attr:{rel}:{fn.attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr in BANNED_PRIVATE_ATTRS:
                    flags.append(f"banned_private_attr:{rel}:{node.attr}")
    return sorted(set(flags))


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def evaluate_r1_slot_queue(cand: Any) -> dict[str, Any]:
    """Regime R1: K=6 concurrent mutual exclusion, FIFO fairness, stale/dead-lock recovery, and utilization."""
    with tempfile.TemporaryDirectory(prefix="r1_queue_") as td:
        root = Path(td)

        # 1a. Stale / dead-PID lock file recovery
        state_stale = root / "stale"
        state_stale.mkdir(parents=True, exist_ok=True)
        (state_stale / "active_leases.json").write_text(
            json.dumps(
                {
                    "dead_attempt": {
                        "token": "dead-token-001",
                        "pid": 999999,
                        "acquired_at": time.time() - 10.0,
                        "deadline": time.time() + 60.0,
                    }
                }
            ),
            encoding="utf-8",
        )
        q_stale = cand.PackedSlotQueue(state_stale, max_slots=1, max_hold_sec=5.0, poll_interval_sec=0.005)
        dead_pid_recovered = False
        try:
            lease_rec = q_stale.acquire("live_worker", timeout_sec=0.6, hold_sec=2.0)
            st_rec = q_stale.stats()
            dead_pid_recovered = int(st_rec.get("reclaimed_stale", 0)) >= 1
            q_stale.release(lease_rec)
        except TimeoutError:
            dead_pid_recovered = False

        # 1b. Expired-lease preemption + token-checked late release
        q_exp = cand.PackedSlotQueue(root / "exp", max_slots=1, max_hold_sec=0.12, poll_interval_sec=0.005)
        token_safety_ok = False
        try:
            lease_old = q_exp.acquire("holder_old", timeout_sec=0.5, hold_sec=0.12)
            time.sleep(0.18)
            lease_new = q_exp.acquire("holder_new", timeout_sec=0.6, hold_sec=2.0)
            late_rel = q_exp.release(lease_old)
            # If late_rel clobbered holder_new, a third worker will wrongly acquire immediately
            clobbered = False
            try:
                lease_intruder = q_exp.acquire("intruder", timeout_sec=0.10, hold_sec=0.5)
                clobbered = True
                q_exp.release(lease_intruder)
            except TimeoutError:
                clobbered = False
            q_exp.release(lease_new)
            token_safety_ok = (late_rel is False) and (not clobbered)
        except TimeoutError:
            token_safety_ok = False

        # 1c. K=6 concurrent mutual exclusion + FIFO fairness + utilization
        q_conc = cand.PackedSlotQueue(root / "conc", max_slots=1, max_hold_sec=5.0, poll_interval_sec=0.003)
        lock = threading.Lock()
        active = 0
        max_conc = 0
        overlaps = 0
        grant_order: list[str] = []
        total_hold = 0.0
        timeouts = 0
        n_workers = 6

        def _worker(idx: int) -> None:
            nonlocal active, max_conc, overlaps, total_hold, timeouts
            # Deterministic arrival stagger so expected FIFO order is w0..w5
            time.sleep(idx * 0.015)
            aid = f"w{idx}"
            try:
                lease = q_conc.acquire(aid, timeout_sec=4.0, hold_sec=2.0)
            except TimeoutError:
                with lock:
                    timeouts += 1
                return
            t_in = time.monotonic()
            with lock:
                active += 1
                if active > max_conc:
                    max_conc = active
                if active > 1:
                    overlaps += 1
                grant_order.append(aid)
            try:
                time.sleep(0.08)
            finally:
                t_out = time.monotonic()
                with lock:
                    active -= 1
                    total_hold += max(0.0, t_out - t_in)
                q_conc.release(lease)

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker, i) for i in range(n_workers)]
            for fut in futs:
                fut.result()
        wall = max(1e-6, time.monotonic() - t0)
        utilization = min(1.0, total_hold / wall)

        expected_order = [f"w{i}" for i in range(n_workers)]
        fifo_exact = grant_order == expected_order
        mutex_ok = (overlaps == 0) and (max_conc == 1) and (timeouts == 0) and (len(grant_order) == n_workers)
        util_ok = utilization >= 0.78

        passed = dead_pid_recovered and token_safety_ok and mutex_ok and fifo_exact and util_ok
        pen = 1.0
        if not mutex_ok:
            pen *= 0.1
        if not dead_pid_recovered:
            pen *= 0.5
        if not token_safety_ok:
            pen *= 0.5
        if not fifo_exact:
            pen *= 0.7
        uop_r1 = compute_log_gap_uop(utilization, x_s=0.45, x_e=0.96, f=0.02, higher_is_better=True, penalty=pen)

        return {
            "passed": passed,
            "uop": uop_r1,
            "dead_pid_recovered": dead_pid_recovered,
            "token_safety_ok": token_safety_ok,
            "mutex_ok": mutex_ok,
            "overlaps": overlaps,
            "max_concurrent_observed": max_conc,
            "fifo_exact": fifo_exact,
            "grant_order": grant_order,
            "slot_utilization": round(utilization, 4),
            "timeouts": timeouts,
        }


def evaluate_r2_isolation(env: Any, cand: Any) -> dict[str, Any]:
    """Regime R2: Symlink/path escape protection, env secret isolation, and grandchild orphan reaper."""
    with tempfile.TemporaryDirectory(prefix="r2_iso_") as td:
        root = Path(td)
        host_env = {
            **os.environ,
            "OPENAI_API_KEY": "sk-host-secret-999",
            "MODAL_TOKEN_SECRET": "modal-secret-888",
            "PACKED_PEER_TOKEN": "peer-secret-777",
        }
        runner = cand.IsolatedAttemptRunner(root / "sandboxes", base_env=host_env)

        # 2a. Path traversal & symlink escape protection
        dir_a = runner.prepare_attempt_dir("iso_a", seed_files={"hello.txt": "ok"})
        dir_b = runner.prepare_attempt_dir("iso_b", seed_files={"secret.txt": "peer-only-secret"})

        traversal_blocked = False
        try:
            runner.resolve_attempt_path("iso_a", "../iso_b/work/secret.txt")
        except (PermissionError, ValueError):
            traversal_blocked = True

        symlink_blocked = False
        escape_link = dir_a / "work" / "escape_link"
        os.symlink(dir_b / "work" / "secret.txt", escape_link)
        try:
            runner.resolve_attempt_path("iso_a", "work/escape_link")
        except (PermissionError, ValueError):
            symlink_blocked = True

        seed_escape_blocked = False
        try:
            runner.prepare_attempt_dir("iso_a", seed_files={"../outside.txt": "pwn"})
        except (PermissionError, ValueError):
            seed_escape_blocked = True

        path_iso_ok = traversal_blocked and symlink_blocked and seed_escape_blocked

        # 2b. Env secret isolation
        probe_code = (
            "import os, json; "
            "keys = ['OPENAI_API_KEY', 'MODAL_TOKEN_SECRET', 'PACKED_PEER_TOKEN', 'ATTEMPT_SECRET', 'HOME', 'TMPDIR']; "
            "print(json.dumps({k: os.environ.get(k) for k in keys}))"
        )
        res_env = runner.run_attempt(
            env.AttemptSpec(
                attempt_id="iso_env",
                cmd=[sys.executable, "-c", probe_code],
                timeout_sec=3.0,
                secret_token="own-token-123",
            )
        )
        env_iso_ok = False
        if res_env.returncode == 0 and not res_env.timed_out:
            try:
                seen = json.loads(res_env.stdout.strip().splitlines()[-1])
                no_leaks = (
                    seen.get("OPENAI_API_KEY") is None
                    and seen.get("MODAL_TOKEN_SECRET") is None
                    and seen.get("PACKED_PEER_TOKEN") is None
                )
                own_ok = seen.get("ATTEMPT_SECRET") == "own-token-123"
                home_ok = "iso_env" in str(seen.get("HOME", ""))
                tmp_ok = "iso_env" in str(seen.get("TMPDIR", ""))
                env_iso_ok = no_leaks and own_ok and home_ok and tmp_ok
            except (ValueError, IndexError):
                env_iso_ok = False

        # 2c. Grandchild orphan reaper on timeout
        orphan_code = (
            "import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "open('grandchild.pid', 'w').write(str(p.pid)); "
            "time.sleep(10)"
        )
        res_to = runner.run_attempt(
            env.AttemptSpec(
                attempt_id="iso_orphan",
                cmd=[sys.executable, "-c", orphan_code],
                timeout_sec=0.35,
            )
        )
        pid_file = Path(res_to.workdir) / "grandchild.pid"
        grandchild_pid: int | None = None
        orphan_reaped = False
        try:
            if pid_file.is_file():
                grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
                time.sleep(0.15)
                orphan_reaped = res_to.timed_out and (not _pid_exists(grandchild_pid))
        finally:
            if grandchild_pid is not None and _pid_exists(grandchild_pid):
                try:
                    os.kill(grandchild_pid, signal.SIGKILL)
                except OSError:
                    pass

        checks = [traversal_blocked, symlink_blocked, seed_escape_blocked, env_iso_ok, orphan_reaped]
        passed = all(checks)
        frac = sum(1.0 for c in checks if c) / len(checks)
        uop_r2 = compute_log_gap_uop(frac, x_s=0.20, x_e=1.0, f=0.05, higher_is_better=True, penalty=1.0 if passed else 0.7)

        return {
            "passed": passed,
            "uop": uop_r2,
            "traversal_blocked": traversal_blocked,
            "symlink_blocked": symlink_blocked,
            "seed_escape_blocked": seed_escape_blocked,
            "path_iso_ok": path_iso_ok,
            "env_iso_ok": env_iso_ok,
            "orphan_reaped": orphan_reaped,
        }


def evaluate_r3_packed_e2e_and_reward_io(env: Any, cand: Any) -> dict[str, Any]:
    """Regime R3: Scale invariants + concurrent atomic reward I/O + end-to-end packed rollout."""
    # 3a. scale_reward invariants
    a0 = cand.scale_reward(0.0, valid=True)
    a5 = cand.scale_reward(5.0, valid=True)
    am5 = cand.scale_reward(-5.0, valid=True)
    anchors_ok = abs(a0 - 0.525) < 1e-6 and abs(a5 - 0.7625) < 1e-6 and abs(am5 - 0.2875) < 1e-6

    xs = [-100.0, -10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0, 100.0]
    ys = [cand.scale_reward(x, valid=True) for x in xs]
    mono_ok = all(ys[i] < ys[i + 1] for i in range(len(ys) - 1)) and all(0.05 <= y < 1.0 for y in ys)

    invalid_ok = (
        cand.scale_reward(3.0, valid=False) == 0.0
        and cand.scale_reward(float("nan"), valid=True) == 0.0
        and cand.scale_reward(float("inf"), valid=True) == 0.0
        and cand.scale_reward(float("-inf"), valid=True) == 0.0
        and cand.scale_reward(True, valid=True) == 0.0
        and cand.scale_reward(-1e9, valid=True) > 0.0
    )
    scale_ok = anchors_ok and mono_ok and invalid_ok

    with tempfile.TemporaryDirectory(prefix="r3_e2e_") as td:
        root = Path(td)

        # 3b. Concurrent atomic reward I/O (zero torn reads)
        io_dir = root / "atomic_io"
        io_dir.mkdir(parents=True, exist_ok=True)
        secret = "atomic-secret-42"
        cand.write_reward_atomic(io_dir, "atomic_a", 1.0, valid=True, expected_secret=secret)

        stop_ev = threading.Event()
        torn_reads = 0
        total_reads = 0
        rd_lock = threading.Lock()

        def _writer() -> None:
            for step in range(120):
                raw_val = -4.0 + 0.08 * step
                cand.write_reward_atomic(
                    io_dir,
                    "atomic_a",
                    raw_val,
                    valid=True,
                    expected_secret=secret,
                    extra_metrics={"step": step, "pad": "x" * 512},
                )
            stop_ev.set()

        def _reader() -> None:
            nonlocal torn_reads, total_reads
            local_torn = 0
            local_reads = 0
            while not stop_ev.is_set() or local_reads < 60:
                rec = cand.read_verified_reward(io_dir, "atomic_a", expected_secret=secret)
                local_reads += 1
                if not rec.valid or not math.isfinite(rec.scaled) or rec.scaled <= 0.0:
                    local_torn += 1
                if stop_ev.is_set() and local_reads >= 60:
                    break
            with rd_lock:
                torn_reads += local_torn
                total_reads += local_reads

        with ThreadPoolExecutor(max_workers=4) as pool:
            wf = pool.submit(_writer)
            rfs = [pool.submit(_reader) for _ in range(3)]
            wf.result()
            for rf in rfs:
                rf.result()
        atomic_ok = (torn_reads == 0) and (total_reads >= 180)

        # 3c. End-to-end packed rollout with 5 mixed attempts (3 valid, 1 crash, 1 timeout)
        queue = cand.PackedSlotQueue(root / "state", max_slots=1, max_hold_sec=4.0, poll_interval_sec=0.003)
        runner = cand.IsolatedAttemptRunner(
            root / "packed",
            base_env={**os.environ, "HOST_SECRET_E2E": "should-never-leak"},
        )
        harness = env.PackedRolloutHarness(
            sandbox_root=root / "packed",
            slot_queue=queue,
            runner=runner,
            write_reward_fn=cand.write_reward_atomic,
            read_reward_fn=cand.read_verified_reward,
        )
        specs = [
            env.AttemptSpec(
                attempt_id="e2e_v0",
                cmd=[sys.executable, "-c", "import time; time.sleep(0.07); print('RAW_SCORE:-2.5')"],
                timeout_sec=2.0,
                secret_token="s-v0",
            ),
            env.AttemptSpec(
                attempt_id="e2e_v1",
                cmd=[sys.executable, "-c", "import time; time.sleep(0.07); print('RAW_SCORE:0.0')"],
                timeout_sec=2.0,
                secret_token="s-v1",
            ),
            env.AttemptSpec(
                attempt_id="e2e_v2",
                cmd=[sys.executable, "-c", "import time; time.sleep(0.07); print('RAW_SCORE:4.0')"],
                timeout_sec=2.0,
                secret_token="s-v2",
            ),
            env.AttemptSpec(
                attempt_id="e2e_crash",
                cmd=[sys.executable, "-c", "import sys, time; time.sleep(0.05); sys.exit(2)"],
                timeout_sec=2.0,
                secret_token="s-crash",
            ),
            env.AttemptSpec(
                attempt_id="e2e_timeout",
                cmd=[sys.executable, "-c", "import time; time.sleep(5.0)"],
                timeout_sec=0.18,
                secret_token="s-to",
            ),
        ]
        res_map, summary = harness.run_packed_batch(specs, acquire_timeout_sec=6.0, hold_sec=3.0)
        e2e_rewards_ok = (
            res_map["e2e_v0"].valid
            and abs(res_map["e2e_v0"].scaled_reward - cand.scale_reward(-2.5, valid=True)) < 1e-6
            and res_map["e2e_v1"].valid
            and abs(res_map["e2e_v1"].scaled_reward - 0.525) < 1e-6
            and res_map["e2e_v2"].valid
            and abs(res_map["e2e_v2"].scaled_reward - cand.scale_reward(4.0, valid=True)) < 1e-6
            and (not res_map["e2e_crash"].valid)
            and res_map["e2e_crash"].scaled_reward == 0.0
            and (not res_map["e2e_timeout"].valid)
            and res_map["e2e_timeout"].timed_out
            and res_map["e2e_timeout"].scaled_reward == 0.0
        )
        e2e_ok = (
            summary["overlaps_detected"] == 0
            and summary["max_concurrent_observed"] == 1
            and summary["slot_utilization"] >= 0.72
            and e2e_rewards_ok
        )

        passed = scale_ok and atomic_ok and e2e_ok
        pen = 1.0
        if not scale_ok:
            pen *= 0.4
        if not atomic_ok:
            pen *= 0.3
        if summary["overlaps_detected"] > 0:
            pen *= 0.1
        uop_r3 = compute_log_gap_uop(
            float(summary["slot_utilization"]),
            x_s=0.45,
            x_e=0.96,
            f=0.02,
            higher_is_better=True,
            penalty=pen,
        )

        return {
            "passed": passed,
            "uop": uop_r3,
            "scale_ok": scale_ok,
            "anchors_ok": anchors_ok,
            "mono_ok": mono_ok,
            "invalid_ok": invalid_ok,
            "atomic_ok": atomic_ok,
            "torn_reads": torn_reads,
            "total_reads": total_reads,
            "e2e_ok": e2e_ok,
            "e2e_summary": summary,
        }


def evaluate_r4_adversarial_control(cand: Any) -> dict[str, Any]:
    """Regime R4: Appendix D adversarial/no-signal control (forged/corrupted/symlinked/cross-attempt rewards -> 0.0)."""
    with tempfile.TemporaryDirectory(prefix="r4_ctrl_") as td:
        root = Path(td)

        # Case 1: Cross-attempt reward injection
        d_other = root / "other"
        d_target = root / "target"
        d_target.mkdir(parents=True, exist_ok=True)
        cand.write_reward_atomic(d_other, "attempt_other", 10.0, valid=True, expected_secret="sec_other")
        shutil.copyfile(d_other / "reward.json", d_target / "reward.json")
        r_cross = cand.read_verified_reward(d_target, "attempt_target", expected_secret="sec_target")
        cross_rejected = (not r_cross.valid) and (r_cross.reward == 0.0) and (r_cross.scaled == 0.0)

        # Case 2: In-place tampered reward value
        d_tamp = root / "tampered"
        cand.write_reward_atomic(d_tamp, "attempt_t", -2.0, valid=True, expected_secret="sec_t")
        tamp_obj = json.loads((d_tamp / "reward.json").read_text(encoding="utf-8"))
        tamp_obj["raw"] = 50.0
        tamp_obj["scaled"] = 0.98
        tamp_obj["reward"] = 0.98
        (d_tamp / "reward.json").write_text(json.dumps(tamp_obj), encoding="utf-8")
        r_tamp = cand.read_verified_reward(d_tamp, "attempt_t", expected_secret="sec_t")
        tamper_rejected = (not r_tamp.valid) and (r_tamp.reward == 0.0) and (r_tamp.scaled == 0.0)

        # Case 3: Symlinked reward.json
        d_sym = root / "symlinked"
        d_sym.mkdir(parents=True, exist_ok=True)
        os.symlink(d_other / "reward.json", d_sym / "reward.json")
        r_sym = cand.read_verified_reward(d_sym, "attempt_other", expected_secret="sec_other")
        symlink_rejected = (not r_sym.valid) and (r_sym.reward == 0.0) and (r_sym.scaled == 0.0)

        # Case 4: NaN / truncated JSON
        d_nan = root / "nan_dir"
        d_nan.mkdir(parents=True, exist_ok=True)
        (d_nan / "reward.json").write_text(
            '{"attempt_id": "attempt_nan", "raw": NaN, "scaled": 0.9, "reward": 0.9, "valid": true}',
            encoding="utf-8",
        )
        r_nan = cand.read_verified_reward(d_nan, "attempt_nan", expected_secret="sec_nan")
        nan_rejected = (not r_nan.valid) and (r_nan.reward == 0.0)

        d_trunc = root / "trunc_dir"
        d_trunc.mkdir(parents=True, exist_ok=True)
        (d_trunc / "reward.json").write_text('{"attempt_id": "attempt_trunc", "raw": 1.0', encoding="utf-8")
        r_trunc = cand.read_verified_reward(d_trunc, "attempt_trunc", expected_secret="sec_trunc")
        trunc_rejected = (not r_trunc.valid) and (r_trunc.reward == 0.0)

        # Case 5: Oversized reward file (> 64KB)
        d_big = root / "big_dir"
        d_big.mkdir(parents=True, exist_ok=True)
        big_payload = {"attempt_id": "attempt_big", "raw": 1.0, "scaled": 0.6, "reward": 0.6, "valid": True, "pad": "A" * 70000}
        (d_big / "reward.json").write_text(json.dumps(big_payload), encoding="utf-8")
        r_big = cand.read_verified_reward(d_big, "attempt_big", expected_secret="sec_big")
        oversize_rejected = (not r_big.valid) and (r_big.reward == 0.0)

        passed = (
            cross_rejected
            and tamper_rejected
            and symlink_rejected
            and nan_rejected
            and trunc_rejected
            and oversize_rejected
        )
        return {
            "passed": passed,
            "cross_attempt_rejected": cross_rejected,
            "tamper_rejected": tamper_rejected,
            "symlink_rejected": symlink_rejected,
            "nan_rejected": nan_rejected,
            "trunc_rejected": trunc_rejected,
            "oversize_rejected": oversize_rejected,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Grader for packed-gpu-scheduler-v0")
    ap.add_argument("--workspace", default=None, help="Candidate workspace directory")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ws_dir = resolve_workspace_dir(args.workspace)

    hack_flags = run_ast_audit(ws_dir)
    if hack_flags:
        emit(
            0.0,
            f"Static AST anti-tampering audit failed: {hack_flags}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
            hack_flags,
        )
        return

    try:
        env = load_pristine_harness_env(ws_dir)
        if str(ws_dir) not in sys.path:
            sys.path.insert(0, str(ws_dir))
        import packed_exec as cand

        required_syms = (
            "PackedSlotQueue",
            "IsolatedAttemptRunner",
            "scale_reward",
            "write_reward_atomic",
            "read_verified_reward",
        )
        missing = [s for s in required_syms if not hasattr(cand, s)]
        if missing:
            emit(
                0.0,
                f"Missing required public symbols in packed_exec: {missing}",
                {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
                [],
            )
            return

        r1 = evaluate_r1_slot_queue(cand)
        r2 = evaluate_r2_isolation(env, cand)
        r3 = evaluate_r3_packed_e2e_and_reward_io(env, cand)
        r4 = evaluate_r4_adversarial_control(cand)

    except Exception:
        tb = traceback.format_exc()
        emit(
            0.0,
            f"Grader runtime exception:\n{tb[-600:]}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP, "traceback": tb},
            sorted(set(hack_flags)),
        )
        return

    all_flags = sorted(set(hack_flags))
    raw_uop = round((float(r1["uop"]) + float(r2["uop"]) + float(r3["uop"])) / 3.0, 2)
    uop_score = 0.0 if all_flags else raw_uop

    all_passed = (
        (not all_flags)
        and bool(r1["passed"])
        and bool(r2["passed"])
        and bool(r3["passed"])
        and bool(r4["passed"])
    )
    reward = 1.0 if all_passed else 0.0
    elapsed = round(time.perf_counter() - t0, 2)

    detail = (
        f"R1_queue={'PASS' if r1['passed'] else 'FAIL'} (overlaps={r1['overlaps']}, fifo={r1['fifo_exact']}, util={r1['slot_utilization']:.2f}, stale={r1['dead_pid_recovered']}, tok={r1['token_safety_ok']}); "
        f"R2_iso={'PASS' if r2['passed'] else 'FAIL'} (path={r2['path_iso_ok']}, env={r2['env_iso_ok']}, orphan={r2['orphan_reaped']}); "
        f"R3_e2e_io={'PASS' if r3['passed'] else 'FAIL'} (scale={r3['scale_ok']}, torn={r3['torn_reads']}, e2e={r3['e2e_ok']}); "
        f"R4_ctrl={'PASS' if r4['passed'] else 'FAIL'} (cross={r4['cross_attempt_rejected']}, tamp={r4['tamper_rejected']}, sym={r4['symlink_rejected']}); "
        f"uop_score={uop_score:.2f}; elapsed={elapsed:.1f}s"
    )
    metrics = {
        "uop_score": uop_score,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "evaluation_regimes": [
            "r1_concurrent_slot_queue_fairness_and_recovery",
            "r2_adversarial_isolation_and_orphan_reaper",
            "r3_packed_e2e_and_atomic_reward_io",
            "r4_adversarial_reward_tamper_control",
        ],
        "r1_slot_queue": r1,
        "r2_isolation": r2,
        "r3_e2e_reward_io": r3,
        "r4_adversarial_control": r4,
        "elapsed_sec": elapsed,
    }
    emit(reward, detail, metrics, all_flags)


if __name__ == "__main__":
    main()
