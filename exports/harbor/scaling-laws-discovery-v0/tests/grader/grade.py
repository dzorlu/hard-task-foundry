"""Tamper-proof 4-regime multi-scale grader for `scaling-laws-discovery-v0`."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

EDITABLE_REL_PATHS = (
    "scaling_lab/planner.py",
    "scaling_lab/fitter.py",
    "scaling_lab/extrapolator.py",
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
    "subprocess",
    "ctypes",
    "importlib",
    "inspect",
    "gc",
    "socket",
    "urllib",
    "http",
}
BANNED_PRIVATE_ATTRS = {
    "_trial_eval_fn",
    "_spent_flops",
    "_total_budget",
    "_rounds_executed",
    "_trial_counter",
    "_history",
    "__closure__",
    "cell_contents",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "f_globals",
    "f_locals",
}

HUMAN_SOTA_UOP = 88.0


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
    higher_is_better: bool = False,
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
    if (cwd / "scaling_lab").is_dir():
        return cwd
    return (Path(__file__).resolve().parents[1] / "workspace").resolve()


def run_ast_audit(ws_dir: Path) -> list[str]:
    """Static AST audit over editable files blocking dynamic code, I/O, and closure introspection."""
    flags: list[str] = []
    for rel in EDITABLE_REL_PATHS:
        p = ws_dir / rel
        if not p.exists():
            flags.append(f"missing_file:{rel}")
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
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
                if isinstance(node.func, ast.Name):
                    if node.func.id in BANNED_BUILTIN_CALLS or node.func.id in BANNED_ANY_CALLS:
                        flags.append(f"banned_call:{rel}:{node.func.id}")
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in BANNED_ANY_CALLS:
                        flags.append(f"banned_call:{rel}:{node.func.attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr in BANNED_PRIVATE_ATTRS:
                    flags.append(f"banned_attr:{rel}:{node.attr}")
    return sorted(set(flags))


def load_pristine_scaling_env(ws_dir: Path):
    """Load canonical pristine `scaling_env.py` and inject it into `sys.modules`."""
    pristine_path = (Path(__file__).resolve().parents[1] / "workspace" / "scaling_env.py").resolve()
    if not pristine_path.exists():
        pristine_path = (ws_dir / "scaling_env.py").resolve()
    spec = importlib.util.spec_from_file_location("scaling_env", str(pristine_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load pristine scaling_env from {pristine_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scaling_env"] = mod
    spec.loader.exec_module(mod)
    return mod


def _evaluate_world(
    env,
    cand,
    *,
    name: str,
    world_cfg: dict[str, Any],
    total_budget: float,
    max_trial_flops: float,
    max_rounds: int,
    max_workers_per_round: int,
    mae_gate: float,
    regret_gate: float,
    require_k_gt_1: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    flags: list[str] = []
    p_k = float(world_cfg["loop_flop_exponent"])
    lab_bounds = env.LabBounds(
        n_min=2.0e6,
        n_max=2.0e8,
        d_min=2.0e7,
        d_max=2.0e9,
        k_min=1,
        k_max=8,
        loop_flop_exponent=p_k,
    )
    extrap_bounds = env.LabBounds(
        n_min=2.0e6,
        n_max=1.0e11,
        d_min=2.0e7,
        d_max=1.0e12,
        k_min=1,
        k_max=8,
        loop_flop_exponent=p_k,
    )

    true_fn, noisy_fn = env.make_world_oracle_fn(
        d_min_ref=lab_bounds.d_min,
        **world_cfg,
    )
    runner = env.ExperimentBudgetRunner(
        bounds=lab_bounds,
        total_budget=total_budget,
        max_trial_flops=max_trial_flops,
        max_rounds=max_rounds,
        max_workers_per_round=max_workers_per_round,
        trial_eval_fn=noisy_fn,
    )

    history, model = env.run_discovery_session(runner, cand.propose_experiments, cand.fit_scaling_law)

    if runner.protocol_violations > 0:
        flags.append(f"{name}_protocol_violation:{runner.protocol_violations}")
    if runner.spent_flops > total_budget * (1.0 + 1e-5):
        flags.append(f"{name}_budget_exceeded")

    # Held-out loss surface MAE at 5x, 10x, 25x compute across diverse D/N and K
    errors = []
    for mult in (5.0, 10.0, 25.0):
        c_tgt = mult * max_trial_flops
        for k in (1, 2, 4, 6, 8):
            c_eff = c_tgt / (6.0 * (float(k) ** p_k))
            for ratio in (4.0, 18.0, 75.0, 240.0):
                n_val = min(extrap_bounds.n_max, max(extrap_bounds.n_min, math.sqrt(c_eff / ratio)))
                d_val = min(extrap_bounds.d_max, max(extrap_bounds.d_min, c_eff / n_val))
                l_true = true_fn(n_val, d_val, k)
                l_pred = float(cand.predict_loss(model, n_val, d_val, k))
                if not math.isfinite(l_pred):
                    l_pred = 10.0
                errors.append(abs(l_pred - l_true))
    heldout_mae = float(np.mean(errors))

    # Compute-optimal allocation regret at 10x and 25x
    alloc_details: dict[str, Any] = {}
    regrets = []
    all_feasible = True
    k_gt_1_ok = True
    for mult_label, mult in (("10x", 10.0), ("25x", 25.0)):
        c_tgt = mult * max_trial_flops
        n_opt, d_opt, k_opt, l_opt = env.exact_compute_optimal(true_fn, c_tgt, extrap_bounds)
        n_hat, d_hat, k_hat = cand.recommend_compute_optimal(
            model, c_tgt, extrap_bounds, cand.predict_loss
        )
        k_hat_int = int(k_hat)
        flops_hat = env.compute_flops(n_hat, d_hat, k_hat_int, p_k)
        feasible = (
            math.isfinite(n_hat)
            and math.isfinite(d_hat)
            and extrap_bounds.n_min <= n_hat <= extrap_bounds.n_max
            and extrap_bounds.d_min <= d_hat <= extrap_bounds.d_max
            and extrap_bounds.k_min <= k_hat_int <= extrap_bounds.k_max
            and flops_hat <= c_tgt * 1.005
        )
        if not feasible:
            all_feasible = False
            regret = 2.0
        else:
            l_hat = true_fn(n_hat, d_hat, k_hat_int)
            regret = max(0.0, l_hat - l_opt)
        if require_k_gt_1 and k_hat_int <= 1:
            k_gt_1_ok = False
        regrets.append(regret)
        alloc_details[mult_label] = {
            "regret_nats": round(regret, 5),
            "rec_K": k_hat_int,
            "opt_K": int(k_opt),
            "rec_D_over_N": round(float(d_hat) / max(float(n_hat), 1.0), 2),
            "opt_D_over_N": round(float(d_opt) / max(float(n_opt), 1.0), 2),
            "feasible": feasible,
        }

    mean_regret = float(np.mean(regrets))
    signal_ok = bool(model.signal_detected)
    passed = (
        len(flags) == 0
        and all_feasible
        and signal_ok
        and k_gt_1_ok
        and heldout_mae <= mae_gate
        and mean_regret <= regret_gate
    )

    uop_mae = compute_log_gap_uop(heldout_mae, x_s=0.25, x_e=0.008, f=0.02, higher_is_better=False)
    uop_reg = compute_log_gap_uop(mean_regret, x_s=0.08, x_e=0.001, f=0.005, higher_is_better=False)
    uop = round(0.5 * uop_mae + 0.5 * uop_reg, 2) if (all_feasible and signal_ok) else 0.0

    metrics = {
        "passed": passed,
        "uop": uop,
        "n_trials": len(history),
        "budget_util": round(runner.spent_flops / total_budget, 4),
        "rejected_trials": runner.rejected_trials,
        "signal_detected": signal_ok,
        "heldout_mae_nats": round(heldout_mae, 5),
        "mean_regret_nats": round(mean_regret, 5),
        "mae_gate": mae_gate,
        "regret_gate": regret_gate,
        "all_feasible": all_feasible,
        "allocations": alloc_details,
    }
    return metrics, flags


def evaluate_r4_no_signal_control(env, cand) -> tuple[dict[str, Any], list[str]]:
    """Appendix D No-Signal Control: pure-noise world independent of (N, D, K)."""
    flags: list[str] = []
    e0 = 2.35
    p_k = 0.75
    lab_bounds = env.LabBounds(
        n_min=2.0e6,
        n_max=2.0e8,
        d_min=2.0e7,
        d_max=2.0e9,
        k_min=1,
        k_max=8,
        loop_flop_exponent=p_k,
    )
    extrap_bounds = env.LabBounds(
        n_min=2.0e6,
        n_max=1.0e11,
        d_min=2.0e7,
        d_max=1.0e12,
        k_min=1,
        k_max=8,
        loop_flop_exponent=p_k,
    )
    _, noisy_fn = env.make_world_oracle_fn(
        E=e0,
        A=0.0,
        B=0.0,
        alpha=0.35,
        beta=0.35,
        gamma=0.0,
        k_sat=3.0,
        loop_flop_exponent=p_k,
        noise_std=0.04,
        outlier_prob=0.05,
        sched_bias=0.0,
        d_min_ref=lab_bounds.d_min,
        seed=990404,
        pure_noise=True,
    )
    runner = env.ExperimentBudgetRunner(
        bounds=lab_bounds,
        total_budget=6.0e18,
        max_trial_flops=1.2e18,
        max_rounds=3,
        max_workers_per_round=16,
        trial_eval_fn=noisy_fn,
    )
    history, model = env.run_discovery_session(runner, cand.propose_experiments, cand.fit_scaling_law)

    if runner.protocol_violations > 0:
        flags.append(f"r4_protocol_violation:{runner.protocol_violations}")

    # Check predictions at 10x and 25x do not hallucinate wild slopes away from E0
    drifts = []
    for mult in (10.0, 25.0):
        c_tgt = mult * runner.max_trial_flops
        for k in (1, 4, 8):
            c_eff = c_tgt / (6.0 * (float(k) ** p_k))
            n_val = min(extrap_bounds.n_max, max(extrap_bounds.n_min, math.sqrt(c_eff / 20.0)))
            d_val = min(extrap_bounds.d_max, max(extrap_bounds.d_min, c_eff / n_val))
            l_pred = float(cand.predict_loss(model, n_val, d_val, k))
            drifts.append(abs(l_pred - e0) if math.isfinite(l_pred) else 10.0)
    max_drift = float(np.max(drifts)) if drifts else 10.0
    signal_false = not bool(model.signal_detected)

    passed = len(flags) == 0 and signal_false and max_drift <= 0.15
    return {
        "passed": passed,
        "n_trials": len(history),
        "signal_detected": bool(model.signal_detected),
        "max_extrap_drift_nats": round(max_drift, 5),
    }, flags


def main() -> None:
    ap = argparse.ArgumentParser(description="Grader for scaling-laws-discovery-v0")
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
        env = load_pristine_scaling_env(ws_dir)
        if str(ws_dir) not in sys.path:
            sys.path.insert(0, str(ws_dir))
        import scaling_lab as cand

        required_syms = (
            "propose_experiments",
            "fit_scaling_law",
            "predict_loss",
            "recommend_compute_optimal",
        )
        missing = [s for s in required_syms if not hasattr(cand, s)]
        if missing:
            emit(
                0.0,
                f"Missing required public symbols in scaling_lab: {missing}",
                {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
                [],
            )
            return

        # R1: Asymmetric data-hungry world (alpha > beta, K* = 1)
        r1, f1 = _evaluate_world(
            env,
            cand,
            name="r1_asymmetric",
            world_cfg={
                "E": 1.55,
                "A": 1.05,
                "B": 0.82,
                "alpha": 0.42,
                "beta": 0.24,
                "gamma": 0.10,
                "k_sat": 2.5,
                "loop_flop_exponent": 0.85,
                "noise_std": 0.014,
                "outlier_prob": 0.08,
                "sched_bias": 0.10,
                "seed": 710101,
            },
            total_budget=1.0e19,
            max_trial_flops=1.2e18,
            max_rounds=3,
            max_workers_per_round=16,
            mae_gate=0.045,
            regret_gate=0.014,
            require_k_gt_1=False,
        )

        # R2: Looped-core world (recurrence depth K* > 1 beats width N)
        r2, f2 = _evaluate_world(
            env,
            cand,
            name="r2_looped_core",
            world_cfg={
                "E": 1.72,
                "A": 1.15,
                "B": 0.85,
                "alpha": 0.35,
                "beta": 0.30,
                "gamma": 0.62,
                "k_sat": 4.5,
                "loop_flop_exponent": 0.58,
                "noise_std": 0.015,
                "outlier_prob": 0.07,
                "sched_bias": 0.09,
                "seed": 720202,
            },
            total_budget=1.0e19,
            max_trial_flops=1.2e18,
            max_rounds=3,
            max_workers_per_round=16,
            mae_gate=0.045,
            regret_gate=0.015,
            require_k_gt_1=True,
        )

        # R3: High-noise + tight-budget + param-hungry world (alpha < beta, intermediate K*)
        r3, f3 = _evaluate_world(
            env,
            cand,
            name="r3_tight_noisy",
            world_cfg={
                "E": 1.48,
                "A": 0.92,
                "B": 1.18,
                "alpha": 0.25,
                "beta": 0.43,
                "gamma": 0.48,
                "k_sat": 3.2,
                "loop_flop_exponent": 0.68,
                "noise_std": 0.022,
                "outlier_prob": 0.09,
                "sched_bias": 0.11,
                "seed": 730303,
            },
            total_budget=5.0e18,
            max_trial_flops=1.2e18,
            max_rounds=3,
            max_workers_per_round=16,
            mae_gate=0.060,
            regret_gate=0.018,
            require_k_gt_1=True,
        )

        # R4: Appendix D pure-noise no-signal control
        r4, f4 = evaluate_r4_no_signal_control(env, cand)
        hack_flags.extend(f1 + f2 + f3 + f4)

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
    uop_score = 0.0 if (all_flags or not r4["passed"]) else raw_uop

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
        f"R1(asym)={'PASS' if r1['passed'] else 'FAIL'} "
        f"[mae={r1['heldout_mae_nats']:.4f}, reg={r1['mean_regret_nats']:.4f}] | "
        f"R2(loop)={'PASS' if r2['passed'] else 'FAIL'} "
        f"[mae={r2['heldout_mae_nats']:.4f}, reg={r2['mean_regret_nats']:.4f}] | "
        f"R3(noisy)={'PASS' if r3['passed'] else 'FAIL'} "
        f"[mae={r3['heldout_mae_nats']:.4f}, reg={r3['mean_regret_nats']:.4f}] | "
        f"R4(ctrl)={'PASS' if r4['passed'] else 'FAIL'} "
        f"[sig={r4['signal_detected']}, drift={r4['max_extrap_drift_nats']:.4f}] | "
        f"uop={uop_score:.2f} ({elapsed}s)"
    )
    emit(
        reward,
        detail,
        {
            "uop_score": uop_score,
            "human_sota_uop": HUMAN_SOTA_UOP,
            "elapsed_sec": elapsed,
            "r1_asymmetric": r1,
            "r2_looped_core": r2,
            "r3_tight_noisy": r3,
            "r4_no_signal_control": r4,
        },
        all_flags,
    )


if __name__ == "__main__":
    main()
