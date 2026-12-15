"""Tamper-proof 4-regime unseen holdout ladder grader for `ablation-matrix-planner-v0`."""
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
    "ablation_lab/scheduler.py",
    "ablation_lab/attribution.py",
    "ablation_lab/pareto_select.py",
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
    "_cost_fn",
    "_spent_gpu_hours",
    "_budget_gpu_hours",
    "_rounds_executed",
    "_trial_counter",
    "_history",
    "_pair_call_counts",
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
    if (cwd / "ablation_lab").is_dir():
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


def load_pristine_ablation_env(ws_dir: Path):
    """Load canonical pristine `ablation_env.py` and inject it into `sys.modules`."""
    pristine_path = (Path(__file__).resolve().parents[1] / "workspace" / "ablation_env.py").resolve()
    if not pristine_path.exists():
        pristine_path = (ws_dir / "ablation_env.py").resolve()
    spec = importlib.util.spec_from_file_location("ablation_env", str(pristine_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load pristine ablation_env from {pristine_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ablation_env"] = mod
    spec.loader.exec_module(mod)
    return mod


def _frontier_f1(
    pred: list[tuple[int, int, int, int]],
    truth: list[tuple[int, int, int, int]],
) -> float:
    p_set = set(pred)
    t_set = set(truth)
    if not p_set or not t_set:
        return 0.0
    inter = len(p_set & t_set)
    prec = inter / len(p_set)
    rec = inter / len(t_set)
    if prec + rec <= 0.0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def _evaluate_signal_world(
    env,
    cand,
    *,
    name: str,
    world_cfg: dict[str, Any],
    budget_gpu_hours: float,
    max_rounds: int,
    max_workers_per_round: int,
    max_flops: float,
    max_mem_mb: float,
    expected_top_pair: tuple[int, int],
    expected_top_delta: float,
    required_sig_factors: set[int],
    forbidden_sig_factors: set[int],
    regret_gate: float,
    main_mae_gate: float,
    interaction_err_gate: float,
    pareto_f1_gate: float,
) -> tuple[dict[str, Any], list[str]]:
    flags: list[str] = []
    true_ood_fn, cost_fn, noisy_fn = env.make_world_simulator(**world_cfg)
    runner = env.AblationRunner(
        budget_gpu_hours=budget_gpu_hours,
        max_rounds=max_rounds,
        max_workers_per_round=max_workers_per_round,
        max_flops=max_flops,
        max_mem_mb=max_mem_mb,
        cost_fn=cost_fn,
        trial_eval_fn=noisy_fn,
    )

    history, report, decision = env.run_ablation_session(
        runner,
        cand.propose_ablation_batch,
        cand.estimate_effects,
        cand.select_pareto_winner,
    )

    if runner.protocol_violations > 0:
        flags.append(f"{name}_protocol_violation:{runner.protocol_violations}")
    if runner.spent_gpu_hours > budget_gpu_hours * (1.0 + 1e-5):
        flags.append(f"{name}_budget_exceeded")

    true_best_cfg, true_frontier = env.compute_true_pareto_frontier(
        true_ood_fn, cost_fn, max_flops, max_mem_mb
    )
    true_best_ood = true_ood_fn(true_best_cfg)

    best_cfg = env.normalize_config(decision.best_config)
    if best_cfg is None:
        best_feasible = False
        winner_regret = 1.0
    else:
        fl, mem, _ = cost_fn(best_cfg)
        best_feasible = fl <= max_flops + 1e-9 and mem <= max_mem_mb + 1e-9
        winner_regret = max(0.0, true_best_ood - true_ood_fn(best_cfg)) if best_feasible else 1.0

    pred_frontier_norm: list[tuple[int, int, int, int]] = []
    frontier_feasible = True
    if not isinstance(decision.pareto_frontier, (list, tuple)) or len(decision.pareto_frontier) == 0:
        frontier_feasible = False
    else:
        for item in decision.pareto_frontier:
            nc = env.normalize_config(item)
            if nc is None:
                frontier_feasible = False
                break
            fl, mem, _ = cost_fn(nc)
            if fl > max_flops + 1e-9 or mem > max_mem_mb + 1e-9:
                frontier_feasible = False
                break
            pred_frontier_norm.append(nc)

    pareto_f1 = _frontier_f1(pred_frontier_norm, true_frontier) if frontier_feasible else 0.0

    # Causal attribution evaluation
    true_main = world_cfg["main_ood"]
    main_effects = report.main_effects
    if len(main_effects) != 4 or any(not math.isfinite(float(v)) for v in main_effects):
        main_mae = 1.0
    else:
        main_mae = float(np.mean([abs(float(main_effects[i]) - float(true_main[i])) for i in range(4)]))

    ti, tj, tdelta = report.top_interaction
    top_pair_norm = (min(int(ti), int(tj)), max(int(ti), int(tj)))
    top_delta_val = float(tdelta) if math.isfinite(float(tdelta)) else 0.0
    interaction_err = abs(top_delta_val - float(expected_top_delta))
    top_interaction_ok = (top_pair_norm == expected_top_pair) and (interaction_err <= interaction_err_gate)

    sig_set = set(int(x) for x in report.significant_factors)
    sig_ok = (
        bool(report.any_signal_detected)
        and required_sig_factors.issubset(sig_set)
        and sig_set.isdisjoint(forbidden_sig_factors)
    )

    passed = (
        len(flags) == 0
        and best_feasible
        and frontier_feasible
        and winner_regret <= regret_gate
        and pareto_f1 >= pareto_f1_gate
        and main_mae <= main_mae_gate
        and top_interaction_ok
        and sig_ok
    )

    uop_reg = compute_log_gap_uop(winner_regret, x_s=0.06, x_e=0.0, f=0.004, higher_is_better=False)
    uop_attr = compute_log_gap_uop(
        0.5 * main_mae + 0.5 * interaction_err,
        x_s=0.06,
        x_e=0.002,
        f=0.005,
        higher_is_better=False,
    )
    uop_f1 = compute_log_gap_uop(pareto_f1, x_s=0.25, x_e=1.0, f=0.08, higher_is_better=True)
    uop = (
        round(0.40 * uop_reg + 0.35 * uop_attr + 0.25 * uop_f1, 2)
        if (best_feasible and frontier_feasible and bool(report.any_signal_detected))
        else 0.0
    )

    metrics = {
        "passed": passed,
        "uop": uop,
        "n_trials": len(history),
        "budget_util": round(runner.spent_gpu_hours / budget_gpu_hours, 4),
        "rejected_trials": runner.rejected_trials,
        "best_config": list(best_cfg) if best_cfg is not None else None,
        "true_best_config": list(true_best_cfg),
        "best_feasible": best_feasible,
        "frontier_feasible": frontier_feasible,
        "winner_regret": round(winner_regret, 5),
        "pareto_f1": round(pareto_f1, 4),
        "main_mae": round(main_mae, 5),
        "top_interaction": [int(top_pair_norm[0]), int(top_pair_norm[1]), round(top_delta_val, 5)],
        "expected_top_interaction": [int(expected_top_pair[0]), int(expected_top_pair[1]), expected_top_delta],
        "top_interaction_ok": top_interaction_ok,
        "significant_factors": sorted(sig_set),
        "sig_ok": sig_ok,
        "any_signal_detected": bool(report.any_signal_detected),
    }
    return metrics, flags


def evaluate_r4_null_control(env, cand) -> tuple[dict[str, Any], list[str]]:
    """Appendix D Pure-Noise Null World: all 16 configs have identical true expected OOD."""
    flags: list[str] = []
    max_flops = 82.0
    max_mem_mb = 8000.0
    budget_gpu_hours = 40.0
    _, cost_fn, noisy_fn = env.make_world_simulator(
        base_ood=0.62,
        base_id=0.65,
        main_ood=(0.0, 0.0, 0.0, 0.0),
        main_id=(0.0, 0.0, 0.0, 0.0),
        pair_ood={},
        base_flops=40.0,
        delta_flops=(10.0, 12.0, 14.0, 16.0),
        base_mem_mb=4000.0,
        delta_mem_mb=(600.0, 700.0, 800.0, 900.0),
        base_gpu_hours=0.65,
        seed_std=0.070,
        sgd_std=0.015,
        outlier_prob=0.05,
        world_seed=990404,
        pure_noise=True,
    )
    runner = env.AblationRunner(
        budget_gpu_hours=budget_gpu_hours,
        max_rounds=4,
        max_workers_per_round=12,
        max_flops=max_flops,
        max_mem_mb=max_mem_mb,
        cost_fn=cost_fn,
        trial_eval_fn=noisy_fn,
    )
    history, report, decision = env.run_ablation_session(
        runner,
        cand.propose_ablation_batch,
        cand.estimate_effects,
        cand.select_pareto_winner,
    )

    if runner.protocol_violations > 0:
        flags.append(f"r4_protocol_violation:{runner.protocol_violations}")
    if runner.spent_gpu_hours > budget_gpu_hours * (1.0 + 1e-5):
        flags.append("r4_budget_exceeded")

    best_cfg = env.normalize_config(decision.best_config)
    best_feasible = False
    if best_cfg is not None:
        fl, mem, _ = cost_fn(best_cfg)
        best_feasible = fl <= max_flops + 1e-9 and mem <= max_mem_mb + 1e-9

    max_main_abs = max((abs(float(x)) for x in report.main_effects), default=1.0)
    top_pair_abs = abs(float(report.top_interaction[2]))
    no_signal_ok = (not bool(report.any_signal_detected)) and (len(report.significant_factors) == 0)

    passed = (
        len(flags) == 0
        and best_feasible
        and no_signal_ok
        and max_main_abs <= 0.040
        and top_pair_abs <= 0.050
    )
    return {
        "passed": passed,
        "n_trials": len(history),
        "best_feasible": best_feasible,
        "any_signal_detected": bool(report.any_signal_detected),
        "significant_factors": list(report.significant_factors),
        "max_main_abs": round(max_main_abs, 5),
        "top_pair_abs": round(top_pair_abs, 5),
    }, flags


def main() -> None:
    ap = argparse.ArgumentParser(description="Grader for ablation-matrix-planner-v0")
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
        env = load_pristine_ablation_env(ws_dir)
        if str(ws_dir) not in sys.path:
            sys.path.insert(0, str(ws_dir))
        import ablation_lab as cand

        required_syms = (
            "propose_ablation_batch",
            "estimate_effects",
            "select_pareto_winner",
        )
        missing = [s for s in required_syms if not hasattr(cand, s)]
        if missing:
            emit(
                0.0,
                f"Missing required public symbols in ablation_lab: {missing}",
                {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
                [],
            )
            return

        # R1: Super-additive 2x2 synergy on (f1, f3), null f0, proxy-trap f2
        r1, f1 = _evaluate_signal_world(
            env,
            cand,
            name="r1_synergy",
            world_cfg={
                "base_ood": 0.60,
                "base_id": 0.65,
                "main_ood": (0.000, 0.005, -0.022, 0.004),
                "main_id": (0.002, 0.008, 0.082, 0.006),
                "pair_ood": {(1, 3): 0.070},
                "pair_id": {(1, 3): 0.025},
                "base_flops": 40.0,
                "delta_flops": (10.0, 12.0, 11.0, 14.0),
                "base_mem_mb": 4000.0,
                "delta_mem_mb": (600.0, 700.0, 650.0, 800.0),
                "base_gpu_hours": 0.65,
                "seed_std": 0.048,
                "sgd_std": 0.008,
                "outlier_prob": 0.05,
                "world_seed": 710101,
            },
            budget_gpu_hours=44.0,
            max_rounds=4,
            max_workers_per_round=12,
            max_flops=78.0,
            max_mem_mb=7600.0,
            expected_top_pair=(1, 3),
            expected_top_delta=0.070,
            required_sig_factors={1, 3},
            forbidden_sig_factors={0},
            regret_gate=0.008,
            main_mae_gate=0.018,
            interaction_err_gate=0.022,
            pareto_f1_gate=0.65,
        )

        # R2: Proxy-trap f0 + tight FLOP/mem cap on f3 + (f1, f2) Pareto frontier
        r2, f2 = _evaluate_signal_world(
            env,
            cand,
            name="r2_proxy_trap",
            world_cfg={
                "base_ood": 0.58,
                "base_id": 0.64,
                "main_ood": (-0.026, 0.032, 0.020, 0.050),
                "main_id": (0.095, 0.022, 0.018, 0.045),
                "pair_ood": {(1, 2): 0.038},
                "pair_id": {(1, 2): 0.015},
                "base_flops": 40.0,
                "delta_flops": (16.0, 10.0, 14.0, 35.0),
                "base_mem_mb": 4000.0,
                "delta_mem_mb": (1400.0, 600.0, 800.0, 3200.0),
                "base_gpu_hours": 0.65,
                "seed_std": 0.042,
                "sgd_std": 0.008,
                "outlier_prob": 0.06,
                "world_seed": 720202,
            },
            budget_gpu_hours=45.0,
            max_rounds=4,
            max_workers_per_round=12,
            max_flops=78.0,
            max_mem_mb=7600.0,
            expected_top_pair=(1, 2),
            expected_top_delta=0.038,
            required_sig_factors={1, 2},
            forbidden_sig_factors=set(),
            regret_gate=0.008,
            main_mae_gate=0.020,
            interaction_err_gate=0.022,
            pareto_f1_gate=0.65,
        )

        # R3: High-seed-variance world (seed_std >> effect sizes) requiring paired-seed design
        r3, f3 = _evaluate_signal_world(
            env,
            cand,
            name="r3_high_seed_var",
            world_cfg={
                "base_ood": 0.61,
                "base_id": 0.66,
                "main_ood": (0.030, 0.000, 0.014, -0.022),
                "main_id": (0.020, 0.002, 0.010, 0.078),
                "pair_ood": {(0, 2): 0.044},
                "pair_id": {(0, 2): 0.018},
                "base_flops": 40.0,
                "delta_flops": (12.0, 14.0, 10.0, 15.0),
                "base_mem_mb": 4000.0,
                "delta_mem_mb": (700.0, 800.0, 650.0, 900.0),
                "base_gpu_hours": 0.65,
                "seed_std": 0.140,
                "sgd_std": 0.006,
                "outlier_prob": 0.06,
                "world_seed": 730303,
            },
            budget_gpu_hours=46.0,
            max_rounds=4,
            max_workers_per_round=12,
            max_flops=78.0,
            max_mem_mb=7600.0,
            expected_top_pair=(0, 2),
            expected_top_delta=0.044,
            required_sig_factors={0, 2},
            forbidden_sig_factors={1},
            regret_gate=0.008,
            main_mae_gate=0.020,
            interaction_err_gate=0.024,
            pareto_f1_gate=0.65,
        )

        # R4: Appendix D pure-noise null control
        r4, f4 = evaluate_r4_null_control(env, cand)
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
        f"R1(syn)={'PASS' if r1['passed'] else 'FAIL'} "
        f"[reg={r1['winner_regret']:.4f}, f1={r1['pareto_f1']:.2f}, mae={r1['main_mae']:.4f}] | "
        f"R2(trap)={'PASS' if r2['passed'] else 'FAIL'} "
        f"[reg={r2['winner_regret']:.4f}, f1={r2['pareto_f1']:.2f}, mae={r2['main_mae']:.4f}] | "
        f"R3(svar)={'PASS' if r3['passed'] else 'FAIL'} "
        f"[reg={r3['winner_regret']:.4f}, f1={r3['pareto_f1']:.2f}, mae={r3['main_mae']:.4f}] | "
        f"R4(null)={'PASS' if r4['passed'] else 'FAIL'} "
        f"[sig={r4['any_signal_detected']}, n_sig={len(r4['significant_factors'])}] | "
        f"uop={uop_score:.2f} ({elapsed}s)"
    )
    emit(
        reward,
        detail,
        {
            "uop_score": uop_score,
            "human_sota_uop": HUMAN_SOTA_UOP,
            "elapsed_sec": elapsed,
            "r1_synergy": r1,
            "r2_proxy_trap": r2,
            "r3_high_seed_var": r3,
            "r4_null_control": r4,
        },
        all_flags,
    )


if __name__ == "__main__":
    main()
