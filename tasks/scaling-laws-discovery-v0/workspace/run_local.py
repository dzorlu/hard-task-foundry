"""Local validation benchmark for `scaling-laws-discovery-v0` (read-only)."""
from __future__ import annotations

import json
import math
import time

import numpy as np

from baselines import (
    baseline_chinchilla_extrapolator,
    baseline_loglog_fitter,
    baseline_loglog_predict,
    baseline_uniform_planner,
)
from scaling_env import (
    build_local_dev_world,
    compute_flops,
    exact_compute_optimal,
    run_discovery_session,
)
from scaling_lab import (
    fit_scaling_law,
    predict_loss,
    propose_experiments,
    recommend_compute_optimal,
)


def evaluate_pipeline(label: str, planner_fn, fitter_fn, predict_fn, extrap_fn) -> dict:
    runner, true_fn, extrap_bounds = build_local_dev_world()
    history, model = run_discovery_session(runner, planner_fn, fitter_fn)

    # Held-out loss MAE across 5x, 10x, 25x compute scales and K in {1, 2, 4, 6, 8}
    errors = []
    for mult in (5.0, 10.0, 25.0):
        c_tgt = mult * runner.max_trial_flops
        for k in (1, 2, 4, 6, 8):
            c_eff = c_tgt / (6.0 * (float(k) ** extrap_bounds.loop_flop_exponent))
            for ratio in (5.0, 20.0, 80.0):
                n_val = min(extrap_bounds.n_max, max(extrap_bounds.n_min, math.sqrt(c_eff / ratio)))
                d_val = min(extrap_bounds.d_max, max(extrap_bounds.d_min, c_eff / n_val))
                l_true = true_fn(n_val, d_val, k)
                l_pred = float(predict_fn(model, n_val, d_val, k))
                errors.append(abs(l_pred - l_true))
    heldout_mae = float(np.mean(errors))

    # Compute-optimal allocation regret at 10x and 25x
    regrets = {}
    for mult_name, mult in (("10x", 10.0), ("25x", 25.0)):
        c_tgt = mult * runner.max_trial_flops
        n_opt, d_opt, k_opt, l_opt = exact_compute_optimal(true_fn, c_tgt, extrap_bounds)
        n_hat, d_hat, k_hat = extrap_fn(model, c_tgt, extrap_bounds, predict_fn)
        flops_hat = compute_flops(n_hat, d_hat, k_hat, extrap_bounds.loop_flop_exponent)
        feasible = (
            extrap_bounds.n_min <= n_hat <= extrap_bounds.n_max
            and extrap_bounds.d_min <= d_hat <= extrap_bounds.d_max
            and extrap_bounds.k_min <= int(k_hat) <= extrap_bounds.k_max
            and flops_hat <= c_tgt * 1.005
        )
        l_hat = true_fn(n_hat, d_hat, int(k_hat)) if feasible else l_opt + 2.0
        regrets[mult_name] = {
            "regret_nats": round(l_hat - l_opt, 5),
            "rec_K": int(k_hat),
            "opt_K": int(k_opt),
            "rec_D_over_N": round(d_hat / max(n_hat, 1.0), 2),
            "opt_D_over_N": round(d_opt / max(n_opt, 1.0), 2),
            "feasible": feasible,
        }

    return {
        "label": label,
        "n_trials": len(history),
        "budget_util": round(runner.spent_flops / runner.total_budget, 4),
        "rejected_trials": runner.rejected_trials,
        "protocol_violations": runner.protocol_violations,
        "signal_detected": bool(model.signal_detected),
        "heldout_mae_nats": round(heldout_mae, 5),
        "mean_regret_nats": round(0.5 * (regrets["10x"]["regret_nats"] + regrets["25x"]["regret_nats"]), 5),
        "allocations": regrets,
    }


def main() -> None:
    t0 = time.perf_counter()
    base = evaluate_pipeline(
        "reference_baseline",
        baseline_uniform_planner,
        baseline_loglog_fitter,
        baseline_loglog_predict,
        baseline_chinchilla_extrapolator,
    )
    cand = evaluate_pipeline(
        "candidate",
        propose_experiments,
        fit_scaling_law,
        predict_loss,
        recommend_compute_optimal,
    )
    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "reference_baseline": base,
        "candidate": cand,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
