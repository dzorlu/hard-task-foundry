"""Reference baselines for local benchmarking in `run_local.py` (read-only)."""
from __future__ import annotations

import math

import numpy as np

from scaling_env import ExperimentBudgetRunner, LabBounds, ScalingLawModel, TrialResult, TrialSpec


def baseline_uniform_planner(
    budget_runner: ExperimentBudgetRunner,
    history: list[TrialResult],
    round_idx: int,
) -> list[TrialSpec]:
    """Fixed small-scale uniform grid with K=1."""
    del history
    if round_idx > 0:
        return []
    b = budget_runner.bounds
    n_grid = np.linspace(b.n_min, min(b.n_max, b.n_min * 8.0), 4)
    d_grid = np.linspace(b.d_min, min(b.d_max, b.d_min * 6.0), 4)
    specs: list[TrialSpec] = []
    remaining = budget_runner.remaining_flops
    for n_val in n_grid:
        for d_val in d_grid:
            if len(specs) >= budget_runner.max_workers_per_round:
                break
            spec = TrialSpec(N=float(n_val), D=float(d_val), K=b.k_min)
            cost = budget_runner.compute_flops(spec.N, spec.D, spec.K)
            if budget_runner.is_spec_valid(spec) and cost <= remaining:
                specs.append(spec)
                remaining -= cost
    return specs


def baseline_loglog_fitter(trials: list[TrialResult], bounds: LabBounds) -> ScalingLawModel:
    """Naive log-log OLS regression ignoring irreducible floor E, K, and outliers."""
    if len(trials) < 3:
        mean_l = float(np.mean([t.loss for t in trials])) if trials else 2.5
        return ScalingLawModel(
            params={"intercept": math.log(max(mean_l, 1e-3)), "coef_n": 0.0, "coef_d": 0.0},
            loop_flop_exponent=bounds.loop_flop_exponent,
            signal_detected=True,
            r2_excess=0.0,
            n_trials_used=len(trials),
        )
    log_n = np.array([math.log(max(t.N, 1.0)) for t in trials], dtype=np.float64)
    log_d = np.array([math.log(max(t.D, 1.0)) for t in trials], dtype=np.float64)
    log_l = np.array([math.log(max(t.loss, 1e-4)) for t in trials], dtype=np.float64)
    X = np.column_stack([np.ones_like(log_n), log_n, log_d])
    coef, _, _, _ = np.linalg.lstsq(X, log_l, rcond=None)
    pred_log_l = X @ coef
    ss_res = float(np.sum((log_l - pred_log_l) ** 2))
    ss_tot = float(np.sum((log_l - np.mean(log_l)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return ScalingLawModel(
        params={"intercept": float(coef[0]), "coef_n": float(coef[1]), "coef_d": float(coef[2])},
        loop_flop_exponent=bounds.loop_flop_exponent,
        signal_detected=True,
        r2_excess=float(max(0.0, min(1.0, r2))),
        n_trials_used=len(trials),
    )


def baseline_loglog_predict(model: ScalingLawModel, N: float, D: float, K: int) -> float:
    del K
    a = float(model.params.get("intercept", 0.9))
    b = float(model.params.get("coef_n", 0.0))
    c = float(model.params.get("coef_d", 0.0))
    return float(math.exp(max(-5.0, min(5.0, a + b * math.log(max(N, 1.0)) + c * math.log(max(D, 1.0))))))


def baseline_chinchilla_extrapolator(
    model: ScalingLawModel,
    C_target: float,
    bounds: LabBounds,
    predict_fn=None,
) -> tuple[float, float, int]:
    """Fixed 20-tokens-per-parameter heuristic at K=1."""
    del model, predict_fn
    k_val = int(bounds.k_min)
    c_eff = float(C_target) / (6.0 * (float(k_val) ** bounds.loop_flop_exponent))
    n_val = min(bounds.n_max, max(bounds.n_min, math.sqrt(max(c_eff / 20.0, 1.0))))
    d_val = min(bounds.d_max, max(bounds.d_min, c_eff / n_val))
    return float(n_val), float(d_val), k_val
