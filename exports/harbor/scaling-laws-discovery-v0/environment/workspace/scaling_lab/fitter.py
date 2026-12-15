"""Baseline scaling-law fitter: naive log-log OLS regression ignoring floor E, K, and outliers."""
from __future__ import annotations

import math

import numpy as np

from scaling_env import LabBounds, ScalingLawModel, TrialResult


def fit_scaling_law(trials: list[TrialResult], bounds: LabBounds) -> ScalingLawModel:
    """Fit a simple log-log linear regression `log(L) = a + b log(N) + c log(D)`."""
    if len(trials) < 3:
        mean_l = float(np.mean([t.loss for t in trials])) if trials else 2.5
        return ScalingLawModel(
            params={"intercept": math.log(max(mean_l, 1e-3)), "coef_n": 0.0, "coef_d": 0.0},
            loop_flop_exponent=bounds.loop_flop_exponent,
            signal_detected=True,
            r2_excess=0.0,
            n_trials_used=len(trials),
            n_outliers_rejected=0,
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
        params={
            "intercept": float(coef[0]),
            "coef_n": float(coef[1]),
            "coef_d": float(coef[2]),
        },
        loop_flop_exponent=bounds.loop_flop_exponent,
        signal_detected=True,
        r2_excess=float(max(0.0, min(1.0, r2))),
        n_trials_used=len(trials),
        n_outliers_rejected=0,
    )


def predict_loss(model: ScalingLawModel, N: float, D: float, K: int) -> float:
    """Predict loss from the log-log OLS model (ignores loop depth K)."""
    del K
    a = float(model.params.get("intercept", 0.9))
    b = float(model.params.get("coef_n", 0.0))
    c = float(model.params.get("coef_d", 0.0))
    log_pred = a + b * math.log(max(float(N), 1.0)) + c * math.log(max(float(D), 1.0))
    return float(math.exp(max(-5.0, min(5.0, log_pred))))
