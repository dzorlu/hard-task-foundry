"""Oracle paired-seed robust factorial attribution estimator."""
from __future__ import annotations

import math

import numpy as np

from ablation_env import ALL_PAIRS, AttributionReport, TrialResult


def _build_design(
    valid: list[TrialResult],
    shared_seeds: list[int],
    include_factorial: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build design matrix X and target vector y for Huber IRLS."""
    seed_to_col = {s: idx for idx, s in enumerate(shared_seeds)}
    n = len(valid)
    p_fact = 10 if include_factorial else 0
    p_seed = len(shared_seeds)
    X = np.zeros((n, 1 + p_fact + p_seed), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)

    for row, r in enumerate(valid):
        X[row, 0] = 1.0
        if include_factorial:
            for i in range(4):
                X[row, 1 + i] = float(r.config[i])
            for k, (i, j) in enumerate(ALL_PAIRS):
                X[row, 5 + k] = float(r.config[i] * r.config[j])
        if r.seed in seed_to_col:
            X[row, 1 + p_fact + seed_to_col[r.seed]] = 1.0
        y[row] = float(r.ood_score)
    return X, y


def _huber_irls(
    X: np.ndarray,
    y: np.ndarray,
    reg_diag: np.ndarray,
    n_iter: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iteratively reweighted Huber ridge regression for outlier-resistant estimation."""
    n, p = X.shape
    w = np.ones(n, dtype=np.float64)
    reg = np.diag(reg_diag)
    beta = np.zeros(p, dtype=np.float64)

    for _ in range(n_iter):
        Xw = X * w[:, None]
        lhs = Xw.T @ X + reg
        rhs = Xw.T @ y
        try:
            beta = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        resid = y - X @ beta
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med)))
        scale = max(1.4826 * mad, 0.004)
        abs_r = np.abs(resid)
        w = np.where(abs_r <= 2.0 * scale, 1.0, (2.0 * scale) / np.maximum(abs_r, 1e-12))
        w = np.where(abs_r > 4.5 * scale, 0.01, w)

    resid = y - X @ beta
    return beta, w, resid


def estimate_effects(history: list[TrialResult]) -> AttributionReport:
    """Estimate OOD main effects, 2x2 interactions, and statistical significance."""
    valid = [r for r in history if (not r.diverged) and math.isfinite(r.ood_score)]
    if len(valid) < 5:
        return AttributionReport(
            main_effects=(0.0, 0.0, 0.0, 0.0),
            pairwise_interactions={pair: 0.0 for pair in ALL_PAIRS},
            top_interaction=(0, 1, 0.0),
            significant_factors=[],
            any_signal_detected=False,
            notes="insufficient valid trials",
        )

    # Identify seeds appearing >= 2 times; drop most frequent seed as reference
    seed_counts: dict[int, int] = {}
    for r in valid:
        seed_counts[r.seed] = seed_counts.get(r.seed, 0) + 1
    repeated_seeds = sorted(
        [s for s, cnt in seed_counts.items() if cnt >= 2],
        key=lambda s: (-seed_counts[s], s),
    )
    shared_seeds = repeated_seeds[1:] if len(repeated_seeds) >= 2 else []

    X_full, y = _build_design(valid, shared_seeds, include_factorial=True)
    p_full = X_full.shape[1]
    reg_full = np.full(p_full, 1e-7, dtype=np.float64)
    reg_full[1:11] = 1e-5  # tiny ridge on factorial terms for rank safety

    beta, w, resid = _huber_irls(X_full, y, reg_full)

    # Effective degrees of freedom and robust parameter covariance
    Xw = X_full * w[:, None]
    xtx = Xw.T @ X_full + np.diag(reg_full)
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)

    # Effective parameter count via trace of hat matrix
    hat_trace = float(np.trace(xtx_inv @ (Xw.T @ X_full)))
    eff_n = float(np.sum(w))
    dof = max(eff_n - hat_trace, 1.0)
    rss_full = float(np.sum(w * (resid ** 2)))
    sigma2 = max(rss_full / dof, 1e-10)

    # Sandwich-like / standard WLS variance estimate
    cov = sigma2 * xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    t_stats = beta / se

    # Null model (intercept + seed fixed effects only) for overall F-test
    X_null, _ = _build_design(valid, shared_seeds, include_factorial=False)
    reg_null = np.full(X_null.shape[1], 1e-7, dtype=np.float64)
    _, w_null, resid_null = _huber_irls(X_null, y, reg_null)
    # Compare on common robust weights to avoid outlier distortion
    w_cmp = np.minimum(w, w_null)
    rss_null_cmp = float(np.sum(w_cmp * (resid_null ** 2)))
    rss_full_cmp = float(np.sum(w_cmp * (resid ** 2)))
    df_signal = max(hat_trace - float(X_null.shape[1]), 1.0)
    f_stat = max(0.0, (rss_null_cmp - rss_full_cmp) / df_signal) / max(rss_full_cmp / dof, 1e-12)

    main_vals = tuple(float(beta[1 + i]) for i in range(4))
    pair_dict = {pair: float(beta[5 + k]) for k, pair in enumerate(ALL_PAIRS)}

    main_t = [abs(float(t_stats[1 + i])) for i in range(4)]
    pair_t = [abs(float(t_stats[5 + k])) for k in range(6)]
    max_abs_t = max(main_t + pair_t)

    # Family-wise error control across 10 factorial hypotheses + overall F-test
    t_crit = 3.25 if dof >= 15.0 else 3.6
    any_signal = bool(dof >= 4.0 and f_stat > 3.2 and max_abs_t > t_crit)

    sig_set: set[int] = set()
    if any_signal:
        for i in range(4):
            if main_t[i] > t_crit:
                sig_set.add(i)
        for k, (i, j) in enumerate(ALL_PAIRS):
            if pair_t[k] > t_crit:
                sig_set.add(i)
                sig_set.add(j)

    # Top pairwise interaction by |delta| (preferring statistically strong interactions when signal exists)
    if any_signal and max(pair_t) > t_crit:
        best_k = int(np.argmax([abs(float(beta[5 + k])) if pair_t[k] > t_crit else -1.0 for k in range(6)]))
    else:
        best_k = int(np.argmax([abs(float(beta[5 + k])) for k in range(6)]))
    ti, tj = ALL_PAIRS[best_k]
    top_interaction = (ti, tj, float(beta[5 + best_k]))

    return AttributionReport(
        main_effects=main_vals,
        pairwise_interactions=pair_dict,
        top_interaction=top_interaction,
        significant_factors=sorted(sig_set),
        any_signal_detected=any_signal,
        notes=f"paired Huber IRLS (F={f_stat:.2f}, max|t|={max_abs_t:.2f}, dof={dof:.1f})",
    )
