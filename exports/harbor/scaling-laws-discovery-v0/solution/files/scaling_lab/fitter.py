"""Oracle robust parametric scaling-law estimator with outlier rejection & signal detection."""
from __future__ import annotations

import math

import numpy as np

from scaling_env import LabBounds, ScalingLawModel, TrialResult

_N0 = 1.0e7
_D0 = 1.0e8


def _loop_factor(k_arr: np.ndarray, k_sat: float) -> np.ndarray:
    km1 = np.maximum(k_arr - 1.0, 0.0)
    return 1.0 + (k_sat * km1) / (k_sat + km1)


def _solve_bounded_wls(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    ridge: np.ndarray,
) -> np.ndarray:
    """Fast active-set bounded weighted least squares for linear parameters."""
    sw = np.sqrt(np.maximum(w, 1e-9))
    Xw = X * sw[:, None]
    yw = y * sw
    G = Xw.T @ Xw + np.diag(ridge)
    rhs = Xw.T @ yw

    p = X.shape[1]
    fixed = np.zeros(p, dtype=bool)
    vals = np.zeros(p, dtype=np.float64)

    for _ in range(6):
        free = ~fixed
        if not np.any(free):
            break
        rhs_eff = rhs[free] - G[np.ix_(free, fixed)] @ vals[fixed] if np.any(fixed) else rhs[free]
        try:
            sol = np.linalg.solve(G[np.ix_(free, free)], rhs_eff)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(G[np.ix_(free, free)], rhs_eff, rcond=None)
        vals[free] = sol

        viol_lo = free & (vals < bounds_lo)
        viol_hi = free & (vals > bounds_hi)
        if not (np.any(viol_lo) or np.any(viol_hi)):
            break
        if np.any(viol_lo):
            idx = int(np.where(viol_lo)[0][np.argmin(vals[viol_lo] - bounds_lo[viol_lo])])
            fixed[idx] = True
            vals[idx] = bounds_lo[idx]
        else:
            idx = int(np.where(viol_hi)[0][np.argmax(vals[viol_hi] - bounds_hi[viol_hi])])
            fixed[idx] = True
            vals[idx] = bounds_hi[idx]

    return np.clip(vals, bounds_lo, bounds_hi)


def _huber_loss(resid: np.ndarray, delta: float) -> float:
    a = np.abs(resid)
    quad = np.minimum(a, delta)
    lin = a - quad
    return float(np.sum(0.5 * quad * quad + delta * lin))


def _fit_given_arrays(
    n_arr: np.ndarray,
    d_arr: np.ndarray,
    k_arr: np.ndarray,
    y_arr: np.ndarray,
    d_min_ref: float,
    *,
    fast_mode: bool = False,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Variable-projection IRLS Huber estimator for `(E, A, B, c_s, alpha, beta, gamma, k_sat)`."""
    n_norm = np.maximum(n_arr / _N0, 1e-6)
    d_norm = np.maximum(d_arr / _D0, 1e-6)
    sched_feat = np.maximum(d_arr / max(d_min_ref, 1.0), 1.0) ** (-0.85)
    has_k_var = len(np.unique(k_arr)) >= 2

    lo_lin = np.array([0.10, 0.0, 0.0, 0.0], dtype=np.float64)
    hi_lin = np.array([5.5, 8.0, 8.0, 0.25], dtype=np.float64)
    ridge = np.array([1e-8, 1e-8, 1e-8, 5e-4], dtype=np.float64)

    ones = np.ones_like(y_arr)
    w_init = np.ones_like(y_arr)
    delta_coarse = 0.045

    def eval_theta(
        alpha: float,
        beta: float,
        gamma: float,
        k_sat: float,
        w: np.ndarray,
        delta: float,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        fk = _loop_factor(k_arr, k_sat) if has_k_var else ones
        x_n = (n_norm ** (-alpha)) * (fk ** (-gamma))
        x_d = d_norm ** (-beta)
        X = np.column_stack([ones, x_n, x_d, sched_feat])
        lin = _solve_bounded_wls(X, y_arr, w, lo_lin, hi_lin, ridge)
        pred = X @ lin
        resid = y_arr - pred
        # Gentle prior preventing degenerate exponent runaway in high-noise / tight-budget regimes
        reg = 1.5e-4 * ((alpha - 0.35) ** 2 + (beta - 0.35) ** 2 + 0.5 * (gamma - 0.35) ** 2)
        loss = _huber_loss(resid, delta) + reg
        return loss, lin, resid

    # Stage 1: Coarse multi-start grid
    if fast_mode:
        alphas = (0.22, 0.34, 0.46)
        betas = (0.22, 0.34, 0.46)
        gammas = (0.10, 0.45) if has_k_var else (0.0,)
        ksats = (3.5,) if has_k_var else (3.0,)
    else:
        alphas = (0.20, 0.30, 0.40, 0.50)
        betas = (0.20, 0.30, 0.40, 0.50)
        gammas = (0.08, 0.32, 0.58) if has_k_var else (0.0,)
        ksats = (1.8, 4.0, 7.0) if has_k_var else (3.0,)

    scored: list[tuple[float, tuple[float, float, float, float]]] = []
    for a in alphas:
        for b in betas:
            for g in gammas:
                for ks in ksats:
                    val, _, _ = eval_theta(a, b, g, ks, w_init, delta_coarse)
                    scored.append((val, (a, b, g, ks)))

    scored.sort(key=lambda item: item[0])
    n_seeds = 1 if fast_mode else 4
    seeds = [item[1] for item in scored[:n_seeds]]

    # Stage 2: IRLS Huber + coordinate pattern search refinement
    best_obj = float("inf")
    best_params: dict[str, float] = {}
    best_resid = np.zeros_like(y_arr)
    best_w = np.ones_like(y_arr)

    n_irls = 2 if fast_mode else 3
    n_shrink = 4 if fast_mode else 8

    for seed_theta in seeds:
        theta = np.array(
            [seed_theta[0], seed_theta[1], seed_theta[2], math.log(max(seed_theta[3], 0.4))],
            dtype=np.float64,
        )
        t_lo = np.array([0.12, 0.12, 0.0, math.log(0.6)], dtype=np.float64)
        t_hi = np.array([0.65, 0.65, 1.10 if has_k_var else 0.0, math.log(15.0)], dtype=np.float64)
        w = np.ones_like(y_arr)
        delta = 0.045

        for _ in range(n_irls):
            steps = np.array([0.06, 0.06, 0.09 if has_k_var else 0.0, 0.30 if has_k_var else 0.0])
            cur_loss, cur_lin, cur_resid = eval_theta(
                float(theta[0]), float(theta[1]), float(theta[2]), math.exp(float(theta[3])), w, delta
            )
            for _ in range(n_shrink):
                improved = False
                dims = (0, 1, 2, 3) if has_k_var else (0, 1)
                for dim in dims:
                    step = steps[dim]
                    if step <= 1e-4:
                        continue
                    for sgn in (-1.0, 1.0):
                        cand = theta.copy()
                        cand[dim] = float(np.clip(cand[dim] + sgn * step, t_lo[dim], t_hi[dim]))
                        if abs(cand[dim] - theta[dim]) < 1e-8:
                            continue
                        val, lin, resid = eval_theta(
                            float(cand[0]), float(cand[1]), float(cand[2]), math.exp(float(cand[3])), w, delta
                        )
                        if val < cur_loss - 1e-9:
                            theta = cand
                            cur_loss, cur_lin, cur_resid = val, lin, resid
                            improved = True
                            break
                if not improved:
                    steps *= 0.5

            mad = float(np.median(np.abs(cur_resid - np.median(cur_resid))))
            sigma = max(1.4826 * mad, 0.010)
            delta = max(1.345 * sigma, 0.018)
            abs_r = np.abs(cur_resid)
            w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
            w = np.where(abs_r > max(3.5 * sigma, 0.14), 0.01 * w, w)

        final_loss, final_lin, final_resid = eval_theta(
            float(theta[0]), float(theta[1]), float(theta[2]), math.exp(float(theta[3])), w, delta
        )
        if final_loss < best_obj:
            best_obj = final_loss
            best_resid = final_resid
            best_w = w
            best_params = {
                "E": float(final_lin[0]),
                "A": float(final_lin[1]),
                "B": float(final_lin[2]),
                "c_sched": float(final_lin[3]),
                "alpha": float(theta[0]),
                "beta": float(theta[1]),
                "gamma": float(theta[2]) if has_k_var else 0.0,
                "k_sat": float(math.exp(float(theta[3]))),
            }

    return best_params, best_resid, best_w


def _predict_with_params(params: dict[str, float], N: float, D: float, K: int) -> float:
    e_val = float(params.get("E", 2.0))
    a_val = float(params.get("A", 0.0))
    b_val = float(params.get("B", 0.0))
    alpha = float(params.get("alpha", 0.35))
    beta = float(params.get("beta", 0.35))
    gamma = float(params.get("gamma", 0.0))
    k_sat = max(float(params.get("k_sat", 3.0)), 1e-3)

    n_val = max(float(N), 1.0)
    d_val = max(float(D), 1.0)
    k_val = max(int(K), 1)
    fk = 1.0 + (k_sat * (k_val - 1.0)) / (k_sat + (k_val - 1.0))
    return float(
        e_val
        + a_val * ((n_val / _N0) ** (-alpha)) * (fk ** (-gamma))
        + b_val * ((d_val / _D0) ** (-beta))
    )


def fit_scaling_law(trials: list[TrialResult], bounds: LabBounds) -> ScalingLawModel:
    """Fit a robust saturating scaling law with outlier rejection and CV signal detection."""
    if len(trials) < 6:
        med_l = float(np.median([t.loss for t in trials])) if trials else 2.5
        return ScalingLawModel(
            params={"E": med_l, "A": 0.0, "B": 0.0, "alpha": 0.3, "beta": 0.3, "gamma": 0.0, "k_sat": 3.0},
            loop_flop_exponent=bounds.loop_flop_exponent,
            signal_detected=False,
            r2_excess=0.0,
            n_trials_used=len(trials),
            n_outliers_rejected=0,
        )

    n_arr = np.array([t.N for t in trials], dtype=np.float64)
    d_arr = np.array([t.D for t in trials], dtype=np.float64)
    k_arr = np.array([t.K for t in trials], dtype=np.float64)
    y_arr = np.array([t.loss for t in trials], dtype=np.float64)

    params, resid, _ = _fit_given_arrays(n_arr, d_arr, k_arr, y_arr, bounds.d_min, fast_mode=False)

    mad = float(np.median(np.abs(resid - np.median(resid))))
    sigma_hat = max(1.4826 * mad, 0.012)
    inlier_mask = np.abs(resid) <= max(3.5 * sigma_hat, 0.14)
    n_outliers = int(np.sum(~inlier_mask))

    inlier_idx = np.where(inlier_mask)[0]
    r2_cv = 0.0
    if len(inlier_idx) >= 8:
        n_folds = 4
        cv_preds = np.zeros(len(inlier_idx), dtype=np.float64)
        cv_base = np.zeros(len(inlier_idx), dtype=np.float64)
        for fold in range(n_folds):
            val_pos = np.arange(fold, len(inlier_idx), n_folds)
            tr_pos = np.setdiff1d(np.arange(len(inlier_idx)), val_pos)
            tr_i = inlier_idx[tr_pos]
            va_i = inlier_idx[val_pos]
            fold_params, _, _ = _fit_given_arrays(
                n_arr[tr_i], d_arr[tr_i], k_arr[tr_i], y_arr[tr_i], bounds.d_min, fast_mode=True
            )
            tr_med = float(np.median(y_arr[tr_i]))
            for pos, gi in zip(val_pos, va_i):
                sched_term = float(fold_params.get("c_sched", 0.0)) * (
                    max(float(d_arr[gi]) / max(bounds.d_min, 1.0), 1.0) ** (-0.85)
                )
                cv_preds[pos] = _predict_with_params(
                    fold_params, float(n_arr[gi]), float(d_arr[gi]), int(k_arr[gi])
                ) + sched_term
                cv_base[pos] = tr_med

        y_in = y_arr[inlier_idx]
        ss_res = float(np.sum((y_in - cv_preds) ** 2))
        ss_tot = float(np.sum((y_in - cv_base) ** 2))
        r2_cv = 1.0 - ss_res / max(ss_tot, 1e-12)

    signal_detected = bool(r2_cv >= 0.25 and len(inlier_idx) >= 8)

    if not signal_detected:
        med_in = float(np.median(y_arr[inlier_idx])) if len(inlier_idx) > 0 else float(np.median(y_arr))
        flat_params = {
            "E": med_in,
            "A": 0.0,
            "B": 0.0,
            "c_sched": 0.0,
            "alpha": 0.3,
            "beta": 0.3,
            "gamma": 0.0,
            "k_sat": 3.0,
        }
        return ScalingLawModel(
            params=flat_params,
            loop_flop_exponent=bounds.loop_flop_exponent,
            signal_detected=False,
            r2_excess=float(max(0.0, min(1.0, r2_cv))),
            n_trials_used=len(trials),
            n_outliers_rejected=n_outliers,
            diagnostics={"r2_cv": float(r2_cv), "sigma_hat": float(sigma_hat)},
        )

    return ScalingLawModel(
        params=params,
        loop_flop_exponent=bounds.loop_flop_exponent,
        signal_detected=True,
        r2_excess=float(max(0.0, min(1.0, r2_cv))),
        n_trials_used=len(trials),
        n_outliers_rejected=n_outliers,
        diagnostics={"r2_cv": float(r2_cv), "sigma_hat": float(sigma_hat)},
    )


def predict_loss(model: ScalingLawModel, N: float, D: float, K: int) -> float:
    """Predict asymptotic loss `L(N, D, K)` from a fitted `ScalingLawModel`."""
    if not model.signal_detected:
        return float(model.params.get("E", 2.0))
    return _predict_with_params(model.params, N, D, K)
