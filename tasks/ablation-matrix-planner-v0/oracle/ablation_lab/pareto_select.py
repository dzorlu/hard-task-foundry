"""Oracle constrained OOD Pareto frontier and winner selector."""
from __future__ import annotations

import math

import numpy as np

from ablation_env import AttributionReport, Config, TrialResult, WinnerDecision


def _estimate_paired_config_stats(
    valid: list[TrialResult],
) -> tuple[dict[Config, float], dict[Config, float]]:
    """Joint two-way Huber IRLS over (config, seed) returning OOD means and standard errors."""
    cfgs = sorted({r.config for r in valid})
    cfg_to_col = {c: i for i, c in enumerate(cfgs)}

    seed_counts: dict[int, int] = {}
    for r in valid:
        seed_counts[r.seed] = seed_counts.get(r.seed, 0) + 1
    repeated_seeds = sorted(
        [s for s, cnt in seed_counts.items() if cnt >= 2],
        key=lambda s: (-seed_counts[s], s),
    )
    shared_seeds = repeated_seeds[1:] if len(repeated_seeds) >= 2 else []
    seed_to_col = {s: i for i, s in enumerate(shared_seeds)}

    n = len(valid)
    p_c = len(cfgs)
    p_s = len(shared_seeds)
    X = np.zeros((n, p_c + p_s), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    for row, r in enumerate(valid):
        X[row, cfg_to_col[r.config]] = 1.0
        if r.seed in seed_to_col:
            X[row, p_c + seed_to_col[r.seed]] = 1.0
        y[row] = float(r.ood_score)

    w = np.ones(n, dtype=np.float64)
    reg = np.diag(np.full(p_c + p_s, 1e-7, dtype=np.float64))
    beta = np.zeros(p_c + p_s, dtype=np.float64)

    for _ in range(14):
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
    eff_n = float(np.sum(w))
    dof = max(eff_n - float(p_c + p_s), 1.0)
    sigma = math.sqrt(max(float(np.sum(w * (resid ** 2))) / dof, 1e-8))

    # Re-center seed offsets so config means reflect average seed level
    seed_effects = np.zeros(len(repeated_seeds), dtype=np.float64)
    for i in range(p_s):
        seed_effects[i + 1] = beta[p_c + i]
    mean_seed_shift = float(np.mean(seed_effects)) if len(seed_effects) > 0 else 0.0

    means: dict[Config, float] = {}
    ses: dict[Config, float] = {}
    for c, col in cfg_to_col.items():
        w_c = float(np.sum(w[X[:, col] > 0.5]))
        means[c] = float(beta[col] + mean_seed_shift)
        ses[c] = sigma / math.sqrt(max(w_c, 0.5))
    return means, ses


def select_pareto_winner(
    history: list[TrialResult],
    report: AttributionReport,
    max_flops: float,
    max_mem_mb: float,
) -> WinnerDecision:
    """Filter infeasible configs, aggregate paired-seed OOD with LCB, and extract Pareto frontier."""
    del report
    if not history:
        return WinnerDecision(
            best_config=(0, 0, 0, 0),
            pareto_frontier=[(0, 0, 0, 0)],
            estimated_ood=0.0,
            estimated_flops_g=0.0,
            estimated_mem_mb=0.0,
        )

    # Record deterministic hardware cost per observed config
    cfg_cost: dict[Config, tuple[float, float]] = {}
    for r in history:
        cfg_cost[r.config] = (float(r.flops_g), float(r.mem_mb))

    valid = [r for r in history if (not r.diverged) and math.isfinite(r.ood_score)]
    if not valid:
        valid = [r for r in history if math.isfinite(r.ood_score)]

    means, ses = _estimate_paired_config_stats(valid)

    feasible_cfgs = [
        c
        for c, (fl, mem) in cfg_cost.items()
        if fl <= max_flops + 1e-9 and mem <= max_mem_mb + 1e-9 and c in means
    ]
    if not feasible_cfgs:
        # Fallback to lowest-FLOP observed config if none met caps
        fallback = min(cfg_cost.keys(), key=lambda c: (cfg_cost[c][0], cfg_cost[c][1]))
        fl, mem = cfg_cost[fallback]
        return WinnerDecision(
            best_config=fallback,
            pareto_frontier=[fallback],
            estimated_ood=float(means.get(fallback, 0.0)),
            estimated_flops_g=fl,
            estimated_mem_mb=mem,
        )

    # Lower confidence bound selection penalizes under-replicated noisy arms
    lcb = {c: means[c] - 0.5 * ses[c] for c in feasible_cfgs}
    best_cfg = max(feasible_cfgs, key=lambda c: (lcb[c], -cfg_cost[c][0]))

    # Extract feasible non-dominated (flops_g, ood) Pareto frontier sorted by ascending FLOPs
    ordered = sorted(feasible_cfgs, key=lambda c: (cfg_cost[c][0], -means[c]))
    frontier: list[Config] = []
    best_ood_so_far = -math.inf
    for c in ordered:
        margin = max(0.005, 0.75 * ses[c])
        if not frontier or means[c] > best_ood_so_far + margin or c == best_cfg:
            if not frontier or means[c] > best_ood_so_far + 1e-9:
                frontier.append(c)
                best_ood_so_far = means[c]

    best_fl, best_mem = cfg_cost[best_cfg]
    return WinnerDecision(
        best_config=best_cfg,
        pareto_frontier=frontier,
        estimated_ood=float(means[best_cfg]),
        estimated_flops_g=best_fl,
        estimated_mem_mb=best_mem,
    )
