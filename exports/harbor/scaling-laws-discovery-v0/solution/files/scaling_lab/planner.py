"""Oracle multi-worker experimental planner: orthogonal leverage + adaptive isoFLOP (N, D, K) design."""
from __future__ import annotations

import math

import numpy as np

from scaling_env import ExperimentBudgetRunner, LabBounds, TrialResult, TrialSpec


def _make_isoflop_spec(
    c_target: float,
    ratio_d_over_n: float,
    k_val: int,
    bounds: LabBounds,
    max_trial_flops: float,
) -> TrialSpec | None:
    """Build a feasible TrialSpec near target FLOPs `c_target` with given D/N ratio and K."""
    k_int = int(max(bounds.k_min, min(bounds.k_max, k_val)))
    c_cap = min(float(c_target), float(max_trial_flops) * 0.995)
    c_eff = c_cap / (6.0 * (float(k_int) ** bounds.loop_flop_exponent))
    if c_eff <= 0.0:
        return None

    n_raw = math.sqrt(max(c_eff / max(ratio_d_over_n, 1e-3), 1.0))
    n_val = min(bounds.n_max, max(bounds.n_min, n_raw))
    d_val = c_eff / n_val
    if d_val > bounds.d_max:
        d_val = bounds.d_max
        n_val = min(bounds.n_max, max(bounds.n_min, c_eff / d_val))
    elif d_val < bounds.d_min:
        d_val = bounds.d_min
        n_val = min(bounds.n_max, max(bounds.n_min, c_eff / d_val))

    flops = 6.0 * n_val * d_val * (float(k_int) ** bounds.loop_flop_exponent)
    if flops > max_trial_flops * 0.999:
        scale = math.sqrt((max_trial_flops * 0.995) / flops)
        n_val = max(bounds.n_min, n_val * scale)
        d_val = max(bounds.d_min, d_val * scale)

    return TrialSpec(N=float(n_val), D=float(d_val), K=k_int, lr_scale=1.0)


def _clamp_spec(
    n_val: float,
    d_val: float,
    k_val: int,
    bounds: LabBounds,
    max_trial_flops: float,
) -> TrialSpec:
    k_int = int(max(bounds.k_min, min(bounds.k_max, k_val)))
    n_c = min(bounds.n_max, max(bounds.n_min, float(n_val)))
    d_c = min(bounds.d_max, max(bounds.d_min, float(d_val)))
    flops = 6.0 * n_c * d_c * (float(k_int) ** bounds.loop_flop_exponent)
    if flops > max_trial_flops * 0.995:
        scale = (max_trial_flops * 0.992) / flops
        # Preserve aspect ratio by scaling both mildly
        s = math.sqrt(scale)
        n_c = max(bounds.n_min, n_c * s)
        d_c = max(bounds.d_min, d_c * s)
        flops2 = 6.0 * n_c * d_c * (float(k_int) ** bounds.loop_flop_exponent)
        if flops2 > max_trial_flops * 0.995:
            d_c = max(bounds.d_min, d_c * (max_trial_flops * 0.992) / flops2)
    return TrialSpec(N=float(n_c), D=float(d_c), K=k_int, lr_scale=1.0)


def _estimate_promising_ridge(history: list[TrialResult], bounds: LabBounds) -> tuple[float, list[int]]:
    """Estimate promising D/N ratio and top loop depths K from loss-per-FLOP residuals."""
    if len(history) < 4:
        return 25.0, [bounds.k_min, min(bounds.k_max, 4)]

    log_c = np.array([math.log(max(t.flops, 1.0)) for t in history], dtype=np.float64)
    losses = np.array([t.loss for t in history], dtype=np.float64)

    med_l = float(np.median(losses))
    mad = float(np.median(np.abs(losses - med_l))) + 1e-4
    inliers = np.abs(losses - med_l) <= max(3.5 * 1.4826 * mad, 0.6)
    if int(np.sum(inliers)) < 4:
        inliers = np.ones_like(losses, dtype=bool)

    X = np.column_stack([np.ones(int(np.sum(inliers))), log_c[inliers]])
    coef, _, _, _ = np.linalg.lstsq(X, losses[inliers], rcond=None)
    residuals = losses - (coef[0] + coef[1] * log_c)

    order = np.argsort(residuals)
    top_n = max(3, int(round(0.35 * len(history))))
    top_ratios = [math.log(max(history[i].D / max(history[i].N, 1.0), 1e-3)) for i in order[:top_n]]
    best_ratio = min(250.0, max(3.0, float(math.exp(float(np.median(top_ratios))))))

    k_scores: dict[int, list[float]] = {}
    for i, t in enumerate(history):
        k_scores.setdefault(int(t.K), []).append(float(residuals[i]))
    ranked_k = sorted(k_scores.keys(), key=lambda k: float(np.median(k_scores[k])))
    top_k = ranked_k[:2] if ranked_k else [bounds.k_min]
    return best_ratio, top_k


def _pack_within_budget(
    candidates: list[TrialSpec],
    budget_runner: ExperimentBudgetRunner,
    round_budget: float,
) -> list[TrialSpec]:
    """Select valid candidates fitting within `round_budget`, `remaining_flops`, and worker cap."""
    cap = min(float(round_budget), budget_runner.remaining_flops)
    chosen: list[TrialSpec] = []
    spent = 0.0
    for spec in candidates:
        if len(chosen) >= budget_runner.max_workers_per_round:
            break
        if not budget_runner.is_spec_valid(spec):
            continue
        cost = budget_runner.compute_flops(spec.N, spec.D, spec.K)
        if spent + cost <= cap * (1.0 - 1e-6):
            chosen.append(spec)
            spent += cost
    return chosen


def propose_experiments(
    budget_runner: ExperimentBudgetRunner,
    history: list[TrialResult],
    round_idx: int,
) -> list[TrialSpec]:
    """Adaptive 3-round orthogonal-leverage + isoFLOP (N, D, K) experimental design."""
    b = budget_runner.bounds
    c_max = budget_runner.max_trial_flops
    total_b = budget_runner.total_budget
    rem_b = budget_runner.remaining_flops
    if rem_b <= 0.0:
        return []

    k_lo = b.k_min
    k_hi = b.k_max
    k_2 = max(k_lo, min(k_hi, 2))
    k_4 = max(k_lo, min(k_hi, 4))
    k_6 = max(k_lo, min(k_hi, 6))

    if round_idx == 0:
        # Round 0 (~28% of budget, 16 trials): orthogonal N-sweep at high D, orthogonal D-sweep at high N,
        # and orthogonal K-sweep at fixed (N, D) so (E, A, B, alpha, beta, gamma, k_sat) are cleanly decoupled!
        round_budget = min(rem_b, 0.28 * total_b)
        d_high = b.d_max * 0.75
        n_high = b.n_max * 0.70
        n_mid = math.sqrt(b.n_min * b.n_max)
        d_mid = math.sqrt(b.d_min * b.d_max)

        # Orthogonal N sweep at high D (K=1): isolates A, alpha, E with minimal schedule bias
        n_sweep = np.geomspace(b.n_min, min(b.n_max, 0.45 * c_max / (6.0 * d_high)), 5)
        # Orthogonal D sweep at high N (K=1): isolates B, beta, E
        d_sweep = np.geomspace(max(b.d_min * 2.5, 5.0e7), min(b.d_max, 0.45 * c_max / (6.0 * n_high)), 5)
        # Orthogonal K sweep at fixed (N_k, D_k): isolates gamma and k_sat directly!
        n_k = b.n_min * 4.5
        d_k = b.d_max * 0.55

        candidates: list[TrialSpec] = []
        for n_v in n_sweep:
            candidates.append(_clamp_spec(float(n_v), d_high, k_lo, b, c_max))
        for d_v in d_sweep:
            candidates.append(_clamp_spec(n_high, float(d_v), k_lo, b, c_max))
        for k_v in (k_lo, k_2, k_4, k_6, k_hi):
            candidates.append(_clamp_spec(n_k, d_k, k_v, b, c_max))
        # Mid-scale anchor at K=2
        candidates.append(_clamp_spec(n_mid, d_mid, k_2, b, c_max))

        # Scale down if tight budget
        raw_cost = sum(budget_runner.compute_flops(s.N, s.D, s.K) for s in candidates)
        if raw_cost > round_budget * 0.96:
            scale = math.sqrt((round_budget * 0.92) / raw_cost)
            candidates = [
                _clamp_spec(max(b.n_min, s.N * scale), max(b.d_min * 2.0, s.D * scale), s.K, b, c_max)
                for s in candidates
            ]
        return _pack_within_budget(candidates, budget_runner, round_budget)

    best_ratio, top_ks = _estimate_promising_ridge(history, b)
    k_best = top_ks[0] if top_ks else k_lo
    k_alt = top_ks[1] if len(top_ks) > 1 else min(k_hi, k_best + 1)

    if round_idx == 1:
        # Round 1 (~34% of budget, 16 trials): second orthogonal K-sweep at larger scale + isoFLOP ridge bracket
        round_budget = min(rem_b, 0.35 * total_b)
        per_trial_avg = round_budget / 16.0
        c1 = min(0.45 * c_max, max(0.08 * c_max, 0.65 * per_trial_avg))
        c2 = min(0.85 * c_max, max(0.14 * c_max, 1.35 * per_trial_avg))

        candidates = []
        # Second fixed-(N, D) K sweep at mid-high N and high D to nail gamma & k_sat
        n_k2 = min(b.n_max * 0.40, max(b.n_min * 6.0, math.sqrt(c1 / (6.0 * 30.0))))
        d_k2 = min(b.d_max * 0.75, max(b.d_min * 4.0, c1 / (6.0 * n_k2 * (float(k_hi) ** b.loop_flop_exponent))))
        for k_v in (k_lo, k_2, k_4, k_6, k_hi):
            candidates.append(_clamp_spec(n_k2, d_k2, k_v, b, c_max))

        # High-compute isoFLOP sweep across D/N at k_best and k_lo
        ratios = [
            max(2.5, best_ratio * 0.20),
            max(4.0, best_ratio * 0.50),
            best_ratio,
            min(300.0, best_ratio * 2.0),
            min(450.0, best_ratio * 4.5),
        ]
        for r_val in ratios:
            s = _make_isoflop_spec(c2, r_val, k_best, b, c_max)
            if s is not None:
                candidates.append(s)

        # High-D & High-N extreme anchors (for irreducible floor E & asymptotic exponents)
        for r_val in (3.0, 20.0, 140.0):
            s = _make_isoflop_spec(c2, r_val, k_lo, b, c_max)
            if s is not None:
                candidates.append(s)
        for k_v in (k_alt, max(k_lo, k_best - 1), min(k_hi, k_best + 1)):
            s = _make_isoflop_spec(c1, best_ratio, k_v, b, c_max)
            if s is not None:
                candidates.append(s)

        return _pack_within_budget(candidates, budget_runner, round_budget)

    # Round 2 (remaining budget, up to 16 trials): high-compute anchors + ridge replicates for outlier immunity
    round_budget = rem_b
    per_trial = round_budget / 12.0
    c_hi = min(0.96 * c_max, max(0.18 * c_max, 1.35 * per_trial))
    c_med = min(0.55 * c_max, max(0.10 * c_max, 0.70 * per_trial))

    plan = [
        (c_hi, best_ratio, k_best),
        (c_hi, best_ratio * 0.55, k_best),
        (c_hi, best_ratio * 1.80, k_best),
        (c_hi, best_ratio, k_alt),
        (c_hi, 3.0, k_lo),
        (c_hi, 180.0, k_lo),
        (c_med, best_ratio, k_lo),
        (c_med, best_ratio, k_hi),
        (c_med, best_ratio * 0.35, k_best),
        (c_med, best_ratio * 2.80, k_best),
        (c_med, 12.0, k_4),
        (c_med, 60.0, k_2),
        (0.45 * c_med, best_ratio, max(k_lo, k_best - 1)),
        (0.45 * c_med, best_ratio, min(k_hi, k_best + 1)),
    ]
    candidates = [
        s
        for (c_t, r_t, k_t) in plan
        if (s := _make_isoflop_spec(c_t, r_t, k_t, b, c_max)) is not None
    ]
    return _pack_within_budget(candidates, budget_runner, round_budget)
