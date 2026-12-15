"""Oracle paired-seed factorial + successive-halving ablation scheduler."""
from __future__ import annotations

import math

import numpy as np

from ablation_env import (
    ALL_CONFIGS,
    ALL_PAIRS,
    AblationRunner,
    Config,
    TrialRequest,
    TrialResult,
)


def _core_factorial_configs() -> list[Config]:
    """Baseline + 4 single-toggles + 6 pairwise-toggles (11 resolution-V arms)."""
    cfgs: list[Config] = [(0, 0, 0, 0)]
    for i in range(4):
        v = [0, 0, 0, 0]
        v[i] = 1
        cfgs.append((v[0], v[1], v[2], v[3]))
    for i, j in ALL_PAIRS:
        v = [0, 0, 0, 0]
        v[i] = 1
        v[j] = 1
        cfgs.append((v[0], v[1], v[2], v[3]))
    return cfgs


def _estimate_config_oods(history: list[TrialResult]) -> tuple[dict[Config, float], dict[Config, int]]:
    """Fast seed-centered robust OOD estimate per observed config."""
    valid = [r for r in history if (not r.diverged) and math.isfinite(r.ood_score)]
    if not valid:
        return {}, {}

    seeds = sorted({r.seed for r in valid})
    cfgs = sorted({r.config for r in valid})
    seed_off = {s: 0.0 for s in seeds}
    cfg_mu = {c: 0.0 for c in cfgs}

    for _ in range(8):
        for c in cfgs:
            vals = [r.ood_score - seed_off[r.seed] for r in valid if r.config == c]
            cfg_mu[c] = float(np.median(vals)) if vals else 0.0
        for s in seeds:
            vals = [r.ood_score - cfg_mu[r.config] for r in valid if r.seed == s]
            seed_off[s] = float(np.median(vals)) if len(vals) >= 2 else 0.0
        mean_off = float(np.mean(list(seed_off.values()))) if seed_off else 0.0
        for s in seeds:
            seed_off[s] -= mean_off

    counts = {c: sum(1 for r in valid if r.config == c) for c in cfgs}
    return cfg_mu, counts


def _predict_all_configs_ood(cfg_mu: dict[Config, float]) -> dict[Config, float]:
    """Predict OOD for all 16 configs from observed config means via additive+pairwise model."""
    if not cfg_mu:
        return {c: 0.0 for c in ALL_CONFIGS}
    base = cfg_mu.get((0, 0, 0, 0), float(np.median(list(cfg_mu.values()))))
    main = [0.0] * 4
    for i in range(4):
        v = [0, 0, 0, 0]
        v[i] = 1
        c1 = (v[0], v[1], v[2], v[3])
        if c1 in cfg_mu:
            main[i] = cfg_mu[c1] - base
    pair: dict[tuple[int, int], float] = {}
    for i, j in ALL_PAIRS:
        v = [0, 0, 0, 0]
        v[i] = 1
        v[j] = 1
        c2 = (v[0], v[1], v[2], v[3])
        if c2 in cfg_mu:
            pair[(i, j)] = cfg_mu[c2] - base - main[i] - main[j]
        else:
            pair[(i, j)] = 0.0

    preds: dict[Config, float] = {}
    for c in ALL_CONFIGS:
        if c in cfg_mu:
            preds[c] = cfg_mu[c]
        else:
            val = base + sum(main[i] * c[i] for i in range(4))
            for (i, j), w in pair.items():
                val += w * c[i] * c[j]
            preds[c] = val
    return preds


def _fit_within_budget(
    runner: AblationRunner,
    candidates: list[tuple[Config, int]],
    max_items: int,
) -> list[TrialRequest]:
    """Pack requested (config, seed) pairs within worker and remaining GPU-hour limits."""
    remaining = runner.remaining_gpu_hours
    batch: list[TrialRequest] = []
    seen: set[tuple[Config, int]] = set()
    for cfg, seed in candidates:
        if len(batch) >= max_items:
            break
        key = (cfg, seed)
        if key in seen:
            continue
        _, _, gpu_h = runner.config_cost(cfg)
        if gpu_h <= remaining + 1e-9:
            batch.append(TrialRequest(config=cfg, seed=seed))
            remaining -= gpu_h
            seen.add(key)
    return batch


def propose_ablation_batch(
    runner: AblationRunner,
    history: list[TrialResult],
    round_idx: int,
) -> list[TrialRequest]:
    """Paired-seed factorial exploration followed by adaptive successive halving."""
    core = _core_factorial_configs()
    feasible_all = [c for c in ALL_CONFIGS if runner.is_feasible(c)]
    max_w = runner.max_workers_per_round

    # Round 0: Full pairwise factorial design on shared seed 100
    if round_idx == 0:
        seed = 100
        # Order feasible core configs first, then infeasible core configs for attribution
        ordered = [c for c in core if runner.is_feasible(c)] + [
            c for c in core if not runner.is_feasible(c)
        ]
        # Fill remaining worker slots with cheapest feasible 3-way configs
        extra = sorted(
            [c for c in feasible_all if c not in ordered],
            key=lambda c: runner.config_cost(c)[0],
        )
        plan = [(c, seed) for c in (ordered + extra)]
        return _fit_within_budget(runner, plan, max_w)

    cfg_mu, counts = _estimate_config_oods(history)
    preds = _predict_all_configs_ood(cfg_mu)

    # Round 1: Replicate core factorial on shared seed 101 + top predicted feasible higher-order arm
    if round_idx == 1:
        seed = 101
        ordered = [c for c in core if runner.is_feasible(c)] + [
            c for c in core if not runner.is_feasible(c)
        ]
        higher_order = sorted(
            [c for c in feasible_all if c not in ordered],
            key=lambda c: (-preds.get(c, -1e9), runner.config_cost(c)[0]),
        )
        plan = [(c, seed) for c in (ordered + higher_order)]
        return _fit_within_budget(runner, plan, max_w)

    # Round 2+: Successive halving focusing paired seeds on Pareto contenders + synergy arms
    # Identify top feasible configs by predicted OOD and Pareto frontier structure
    feas_sorted_ood = sorted(
        feasible_all,
        key=lambda c: (-preds.get(c, -1e9), runner.config_cost(c)[0]),
    )

    # Current estimated Pareto frontier among feasible configs
    feas_by_flops = sorted(feasible_all, key=lambda c: (runner.config_cost(c)[0], -preds.get(c, -1e9)))
    frontier_cands: list[Config] = []
    best_seen = -math.inf
    for c in feas_by_flops:
        val = preds.get(c, -1e9)
        if val > best_seen - 0.005:
            frontier_cands.append(c)
            if val > best_seen:
                best_seen = val

    # Arms that had fewer than 2 valid runs (e.g., due to divergence)
    under_sampled = [c for c in core if counts.get(c, 0) < 2]

    # Build priority arm list for this round
    priority: list[Config] = []
    for c in [(0, 0, 0, 0)] + feas_sorted_ood[:5] + frontier_cands + under_sampled:
        if c not in priority:
            priority.append(c)

    # Add single-toggle arms of factors active in top 2 feasible configs to sharpen attribution
    for top_c in feas_sorted_ood[:2]:
        for i in range(4):
            if top_c[i] == 1:
                v = [0, 0, 0, 0]
                v[i] = 1
                sc = (v[0], v[1], v[2], v[3])
                if sc not in priority:
                    priority.append(sc)

    if round_idx == 2:
        seed = 102
        plan = [(c, seed) for c in priority[:max_w]]
        return _fit_within_budget(runner, plan, max_w)

    # Final round(s): concentrate remaining budget on top contenders across paired seeds 103, 104
    top_focus = priority[: min(6, len(priority))]
    plan: list[tuple[Config, int]] = []
    base_seed = 100 + round_idx
    for c in top_focus:
        plan.append((c, base_seed))
    for c in top_focus[:4]:
        plan.append((c, base_seed + 1))
    return _fit_within_budget(runner, plan, max_w)
