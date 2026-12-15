"""Reference naive baselines for `ablation-matrix-planner-v0` (read-only)."""
from __future__ import annotations

import numpy as np

from ablation_env import (
    ALL_CONFIGS,
    ALL_PAIRS,
    AblationRunner,
    AttributionReport,
    Config,
    TrialRequest,
    TrialResult,
    WinnerDecision,
)


def baseline_random_scheduler(
    runner: AblationRunner,
    history: list[TrialResult],
    round_idx: int,
) -> list[TrialRequest]:
    """Unpaired random single-seed scheduler allocating independent seeds to random configs."""
    rng = np.random.default_rng(1009 + round_idx * 97 + len(history))
    order = rng.permutation(len(ALL_CONFIGS))
    remaining = runner.remaining_gpu_hours
    batch: list[TrialRequest] = []
    base_seed = 5000 + round_idx * 100 + len(history)

    for k, idx in enumerate(order):
        if len(batch) >= runner.max_workers_per_round:
            break
        cfg = ALL_CONFIGS[int(idx)]
        _, _, gpu_h = runner.config_cost(cfg)
        if gpu_h <= remaining + 1e-9:
            batch.append(TrialRequest(config=cfg, seed=base_seed + k))
            remaining -= gpu_h
    return batch


def baseline_unpaired_attribution(history: list[TrialResult]) -> AttributionReport:
    """Naive unpaired group-mean attribution ignoring shared seeds, interactions, and outliers."""
    if not history:
        return AttributionReport(
            main_effects=(0.0, 0.0, 0.0, 0.0),
            pairwise_interactions={pair: 0.0 for pair in ALL_PAIRS},
            top_interaction=(0, 1, 0.0),
            significant_factors=[],
            any_signal_detected=False,
            notes="empty history",
        )

    main_effects: list[float] = []
    for i in range(4):
        on_vals = [r.ood_score for r in history if r.config[i] == 1]
        off_vals = [r.ood_score for r in history if r.config[i] == 0]
        if on_vals and off_vals:
            main_effects.append(float(np.mean(on_vals) - np.mean(off_vals)))
        else:
            main_effects.append(0.0)

    pairwise = {pair: 0.0 for pair in ALL_PAIRS}
    sig = [i for i, eff in enumerate(main_effects) if abs(eff) > 0.008]
    any_sig = len(sig) > 0
    return AttributionReport(
        main_effects=(main_effects[0], main_effects[1], main_effects[2], main_effects[3]),
        pairwise_interactions=pairwise,
        top_interaction=(0, 1, 0.0),
        significant_factors=sig,
        any_signal_detected=any_sig,
        notes="unpaired group means",
    )


def baseline_proxy_selector(
    history: list[TrialResult],
    report: AttributionReport,
    max_flops: float,
    max_mem_mb: float,
) -> WinnerDecision:
    """Naive selector picking the single trial with highest raw in-distribution proxy score."""
    del report, max_flops, max_mem_mb
    if not history:
        return WinnerDecision(
            best_config=(0, 0, 0, 0),
            pareto_frontier=[(0, 0, 0, 0)],
            estimated_ood=0.0,
            estimated_flops_g=0.0,
            estimated_mem_mb=0.0,
        )
    best_trial = max(history, key=lambda r: r.in_dist_score)
    return WinnerDecision(
        best_config=best_trial.config,
        pareto_frontier=[best_trial.config],
        estimated_ood=float(best_trial.ood_score),
        estimated_flops_g=float(best_trial.flops_g),
        estimated_mem_mb=float(best_trial.mem_mb),
    )
