"""Constrained OOD Pareto frontier and winner selector (starter baseline)."""
from __future__ import annotations

from ablation_env import AttributionReport, TrialResult, WinnerDecision


def select_pareto_winner(
    history: list[TrialResult],
    report: AttributionReport,
    max_flops: float,
    max_mem_mb: float,
) -> WinnerDecision:
    """Select the constrained OOD winner and feasible Pareto frontier."""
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
