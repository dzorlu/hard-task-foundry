"""Baseline experimental planner: fixed small-scale uniform grid with K=1."""
from __future__ import annotations

import numpy as np

from scaling_env import ExperimentBudgetRunner, TrialResult, TrialSpec


def propose_experiments(
    budget_runner: ExperimentBudgetRunner,
    history: list[TrialResult],
    round_idx: int,
) -> list[TrialSpec]:
    """Propose a simple uniform grid of small-scale K=1 experiments."""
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
