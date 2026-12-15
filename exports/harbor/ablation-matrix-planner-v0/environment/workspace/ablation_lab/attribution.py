"""Causal main-effect and 2x2 interaction attribution estimator (starter baseline)."""
from __future__ import annotations

import numpy as np

from ablation_env import ALL_PAIRS, AttributionReport, TrialResult


def estimate_effects(history: list[TrialResult]) -> AttributionReport:
    """Estimate OOD main effects, pairwise interactions, and significance from trial history."""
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
    return AttributionReport(
        main_effects=(main_effects[0], main_effects[1], main_effects[2], main_effects[3]),
        pairwise_interactions=pairwise,
        top_interaction=(0, 1, 0.0),
        significant_factors=sig,
        any_signal_detected=len(sig) > 0,
        notes="starter unpaired group means",
    )
