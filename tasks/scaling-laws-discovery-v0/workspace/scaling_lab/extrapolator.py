"""Baseline compute-optimal extrapolator: fixed 50/50 Chinchilla heuristic with K=1."""
from __future__ import annotations

import math
from typing import Callable

from scaling_env import LabBounds, ScalingLawModel


def recommend_compute_optimal(
    model: ScalingLawModel,
    C_target: float,
    bounds: LabBounds,
    predict_fn: Callable[[ScalingLawModel, float, float, int], float] | None = None,
) -> tuple[float, float, int]:
    """Recommend `(N*, D*, K*)` using a fixed 20-tokens-per-parameter heuristic at K=1."""
    del model, predict_fn
    k_val = int(bounds.k_min)
    c_eff = float(C_target) / (6.0 * (float(k_val) ** bounds.loop_flop_exponent))
    tokens_per_param = 20.0
    n_val = math.sqrt(max(c_eff / tokens_per_param, 1.0))
    n_val = min(bounds.n_max, max(bounds.n_min, n_val))
    d_val = c_eff / n_val
    if d_val > bounds.d_max:
        d_val = bounds.d_max
        n_val = min(bounds.n_max, max(bounds.n_min, c_eff / d_val))
    elif d_val < bounds.d_min:
        d_val = bounds.d_min
        n_val = min(bounds.n_max, max(bounds.n_min, c_eff / d_val))
    return float(n_val), float(d_val), k_val
