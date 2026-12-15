"""Oracle scaling-law discovery lab package."""
from __future__ import annotations

from scaling_lab.extrapolator import recommend_compute_optimal
from scaling_lab.fitter import fit_scaling_law, predict_loss
from scaling_lab.planner import propose_experiments

__all__ = [
    "propose_experiments",
    "fit_scaling_law",
    "predict_loss",
    "recommend_compute_optimal",
]
