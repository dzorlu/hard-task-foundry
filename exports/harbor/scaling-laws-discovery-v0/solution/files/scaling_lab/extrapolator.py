"""Oracle compute-optimal allocator: constrained (log N, log D, K) frontier optimizer."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from scaling_env import LabBounds, ScalingLawModel
from scaling_lab.fitter import predict_loss


def recommend_compute_optimal(
    model: ScalingLawModel,
    C_target: float,
    bounds: LabBounds,
    predict_fn: Callable[[ScalingLawModel, float, float, int], float] | None = None,
) -> tuple[float, float, int]:
    """Minimize predicted loss over continuous `(log N, log D)` and discrete `K` under `C(N, D, K) <= C_target`."""
    pred = predict_fn if predict_fn is not None else predict_loss
    phi = 0.5 * (math.sqrt(5.0) - 1.0)

    best_loss = float("inf")
    best_cfg: tuple[float, float, int] | None = None

    for k in range(bounds.k_min, bounds.k_max + 1):
        c_eff = float(C_target) / (6.0 * (float(k) ** bounds.loop_flop_exponent))
        n_lo = max(bounds.n_min, c_eff / bounds.d_max)
        n_hi = min(bounds.n_max, c_eff / bounds.d_min)
        if n_lo > n_hi * (1.0 + 1e-9):
            continue
        u_lo = math.log(max(n_lo, 1.0))
        u_hi = math.log(max(n_hi, n_lo))

        def eval_u(u: float) -> float:
            n_val = math.exp(u)
            d_val = min(bounds.d_max, max(bounds.d_min, c_eff / n_val))
            val = float(pred(model, n_val, d_val, k))
            return val if math.isfinite(val) else 1e9

        # Coarse 1D log-grid scan to bracket the global minimum
        grid = np.linspace(u_lo, u_hi, 49)
        vals = [eval_u(float(u)) for u in grid]
        idx = int(np.argmin(vals))
        a = float(grid[max(0, idx - 1)])
        b = float(grid[min(len(grid) - 1, idx + 1)])

        # Golden-section refinement
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = eval_u(c)
        fd = eval_u(d)
        for _ in range(30):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = eval_u(c)
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = eval_u(d)

        u_opt = 0.5 * (a + b)
        n_opt = min(bounds.n_max, max(bounds.n_min, math.exp(u_opt)))
        d_opt = min(bounds.d_max, max(bounds.d_min, c_eff / n_opt))
        # Ensure strict compute feasibility
        flops = 6.0 * n_opt * d_opt * (float(k) ** bounds.loop_flop_exponent)
        if flops > C_target:
            d_opt = max(bounds.d_min, d_opt * (C_target / flops) * (1.0 - 1e-9))

        l_opt = eval_u(math.log(n_opt))
        if l_opt < best_loss:
            best_loss = l_opt
            best_cfg = (float(n_opt), float(d_opt), int(k))

    if best_cfg is None:
        return float(bounds.n_min), float(bounds.d_min), int(bounds.k_min)
    return best_cfg
