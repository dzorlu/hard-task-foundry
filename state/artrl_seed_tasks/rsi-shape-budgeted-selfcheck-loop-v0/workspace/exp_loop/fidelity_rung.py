import numpy as np

def allocate_rung_schedule(n_candidates: int, usable_budget: float) -> list[tuple[int, float]]:
    # Returns list of (keep_count, fidelity_cost_per_candidate)
    per_cand = max(1.0, usable_budget / max(1, n_candidates))
    return [(n_candidates, per_cand)]
