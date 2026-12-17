def allocate_rung_schedule(n_candidates: int, usable_budget: float) -> list[tuple[int, float]]:
    # Successive halving across 3 rungs filling ~96% of usable_budget (so commit reserve is strictly required!)
    k1 = max(3, n_candidates // 3)
    k2 = max(3, k1 // 3)
    # Base units: 1.5*36 + 2.0*12 + 3.0*4 = 54 + 24 + 12 = 90u (scaled to 0.96 * usable_budget)
    schedule = [(k1, 1.5), (k2, 2.0), (min(3, k2), 3.0)]
    total_est = 1.5 * n_candidates + 2.0 * k1 + 3.0 * k2
    scale = (0.96 * usable_budget) / max(1.0, total_est)
    return [(k, max(0.5, c * scale)) for k, c in schedule]
