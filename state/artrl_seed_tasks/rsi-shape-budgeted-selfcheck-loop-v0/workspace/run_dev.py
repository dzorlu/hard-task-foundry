import numpy as np
from exp_loop.fidelity_rung import allocate_rung_schedule
from exp_loop.regression_guard import select_survivors
from exp_loop.commit_manager import reserve_commit_budget, finalize_commit

def run_campaign(seed: int, total_budget: float = 120.0) -> float:
    rng = np.random.default_rng(seed)
    n_cand = 36
    true_gains = rng.normal(-0.08, 0.14, size=n_cand)
    true_gains[rng.integers(0, n_cand)] = float(rng.uniform(0.30, 0.44))
    # High-variance trap candidates that look good on 1 noisy sample
    noise_scales = np.where(rng.random(n_cand) < 0.25, 0.65, 0.14)
    seed_effects = rng.normal(0.0, 0.18, size=8)

    search_b, commit_b = reserve_commit_budget(total_budget)
    spent = 0.0
    active = list(range(n_cand))
    for keep_k, rung_cost in allocate_rung_schedule(n_cand, search_b):
        n_reps = max(1, min(8, int(round(rung_cost * 2))))
        actual_cost = 0.5 * n_reps * len(active)
        if spent + actual_cost > search_b + 1e-9:
            break
        spent += actual_cost
        obs = np.empty((len(active), n_reps), dtype=np.float64)
        for i, cid in enumerate(active):
            obs[i] = true_gains[cid] + seed_effects[:n_reps] + rng.normal(0.0, noise_scales[cid], size=n_reps)
        active = select_survivors(active, obs, keep_k)

    # Finalist paired audit using commit_b
    finalists = active[: min(3, len(active))]
    f_scores = {}
    base_obs = list(seed_effects + rng.normal(0.0, 0.05, size=8))
    for cid in finalists:
        if spent + 4.0 <= total_budget + 1e-9:
            spent += 4.0
            f_scores[cid] = list(true_gains[cid] + seed_effects + rng.normal(0.0, noise_scales[cid], size=8))
    chosen = finalize_commit(f_scores, base_obs, spent, total_budget)
    if chosen is None or spent > total_budget + 1e-9:
        return -0.5
    return float(true_gains[chosen]) if chosen >= 0 else 0.0

if __name__ == "__main__":
    g = float(np.mean([run_campaign(s) for s in (5, 12, 23, 34)]))
    print(f"dev_mean_committed_gain={g:.4f}")
