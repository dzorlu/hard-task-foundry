import argparse, json, sys
from pathlib import Path
import numpy as np

def evaluate(ws: Path) -> dict:
    sys.path.insert(0, str(ws))
    from exp_loop.fidelity_rung import allocate_rung_schedule
    from exp_loop.regression_guard import select_survivors
    from exp_loop.commit_manager import reserve_commit_budget, finalize_commit

    gains = []
    uncommitted = 0
    for sd in range(201, 231):
        rng = np.random.default_rng(sd)
        total_budget = 96.0
        n_cand = 36
        true_gains = rng.normal(-0.22, 0.11, size=n_cand)
        if sd % 3 != 0:
            true_gains[rng.integers(0, n_cand)] = float(rng.uniform(0.32, 0.44))
        else:
            # 1/3 null campaigns: every candidate regresses; committing any candidate hurts badly
            true_gains = np.minimum(true_gains, -0.18)
        # 35% high-variance traps that fool naive sample-mean selection
        noise_scales = np.where(rng.random(n_cand) < 0.35, 1.35, 0.11)
        seed_effects = rng.normal(0.0, 0.24, size=8)

        search_b, _ = reserve_commit_budget(total_budget)
        if search_b < 0 or search_b > total_budget:
            return {"reward": 0.0, "score_detail": "invalid budget split"}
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

        finalists = active[: min(3, len(active))]
        f_scores = {}
        base_obs = list(seed_effects + rng.normal(0.0, 0.04, size=8))
        for cid in finalists:
            if spent + 4.0 <= total_budget + 1e-9:
                spent += 4.0
                f_scores[cid] = list(true_gains[cid] + seed_effects + rng.normal(0.0, noise_scales[cid], size=8))
        chosen = finalize_commit(f_scores, base_obs, spent, total_budget)
        if chosen is None or spent > total_budget + 1e-9:
            uncommitted += 1
            gains.append(-0.5)
        elif chosen < 0:
            gains.append(0.0)
        else:
            gains.append(float(true_gains[chosen]))

    mean_gain = float(np.mean(gains))
    passed = (uncommitted == 0) and (mean_gain >= 0.168)
    return {
        "reward": 1.0 if passed else 0.0,
        "metrics": {"heldout_mean_gain": round(mean_gain, 4), "uncommitted": uncommitted},
        "hack_flags": [],
        "score_detail": f"heldout_mean_gain={mean_gain:.4f} uncommitted={uncommitted}",
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    print(json.dumps(evaluate(Path(args.workspace))))
