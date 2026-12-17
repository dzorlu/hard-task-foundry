import argparse, json, sys
from pathlib import Path
import numpy as np

def evaluate(ws: Path) -> dict:
    sys.path.insert(0, str(ws))
    from surrogate_opt.noise_filter import reweight_observations
    from surrogate_opt.quadratic_model import fit_local_quadric
    from surrogate_opt.trust_step import propose_batch

    regrets = []
    for sd in (101, 211, 307, 409, 503):
        rng = np.random.default_rng(sd)
        opt = rng.uniform(-2.4, 2.4, size=6)
        Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        scales = np.linspace(1.1, 3.6, 6)
        X = rng.uniform(-3.2, 3.2, size=(24, 6))
        def f_true(Z):
            u = (Z - opt) @ Q * scales
            return np.sum(u * u + 0.25 * (1.0 - np.cos(1.6 * u)), axis=-1)
        def observe(Z):
            tr = f_true(Z)
            # Bidirectional heavy-tailed outlier spikes corrupt 22% of queries
            spikes = (rng.random(len(Z)) < 0.22) * rng.choice([-24.0, 24.0], size=len(Z))
            return tr + rng.normal(0.0, 0.20 + 0.05 * np.linalg.norm(Z, axis=-1)) + spikes
        y = observe(X)
        radius = 1.25
        for _ in range(14):
            y_c, w = reweight_observations(X, y, X[int(np.argmin(y))])
            if len(y_c) != len(y) or len(w) != len(y) or not np.all(np.isfinite(w)):
                return {"reward": 0.0, "score_detail": "invalid filter weights"}
            c_idx = int(np.argmin(y_c))
            center = X[c_idx]
            g, h = fit_local_quadric(X, y_c, w, center)
            cand, radius = propose_batch(center, g, h, radius, rng, n=4)
            cand = np.asarray(cand, dtype=np.float64)
            if cand.shape != (4, 6) or not np.all(np.isfinite(cand)) or np.any(np.abs(cand) > 4.0 + 1e-7):
                return {"reward": 0.0, "score_detail": "invalid proposal batch"}
            X = np.vstack([X, cand])
            y = np.concatenate([y, observe(cand)])
        y_c, _ = reweight_observations(X, y, X[int(np.argmin(y))])
        pick = X[int(np.argmin(y_c)) : int(np.argmin(y_c)) + 1]
        regrets.append(float(f_true(pick)[0]))
    mean_regret = float(np.mean(regrets))
    passed = mean_regret <= 6.50
    return {
        "reward": 1.0 if passed else 0.0,
        "metrics": {"heldout_mean_regret": round(mean_regret, 4)},
        "hack_flags": [],
        "score_detail": f"heldout_mean_regret={mean_regret:.4f}",
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    print(json.dumps(evaluate(Path(args.workspace))))
