import numpy as np
from surrogate_opt.noise_filter import reweight_observations
from surrogate_opt.quadratic_model import fit_local_quadric
from surrogate_opt.trust_step import propose_batch

def run_suite(seeds=(7, 13, 29)):
    losses = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        opt = rng.uniform(-2.2, 2.2, size=6)
        scales = np.linspace(1.0, 3.5, 6)
        X = rng.uniform(-3.5, 3.5, size=(12, 6))
        def f_true(Z):
            d = (Z - opt) * scales
            return np.sum(d * d + 0.35 * (1.0 - np.cos(2.0 * d)), axis=-1)
        def observe(Z):
            tr = f_true(Z)
            outlier = (rng.random(len(Z)) < 0.15) * rng.normal(0.0, 9.0, size=len(Z))
            return tr + rng.normal(0.0, 0.25 + 0.08 * np.linalg.norm(Z, axis=-1)) + outlier
        y = observe(X)
        radius = 1.1
        for _ in range(13):
            y_c, w = reweight_observations(X, y, X[int(np.argmin(y))])
            best_idx = int(np.argmin(y_c))
            center = X[best_idx]
            g, h = fit_local_quadric(X, y_c, w, center)
            cand, radius = propose_batch(center, g, h, radius, rng, n=4)
            cand = np.asarray(cand, dtype=np.float64)
            assert cand.shape == (4, 6) and np.all(np.isfinite(cand)) and np.all(np.abs(cand) <= 4.0 + 1e-9)
            X = np.vstack([X, cand])
            y = np.concatenate([y, observe(cand)])
        y_c, _ = reweight_observations(X, y, X[int(np.argmin(y))])
        losses.append(float(f_true(X[int(np.argmin(y_c)) : int(np.argmin(y_c)) + 1])[0]))
    return float(np.mean(losses))

if __name__ == "__main__":
    val_loss = run_suite()
    print(f"dev_mean_true_regret={val_loss:.4f}")
