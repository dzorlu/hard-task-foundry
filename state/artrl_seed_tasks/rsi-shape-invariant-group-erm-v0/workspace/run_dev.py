import numpy as np
from inv_erm.representation import fit_transform_features, apply_features
from inv_erm.irm_solver import fit_invariant_weights
from inv_erm.calibrator import fit_temperature, predict_proba

def make_cohort(rng, n: int, spur_corr: float, env_shift: float):
    y = (rng.random(n) > 0.5).astype(np.float64)
    ys = 2.0 * y - 1.0
    causal = ys[:, None] * np.array([[0.75, -0.65, 0.55, -0.50, 0.45, 0.40]]) + rng.normal(0.0, 0.95, size=(n, 6))
    flip = np.where(rng.random(n) < abs(spur_corr), np.sign(spur_corr) * ys, -np.sign(spur_corr) * ys)
    spurious = flip[:, None] * np.array([[2.2, -1.9, 2.0, 1.7]]) + env_shift + rng.normal(0.0, 0.55, size=(n, 4))
    noise = rng.normal(0.0, 1.2, size=(n, 6))
    return np.hstack([causal, spurious, noise]), y

def eval_pipeline(seed: int = 17):
    rng = np.random.default_rng(seed)
    Xs, ys, es = [], [], []
    for eid, (sc, sh) in enumerate([(0.92, -0.6), (0.76, 0.2), (0.58, 0.9)]):
        Xe, ye = make_cohort(rng, 260, sc, sh)
        Xs.append(Xe); ys.append(ye); es.append(np.full(len(ye), eid))
    X_tr = np.vstack(Xs); y_tr = np.concatenate(ys); e_tr = np.concatenate(es)
    Z_tr, st = fit_transform_features(X_tr, e_tr)
    w, b = fit_invariant_weights(Z_tr, y_tr, e_tr)
    t_cal, s_cal = fit_temperature(Z_tr @ w + b, y_tr, e_tr)
    X_ood, y_ood = make_cohort(rng, 400, -0.85, -1.1)
    probs = predict_proba(apply_features(X_ood, st) @ w + b, t_cal, s_cal)
    acc = float(np.mean((probs >= 0.5) == y_ood))
    brier = float(np.mean((probs - y_ood) ** 2))
    return acc, brier

if __name__ == "__main__":
    acc, br = eval_pipeline()
    print(f"dev_ood_acc={acc:.4f} dev_ood_brier={br:.4f}")
