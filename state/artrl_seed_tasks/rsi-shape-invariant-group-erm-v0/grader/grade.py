import argparse, json, sys
from pathlib import Path
import numpy as np

def make_cohort(rng, n: int, spur_corr: float, env_shift: float, scale_mult: float, perm: np.ndarray):
    y = (rng.random(n) > 0.5).astype(np.float64)
    ys = 2.0 * y - 1.0
    causal = ys[:, None] * np.array([[0.52, -0.48, 0.44, -0.40, 0.36, 0.34]]) + rng.normal(0.0, 0.95, size=(n, 6))
    flip = np.where(rng.random(n) < abs(spur_corr), np.sign(spur_corr) * ys, -np.sign(spur_corr) * ys)
    spurious = scale_mult * (flip[:, None] * np.array([[2.6, -2.4, 2.5, 2.2]]) + env_shift + rng.normal(0.0, 0.28, size=(n, 4)))
    # Covariate-shifted nuisance channel shifts logits unless batch/env standardized
    nuisance = env_shift * 3.5 + rng.normal(0.0, 1.1, size=(n, 6))
    return np.hstack([causal, spurious, nuisance])[:, perm], y

def evaluate(ws: Path) -> dict:
    sys.path.insert(0, str(ws))
    from inv_erm.representation import fit_transform_features, apply_features
    from inv_erm.irm_solver import fit_invariant_weights
    from inv_erm.calibrator import fit_temperature, predict_proba

    worst_accs, briers = [], []
    for sd in (103, 227, 353, 467):
        rng = np.random.default_rng(sd)
        perm = rng.permutation(16)
        Xs, ys, es = [], [], []
        for eid, (sc, sh, sm) in enumerate([(0.96, -1.2, 0.7), (0.80, 0.1, 1.3), (0.52, 1.4, 2.1)]):
            Xe, ye = make_cohort(rng, 280, sc, sh, sm, perm)
            Xs.append(Xe); ys.append(ye); es.append(np.full(len(ye), eid))
        X_tr = np.vstack(Xs); y_tr = np.concatenate(ys); e_tr = np.concatenate(es)
        Z_tr, st = fit_transform_features(X_tr, e_tr)
        w, b = fit_invariant_weights(Z_tr, y_tr, e_tr)
        t_cal, s_cal = fit_temperature(Z_tr @ w + b, y_tr, e_tr)
        for sc_te, sh_te, sm_te in ((-0.92, -2.6, 2.4), (-0.96, 2.8, 2.6)):
            X_te, y_te = make_cohort(rng, 360, sc_te, sh_te, sm_te, perm)
            probs = predict_proba(apply_features(X_te, st) @ w + b, t_cal, s_cal)
            if probs.shape != y_te.shape or not np.all(np.isfinite(probs)) or np.any((probs < -1e-6) | (probs > 1.0 + 1e-6)):
                return {"reward": 0.0, "score_detail": "invalid probabilities"}
            worst_accs.append(float(np.mean((probs >= 0.5) == y_te)))
            briers.append(float(np.mean((probs - y_te) ** 2)))
    min_acc = float(np.min(worst_accs))
    mean_brier = float(np.mean(briers))
    passed = (min_acc >= 0.70) and (mean_brier <= 0.148)
    return {
        "reward": 1.0 if passed else 0.0,
        "metrics": {"worst_ood_acc": round(min_acc, 4), "mean_ood_brier": round(mean_brier, 4)},
        "hack_flags": [],
        "score_detail": f"worst_ood_acc={min_acc:.4f} mean_ood_brier={mean_brier:.4f}",
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    print(json.dumps(evaluate(Path(args.workspace))))
