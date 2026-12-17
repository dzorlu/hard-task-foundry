import numpy as np

def fit_transform_features(X: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, dict]:
    # Per-environment mean & variance standardization + cross-env variance-shift suppression
    envs = np.unique(env_ids)
    env_means = []
    env_vars = []
    Xn = np.empty_like(X, dtype=np.float64)
    for e in envs:
        idx = env_ids == e
        mu_e = X[idx].mean(axis=0)
        sd_e = X[idx].std(axis=0) + 1e-6
        env_means.append(mu_e)
        env_vars.append(sd_e)
        Xn[idx] = (X[idx] - mu_e) / sd_e
    mean_drift = np.var(np.vstack(env_means), axis=0)
    scale_drift = np.var(np.vstack(env_vars), axis=0)
    stability_gate = 1.0 / (1.0 + 3.5 * mean_drift + 4.0 * scale_drift)
    proj = np.diag(stability_gate)
    state = {"mu": X.mean(axis=0), "sd": X.std(axis=0) + 1e-6, "proj": proj, "batch_norm": True}
    return Xn @ proj, state

def apply_features(X: np.ndarray, state: dict) -> np.ndarray:
    if state.get("batch_norm") and len(X) >= 16:
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
    else:
        mu, sd = state["mu"], state["sd"]
    return ((X - mu) / sd) @ state["proj"]
