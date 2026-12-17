import numpy as np

def fit_invariant_weights(Z: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, float]:
    envs = np.unique(env_ids)
    d = Z.shape[1]
    yc = 2.0 * y - 1.0
    per_env_w = []
    cov_sum = np.zeros((d, d), dtype=np.float64)
    rhs_sum = np.zeros(d, dtype=np.float64)
    for e in envs:
        idx = env_ids == e
        Ze = Z[idx] - Z[idx].mean(axis=0, keepdims=True)
        ye = yc[idx] - yc[idx].mean()
        we = np.linalg.solve(Ze.T @ Ze + 10.0 * np.eye(d), Ze.T @ ye)
        per_env_w.append(we)
        cov_sum += (Ze.T @ Ze) / len(ye)
        rhs_sum += (Ze.T @ ye) / len(ye)
    W_stack = np.vstack(per_env_w)
    grad_var = np.var(W_stack, axis=0)
    env_corrs = np.vstack([(Z[env_ids == e].T @ (yc[env_ids == e] - yc[env_ids == e].mean())) / np.sum(env_ids == e) for e in envs])
    corr_drift = np.var(env_corrs, axis=0)
    inv_pen = np.diag(0.30 + 60.0 * grad_var + 95.0 * corr_drift)
    w = np.linalg.solve(cov_sum / len(envs) + inv_pen, rhs_sum / len(envs))
    b = float(np.mean(yc) * 0.25)
    return w, b
