import numpy as np

def fit_invariant_weights(Z: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, float]:
    yc = 2.0 * y - 1.0
    w = np.linalg.solve(Z.T @ Z + 0.5 * np.eye(Z.shape[1]), Z.T @ yc)
    b = float(np.mean(yc - Z @ w))
    return w, b
