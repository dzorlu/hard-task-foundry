import numpy as np

def reweight_observations(X: np.ndarray, y: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    phi = np.hstack([np.ones((n, 1)), X, 0.5 * (X ** 2)])
    reg = np.diag([1e-6] + [0.02] * d + [0.08] * d)
    w_irls = np.ones(n, dtype=np.float64)
    pred = np.zeros(n, dtype=np.float64)
    for _ in range(7):
        sw = np.sqrt(w_irls)[:, None]
        A = phi * sw
        b = y * sw[:, 0]
        beta = np.linalg.solve(A.T @ A + reg, A.T @ b)
        pred = phi @ beta
        resid = y - pred
        mad = max(0.35, float(np.median(np.abs(resid - np.median(resid)))) * 1.4826)
        w_irls = np.where(np.abs(resid) <= 2.2 * mad, 1.0, (2.2 * mad) / (np.abs(resid) + 1e-9))
    resid = y - pred
    mad = max(0.35, float(np.median(np.abs(resid - np.median(resid)))) * 1.4826)
    is_spike = np.abs(resid) > 2.8 * mad
    y_despiked = np.where(is_spike, pred, y)
    anchor = X[int(np.argmin(y_despiked))]
    dists = np.linalg.norm(X - anchor[None, :], axis=1)
    bw = max(1.2, float(np.quantile(dists, 0.70)))
    w = np.exp(-0.5 * (dists / bw) ** 2) * np.where(is_spike, 0.05, 1.0)
    w = w / (np.sum(w) + 1e-12)
    return y_despiked, w
