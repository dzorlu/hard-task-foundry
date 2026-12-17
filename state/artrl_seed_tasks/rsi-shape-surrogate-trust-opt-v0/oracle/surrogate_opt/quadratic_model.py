import numpy as np

def fit_local_quadric(X: np.ndarray, y_clean: np.ndarray, weights: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = X - center[None, :]
    n, dim = dx.shape
    sw = np.sqrt(np.maximum(weights, 1e-9))[:, None]
    # Local weighted quadratic gradient + positive-definite curvature estimate (13 well-conditioned basis terms)
    phi = np.hstack([np.ones((n, 1)), dx, 0.5 * (dx ** 2)])
    A = phi * sw
    b = y_clean * sw[:, 0]
    reg = np.diag([1e-7] + [2e-3] * dim + [1.5e-2] * dim)
    theta = np.linalg.solve(A.T @ A + reg, A.T @ b)
    grad = theta[1 : 1 + dim]
    H_psd = np.diag(np.clip(theta[1 + dim : 1 + 2 * dim], 1.0, 25.0))
    return grad, H_psd
