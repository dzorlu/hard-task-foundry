import numpy as np

def fit_local_quadric(X: np.ndarray, y_clean: np.ndarray, weights: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dim = center.shape[0]
    grad = np.zeros(dim, dtype=np.float64)
    hess_diag = np.ones(dim, dtype=np.float64)
    return grad, hess_diag
