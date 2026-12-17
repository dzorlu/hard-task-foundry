import numpy as np

def propose_batch(center: np.ndarray, grad: np.ndarray, hess_diag: np.ndarray, radius: float, rng: np.random.Generator, n: int = 4) -> tuple[np.ndarray, float]:
    pts = np.clip(center[None, :] + rng.uniform(-2.2, 2.2, size=(n, center.shape[0])), -4.0, 4.0)
    return pts, radius
