import numpy as np

def reweight_observations(X: np.ndarray, y: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.ones(len(y), dtype=np.float64) / max(1, len(y))
    return y.astype(np.float64), w
