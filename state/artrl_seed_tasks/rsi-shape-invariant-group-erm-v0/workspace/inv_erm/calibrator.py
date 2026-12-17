import numpy as np

def fit_temperature(logits: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[float, float]:
    return 1.0, 0.0

def predict_proba(logits: np.ndarray, temp: float, shift: float) -> np.ndarray:
    z = np.clip((logits + shift) / max(1e-4, temp), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))
