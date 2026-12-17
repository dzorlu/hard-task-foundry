import numpy as np

def fit_transform_features(X: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, dict]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    state = {"mu": mu, "sd": sd, "proj": np.eye(X.shape[1])}
    return (X - mu) / sd, state

def apply_features(X: np.ndarray, state: dict) -> np.ndarray:
    return ((X - state["mu"]) / state["sd"]) @ state["proj"]
