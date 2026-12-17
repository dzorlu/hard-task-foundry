import numpy as np

def tiled_backward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, O: np.ndarray, dO: np.ndarray, lse: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
