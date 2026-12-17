import numpy as np

def active_kv_blocks(q_start: int, q_end: int, seq_len: int, block_size: int, window: int) -> list[tuple[int, int]]:
    return [(0, min(seq_len, q_end))]

def tile_valid_mask(q_idx: np.ndarray, k_idx: np.ndarray, window: int) -> np.ndarray:
    return q_idx[:, None] >= k_idx[None, :]
