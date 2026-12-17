import numpy as np

def active_kv_blocks(q_start: int, q_end: int, seq_len: int, block_size: int, window: int) -> list[tuple[int, int]]:
    k_min = max(0, q_start - window + 1)
    first_blk = (k_min // block_size) * block_size
    blocks: list[tuple[int, int]] = []
    for ks in range(first_blk, min(seq_len, q_end), block_size):
        ke = min(seq_len, ks + block_size)
        if ks < q_end and (ke - 1) >= (q_start - window + 1):
            blocks.append((ks, ke))
    return blocks

def tile_valid_mask(q_idx: np.ndarray, k_idx: np.ndarray, window: int) -> np.ndarray:
    diff = q_idx[:, None] - k_idx[None, :]
    return (diff >= 0) & (diff < window)
