import numpy as np
from tiled_attn.mask_tiles import active_kv_blocks, tile_valid_mask

def tiled_forward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    B, H, S, D = Q.shape
    scale = 1.0 / np.sqrt(float(D))
    out = np.zeros_like(Q, dtype=np.float64)
    lse = np.zeros((B, H, S), dtype=np.float64)
    for qs in range(0, S, block_size):
        qe = min(S, qs + block_size)
        q_tile = Q[:, :, qs:qe, :].astype(np.float64)
        q_idx = np.arange(qs, qe)
        for ks, ke in active_kv_blocks(qs, qe, S, block_size, window):
            k_tile = K[:, :, ks:ke, :].astype(np.float64)
            v_tile = V[:, :, ks:ke, :].astype(np.float64)
            scores = np.einsum("bhqd,bhkd->bhqk", q_tile, k_tile) * scale
            m = tile_valid_mask(q_idx, np.arange(ks, ke), window)
            w = np.where(m[None, None, :, :], np.exp(np.clip(scores, -20.0, 20.0)), 0.0)
            denom = np.sum(w, axis=-1, keepdims=True) + 1e-9
            out[:, :, qs:qe, :] = np.einsum("bhqk,bhkd->bhqd", w / denom, v_tile)
            lse[:, :, qs:qe] = np.log(denom[..., 0])
    return out.astype(Q.dtype), lse
