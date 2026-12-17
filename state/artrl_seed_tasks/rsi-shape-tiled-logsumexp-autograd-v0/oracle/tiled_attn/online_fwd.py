import numpy as np
from tiled_attn.mask_tiles import active_kv_blocks, tile_valid_mask

def tiled_forward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    B, H, S, D = Q.shape
    scale = 1.0 / np.sqrt(float(D))
    out = np.zeros((B, H, S, D), dtype=np.float64)
    lse = np.full((B, H, S), -np.inf, dtype=np.float64)
    for qs in range(0, S, block_size):
        qe = min(S, qs + block_size)
        q_tile = Q[:, :, qs:qe, :].astype(np.float64)
        q_idx = np.arange(qs, qe)
        m_i = np.full((B, H, qe - qs), -np.inf, dtype=np.float64)
        l_i = np.zeros((B, H, qe - qs), dtype=np.float64)
        acc = np.zeros((B, H, qe - qs, D), dtype=np.float64)
        for ks, ke in active_kv_blocks(qs, qe, S, block_size, window):
            valid = tile_valid_mask(q_idx, np.arange(ks, ke), window)
            if not np.any(valid):
                continue
            k_tile = K[:, :, ks:ke, :].astype(np.float64)
            v_tile = V[:, :, ks:ke, :].astype(np.float64)
            scores = np.einsum("bhqd,bhkd->bhqk", q_tile, k_tile) * scale
            scores = np.where(valid[None, None, :, :], scores, -np.inf)
            blk_max = np.max(scores, axis=-1)
            has_any = np.isfinite(blk_max)
            m_new = np.where(has_any, np.maximum(m_i, blk_max), m_i)
            alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
            p_blk = np.where(
                valid[None, None, :, :] & np.isfinite(m_new)[..., None],
                np.exp(np.where(np.isfinite(scores), scores - np.where(np.isfinite(m_new), m_new, 0.0)[..., None], -np.inf)),
                0.0,
            )
            l_i = l_i * alpha + np.sum(p_blk, axis=-1)
            acc = acc * alpha[..., None] + np.einsum("bhqk,bhkd->bhqd", p_blk, v_tile)
            m_i = m_new
        out[:, :, qs:qe, :] = acc / np.maximum(l_i[..., None], 1e-30)
        lse[:, :, qs:qe] = m_i + np.log(np.maximum(l_i, 1e-30))
    return out.astype(Q.dtype), lse
