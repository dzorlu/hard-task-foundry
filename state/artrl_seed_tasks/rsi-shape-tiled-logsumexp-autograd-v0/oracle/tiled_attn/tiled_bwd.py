import numpy as np
from tiled_attn.mask_tiles import active_kv_blocks, tile_valid_mask

def tiled_backward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, O: np.ndarray, dO: np.ndarray, lse: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B, H, S, D = Q.shape
    scale = 1.0 / np.sqrt(float(D))
    Qf = Q.astype(np.float64)
    Kf = K.astype(np.float64)
    Vf = V.astype(np.float64)
    Of = O.astype(np.float64)
    dOf = dO.astype(np.float64)
    row_dot = np.sum(Of * dOf, axis=-1)  # (B, H, S)
    dQ = np.zeros_like(Qf)
    dK = np.zeros_like(Kf)
    dV = np.zeros_like(Vf)
    for qs in range(0, S, block_size):
        qe = min(S, qs + block_size)
        q_tile = Qf[:, :, qs:qe, :]
        do_tile = dOf[:, :, qs:qe, :]
        lse_tile = lse[:, :, qs:qe]
        delta_tile = row_dot[:, :, qs:qe]
        q_idx = np.arange(qs, qe)
        for ks, ke in active_kv_blocks(qs, qe, S, block_size, window):
            valid = tile_valid_mask(q_idx, np.arange(ks, ke), window)
            if not np.any(valid):
                continue
            k_tile = Kf[:, :, ks:ke, :]
            v_tile = Vf[:, :, ks:ke, :]
            scores = np.einsum("bhqd,bhkd->bhqk", q_tile, k_tile) * scale
            P = np.where(valid[None, None, :, :], np.exp(scores - lse_tile[..., None]), 0.0)
            dV[:, :, ks:ke, :] += np.einsum("bhqk,bhqd->bhkd", P, do_tile)
            dP = np.einsum("bhqd,bhkd->bhqk", do_tile, v_tile)
            dS = P * (dP - delta_tile[..., None]) * scale
            dQ[:, :, qs:qe, :] += np.einsum("bhqk,bhkd->bhqd", dS, k_tile)
            dK[:, :, ks:ke, :] += np.einsum("bhqk,bhqd->bhkd", dS, q_tile)
    return dQ.astype(Q.dtype), dK.astype(K.dtype), dV.astype(V.dtype)
