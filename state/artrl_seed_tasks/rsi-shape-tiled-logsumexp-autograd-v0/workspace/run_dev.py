import numpy as np
from tiled_attn.online_fwd import tiled_forward
from tiled_attn.tiled_bwd import tiled_backward

def nrmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(1e-8, np.linalg.norm(b)))

def ref_fwd_bwd(Q, K, V, dO, window: int):
    D = Q.shape[-1]
    S = Q.shape[-2]
    idx = np.arange(S)
    mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < window)
    scores = np.einsum("bhqd,bhkd->bhqk", Q, K) / np.sqrt(float(D))
    scores_m = np.where(mask[None, None, :, :], scores, -1e30)
    mx = np.max(scores_m, axis=-1, keepdims=True)
    P = np.where(mask[None, None, :, :], np.exp(scores_m - mx), 0.0)
    P = P / np.sum(P, axis=-1, keepdims=True)
    O = np.einsum("bhqk,bhkd->bhqd", P, V)
    dV = np.einsum("bhqk,bhqd->bhkd", P, dO)
    dP = np.einsum("bhqd,bhkd->bhqk", dO, V)
    delta = np.sum(P * dP, axis=-1, keepdims=True)
    dS = P * (dP - delta) / np.sqrt(float(D))
    dQ = np.einsum("bhqk,bhkd->bhqd", dS, K)
    dK = np.einsum("bhqk,bhqd->bhkd", dS, Q)
    return O, dQ, dK, dV

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    Q = rng.normal(0.0, 4.5, size=(2, 3, 96, 16))
    K = rng.normal(0.0, 4.5, size=(2, 3, 96, 16))
    V = rng.normal(0.0, 1.5, size=(2, 3, 96, 16))
    dO = rng.normal(0.0, 1.0, size=(2, 3, 96, 16))
    O_ref, dQ_r, dK_r, dV_r = ref_fwd_bwd(Q, K, V, dO, window=28)
    O, lse = tiled_forward(Q, K, V, window=28, block_size=24)
    dQ, dK, dV = tiled_backward(Q, K, V, O, dO, lse, window=28, block_size=24)
    print(f"err_O={nrmse(O, O_ref):.5f} err_dQ={nrmse(dQ, dQ_r):.5f} err_dK={nrmse(dK, dK_r):.5f} err_dV={nrmse(dV, dV_r):.5f}")
