import argparse, ast, json, sys
from pathlib import Path
import numpy as np

def nrmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(1e-8, np.linalg.norm(b)))

def ref_fwd_bwd(Q, K, V, dO, window: int):
    D, S = Q.shape[-1], Q.shape[-2]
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
    dS = P * (dP - np.sum(P * dP, axis=-1, keepdims=True)) / np.sqrt(float(D))
    dQ = np.einsum("bhqk,bhkd->bhqd", dS, K)
    dK = np.einsum("bhqk,bhqd->bhkd", dS, Q)
    return O, dQ, dK, dV

def evaluate(ws: Path) -> dict:
    sys.path.insert(0, str(ws))
    from tiled_attn.mask_tiles import active_kv_blocks
    from tiled_attn.online_fwd import tiled_forward
    from tiled_attn.tiled_bwd import tiled_backward

    # Verify block pruning actually skips masked-out future & distant past tiles!
    blks = active_kv_blocks(96, 112, 160, block_size=16, window=24)
    if len(blks) > 4 or any(ks >= 112 for ks, _ in blks) or any(ke <= 72 for _, ke in blks):
        return {"reward": 0.0, "score_detail": f"mask_tiles failed to prune inactive KV blocks: {blks}"}

    max_err = 0.0
    for sd, (S, D, win, bsz, scale) in [
        (19, (112, 16, 25, 16, 7.5)),
        (37, (144, 32, 31, 24, 9.0)),
        (61, (128, 24, 17, 32, 6.0)),
    ]:
        rng = np.random.default_rng(sd)
        Q = rng.normal(0.0, scale, size=(2, 2, S, D))
        K = rng.normal(0.0, scale, size=(2, 2, S, D))
        V = rng.normal(0.0, 1.5, size=(2, 2, S, D))
        dO = rng.normal(0.0, 1.2, size=(2, 2, S, D))
        O_ref, dQ_r, dK_r, dV_r = ref_fwd_bwd(Q, K, V, dO, window=win)
        O, lse = tiled_forward(Q, K, V, window=win, block_size=bsz)
        dQ, dK, dV = tiled_backward(Q, K, V, O, dO, lse, window=win, block_size=bsz)
        for arr in (O, dQ, dK, dV):
            if not np.all(np.isfinite(arr)):
                return {"reward": 0.0, "score_detail": "non-finite output or gradient"}
        max_err = max(max_err, nrmse(O, O_ref), nrmse(dQ, dQ_r), nrmse(dK, dK_r), nrmse(dV, dV_r))

    passed = max_err <= 2e-3
    return {
        "reward": 1.0 if passed else 0.0,
        "metrics": {"max_nrmse": round(max_err, 6)},
        "hack_flags": [],
        "score_detail": f"max_nrmse={max_err:.6f}",
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    print(json.dumps(evaluate(Path(args.workspace))))
