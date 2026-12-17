import numpy as np

def select_survivors(cand_ids: list[int], obs_matrix: np.ndarray, keep_k: int) -> list[int]:
    col_median = np.median(obs_matrix, axis=0, keepdims=True)
    centered = obs_matrix - col_median
    n_reps = centered.shape[1]
    mu = np.mean(centered, axis=1)
    sd = np.std(centered, axis=1) if n_reps > 1 else np.zeros(len(cand_ids))
    lcb = mu - (1.05 / np.sqrt(float(max(1, n_reps)))) * sd
    order = np.argsort(-lcb)[: max(1, min(len(cand_ids), keep_k))]
    return [cand_ids[int(i)] for i in order]
