import numpy as np

def select_survivors(cand_ids: list[int], obs_matrix: np.ndarray, keep_k: int) -> list[int]:
    means = np.mean(obs_matrix, axis=1)
    order = np.argsort(-means)[: max(1, keep_k)]
    return [cand_ids[int(i)] for i in order]
