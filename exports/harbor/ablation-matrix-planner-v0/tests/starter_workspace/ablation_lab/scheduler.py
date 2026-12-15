"""Multi-worker ablation batch scheduler (starter baseline)."""
from __future__ import annotations

import numpy as np

from ablation_env import ALL_CONFIGS, AblationRunner, TrialRequest, TrialResult


def propose_ablation_batch(
    runner: AblationRunner,
    history: list[TrialResult],
    round_idx: int,
) -> list[TrialRequest]:
    """Propose a batch of parallel (config, seed) worker trials for `round_idx`."""
    rng = np.random.default_rng(2027 + round_idx * 131 + len(history))
    order = rng.permutation(len(ALL_CONFIGS))
    remaining = runner.remaining_gpu_hours
    batch: list[TrialRequest] = []
    base_seed = 7000 + round_idx * 100 + len(history)

    for k, idx in enumerate(order):
        if len(batch) >= runner.max_workers_per_round:
            break
        cfg = ALL_CONFIGS[int(idx)]
        _, _, gpu_h = runner.config_cost(cfg)
        if gpu_h <= remaining + 1e-9:
            batch.append(TrialRequest(config=cfg, seed=base_seed + k))
            remaining -= gpu_h
    return batch
