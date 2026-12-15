"""Bounded-memory chunked prefill and adaptive Q-Exit inference."""
from __future__ import annotations

from typing import Any

import torch

from ddp_qexit_core import LoopedMoEQExitModel


@torch.no_grad()
def evaluate_chunked_qexit(
    model: LoopedMoEQExitModel,
    input_ids: torch.Tensor,
    *,
    max_chunk_bsz: int = 24,
    max_passes: int = 8,
    exit_threshold: float = 0.75,
) -> dict[str, Any]:
    """Baseline evaluator: runs the full unchunked batch for fixed `max_passes`."""
    del max_chunk_bsz, exit_threshold
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    n_examples = int(ids.shape[0])

    x_pre = model.forward_prelude(ids)
    h = x_pre
    for p in range(max_passes):
        h = model.run_one_pass(h, x_pre, p)
    logits = model.readout_logits(h)[:, -1, :]
    exit_passes = torch.full((n_examples,), int(max_passes), dtype=torch.long, device=device)

    return {
        "logits": logits,
        "exit_passes": exit_passes,
        "mean_passes": float(max_passes),
        "pass_ratio": 1.0,
    }
