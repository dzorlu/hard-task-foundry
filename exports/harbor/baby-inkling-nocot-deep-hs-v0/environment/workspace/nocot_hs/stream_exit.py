"""Baseline uniform fixed-pass Zero-CoT predictor."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


@torch.no_grad()
def streamed_adaptive_predict(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    max_passes: int = 16,
) -> dict[str, Any]:
    """Uniform fixed-pass sweep running all batch items to `max_passes`."""
    model.eval()
    bsz = int(input_ids.shape[0])
    device = input_ids.device

    x_pre = model.forward_prelude(input_ids)
    state = model.init_state(x_pre)
    active_batch_trace: list[int] = []

    for pass_idx in range(int(max_passes)):
        active_batch_trace.append(bsz)
        state = model.run_one_pass(state, x_pre, pass_idx)

    logits = model.readout_logits(state)[:, -1, :]
    pred_ids = logits.argmax(dim=-1)
    exit_passes = torch.full((bsz,), int(max_passes), dtype=torch.long, device=device)
    return {
        "pred_ids": pred_ids,
        "exit_passes": exit_passes,
        "active_batch_trace": active_batch_trace,
    }
