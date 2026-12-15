"""Read-only competing reference baselines for `ddp-chunked-qexit-resume-v0`."""
from __future__ import annotations

from typing import Any

import torch

from ddp_qexit_core import (
    LoopedMoEQExitModel,
    run_single_rank_reference,
)


def run_competing_baselines(
    train_model: LoopedMoEQExitModel,
    ddp_batches: list[tuple[torch.Tensor, torch.Tensor]],
    eval_model: LoopedMoEQExitModel,
    eval_ids: torch.Tensor,
    eval_targets: torch.Tensor,
    *,
    max_passes: int = 8,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluates single-rank global-batch reference and fixed-depth unchunked inference."""
    ref = run_single_rank_reference(train_model, ddp_batches, num_passes=2)

    ids = eval_ids.to(device)
    tgts = eval_targets.to(device)
    with torch.no_grad():
        logits_full = eval_model.forward_logits(ids, num_passes=max_passes)[:, -1, :]
        full_acc = float((logits_full.argmax(dim=-1) == tgts).float().mean().item())

        logits_shallow = eval_model.forward_logits(ids, num_passes=2)[:, -1, :]
        shallow_acc = float((logits_shallow.argmax(dim=-1) == tgts).float().mean().item())

    return [
        {
            "name": "single_rank_global_batch_ref",
            "steps": ref["step"],
            "final_loss": round(ref["losses"][-1], 6),
        },
        {
            "name": "fixed_full_pass_unchunked",
            "max_passes": max_passes,
            "mean_passes": float(max_passes),
            "pass_ratio": 1.0,
            "accuracy": round(full_acc, 4),
        },
        {
            "name": "fixed_shallow_2pass_unchunked",
            "max_passes": 2,
            "mean_passes": 2.0,
            "pass_ratio": round(2.0 / float(max_passes), 4),
            "accuracy": round(shallow_acc, 4),
        },
    ]
