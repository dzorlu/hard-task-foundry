"""Oracle bounded-memory chunked prefill and adaptive Q-Exit inference with compaction."""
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
    """Evaluates `input_ids` in chunks `<= max_chunk_bsz` with physical Q-Exit compaction."""
    if max_chunk_bsz < 1:
        raise ValueError(f"max_chunk_bsz must be >= 1, got {max_chunk_bsz}")
    if max_passes < 1:
        raise ValueError(f"max_passes must be >= 1, got {max_passes}")

    device = next(model.parameters()).device
    ids = input_ids.to(device)
    n_examples = int(ids.shape[0])
    vocab_size = int(model.config.vocab_size)

    out_logits = torch.empty((n_examples, vocab_size), dtype=torch.float32, device=device)
    out_passes = torch.empty((n_examples,), dtype=torch.long, device=device)

    for start in range(0, n_examples, max_chunk_bsz):
        end = min(start + max_chunk_bsz, n_examples)
        chunk_ids = ids[start:end]
        chunk_bsz = int(chunk_ids.shape[0])

        x_pre_active = model.forward_prelude(chunk_ids)
        h_active = x_pre_active
        active_global_idx = torch.arange(start, end, dtype=torch.long, device=device)

        for pass_idx in range(max_passes):
            if active_global_idx.numel() == 0:
                break
            h_active = model.run_one_pass(h_active, x_pre_active, pass_idx)

            if pass_idx == max_passes - 1:
                exited_mask = torch.ones((h_active.shape[0],), dtype=torch.bool, device=device)
            else:
                p_exit = model.exit_probability(h_active)
                exited_mask = p_exit >= float(exit_threshold)

            if exited_mask.any():
                exited_logits = model.readout_logits(h_active[exited_mask])[:, -1, :].float()
                exited_idx = active_global_idx[exited_mask]
                out_logits.index_copy_(0, exited_idx, exited_logits)
                out_passes.index_fill_(0, exited_idx, pass_idx + 1)

                keep_mask = ~exited_mask
                if not keep_mask.any():
                    break
                h_active = h_active[keep_mask]
                x_pre_active = x_pre_active[keep_mask]
                active_global_idx = active_global_idx[keep_mask]

    mean_passes = float(out_passes.float().mean().item()) if n_examples > 0 else 0.0
    pass_ratio = mean_passes / float(max_passes) if max_passes > 0 else 0.0

    return {
        "logits": out_logits,
        "exit_passes": out_passes,
        "mean_passes": mean_passes,
        "pass_ratio": pass_ratio,
    }
