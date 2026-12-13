"""Reference streamed Zero-CoT predictor with state-convergence halting and active-batch compaction.

Executes a single multi-pass sweep over `input_ids`, monitoring per-item `<box>`
carry-state relative convergence alongside selective Coda top-2 logit margin
confirmation, and physically slices settled batch items out of `x_prelude` and
all carried state tensors (`H`, `S`) before deeper core passes run.
"""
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
    """Single streamed multi-pass sweep with physical active-batch compaction."""
    model.eval()
    b_total = int(input_ids.shape[0])
    device = input_ids.device

    x_anc = model.forward_prelude(input_ids)
    state = model.init_state(x_anc)

    active_idx = torch.arange(b_total, dtype=torch.long, device=device)
    pred_ids = torch.zeros(b_total, dtype=torch.long, device=device)
    exit_passes = torch.full((b_total,), int(max_passes), dtype=torch.long, device=device)
    active_batch_trace: list[int] = []

    carry_lane = 1 if ("H" in state and state["H"].ndim == 4 and state["H"].shape[2] > 1) else 0

    for pass_idx in range(int(max_passes)):
        if active_idx.numel() == 0:
            break

        active_batch_trace.append(int(active_idx.numel()))
        prev_box = (
            state["H"][:, -1, carry_lane, :].clone()
            if "H" in state
            else next(iter(state.values()))[:, -1].clone()
        )

        state = model.run_one_pass(state, x_anc, pass_idx)
        pass_num = pass_idx + 1

        if pass_num == int(max_passes):
            final_logits = model.readout_logits(state)[:, -1, :]
            pred_ids[active_idx] = final_logits.argmax(dim=-1)
            exit_passes[active_idx] = pass_num
            break

        curr_box = (
            state["H"][:, -1, carry_lane, :]
            if "H" in state
            else next(iter(state.values()))[:, -1]
        )
        rel_delta = (curr_box - prev_box).norm(dim=-1) / curr_box.norm(dim=-1).clamp_min(1e-6)
        halt_candidates = (pass_num >= 2) & (rel_delta < 0.022)

        if bool(halt_candidates.any()):
            sub_state = {k: v[halt_candidates] for k, v in state.items()}
            sub_logits = model.readout_logits(sub_state)[:, -1, :]
            top2 = sub_logits.topk(2, dim=-1).values
            confirmed = (top2[:, 0] - top2[:, 1]) > 2.0

            if bool(confirmed.any()):
                cand_local = halt_candidates.nonzero(as_tuple=False).squeeze(-1)
                done_local = cand_local[confirmed]
                done_global = active_idx[done_local]

                pred_ids[done_global] = sub_logits[confirmed].argmax(dim=-1)
                exit_passes[done_global] = pass_num

                keep_mask = torch.ones(active_idx.numel(), dtype=torch.bool, device=device)
                keep_mask[done_local] = False
                active_idx = active_idx[keep_mask]
                x_anc = x_anc[keep_mask]
                state = {k: v[keep_mask] for k, v in state.items()}

    return {
        "pred_ids": pred_ids,
        "exit_passes": exit_passes,
        "active_batch_trace": active_batch_trace,
    }
