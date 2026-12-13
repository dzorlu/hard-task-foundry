"""Read-only competing Zero-CoT looped baselines under the same footprint budget.

Provides:
  - **Baseline A (`PretrainedAnchorBaseline`)**: Unmodified frozen `AnchorLoopLM`
    evaluated at shallow (`3` passes) and deep (`16` passes) unrolls.
  - **Baseline B (`LowRankPassAdapterLM`)**: Zero-initialized rank-8 single-lane
    bottleneck pass adapter trained with randomized multi-pass supervision (`{2, 4, 8}`
    passes) and confidence-threshold halting (without active-batch compaction).
"""
from __future__ import annotations

import math
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_core import AdaptationBudget, AnchorLoopLM, unit_rms_norm
from bbh_micro import collate_batch


class LowRankPassAdapterLM(nn.Module):
    """Single-lane zero-initialized low-rank cross-pass residual adapter."""

    def __init__(self, anchor: AnchorLoopLM, rank: int = 8):
        super().__init__()
        self.anchor = anchor
        self.dim = anchor.dim
        self.down = nn.Linear(self.dim, rank, bias=False)
        self.up = nn.Linear(rank, self.dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

        nn.init.normal_(self.down.weight, std=0.1 / math.sqrt(self.dim))
        nn.init.normal_(self.up.weight, std=0.1 / math.sqrt(rank))

    def forward_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.anchor.forward_prelude(input_ids)

    def init_state(self, x_prelude: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"x": x_prelude.clone()}

    def run_one_pass(
        self,
        state: dict[str, torch.Tensor],
        x_prelude: torch.Tensor,
        pass_idx: int,
    ) -> dict[str, torch.Tensor]:
        del x_prelude, pass_idx
        x = state["x"]
        for blk in self.anchor.core:
            x = blk(x)
        g = 0.5 * torch.tanh(2.0 * self.gate)
        corr = g * self.up(F.silu(self.down(unit_rms_norm(x))))
        return {"x": x + corr}

    def readout_logits(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.anchor.forward_coda(state["x"])

    def forward_logits(self, input_ids: torch.Tensor, num_passes: int = 3) -> torch.Tensor:
        x_pre = self.forward_prelude(input_ids)
        st = self.init_state(x_pre)
        for p_idx in range(int(num_passes)):
            st = self.run_one_pass(st, x_pre, p_idx)
        return self.readout_logits(st)


def fit_baseline_b(
    anchor: AnchorLoopLM,
    train_examples: list[dict[str, Any]],
    *,
    budget: AdaptationBudget,
    steps: int = 12,
) -> LowRankPassAdapterLM:
    """Fit Baseline B across `{2, 4, 8}` pass depths within budget."""
    device = next(anchor.parameters()).device
    model = LowRankPassAdapterLM(anchor, rank=8).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1.5e-2, weight_decay=1e-4)

    allowed = [ex for ex in train_examples if int(ex.get("hops", 1)) <= budget.max_train_hops]
    rng = random.Random(2025)
    t0 = time.perf_counter()

    model.train()
    for step_idx in range(steps):
        if time.perf_counter() - t0 > budget.max_adapt_wall_sec * 0.5:
            break
        batch = [allowed[rng.randrange(len(allowed))] for _ in range(24)]
        input_ids, answer_ids, _ = collate_batch(batch, device=device)
        depth = (2, 4, min(8, budget.max_train_passes))[step_idx % 3]
        logits = model.forward_logits(input_ids, num_passes=depth)[:, -1, :]
        loss = F.cross_entropy(logits, answer_ids)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

    model.eval()
    return model


@torch.no_grad()
def predict_baseline_b_uncompacted(
    model: LowRankPassAdapterLM,
    input_ids: torch.Tensor,
    *,
    max_passes: int = 16,
    conf_threshold: float = 0.90,
) -> dict[str, Any]:
    """Confidence-masked halting without physical batch slicing (full batch runs every pass)."""
    bsz = int(input_ids.shape[0])
    device = input_ids.device
    x_pre = model.forward_prelude(input_ids)
    st = model.init_state(x_pre)

    settled = torch.zeros(bsz, dtype=torch.bool, device=device)
    pred_ids = torch.zeros(bsz, dtype=torch.long, device=device)
    exit_passes = torch.full((bsz,), int(max_passes), dtype=torch.long, device=device)
    trace: list[int] = []

    for p_idx in range(int(max_passes)):
        trace.append(bsz)
        st = model.run_one_pass(st, x_pre, p_idx)
        logits = model.readout_logits(st)[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        conf, top_id = probs.max(dim=-1)
        newly_done = (~settled) & ((conf >= conf_threshold) | (p_idx + 1 == max_passes))
        if newly_done.any():
            pred_ids[newly_done] = top_id[newly_done]
            exit_passes[newly_done] = p_idx + 1
            settled = settled | newly_done
        if bool(settled.all()):
            break

    return {
        "pred_ids": pred_ids,
        "exit_passes": exit_passes,
        "active_batch_trace": trace,
    }
