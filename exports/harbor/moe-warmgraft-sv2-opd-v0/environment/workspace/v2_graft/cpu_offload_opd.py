"""Starter baseline: standard on-device AdamW with shallow 2-pass cross-entropy fine-tuning."""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_hs_core import GraftBudget, ParentMoEHS


def train_cpu_offload_opd(
    model: nn.Module,
    teacher: ParentMoEHS,
    train_examples: list[dict[str, Any]],
    *,
    budget: GraftBudget = GraftBudget(),
) -> dict[str, Any]:
    """Baseline full-batch on-device AdamW training on 2-pass cross-entropy."""
    del teacher
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)

    input_ids = torch.tensor([ex["input_ids"] for ex in train_examples], dtype=torch.long, device=device)
    answer_ids = torch.tensor([ex["answer_id"] for ex in train_examples], dtype=torch.long, device=device)
    n_total = int(input_ids.shape[0])
    batch_size = min(32, n_total)

    steps = 0
    last_loss = 0.0
    max_steps = 12
    for step_i in range(max_steps):
        if time.perf_counter() - t0 > budget.max_train_wall_sec * 0.8:
            break
        start = (step_i * batch_size) % n_total
        end = min(start + batch_size, n_total)
        x_b = input_ids[start:end]
        y_b = answer_ids[start:end]

        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_logits(x_b, num_passes=2)[:, -1, :]
        loss = F.cross_entropy(logits, y_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        last_loss = float(loss.item())
        steps += 1

    model.eval()
    return {
        "optimizer": optimizer,
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "grad_accum": 1,
        "micro_batch_size": batch_size,
    }
