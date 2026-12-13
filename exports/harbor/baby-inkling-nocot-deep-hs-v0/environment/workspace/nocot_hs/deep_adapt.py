"""Baseline fixed-depth Zero-CoT adaptation on shallow-to-medium problems."""
from __future__ import annotations

import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_core import AdaptationBudget, AnchorLoopLM
from bbh_micro import collate_batch


def adapt_deep_passes(
    model: nn.Module,
    anchor: AnchorLoopLM,
    train_examples: list[dict[str, Any]],
    *,
    budget: AdaptationBudget,
) -> dict[str, Any]:
    """Baseline fixed-depth terminal `<box>` cross-entropy adaptation."""
    del anchor
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or not train_examples:
        return {"steps": 0, "wall_sec": 0.0, "final_loss": 0.0}

    allowed = [ex for ex in train_examples if int(ex.get("hops", 1)) <= budget.max_train_hops]
    rng = random.Random(1234)
    optimizer = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=1e-4)

    target_passes = min(4, budget.max_train_passes)
    batch_size = 24
    max_steps = 20
    last_loss = 0.0
    steps_run = 0

    model.train()
    for _ in range(max_steps):
        if time.perf_counter() - t0 > budget.max_adapt_wall_sec * 0.85:
            break
        batch = [allowed[rng.randrange(len(allowed))] for _ in range(batch_size)]
        input_ids, answer_ids, _ = collate_batch(batch, device=device)

        logits = model.forward_logits(input_ids, num_passes=target_passes)[:, -1, :]
        loss = F.cross_entropy(logits, answer_ids)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        last_loss = float(loss.item())
        steps_run += 1

    model.eval()
    return {
        "steps": steps_run,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "final_loss": round(last_loss, 5),
    }
