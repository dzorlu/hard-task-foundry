"""Simulated multi-rank DDP trainer for looped aux-loss-free MoE models."""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from ddp_qexit_core import LoopedMoEQExitModel


def create_ddp_trainer_state(
    base_model: LoopedMoEQExitModel,
    *,
    world_size: int = 2,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    bias_lr: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Initializes `world_size` rank replicas and per-rank AdamW optimizers."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    device = next(base_model.parameters()).device
    ranks: list[LoopedMoEQExitModel] = []
    optimizers: list[torch.optim.AdamW] = []
    for _ in range(world_size):
        replica = copy.deepcopy(base_model).to(device)
        replica.train()
        opt = torch.optim.AdamW(replica.parameters(), lr=lr, weight_decay=weight_decay)
        ranks.append(replica)
        optimizers.append(opt)
    return {
        "ranks": ranks,
        "optimizers": optimizers,
        "model": ranks[0],
        "world_size": int(world_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "bias_lr": float(bias_lr),
        "seed": int(seed),
        "step": 0,
        "losses": [],
    }


def ddp_train_step(
    trainer_state: dict[str, Any],
    global_input_ids: torch.Tensor,
    global_targets: torch.Tensor,
    *,
    num_passes: int = 2,
) -> float:
    """Runs one multi-rank training step (baseline: independent local rank updates)."""
    ranks: list[LoopedMoEQExitModel] = trainer_state["ranks"]
    optimizers: list[torch.optim.AdamW] = trainer_state["optimizers"]
    world_size = int(trainer_state["world_size"])
    bias_lr = float(trainer_state["bias_lr"])

    device = next(ranks[0].parameters()).device
    id_chunks = global_input_ids.to(device).chunk(world_size, dim=0)
    tgt_chunks = global_targets.to(device).chunk(world_size, dim=0)

    step_losses: list[float] = []
    for rank_idx in range(world_size):
        model = ranks[rank_idx]
        opt = optimizers[rank_idx]
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model.forward_logits(id_chunks[rank_idx], num_passes=num_passes)[:, -1, :]
        loss = F.cross_entropy(logits, tgt_chunks[rank_idx])
        loss.backward()
        opt.step()
        with torch.no_grad():
            for moe in model.moe_layers():
                moe.apply_expert_bias_update(moe.last_expert_counts.clone(), bias_lr=bias_lr)
        step_losses.append(float(loss.item()))

    mean_loss = sum(step_losses) / float(world_size)
    trainer_state["step"] = int(trainer_state["step"]) + 1
    trainer_state["losses"].append(mean_loss)
    return mean_loss


def run_ddp_training(
    base_model: LoopedMoEQExitModel,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    world_size: int = 2,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    bias_lr: float = 0.05,
    num_passes: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Runs a multi-step simulated DDP training loop."""
    state = create_ddp_trainer_state(
        base_model,
        world_size=world_size,
        lr=lr,
        weight_decay=weight_decay,
        bias_lr=bias_lr,
        seed=seed,
    )
    for ids, tgts in batches:
        ddp_train_step(state, ids, tgts, num_passes=num_passes)
    return state
