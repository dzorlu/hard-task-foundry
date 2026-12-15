"""Oracle synchronized multi-rank DDP trainer for looped aux-loss-free MoE models."""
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
    """Initializes `world_size` synchronized rank replicas and per-rank AdamW optimizers."""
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
    """Runs one synchronized multi-rank DDP step with exact gradient & expert_bias all-reduce."""
    ranks: list[LoopedMoEQExitModel] = trainer_state["ranks"]
    optimizers: list[torch.optim.AdamW] = trainer_state["optimizers"]
    world_size = int(trainer_state["world_size"])
    bias_lr = float(trainer_state["bias_lr"])

    device = next(ranks[0].parameters()).device
    ids_dev = global_input_ids.to(device)
    tgts_dev = global_targets.to(device)
    total_bsz = float(ids_dev.shape[0])

    id_chunks = ids_dev.chunk(world_size, dim=0)
    tgt_chunks = tgts_dev.chunk(world_size, dim=0)
    chunk_weights = [float(c.shape[0]) / total_bsz for c in id_chunks]

    # 1. Local forward & backward on each rank replica
    weighted_loss = 0.0
    for rank_idx in range(world_size):
        model = ranks[rank_idx]
        opt = optimizers[rank_idx]
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model.forward_logits(id_chunks[rank_idx], num_passes=num_passes)[:, -1, :]
        loss = F.cross_entropy(logits, tgt_chunks[rank_idx])
        loss.backward()
        weighted_loss += chunk_weights[rank_idx] * float(loss.item())

    # 2. Exact gradient all-reduce across ranks (handling unused-expert None gradients cleanly)
    with torch.no_grad():
        rank_params = [list(m.parameters()) for m in ranks]
        num_params = len(rank_params[0])
        for p_idx in range(num_params):
            any_grad = False
            acc: torch.Tensor | None = None
            for r in range(world_size):
                g = rank_params[r][p_idx].grad
                if g is not None:
                    any_grad = True
                    scaled = g.detach() * chunk_weights[r]
                    acc = scaled if acc is None else (acc + scaled)
            if not any_grad:
                for r in range(world_size):
                    rank_params[r][p_idx].grad = None
            else:
                assert acc is not None
                for r in range(world_size):
                    rank_params[r][p_idx].grad = acc.clone()

        # 3. Synchronized aux-loss-free MoE expert_bias all-reduce
        num_moe = len(ranks[0].moe_layers())
        for l_idx in range(num_moe):
            global_counts = torch.zeros_like(ranks[0].moe_layers()[l_idx].last_expert_counts)
            for r in range(world_size):
                global_counts.add_(ranks[r].moe_layers()[l_idx].last_expert_counts)
            for r in range(world_size):
                ranks[r].moe_layers()[l_idx].apply_expert_bias_update(global_counts, bias_lr=bias_lr)

    # 4. Synchronized optimizer step on every rank
    for r in range(world_size):
        optimizers[r].step()

    trainer_state["step"] = int(trainer_state["step"]) + 1
    trainer_state["losses"].append(float(weighted_loss))
    return float(weighted_loss)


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
    """Runs a multi-step synchronized DDP training loop."""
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
