"""Read-only competing baseline for `verl-async-agent-loop-v0`.

Implements an unfiltered off-policy PPO step (`unfiltered_offpolicy_ppo_step`) against
`batch.rollout_log_probs` across all worker shards (including severely lagging `version = 0`
replicas) without staleness gating, dual-clip bounds, or context-evicting stepwise rows.
"""
from __future__ import annotations

import torch

from async_agent_trainer import (
    AsyncTrainConfig,
    RolloutBatch,
    compute_actor_log_probs,
    compute_episode_grpo_advantages,
)
from rollout_env import CausalRoPEActor


def unfiltered_offpolicy_ppo_step(
    actor: CausalRoPEActor,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    config: AsyncTrainConfig,
) -> dict[str, float]:
    """Standard multi-epoch PPO clipping against behavior `rollout_log_probs` on all shards."""
    advantages, weights = compute_episode_grpo_advantages(batch)
    actor.train()
    last_loss = 0.0
    for _ in range(config.ppo_epochs):
        cur_lp = compute_actor_log_probs(actor, batch, temperature=config.temperature)
        ratio = (cur_lp - batch.rollout_log_probs).clamp(-10.0, 10.0).exp()
        pg1 = -advantages * ratio
        pg2 = -advantages * ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
        loss = (torch.maximum(pg1, pg2) * weights).sum()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
        optimizer.step()
        last_loss = float(loss.item())
    actor.eval()
    return {"loss": last_loss}
