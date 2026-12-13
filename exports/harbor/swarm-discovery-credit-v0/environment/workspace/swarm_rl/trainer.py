"""Baseline Uncentered Clipped Importance-Sampling Policy Trainer (`swarm_rl/trainer.py`)."""
from __future__ import annotations

import torch

from discovery_env import CreditConfig, RolloutBatch, SwarmPolicyNet, TrainerConfig
from .credit import assign_swarm_advantages


def policy_gradient_loss(
    policy: SwarmPolicyNet,
    batch: RolloutBatch,
    advantages: torch.Tensor,
    config: TrainerConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Standard uncentered upper-clipped importance-sampling REINFORCE surrogate."""
    new_logprobs, _, entropy = policy.action_and_sample_logprobs(
        batch.obs_with_inbox,
        batch.actions,
        batch.sample_actions,
    )
    log_ratio = (new_logprobs - batch.old_logprobs).clamp(-12.0, 12.0)
    ratio = torch.exp(log_ratio)
    clipped_w = torch.clamp(ratio, max=1.0 + config.clip_eps).detach()

    adv_tok = advantages.detach().unsqueeze(-1).expand_as(new_logprobs)
    pg_loss = -(clipped_w * adv_tok * new_logprobs).mean()
    total_loss = pg_loss - config.entropy_coef * entropy

    stats = {
        "pg_loss": float(pg_loss.detach().item()),
        "entropy": float(entropy.detach().item()),
        "mean_ratio": float(ratio.detach().mean().item()),
    }
    return total_loss, stats


def train_swarm_step(
    policy: SwarmPolicyNet,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    credit_cfg: CreditConfig,
    trainer_cfg: TrainerConfig,
) -> dict[str, float]:
    """Run one multi-agent policy gradient update step on a lagged `RolloutBatch`."""
    advantages = assign_swarm_advantages(batch, policy, credit_cfg)
    loss, stats = policy_gradient_loss(policy, batch, advantages, trainer_cfg)

    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), trainer_cfg.max_grad_norm).item())
    optimizer.step()

    stats["grad_norm"] = grad_norm
    return stats
