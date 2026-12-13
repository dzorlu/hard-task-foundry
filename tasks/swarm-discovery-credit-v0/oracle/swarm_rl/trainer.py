"""Off-Policy IcePop + Detached K-Sample Score-Centered Policy Trainer (`oracle/swarm_rl/trainer.py`)."""
from __future__ import annotations

import torch

from discovery_env import CreditConfig, RolloutBatch, SwarmPolicyNet, TrainerConfig
from .credit import assign_swarm_advantages


def _icepop_w(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    low: float,
    high: float,
    clip_eps: float,
) -> torch.Tensor:
    """Detached two-sided IcePop trust-region weight: soft-clamped inside `[low, high]`, `0.0` outside."""
    ratio = torch.exp((logp_new - logp_old).clamp(-20.0, 20.0))
    inside = (ratio >= low) & (ratio <= high)
    tamed = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    return torch.where(inside, tamed, torch.zeros_like(ratio)).detach()


def policy_gradient_loss(
    policy: SwarmPolicyNet,
    batch: RolloutBatch,
    advantages: torch.Tensor,
    config: TrainerConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """IcePop + detached K-sample score-centered policy gradient loss.

    Guarantees exact zero expected gradient shift under arbitrary constant advantage offsets
    even when `policy` lags behind behavior policy `pi_old` under active ratio truncation.
    """
    real_lp_new, samp_lp_new, entropy = policy.action_and_sample_logprobs(
        batch.obs_with_inbox,
        batch.actions,
        batch.sample_actions,
    )
    w_real = _icepop_w(real_lp_new, batch.old_logprobs, config.icepop_low, config.icepop_high, config.clip_eps)
    w_samp = _icepop_w(
        samp_lp_new, batch.sample_old_logprobs, config.icepop_low, config.icepop_high, config.clip_eps
    )

    adv_tok = advantages.detach().unsqueeze(-1).expand_as(real_lp_new)
    k_draws = float(samp_lp_new.shape[-1])

    realized_coeff = (-adv_tok * w_real).detach()
    baseline_coeff = ((adv_tok.unsqueeze(-1) * w_samp) / k_draws).detach()

    pg_loss = (realized_coeff * real_lp_new).mean() + (baseline_coeff * samp_lp_new).sum(dim=-1).mean()
    total_loss = pg_loss - config.entropy_coef * entropy

    active_frac = float((w_real > 0.0).float().mean().item())
    stats = {
        "pg_loss": float(pg_loss.detach().item()),
        "entropy": float(entropy.detach().item()),
        "icepop_active_frac": active_frac,
        "mean_w_real": float(w_real.mean().item()),
    }
    return total_loss, stats


def train_swarm_step(
    policy: SwarmPolicyNet,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    credit_cfg: CreditConfig,
    trainer_cfg: TrainerConfig,
) -> dict[str, float]:
    """Execute one IcePop score-centered multi-agent policy optimization step."""
    advantages = assign_swarm_advantages(batch, policy, credit_cfg)
    loss, stats = policy_gradient_loss(policy, batch, advantages, trainer_cfg)

    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), trainer_cfg.max_grad_norm).item())
    optimizer.step()

    stats["grad_norm"] = grad_norm
    return stats
