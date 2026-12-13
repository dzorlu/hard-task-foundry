"""Baseline Team Z-Score GRPO Credit Assignment (`swarm_rl/credit.py`)."""
from __future__ import annotations

import torch

from discovery_env import CreditConfig, RolloutBatch, SwarmPolicyNet


def compute_team_advantages(
    team_scores: torch.Tensor,
    config: CreditConfig,
) -> torch.Tensor:
    """Standard mean-seeking group z-score advantage across `G` parallel rollouts `[P, G]`."""
    mean = team_scores.mean(dim=-1, keepdim=True)
    std = team_scores.std(dim=-1, unbiased=False, keepdim=True)
    return torch.where(std > 1e-6, (team_scores - mean) / (std + 1e-6), torch.zeros_like(team_scores))


def compute_behavioral_repulsion(
    behav_vecs: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Baseline uniform intra-team bonus (`[P, G, N]`, zero diversity shaping)."""
    return torch.zeros(behav_vecs.shape[:3], dtype=behav_vecs.dtype, device=behav_vecs.device)


def assign_swarm_advantages(
    batch: RolloutBatch,
    policy: SwarmPolicyNet,
    config: CreditConfig,
) -> torch.Tensor:
    """Broadcast shared team z-score advantage uniformly across all agents and rounds `[P, G, N, R]`."""
    team_adv = compute_team_advantages(batch.team_scores, config)
    repel = compute_behavioral_repulsion(batch.behav_vecs, batch.valid_mask)
    per_agent = team_adv.unsqueeze(-1) + config.repulsion_coef * repel
    return per_agent.unsqueeze(-1).expand(
        batch.num_problems, batch.group_size, batch.n_agents, batch.n_rounds
    ).contiguous()
