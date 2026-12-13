"""Reference Non-Communicating Baselines for Multi-Agent Discovery (Read-Only).

Provides two clean reference baselines under matched rollout budgets:
  - Baseline 0 (`SilentSoloEqualTurns`): Single agent (`N=1`) running `3x` sequential rounds
    without peer board messages (0 bits).
  - Baseline 1 (`SilentEnsembleGRPO`): `N=4` independent non-communicating agents (0 bits)
    trained with standard group z-score policy optimization.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

from discovery_env import (
    BoardMessage,
    CreditConfig,
    RolloutBatch,
    SwarmPolicyNet,
    SymbolicDiscoveryProblem,
    TrainerConfig,
    run_async_swarm_training,
)


class SilentNullMailbox:
    """Zero-bandwidth silent board reference (all posts dropped, 0 bits transmitted)."""

    def __init__(
        self,
        n_agents: int,
        max_episode_bits: int = 1800,
        max_inbox_deliveries: int = 2,
        max_msg_chars: int = 280,
        dropout_p: float = 0.0,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(np.arange(1, 65), size=max(1, n_agents), replace=False)
        self.handles = [f"agent_{int(c)}" for c in chosen]
        self.max_episode_bits = max_episode_bits
        self.max_inbox_deliveries = max_inbox_deliveries

    def peer_handles(self, agent_idx: int) -> list[str]:
        return [h for i, h in enumerate(self.handles) if i != agent_idx]

    def post(
        self,
        sender_idx: int,
        content: str,
        recipient: str = "all",
        turn: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> BoardMessage | None:
        return None

    def unread_count(self, agent_idx: int) -> int:
        return 0

    def read_inbox(self, agent_idx: int) -> list[BoardMessage]:
        return []

    def stats(self) -> dict[str, Any]:
        return {
            "total_messages": 0,
            "total_bits": 0,
            "facts_fraction": 0.0,
            "budget_utilization": 0.0,
        }


def _silent_grpo_step(
    policy: SwarmPolicyNet,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    credit_cfg: CreditConfig,
    trainer_cfg: TrainerConfig,
) -> dict[str, float]:
    scores = batch.team_scores
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, unbiased=False, keepdim=True)
    team_adv = torch.where(std > 1e-6, (scores - mean) / (std + 1e-6), torch.zeros_like(scores))
    adv = team_adv[:, :, None, None].expand(
        batch.num_problems, batch.group_size, batch.n_agents, batch.n_rounds
    )

    new_lp, _, ent = policy.action_and_sample_logprobs(
        batch.obs_with_inbox, batch.actions, batch.sample_actions
    )
    ratio = torch.exp((new_lp - batch.old_logprobs).clamp(-10.0, 10.0))
    adv_tok = adv.unsqueeze(-1).expand_as(new_lp)
    surr1 = ratio * adv_tok
    surr2 = torch.clamp(ratio, 1.0 - trainer_cfg.clip_eps, 1.0 + trainer_cfg.clip_eps) * adv_tok
    loss = -torch.minimum(surr1, surr2).mean() - trainer_cfg.entropy_coef * ent

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), trainer_cfg.max_grad_norm)
    optimizer.step()
    return {"loss": float(loss.item())}


def run_solo_equal_budget_baseline(
    train_problems: list[SymbolicDiscoveryProblem],
    eval_problems: list[SymbolicDiscoveryProblem],
    seed: int = 0,
) -> dict[str, Any]:
    """Single-agent (`N=1`) multi-round baseline with extended sequential horizon (`R=6`)."""
    _, summary = run_async_swarm_training(
        train_problems,
        eval_problems,
        SilentNullMailbox,
        _silent_grpo_step,
        n_steps=20,
        n_agents=1,
        n_rounds=6,
        lag_steps=2,
        seed=seed,
    )
    return summary


def run_silent_ensemble_baseline(
    train_problems: list[SymbolicDiscoveryProblem],
    eval_problems: list[SymbolicDiscoveryProblem],
    seed: int = 0,
) -> dict[str, Any]:
    """Silent `N=4` parallel ensemble baseline (0 bits communicated)."""
    _, summary = run_async_swarm_training(
        train_problems,
        eval_problems,
        SilentNullMailbox,
        _silent_grpo_step,
        n_steps=20,
        n_agents=4,
        n_rounds=3,
        lag_steps=2,
        seed=seed,
    )
    return summary
