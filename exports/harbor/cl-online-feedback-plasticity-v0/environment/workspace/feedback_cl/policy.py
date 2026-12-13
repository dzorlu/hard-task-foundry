"""Within-episode multi-try bandit action policy and compositional readout.

Baseline implementation: greedy first-try readout with within-episode tried-action
masking, inverse-count exploration bonus on retries, and additive operator readout.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from feedback_cl.memory import OperatorMemoryBank


class BanditActionPolicy:
    """Selects discrete actions within multi-try episodes and paired-org compositions."""

    def __init__(
        self,
        n_actions: int,
        explore_coef: float = 0.25,
        device: str = "cpu",
    ) -> None:
        self.n_actions = int(n_actions)
        self.explore_coef = float(explore_coef)
        self.device = device
        self.ep_tried_mask = torch.zeros(self.n_actions, dtype=torch.float32, device=device)

    def reset_episode(self) -> None:
        self.ep_tried_mask.zero_()

    @torch.no_grad()
    def select_compositional(
        self,
        memory: OperatorMemoryBank,
        base_policy: nn.Module,
        org_a: int,
        org_b: int,
        x_ctx: torch.Tensor,
    ) -> int:
        x = F.normalize(x_ctx.to(dtype=torch.float32), dim=-1)
        has_a = memory.has_org_evidence(org_a)
        has_b = memory.has_org_evidence(org_b)
        if not (has_a and has_b):
            logits = base_policy.forward_logits(org_a, org_b, x_ctx)
            return int(logits.argmax().item())
        scores = (memory.read_operator(org_a) + memory.read_operator(org_b)) @ x
        return int(scores.argmax().item())

    @torch.no_grad()
    def select_single(
        self,
        memory: OperatorMemoryBank,
        base_policy: nn.Module,
        org_a: int,
        x_ctx: torch.Tensor,
        try_idx: int,
    ) -> int:
        if try_idx == 0:
            self.reset_episode()

        x = F.normalize(x_ctx.to(dtype=torch.float32), dim=-1)
        if memory.has_org_evidence(org_a):
            scores = memory.read_operator(org_a) @ x
        else:
            scores = 0.05 * base_policy.forward_logits(org_a, -1, x_ctx).detach().to(torch.float32)

        if try_idx > 0:
            counts = memory.read_counts(org_a)
            bonus = self.explore_coef / torch.sqrt(counts + 1.0)
            scores = scores + bonus

        masked = torch.where(self.ep_tried_mask > 0.5, torch.full_like(scores, -1e9), scores)
        choice = int(masked.argmax().item())
        self.ep_tried_mask[choice] = 1.0
        return choice
