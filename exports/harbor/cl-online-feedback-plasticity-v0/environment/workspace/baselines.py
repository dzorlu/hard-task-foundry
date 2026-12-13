"""Read-only reference baselines for cl-online-feedback-plasticity-v0.

Provides two competing reference agents obeying the <= 8,192 float state budget:
  1. FrozenBaseOnlyAgent: Zero-plasticity floor delegating all queries to base_policy.
  2. ContextualREINFORCEAdapterAgent: Shared online REINFORCE policy-gradient adapter over
     context vectors and detached base-policy logits with within-episode tried-action masking.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenBaseOnlyAgent:
    """Zero-adaptation reference delegating directly to the frozen base policy."""

    def __init__(self, base_policy: nn.Module, device: str = "cpu") -> None:
        self.base = base_policy
        self.device = device
        self.n_actions = int(getattr(base_policy, "n_actions", 12))
        self.ep_mask = torch.zeros(self.n_actions, dtype=torch.float32, device=device)

    @torch.no_grad()
    def act(self, org_a: int, org_b: int, x_ctx: torch.Tensor, try_idx: int) -> int:
        if try_idx == 0:
            self.ep_mask.zero_()
        logits = self.base.forward_logits(org_a, org_b, x_ctx).detach().clone()
        logits = torch.where(self.ep_mask > 0.5, torch.full_like(logits, -1e9), logits)
        choice = int(logits.argmax().item())
        self.ep_mask[choice] = 1.0
        return choice

    def observe_feedback(
        self,
        org_a: int,
        org_b: int,
        x_ctx: torch.Tensor,
        action: int,
        reward: int,
        try_idx: int,
    ) -> None:
        return None


class ContextualREINFORCEAdapterAgent:
    """Online contextual REINFORCE residual adapter over base-policy logits and context."""

    def __init__(self, base_policy: nn.Module, device: str = "cpu") -> None:
        self.base = base_policy
        self.device = device
        self.d_ctx = int(getattr(base_policy, "d_ctx", 6))
        self.n_actions = int(getattr(base_policy, "n_actions", 12))
        self.n_orgs = int(getattr(base_policy, "n_orgs", 5))
        self.general_org = int(getattr(base_policy, "general_org", self.n_orgs))

        in_dim = self.d_ctx + self.n_actions + (self.n_orgs + 1)
        self.adapter = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.Tanh(),
            nn.Linear(32, self.n_actions),
        ).to(device)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.opt = torch.optim.SGD(self.adapter.parameters(), lr=0.12)
        self.ep_mask = torch.zeros(self.n_actions, dtype=torch.float32, device=device)

    def _features(self, org_a: int, org_b: int, x_ctx: torch.Tensor) -> torch.Tensor:
        base_l = self.base.forward_logits(org_a, org_b, x_ctx).detach()
        org_vec = torch.zeros(self.n_orgs + 1, dtype=torch.float32, device=x_ctx.device)
        if 0 <= org_a <= self.n_orgs:
            org_vec[org_a] += 1.0
        if 0 <= org_b <= self.n_orgs:
            org_vec[org_b] += 1.0
            org_vec *= 0.5
        return torch.cat([F.normalize(x_ctx, dim=-1), 0.1 * base_l, org_vec], dim=-1)

    @torch.no_grad()
    def act(self, org_a: int, org_b: int, x_ctx: torch.Tensor, try_idx: int) -> int:
        if org_a == self.general_org and org_b < 0:
            return int(self.base.forward_logits(org_a, org_b, x_ctx).argmax().item())
        if try_idx == 0:
            self.ep_mask.zero_()
        base_l = self.base.forward_logits(org_a, org_b, x_ctx).detach()
        logits = base_l + self.adapter(self._features(org_a, org_b, x_ctx))
        masked = torch.where(self.ep_mask > 0.5, torch.full_like(logits, -1e9), logits)
        if try_idx == 0:
            choice = int(masked.argmax().item())
        else:
            probs = F.softmax(masked, dim=-1)
            choice = int(torch.multinomial(probs, 1).item())
        self.ep_mask[choice] = 1.0
        return choice

    def observe_feedback(
        self,
        org_a: int,
        org_b: int,
        x_ctx: torch.Tensor,
        action: int,
        reward: int,
        try_idx: int,
    ) -> None:
        if org_a == self.general_org or org_b >= 0:
            return
        base_l = self.base.forward_logits(org_a, org_b, x_ctx).detach()
        logits = base_l + self.adapter(self._features(org_a, org_b, x_ctx))
        log_probs = F.log_softmax(logits, dim=-1)
        advantage = 1.0 if reward == 1 else -0.18
        loss = -advantage * log_probs[int(action)]
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
