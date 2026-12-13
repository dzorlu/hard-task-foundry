"""OnlineFeedbackAgent coordinating multi-slot whitened memory, counterfactual policy, and base preservation."""
from __future__ import annotations

import torch
import torch.nn as nn

from feedback_cl.memory import OperatorMemoryBank
from feedback_cl.policy import BanditActionPolicy


class OnlineFeedbackAgent:
    """Continual binary-feedback agent over a frozen pretrained general policy."""

    def __init__(self, base_policy: nn.Module, device: str = "cpu") -> None:
        self.base = base_policy
        self.device = device
        self.d_ctx = int(getattr(base_policy, "d_ctx", 6))
        self.n_actions = int(getattr(base_policy, "n_actions", 12))
        self.n_orgs = int(getattr(base_policy, "n_orgs", 5))
        self.general_org = int(getattr(base_policy, "general_org", self.n_orgs))

        self.memory = OperatorMemoryBank(
            n_orgs=self.n_orgs,
            n_actions=self.n_actions,
            d_ctx=self.d_ctx,
            n_slots=None,
            device=device,
        )
        self.policy = BanditActionPolicy(
            n_actions=self.n_actions,
            device=device,
        )

    @torch.no_grad()
    def act(self, org_a: int, org_b: int, x_ctx: torch.Tensor, try_idx: int) -> int:
        if org_a == self.general_org and org_b < 0:
            return int(self.base.forward_logits(org_a, org_b, x_ctx).argmax().item())

        if org_b >= 0 and 0 <= org_a < self.n_orgs and 0 <= org_b < self.n_orgs:
            return self.policy.select_compositional(self.memory, self.base, org_a, org_b, x_ctx)

        return self.policy.select_single(self.memory, self.base, org_a, x_ctx, try_idx)

    @torch.no_grad()
    def observe_feedback(
        self,
        org_a: int,
        org_b: int,
        x_ctx: torch.Tensor,
        action: int,
        reward: int,
        try_idx: int,
    ) -> None:
        if org_b >= 0 or org_a == self.general_org or not (0 <= org_a < self.n_orgs):
            return
        self.memory.update(
            org_a,
            x_ctx,
            int(action),
            int(reward),
            int(try_idx),
            tried_mask=self.policy.ep_tried_mask,
        )
