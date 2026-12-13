"""Per-organization fast-weight linear bandit memory bank.

Baseline implementation: single-bank online EMA ridge-regularized linear operator
estimator per organization within the bounded float32 state budget.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class OperatorMemoryBank:
    """Bounded float32 per-organization linear operator state."""

    def __init__(
        self,
        n_orgs: int,
        n_actions: int,
        d_ctx: int,
        lr: float = 0.35,
        decay: float = 0.015,
        device: str = "cpu",
    ) -> None:
        self.n_orgs = int(n_orgs)
        self.n_actions = int(n_actions)
        self.d_ctx = int(d_ctx)
        self.lr = float(lr)
        self.decay = float(decay)
        self.device = device

        self.weights = torch.zeros(
            self.n_orgs, self.n_actions, self.d_ctx, dtype=torch.float32, device=device
        )
        self.action_counts = torch.zeros(
            self.n_orgs, self.n_actions, dtype=torch.float32, device=device
        )

    def has_org_evidence(self, org: int) -> bool:
        if not (0 <= org < self.n_orgs):
            return False
        return float(self.action_counts[org].sum().item()) > 0.5

    def read_operator(self, org: int) -> torch.Tensor:
        return self.weights[org]

    def read_counts(self, org: int) -> torch.Tensor:
        return self.action_counts[org]

    @torch.no_grad()
    def update(
        self,
        org: int,
        x_ctx: torch.Tensor,
        action: int,
        reward: int,
        try_idx: int,
    ) -> None:
        if not (0 <= org < self.n_orgs):
            return
        x = F.normalize(x_ctx.to(dtype=torch.float32), dim=-1)
        w_org = self.weights[org]
        pred = float((w_org[action] @ x).item())
        target = 1.0 if int(reward) == 1 else -0.25
        err = target - pred
        w_org[action].mul_(1.0 - self.decay).add_(self.lr * err * x)
        self.action_counts[org, action] += 1.0
