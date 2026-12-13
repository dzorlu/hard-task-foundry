"""Counterfactual within-episode bandit exploration and calibrated operator composition.

Implements:
  - Strict within-episode refuted-action elimination across multi-try budgets;
  - Archived-slot diagnostic probing on retry try_idx == 1 for single-episode A -> B -> A recall;
  - Positive-exposure and inverse-count optimism exploration across unrefuted candidates;
  - Scale-calibrated zero-shot additive operator readout for paired (org_a, org_b) queries.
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
        explore_coef: float = 0.18,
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

        w_a = memory.read_operator(org_a)
        w_b = memory.read_operator(org_b)
        scores = (w_a + w_b) @ x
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
        cur_s = memory.active_slot(org_a)

        # On retry try_idx == 1, probe the highest-evidence consolidated archive slot
        if try_idx == 1:
            best_arch_slot = -1
            best_arch_score = -1e9
            for sl in range(memory.n_slots):
                if sl != cur_s and memory.is_slot_consolidated(org_a, sl):
                    sc = float(memory.slot_scores[org_a, sl].item())
                    if sc > best_arch_score:
                        best_arch_score = sc
                        best_arch_slot = sl
            if best_arch_slot >= 0 and (
                best_arch_score > -2.8 or memory.is_slot_consolidated(org_a, cur_s)
            ):
                cand = int((memory.calibrated_slot_operator(org_a, best_arch_slot) @ x).argmax().item())
                if float(self.ep_tried_mask[cand].item()) < 0.5:
                    self.ep_tried_mask[cand] = 1.0
                    return cand

        if memory.has_org_evidence(org_a):
            scores = memory.calibrated_slot_operator(org_a, cur_s) @ x
            pos_c = memory.read_pos_counts(org_a)
            if try_idx == 0:
                scores = scores + 0.12 * (pos_c < 0.5).to(dtype=torch.float32)
            else:
                if float(memory.org_streak_miss[org_a].item()) >= 1.0:
                    st_op = memory.staging_operator(org_a)
                    if float(st_op.norm().item()) > 1e-4:
                        scores = 0.50 * scores + 0.50 * (st_op @ x)
                cnt = memory.read_counts(org_a)
                scores = (
                    scores
                    + 1.05 / (pos_c + 1.0)
                    + (self.explore_coef * (1.0 + 0.25 * float(try_idx))) / torch.sqrt(cnt + 1.0)
                )
        else:
            cnt = memory.read_counts(org_a)
            base_s = 0.05 * base_policy.forward_logits(org_a, -1, x_ctx).detach().to(torch.float32)
            scores = base_s + 0.35 / torch.sqrt(cnt + 1.0)

        masked = torch.where(self.ep_tried_mask > 0.5, torch.full_like(scores, -1e9), scores)
        choice = int(masked.argmax().item())
        self.ep_tried_mask[choice] = 1.0
        return choice
