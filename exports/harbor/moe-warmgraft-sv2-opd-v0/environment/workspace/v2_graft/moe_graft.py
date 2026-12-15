"""Starter baseline: preserves the 8-expert parent core without MoE warm-graft expansion."""
from __future__ import annotations

import copy

import torch

from moe_hs_core import DonorTeacherBundle, ParentMoEHS


@torch.no_grad()
def warm_graft_core_moe(
    parent: ParentMoEHS,
    donor_bundle: DonorTeacherBundle,
    *,
    target_core_experts: int = 24,
) -> ParentMoEHS:
    """Baseline cloning `parent` directly without expanding core experts from `donor_bundle`."""
    del donor_bundle, target_core_experts
    return copy.deepcopy(parent)
