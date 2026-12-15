"""Read-only competing reference baselines for `moe-warmgraft-sv2-opd-v0`."""
from __future__ import annotations

import copy
from typing import Any

import torch

from moe_hs_core import (
    DonorTeacherBundle,
    GraftBudget,
    ParentMoEHS,
    compute_core_routing_entropy,
    measure_graft_footprint,
)
from v2_graft.sv2_memory import SharedV1MemoryModel


@torch.no_grad()
def _eval_acc(model: Any, examples: list[dict[str, Any]], num_passes: int, device: torch.device) -> float:
    ids = torch.tensor([ex["input_ids"] for ex in examples], dtype=torch.long, device=device)
    ans = torch.tensor([ex["answer_id"] for ex in examples], dtype=torch.long, device=device)
    logits = model.forward_logits(ids, num_passes=num_passes)[:, -1, :]
    return float((logits.argmax(dim=-1) == ans).float().mean().item())


def run_competing_baselines(
    parent: ParentMoEHS,
    donor_bundle: DonorTeacherBundle,
    eval_splits: dict[str, list[dict[str, Any]]],
    probe_ids: torch.Tensor,
    *,
    budget: GraftBudget = GraftBudget(),
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluates two working reference baselines (raw 8-expert parent and shared v1 memory)."""
    results: list[dict[str, Any]] = []

    # Baseline 1: Untouched 8-expert ParentMoEHS
    parent_copy = copy.deepcopy(parent).to(device).eval()
    mix_ids = torch.tensor([ex["input_ids"] for ex in eval_splits["med_3_4h"]], dtype=torch.long, device=device)
    p_ent = compute_core_routing_entropy(parent_copy, mix_ids, num_passes=8)
    results.append(
        {
            "name": "parent_8exp_raw",
            "core_experts": parent_copy.num_experts,
            "step0_max_abs_diff": 0.0,
            "shallow_1_2_acc": round(
                0.5
                * (
                    _eval_acc(parent_copy, eval_splits["shallow_1h"], 1, device)
                    + _eval_acc(parent_copy, eval_splits["shallow_1_2h"], 2, device)
                ),
                4,
            ),
            "med_3_4_p8_acc": round(_eval_acc(parent_copy, eval_splits["med_3_4h"], 8, device), 4),
            "ood_5_7_p16_acc": round(_eval_acc(parent_copy, eval_splits["ood_5_7h"], 16, device), 4),
            "norm_entropy": p_ent["mean_norm_entropy"],
        }
    )

    # Baseline 2: Shared v1 single-head memory on 8-expert parent (no MoE expansion)
    v1_model = SharedV1MemoryModel(copy.deepcopy(parent).to(device)).to(device).eval()
    v1_fp = measure_graft_footprint(parent, v1_model, probe_ids, budget=budget, check_step0_equivalence=True)
    v1_ent = compute_core_routing_entropy(v1_model, mix_ids, num_passes=8)
    results.append(
        {
            "name": "shared_v1_8exp",
            "core_experts": v1_fp["core_experts"][0],
            "step0_max_abs_diff": round(v1_fp["step0_max_abs_diff"], 6),
            "shallow_1_2_acc": round(
                0.5
                * (
                    _eval_acc(v1_model, eval_splits["shallow_1h"], 1, device)
                    + _eval_acc(v1_model, eval_splits["shallow_1_2h"], 2, device)
                ),
                4,
            ),
            "med_3_4_p8_acc": round(_eval_acc(v1_model, eval_splits["med_3_4h"], 8, device), 4),
            "ood_5_7_p16_acc": round(_eval_acc(v1_model, eval_splits["ood_5_7h"], 16, device), 4),
            "norm_entropy": v1_ent["mean_norm_entropy"],
        }
    )

    del donor_bundle
    return results
