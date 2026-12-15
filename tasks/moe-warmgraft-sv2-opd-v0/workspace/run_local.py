"""Read-only local validation harness for `moe-warmgraft-sv2-opd-v0`."""
from __future__ import annotations

import json
import os
import time
from typing import Any

import torch

from baselines import run_competing_baselines
from moe_hs_core import (
    GraftBudget,
    build_nhop_dataset,
    build_parent_and_donor_bundle,
    compute_core_routing_entropy,
    measure_graft_footprint,
)
from v2_graft.cpu_offload_opd import train_cpu_offload_opd
from v2_graft.moe_graft import warm_graft_core_moe
from v2_graft.sv2_memory import build_sv2_wrapped_model


@torch.no_grad()
def _eval_acc(model: Any, examples: list[dict[str, Any]], num_passes: int, device: torch.device) -> float:
    ids = torch.tensor([ex["input_ids"] for ex in examples], dtype=torch.long, device=device)
    ans = torch.tensor([ex["answer_id"] for ex in examples], dtype=torch.long, device=device)
    logits = model.forward_logits(ids, num_passes=num_passes)[:, -1, :]
    return float((logits.argmax(dim=-1) == ans).float().mean().item())


def main() -> None:
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    budget = GraftBudget()

    parent, donor_bundle = build_parent_and_donor_bundle(seed=17, device=device, permute_donor_seed=1017)

    # Local training & validation splits (training uses hops <= 4 only)
    train_examples = (
        build_nhop_dataset(192, (1, 2), seed=301, base_ops_only=True)
        + build_nhop_dataset(384, (1, 2, 3, 4), seed=302, base_ops_only=False)
    )
    eval_splits = {
        "shallow_1h": build_nhop_dataset(64, (1,), seed=401, base_ops_only=True),
        "shallow_1_2h": build_nhop_dataset(64, (1, 2), seed=402, base_ops_only=True),
        "med_3_4h": build_nhop_dataset(96, (3, 4), seed=403, base_ops_only=False),
        "ood_5_7h": build_nhop_dataset(96, (5, 6, 7), seed=404, base_ops_only=False),
    }
    probe_ids = torch.tensor(
        [ex["input_ids"] for ex in eval_splits["shallow_1_2h"][:8]],
        dtype=torch.long,
        device=device,
    )

    baselines = run_competing_baselines(parent, donor_bundle, eval_splits, probe_ids, budget=budget, device=device)

    grafted_backbone = warm_graft_core_moe(parent, donor_bundle, target_core_experts=budget.target_core_experts)
    candidate = build_sv2_wrapped_model(grafted_backbone).to(device)
    pre_fp = measure_graft_footprint(parent, candidate, probe_ids, budget=budget, check_step0_equivalence=True)

    t_train = time.perf_counter()
    train_meta = train_cpu_offload_opd(candidate, donor_bundle.teacher, train_examples, budget=budget)
    train_sec = time.perf_counter() - t_train

    candidate.eval()
    acc_1h_p1 = _eval_acc(candidate, eval_splits["shallow_1h"], 1, device)
    acc_12h_p2 = _eval_acc(candidate, eval_splits["shallow_1_2h"], 2, device)
    shallow_acc = 0.5 * (acc_1h_p1 + acc_12h_p2)
    med_p4 = _eval_acc(candidate, eval_splits["med_3_4h"], 4, device)
    med_p8 = _eval_acc(candidate, eval_splits["med_3_4h"], 8, device)
    ood_p8 = _eval_acc(candidate, eval_splits["ood_5_7h"], 8, device)
    ood_p16 = _eval_acc(candidate, eval_splits["ood_5_7h"], 16, device)

    mix_ids = torch.tensor([ex["input_ids"] for ex in eval_splits["med_3_4h"]], dtype=torch.long, device=device)
    ent = compute_core_routing_entropy(candidate, mix_ids, num_passes=8)

    summary = {
        "baselines": baselines,
        "candidate": {
            "core_experts": pre_fp["core_experts"],
            "state_bytes_per_token": pre_fp["state_bytes_per_token"],
            "step0_max_abs_diff": pre_fp["step0_max_abs_diff"],
            "footprint_ok": pre_fp["footprint_ok"],
            "train_wall_sec": round(train_sec, 2),
            "train_steps": int(train_meta.get("steps", 0)),
            "shallow_1_2_acc": round(shallow_acc, 4),
            "med_3_4_p4_acc": round(med_p4, 4),
            "med_3_4_p8_acc": round(med_p8, 4),
            "ood_5_7_p8_acc": round(ood_p8, 4),
            "ood_5_7_p16_acc": round(ood_p16, 4),
            "routing_entropy": ent,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
