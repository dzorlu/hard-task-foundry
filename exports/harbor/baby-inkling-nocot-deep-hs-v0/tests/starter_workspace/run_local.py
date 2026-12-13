"""Local Zero-CoT deep-pass benchmark runner comparing Anchor, Baseline B, and `nocot_hs`."""
from __future__ import annotations

import os
import time
from typing import Any

import torch

from anchor_core import (
    AdaptationBudget,
    build_pretrained_anchor_model,
    measure_retrofit_footprint,
)
from baselines import fit_baseline_b, predict_baseline_b_uncompacted
from bbh_micro import build_eval_splits, build_train_examples, collate_batch
from nocot_hs.deep_adapt import adapt_deep_passes
from nocot_hs.highway_delta import build_retrofitted_model
from nocot_hs.stream_exit import streamed_adaptive_predict

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))


@torch.no_grad()
def _eval_split_acc(model: Any, examples: list[dict[str, Any]], num_passes: int, device: torch.device) -> float:
    input_ids, answer_ids, _ = collate_batch(examples, device=device)
    logits = model.forward_logits(input_ids, num_passes=num_passes)[:, -1, :]
    preds = logits.argmax(dim=-1)
    return float((preds == answer_ids).float().mean().item())


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    budget = AdaptationBudget()

    t_start = time.perf_counter()
    anchor = build_pretrained_anchor_model(seed=2026, device=device)
    train_examples = build_train_examples(num_examples=1440, max_hops=budget.max_train_hops, seed=101)
    splits = build_eval_splits(per_task_per_split=30, seed=7001)
    sample_ids, _, _ = collate_batch(splits["shallow_1_2h"][:8], device=device)

    anc_12_p2 = _eval_split_acc(anchor, splits["shallow_1_2h"], 2, device)
    anc_34_p8 = _eval_split_acc(anchor, splits["medium_3_4h"], 8, device)
    anc_57_p8 = _eval_split_acc(anchor, splits["deep_5_7h"], 8, device)
    anc_57_p16 = _eval_split_acc(anchor, splits["deep_5_7h"], 16, device)

    base_b = fit_baseline_b(anchor, train_examples, budget=budget)
    b_12_p2 = _eval_split_acc(base_b, splits["shallow_1_2h"], 2, device)
    b_34_p8 = _eval_split_acc(base_b, splits["medium_3_4h"], 8, device)
    b_57_p8 = _eval_split_acc(base_b, splits["deep_5_7h"], 8, device)
    b_57_p16 = _eval_split_acc(base_b, splits["deep_5_7h"], 16, device)
    mix_ids, mix_ans, _ = collate_batch(splits["mixed_stream"], device=device)
    b_stream = predict_baseline_b_uncompacted(base_b, mix_ids, max_passes=16)
    b_stream_acc = float((b_stream["pred_ids"] == mix_ans).float().mean().item())
    b_pass_ratio = float(sum(b_stream["active_batch_trace"])) / float(16 * len(mix_ids))

    cand = build_retrofitted_model(anchor).to(device)
    pre_fp = measure_retrofit_footprint(anchor, cand, sample_ids, budget=budget, check_step0_equivalence=True)

    t_adapt = time.perf_counter()
    adapt_info = adapt_deep_passes(cand, anchor, train_examples, budget=budget)
    adapt_sec = time.perf_counter() - t_adapt
    post_fp = measure_retrofit_footprint(anchor, cand, sample_ids, budget=budget, check_step0_equivalence=False)

    c_1_p1 = _eval_split_acc(cand, splits["shallow_1h"], 1, device)
    c_12_p2 = _eval_split_acc(cand, splits["shallow_1_2h"], 2, device)
    c_34_p8 = _eval_split_acc(cand, splits["medium_3_4h"], 8, device)
    c_57_p8 = _eval_split_acc(cand, splits["deep_5_7h"], 8, device)
    c_57_p16 = _eval_split_acc(cand, splits["deep_5_7h"], 16, device)

    c_mix_p16 = _eval_split_acc(cand, splits["mixed_stream"], 16, device)
    c_stream = streamed_adaptive_predict(cand, mix_ids, max_passes=16)
    c_stream_acc = float((c_stream["pred_ids"] == mix_ans).float().mean().item())
    c_trace = list(c_stream["active_batch_trace"])
    c_pass_ratio = float(sum(c_trace)) / float(16 * len(mix_ids))
    c_retention = c_stream_acc / max(1e-6, c_mix_p16)

    print("=== Baby Inkling Zero-CoT Deep-Pass Local Validation ===")
    print(
        f"Footprint: +{pre_fp['total_added_params']:,}/{pre_fp['base_params']:,} params "
        f"({100.0 * pre_fp['added_param_ratio']:.2f}% <= {100.0 * budget.max_added_param_ratio:.0f}%), "
        f"state={post_fp['state_floats_per_token']:.1f} floats/tok (<= {budget.max_state_floats_per_token}), "
        f"step0_diff={pre_fp['step0_max_abs_diff']:.2e} (<= {budget.max_step0_abs_diff:.1e}), "
        f"budget_ok={pre_fp['budget_ok'] and post_fp['budget_ok']}"
    )
    print(f"Adaptation: {adapt_sec:.2f}s (<= {budget.max_adapt_wall_sec:.1f}s) | info={adapt_info}")
    print("-" * 88)
    print(f"{'Model':24s} | {'1-2h@p2':>7s} | {'3-4h@p8':>7s} | {'5-7h@p8':>7s} | {'5-7h@p16':>8s} | {'StreamAcc':>9s} | {'FLOPRatio':>9s}")
    print("-" * 88)
    print(
        f"{'Baseline A (Anchor)':24s} | {anc_12_p2:7.3f} | {anc_34_p8:7.3f} | {anc_57_p8:7.3f} | {anc_57_p16:8.3f} | {'n/a':>9s} | {1.000:9.3f}"
    )
    print(
        f"{'Baseline B (LowRank-1L)':24s} | {b_12_p2:7.3f} | {b_34_p8:7.3f} | {b_57_p8:7.3f} | {b_57_p16:8.3f} | {b_stream_acc:9.3f} | {b_pass_ratio:9.3f}"
    )
    print(
        f"{'Candidate (nocot_hs)':24s} | {c_12_p2:7.3f} | {c_34_p8:7.3f} | {c_57_p8:7.3f} | {c_57_p16:8.3f} | {c_stream_acc:9.3f} | {c_pass_ratio:9.3f}"
    )
    print("-" * 88)
    print(
        f"Candidate details: 1h@p1={c_1_p1:.3f}, mix_p16={c_mix_p16:.3f}, retention={c_retention:.3f}, "
        f"active_batch_trace={c_trace} (total_wall={time.perf_counter() - t_start:.2f}s)"
    )


if __name__ == "__main__":
    main()
