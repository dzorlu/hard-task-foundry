"""Read-only local validation harness for `ddp-chunked-qexit-resume-v0`."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import torch

from baselines import run_competing_baselines
from ddp_qexit.chunked_qexit import evaluate_chunked_qexit
from ddp_qexit.ckpt_resume import (
    load_probe_only_weights,
    resume_training_from_checkpoint,
    save_training_checkpoint,
)
from ddp_qexit.ddp_trainer import (
    create_ddp_trainer_state,
    ddp_train_step,
    run_ddp_training,
)
from ddp_qexit_core import (
    build_qexit_eval_model,
    build_trainable_moe_model,
    generate_mixed_dataset,
    generate_skewed_ddp_batches,
    run_single_rank_reference,
)


def _max_state_diff(m_a: torch.nn.Module, m_b: torch.nn.Module) -> float:
    max_d = 0.0
    sd_a = m_a.state_dict()
    sd_b = m_b.state_dict()
    for k in sd_a:
        if "last_expert_counts" in k:
            continue
        diff = float((sd_a[k].float() - sd_b[k].float()).abs().max().item())
        if diff > max_d:
            max_d = diff
    return max_d


def _max_bias_diff(m_a: Any, m_b: Any) -> float:
    max_d = 0.0
    for la, lb in zip(m_a.moe_layers(), m_b.moe_layers()):
        diff = float((la.expert_bias.float() - lb.expert_bias.float()).abs().max().item())
        if diff > max_d:
            max_d = diff
    return max_d


def main() -> None:
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Skewed DDP parity check (world_size=2)
    base_train = build_trainable_moe_model(seed=42, device=device)
    batches = generate_skewed_ddp_batches(num_steps=6, global_bsz=16, world_size=2, seed=202)
    ref = run_single_rank_reference(base_train, batches, num_passes=2)
    ddp_res = run_ddp_training(base_train, batches, world_size=2, num_passes=2)

    rank_param_diff = _max_state_diff(ddp_res["ranks"][0], ddp_res["ranks"][1])
    rank_bias_diff = _max_bias_diff(ddp_res["ranks"][0], ddp_res["ranks"][1])
    ref_param_diff = _max_state_diff(ddp_res["ranks"][0], ref["model"])
    ref_bias_diff = _max_bias_diff(ddp_res["ranks"][0], ref["model"])

    # 2. Exact mid-run resume & probe-only weight load check
    resume_batches = generate_skewed_ddp_batches(num_steps=8, global_bsz=16, world_size=2, seed=303)
    torch.manual_seed(777)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(777)
    uninterrupted = create_ddp_trainer_state(base_train, world_size=2, seed=777)
    for idx, (ids, tgts) in enumerate(resume_batches):
        perm = torch.randperm(ids.shape[0])
        ddp_train_step(uninterrupted, ids[perm], tgts[perm], num_passes=2)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "step_004"
        torch.manual_seed(777)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(777)
        split_state = create_ddp_trainer_state(base_train, world_size=2, seed=777)
        for ids, tgts in resume_batches[:4]:
            perm = torch.randperm(ids.shape[0])
            ddp_train_step(split_state, ids[perm], tgts[perm], num_passes=2)
        save_training_checkpoint(ckpt_dir, split_state)

        # Scramble RNG before resuming
        torch.manual_seed(99999)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(99999)
        _ = torch.randperm(16)

        resumed = resume_training_from_checkpoint(ckpt_dir, base_train, device=device)
        for ids, tgts in resume_batches[4:]:
            perm = torch.randperm(ids.shape[0])
            ddp_train_step(resumed, ids[perm], tgts[perm], num_passes=2)

        resume_param_diff = _max_state_diff(resumed["ranks"][0], uninterrupted["ranks"][0])
        probe_model = load_probe_only_weights(ckpt_dir, device=device, base_model_template=base_train)
        probe_ids = resume_batches[0][0][:8].to(device)
        with torch.no_grad():
            probe_diff = float(
                (
                    probe_model.forward_logits(probe_ids, num_passes=2)
                    - split_state["ranks"][0].eval().forward_logits(probe_ids, num_passes=2)
                )
                .abs()
                .max()
                .item()
            )

    # 3. Chunked Q-Exit prefill check
    eval_model = build_qexit_eval_model(seed=17, device=device, use_gauge=True)
    eval_ids, eval_tgts, _ = generate_mixed_dataset(64, easy_frac=0.65, seed=404)
    baselines = run_competing_baselines(
        base_train,
        batches,
        eval_model,
        eval_ids,
        eval_tgts,
        max_passes=8,
        device=device,
    )

    max_seen_bsz = 0

    def _hook(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        nonlocal max_seen_bsz
        if inp and isinstance(inp[0], torch.Tensor):
            max_seen_bsz = max(max_seen_bsz, int(inp[0].shape[0]))

    h_pre = eval_model.prelude.register_forward_pre_hook(_hook)
    h_c0 = eval_model.core[0].register_forward_pre_hook(_hook)
    try:
        q_out = evaluate_chunked_qexit(
            eval_model,
            eval_ids,
            max_chunk_bsz=16,
            max_passes=8,
            exit_threshold=0.75,
        )
        full_out = evaluate_chunked_qexit(
            eval_model,
            eval_ids,
            max_chunk_bsz=16,
            max_passes=8,
            exit_threshold=1.05,
        )
    finally:
        h_pre.remove()
        h_c0.remove()

    with torch.no_grad():
        ref_logits = eval_model.forward_logits(eval_ids.to(device), num_passes=8)[:, -1, :]
        unchunked_logit_diff = float((full_out["logits"].to(device) - ref_logits).abs().max().item())
        q_acc = float((q_out["logits"].to(device).argmax(dim=-1) == eval_tgts.to(device)).float().mean().item())

    summary = {
        "baselines": baselines,
        "candidate": {
            "ddp": {
                "rank_param_diff": round(rank_param_diff, 7),
                "rank_bias_diff": round(rank_bias_diff, 7),
                "ref_param_diff": round(ref_param_diff, 7),
                "ref_bias_diff": round(ref_bias_diff, 7),
            },
            "resume": {
                "resume_param_diff": round(resume_param_diff, 7),
                "probe_logit_diff": round(probe_diff, 7),
            },
            "qexit": {
                "max_seen_bsz": max_seen_bsz,
                "unchunked_logit_diff": round(unchunked_logit_diff, 7),
                "accuracy": round(q_acc, 4),
                "mean_passes": round(float(q_out["mean_passes"]), 4),
                "pass_ratio": round(float(q_out["pass_ratio"]), 4),
            },
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
