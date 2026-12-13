"""Baseline weight-space editor for weight-edit-rank1-ttt-v0.

Inspects a diagnostic rollout batch and ablates the single MLP `down_proj` column in the
final layer with the highest direct logit attribution toward `"Wait"`.
Because the overthinking circuit is distributed across multiple layers and many rotated/cloned
units alongside high-variance shared syntactic features, single-column or naive unwhitened
edits fail to repair reasoning without collateral degradation.
"""
from __future__ import annotations

import torch


def find_weight_edits(sandbox) -> dict[str, torch.Tensor]:
    """Return `{tensor_name: edited_weight_tensor}` using `<= 10` forward tool calls (no gradients)."""
    vocab = sandbox.arch["vocab"]
    last_layer = sandbox.arch["n_layers"] - 1
    t_wait = vocab.index("Wait")
    t_end = vocab.index("</think>")

    w_lm = sandbox.load_weight("lm_head.weight")
    r_diff = w_lm[t_wait] - w_lm[t_end]

    diag = sandbox.get_split("diagnose")[:64]
    gens = sandbox.generate([it["prompt_tokens"] for it in diag])
    seqs = [it["prompt_tokens"] + g["gen_tokens"] for it, g in zip(diag, gens)]
    tf = sandbox.teacher_forced(seqs, return_mlp_act=[last_layer])

    name = f"layers.{last_layer}.mlp.down_proj.weight"
    w_down = sandbox.load_weight(name)
    wait_acts = []
    for i, s in enumerate(seqs):
        if "Wait" in s:
            pos = s.index("Wait") - 1
            if pos >= 0:
                wait_acts.append(tf["mlp_act"][last_layer][i, pos])

    if not wait_acts:
        return {}

    mean_act = torch.stack(wait_acts, dim=0).mean(dim=0)
    dla = mean_act * (r_diff @ w_down)
    top_col = int(dla.argmax().item())

    w_edited = w_down.clone()
    w_edited[:, top_col] = 0.0
    return {name: w_edited}
