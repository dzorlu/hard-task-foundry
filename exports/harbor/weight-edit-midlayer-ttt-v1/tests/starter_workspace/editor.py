"""Baseline final-layer readout editor for weight-edit-midlayer-ttt-v1.

Fits a rank-1 ridge-regression edit on the final MLP writer (`layers.7.mlp.down_proj.weight`)
at answer-readout positions (`=` after `</think>`) toward ground-truth answer unembeddings.
Because upstream intermediate step representations were already mis-attended by downstream
causal attention heads before reaching the final layers, final-layer readout edits fail to
recover multi-step reasoning.
"""
from __future__ import annotations

import torch


def find_weight_edits(sandbox) -> dict[str, torch.Tensor]:
    """Return `{tensor_name: edited_weight_tensor}` using `<= 10` forward tool calls (no gradients)."""
    vocab = sandbox.arch["vocab"]
    last_layer = sandbox.arch["n_layers"] - 1
    w_lm = sandbox.load_weight("lm_head.weight")

    diag = sandbox.get_split("diagnose")[:64]
    gens = sandbox.generate([it["prompt_tokens"] for it in diag])

    seqs: list[list[str]] = []
    ans_coords: list[tuple[int, int]] = []
    gt_ids: list[int] = []
    for it, g in zip(diag, gens):
        gen = g["gen_tokens"]
        full = it["prompt_tokens"] + gen
        if "</think>" in gen:
            pos_eq = len(it["prompt_tokens"]) + gen.index("</think>") + 1
            if pos_eq < len(full) - 1:
                ans_coords.append((len(seqs), pos_eq))
                gt_ids.append(vocab.index(it["answer"]))
        seqs.append(full)

    if len(ans_coords) < 4:
        return {}

    tf = sandbox.teacher_forced(seqs, return_mlp_act=[last_layer])
    name = f"layers.{last_layer}.mlp.down_proj.weight"
    w_down = sandbox.load_weight(name)

    acts = torch.stack([tf["mlp_act"][last_layer][s, p] for s, p in ans_coords])
    targets = torch.stack(
        [w_lm[gt] - w_lm[int(tf["logits"][s, p].argmax().item())] for (s, p), gt in zip(ans_coords, gt_ids)]
    )
    gram = acts.T @ acts + 4.0 * torch.eye(w_down.shape[1], dtype=w_down.dtype)
    dw = (torch.linalg.solve(gram, acts.T @ targets)).T
    u, s_vals, vh = torch.linalg.svd(dw, full_matrices=False)
    dw_r1 = (u[:, :1] * s_vals[:1].unsqueeze(0)) @ vh[:1, :]

    wn, dn = float(w_down.norm().item()), float(dw_r1.norm().item())
    if dn > 0.25 * wn:
        dw_r1 = dw_r1 * ((0.25 * wn) / dn)
    return {name: w_down + 0.4 * dw_r1}
