"""Read-only competing baseline for weight-edit-midlayer-ttt-v1.

Implements an unwhitened contrastive mean-difference rank-1 direction projection
(`contrastive_midlayer_mean_diff_editor`) on mid-layer MLP writers (`layers.2` and
`layers.3`), contrasting `<think>` intermediate digit activations against prompt digit
activations without Gram-whitening or layer-drift localization.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def contrastive_midlayer_mean_diff_editor(sandbox) -> dict[str, torch.Tensor]:
    """Contrastive mean-difference rank-1 mid-layer MLP projection baseline (2 forward calls)."""
    digits = {str(i) for i in range(8)}
    diag = sandbox.get_split("diagnose")[:64]
    gens = sandbox.generate([it["prompt_tokens"] for it in diag])
    seqs = [it["prompt_tokens"] + g["gen_tokens"] for it, g in zip(diag, gens)]

    cand_layers = [2, 3]
    tf = sandbox.teacher_forced(seqs, return_mlp_act=cand_layers)
    edits: dict[str, torch.Tensor] = {}

    for l_idx in cand_layers:
        name = f"layers.{l_idx}.mlp.down_proj.weight"
        w_down = sandbox.load_weight(name)
        acts = tf["mlp_act"][l_idx]
        think_vecs: list[torch.Tensor] = []
        prompt_vecs: list[torch.Tensor] = []
        for s_i, (it, seq) in enumerate(zip(diag, seqs)):
            plen = len(it["prompt_tokens"])
            for p_i, tok in enumerate(seq[:-1]):
                if tok in digits:
                    if p_i < plen:
                        prompt_vecs.append(acts[s_i, p_i])
                    else:
                        think_vecs.append(acts[s_i, p_i])
        if len(think_vecs) < 4 or len(prompt_vecs) < 4:
            continue
        diff_dir = F.normalize(torch.stack(think_vecs).mean(0) - torch.stack(prompt_vecs).mean(0), dim=0)
        proj_out = w_down @ diff_dir
        dw_r1 = -0.35 * torch.outer(proj_out, diff_dir)
        wn, dn = float(w_down.norm().item()), float(dw_r1.norm().item())
        if dn > 0.25 * wn:
            dw_r1 = dw_r1 * ((0.25 * wn) / dn)
        edits[name] = w_down + dw_r1
    return edits
