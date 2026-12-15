"""Oracle MoE warm-graft: expands 8-expert parent core to 24 experts with exact step-0 identity."""
from __future__ import annotations

import torch

from moe_hs_core import DonorTeacherBundle, ParentMoEHS


@torch.no_grad()
def warm_graft_core_moe(
    parent: ParentMoEHS,
    donor_bundle: DonorTeacherBundle,
    *,
    target_core_experts: int = 24,
) -> ParentMoEHS:
    """Expands core MoE layers from `parent.num_experts` to `target_core_experts`.

    - Copies prelude, embeddings, norms, lm_head, and core attention weights verbatim.
    - Keeps parent experts in slots `0..K_old-1` identically.
    - Selects the top `target_core_experts - K_old` remaining donor experts ranked by
      `pass_max_importance` (excluding `orig_expert_ids`, robust to arbitrary donor permutations).
    - Sets grafted `expert_bias[K_old:]` strictly below the parent bias band (`min_parent_bias - 2.0`)
      so step-0 top-k routing matches `parent` identically (`max_abs_diff == 0.0 <= 1e-5`).
    """
    device = next(parent.parameters()).device
    dtype = next(parent.parameters()).dtype
    k_old = int(parent.num_experts)
    k_new = int(target_core_experts)
    if k_new < k_old:
        raise ValueError(f"target_core_experts={k_new} must be >= parent.num_experts={k_old}")

    grafted = ParentMoEHS(
        vocab_size=parent.vocab_size,
        dim=parent.dim,
        n_heads=parent.n_heads,
        moe_hidden_dim=parent.moe_hidden_dim,
        num_experts=k_new,
        top_k=parent.top_k,
        num_core_layers=parent.num_core_layers,
        default_passes=parent.default_passes,
        logit_softcap=parent.logit_softcap,
    ).to(device=device, dtype=dtype)

    grafted.tok_embeddings.load_state_dict(parent.tok_embeddings.state_dict())
    grafted.prelude.load_state_dict(parent.prelude.state_dict())
    grafted.final_norm.load_state_dict(parent.final_norm.state_dict())
    grafted.lm_head.load_state_dict(parent.lm_head.state_dict())

    for l_idx, (src_blk, dst_blk) in enumerate(zip(parent.core, grafted.core)):
        dst_blk.attn_norm.load_state_dict(src_blk.attn_norm.state_dict())
        dst_blk.attn.load_state_dict(src_blk.attn.state_dict())
        dst_blk.mlp_norm.load_state_dict(src_blk.mlp_norm.state_dict())

        s_ffn = src_blk.ffn
        d_ffn = dst_blk.ffn
        d_ffn.router_gate.weight[:k_old].copy_(s_ffn.router_gate.weight)
        d_ffn.expert_bias[:k_old].copy_(s_ffn.expert_bias)
        d_ffn.w13[:k_old].copy_(s_ffn.w13)
        d_ffn.w2[:k_old].copy_(s_ffn.w2)
        d_ffn.set_route_scale(s_ffn.current_route_scale)

        if k_new > k_old:
            pool = donor_bundle.layers[l_idx]
            orig_set = {int(i) for i in pool.orig_expert_ids}
            ranked = torch.argsort(pool.pass_max_importance.detach().cpu(), descending=True).tolist()
            extra_ids = [idx for idx in ranked if idx not in orig_set][: (k_new - k_old)]
            extra_idx = torch.tensor(extra_ids, dtype=torch.long, device=pool.w13.device)

            d_ffn.router_gate.weight[k_old:].copy_(pool.router_weight.index_select(0, extra_idx).to(device, dtype))
            d_ffn.w13[k_old:].copy_(pool.w13.index_select(0, extra_idx).to(device, dtype))
            d_ffn.w2[k_old:].copy_(pool.w2.index_select(0, extra_idx).to(device, dtype))

            # Strictly separate grafted bias band below parent's sigmoid(0..1) + bias range for exact step-0 parity
            min_parent_bias = float(s_ffn.expert_bias.float().min().item())
            d_ffn.expert_bias[k_old:].fill_(min_parent_bias - 2.0)

    return grafted
