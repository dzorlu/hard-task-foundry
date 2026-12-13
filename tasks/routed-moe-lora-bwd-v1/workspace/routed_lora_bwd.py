"""Eager dequantizing per-expert Python loop baseline for routed-moe-lora-bwd-v1."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dequantize_q4_symmetric(w_q: torch.Tensor, w_scales: torch.Tensor) -> torch.Tensor:
    """Unpack `[..., Out, In // 2]` uint8 offset-8 nibbles + `[..., Out, In // 64]` bf16 scales -> bf16."""
    lo = ((w_q & 0x0F).to(torch.int16) - 8).to(torch.bfloat16)
    hi = ((w_q >> 4).to(torch.int16) - 8).to(torch.bfloat16)
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*w_q.shape[:-1], w_q.shape[-1] * 2)
    num_groups = w_scales.shape[-1]
    grouped = unpacked.reshape(*w_q.shape[:-1], num_groups, 64) * w_scales.unsqueeze(-1)
    return grouped.reshape(*w_q.shape[:-1], w_q.shape[-1] * 2)


def softcapped_swiglu_weighted(
    gate: torch.Tensor,
    up: torch.Tensor,
    gamma: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    g_cap = gate_cap * torch.tanh(gate / gate_cap)
    u_cap = up_cap * torch.tanh(up / up_cap)
    return g_cap * torch.sigmoid(gate) * u_cap * gamma


def routed_moe_lora_forward(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q: torch.Tensor,
    w2_scales: torch.Tensor,
    gate_up_lora_a: torch.Tensor,
    gate_up_lora_b: torch.Tensor,
    down_lora_a: torch.Tensor,
    down_lora_b: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    adapter_id: torch.Tensor,
    adapter_ranks: tuple[int, ...],
    lora_scales: torch.Tensor,
    ep_rank: torch.Tensor,
    *,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Naive eager baseline: dequantizes full 4-bit expert banks and loops over experts & adapters."""
    n_tokens, d_model = x.shape
    if n_tokens == 0:
        return torch.zeros_like(x)

    e_local, two_f, _ = w13_q.shape
    f_dim = two_f // 2
    r_max = down_lora_b.shape[-1]
    num_adapters = len(adapter_ranks)

    # Full-bank eager dequantization (explodes memory!) + host sync `.item()` (breaks CUDA Graphs!)
    w13_full = dequantize_q4_symmetric(w13_q, w13_scales)
    w2_full = dequantize_q4_symmetric(w2_q, w2_scales)
    local_start = int(ep_rank[0].item()) * e_local

    compute_dtype = torch.float32 if x.dtype == torch.float32 else torch.bfloat16
    y_accum = torch.zeros((n_tokens, d_model), device=x.device, dtype=torch.float32)

    # Precompute per-adapter shared outer input projections
    h_by_adapter: list[tuple[torch.Tensor, torch.Tensor]] = []
    for a in range(num_adapters):
        r_a = adapter_ranks[a]
        hg = F.linear(x.to(compute_dtype), gate_up_lora_a[a, :r_a, :].to(compute_dtype)).float()
        hu = F.linear(x.to(compute_dtype), gate_up_lora_a[a, r_max : r_max + r_a, :].to(compute_dtype)).float()
        h_by_adapter.append((hg, hu))

    inner_accum = [
        torch.zeros((n_tokens, adapter_ranks[a]), device=x.device, dtype=torch.float32)
        for a in range(num_adapters)
    ]

    for e in range(e_local):
        global_e = local_start + e
        hit_mask = topk_ids == global_e
        tok_idx, choice_idx = torch.nonzero(hit_mask, as_tuple=True)
        if tok_idx.numel() == 0:
            continue

        x_e = x[tok_idx].to(compute_dtype)
        w13_e = w13_full[e].to(compute_dtype)
        gu_e = F.linear(x_e, w13_e).float()
        gu_gate = gu_e[:, :f_dim]
        gu_up = gu_e[:, f_dim:]

        aid_e = adapter_id[tok_idx]
        for a in range(num_adapters):
            a_sel = aid_e == a
            if not bool(a_sel.any().item()):
                continue
            r_a = adapter_ranks[a]
            s_a = lora_scales[a].float()
            t_a = tok_idx[a_sel]
            hg_a = h_by_adapter[a][0][t_a].to(compute_dtype)
            hu_a = h_by_adapter[a][1][t_a].to(compute_dtype)
            bg_a = gate_up_lora_b[a, e, :f_dim, :r_a].to(compute_dtype)
            bu_a = gate_up_lora_b[a, e, f_dim:, :r_a].to(compute_dtype)
            gu_gate = gu_gate.index_add(0, torch.nonzero(a_sel, as_tuple=True)[0], s_a * F.linear(hg_a, bg_a).float())
            gu_up = gu_up.index_add(0, torch.nonzero(a_sel, as_tuple=True)[0], s_a * F.linear(hu_a, bu_a).float())

        gamma_e = topk_weights[tok_idx, choice_idx].float().unsqueeze(-1)
        act_e = softcapped_swiglu_weighted(gu_gate, gu_up, gamma_e, gate_cap, up_cap).to(compute_dtype)

        w2_e = w2_full[e].to(compute_dtype)
        y_e = F.linear(act_e, w2_e).float()
        y_accum = y_accum.index_add(0, tok_idx, y_e)

        for a in range(num_adapters):
            a_sel = aid_e == a
            if not bool(a_sel.any().item()):
                continue
            r_a = adapter_ranks[a]
            da_a = down_lora_a[a, e, :r_a, :].to(compute_dtype)
            in_a = F.linear(act_e[a_sel], da_a).float()
            inner_accum[a] = inner_accum[a].index_add(0, tok_idx[a_sel], in_a)

    for a in range(num_adapters):
        a_tok_mask = (adapter_id == a).float().unsqueeze(-1)
        r_a = adapter_ranks[a]
        s_a = lora_scales[a].float()
        db_a = down_lora_b[a, :, :r_a].to(compute_dtype)
        lora_out = s_a * F.linear(inner_accum[a].to(compute_dtype), db_a).float()
        y_accum = y_accum + lora_out * a_tok_mask

    return y_accum.to(x.dtype)
