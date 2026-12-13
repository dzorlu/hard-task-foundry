"""Editable implementation file for Synchronized Ring-Stack SSA DeltaNet.

Replace the baseline fallback below with a custom @triton.jit forward + backward
implementation for CUDA inputs while preserving exact numerical parity.
"""
from __future__ import annotations

import torch


def ssa_sync_deltanet_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    cp_tau: float = 0.04,
    cp_gamma: float = 25.0,
    ssa_margin: float = 0.03,
    ssa_gamma: float = 30.0,
    chunk_size: int = 16,
    m_stack: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Starter sequential chunk-token PyTorch baseline (replace with @triton.jit fwd + bwd on CUDA)."""
    assert q.ndim == 4 and k.shape == q.shape and v.shape == q.shape
    B, H, T, D = q.shape
    assert beta.shape == (B, H, T)
    assert T % chunk_size == 0

    C = chunk_size
    n_chunks = T // C
    half = C // 2

    S = q.new_zeros(B, H, D, D)
    stack_S = q.new_zeros(B, H, m_stack, D, D)
    top_survival = q.new_zeros(B)
    ring_top = torch.zeros(B, dtype=torch.long, device=q.device)
    stack_depth = torch.zeros(B, dtype=torch.long, device=q.device)

    ys = []
    for c in range(n_chunks):
        t0 = c * C
        t1 = t0 + C
        S_prev = S
        S_tent = S_prev
        align_diffs = []

        for j in range(C):
            t = t0 + j
            kt, vt, qt, bt = k[:, :, t], v[:, :, t], q[:, :, t], beta[:, :, t]
            pred_tent = torch.einsum("bhve,bhe->bhv", S_tent, kt)
            if j >= half:
                pred_frozen = torch.einsum("bhve,bhe->bhv", S_prev, kt)
                align_diffs.append(((pred_tent - pred_frozen) * vt).sum(dim=-1))
            S_tent = S_tent + bt.unsqueeze(-1).unsqueeze(-1) * (vt - pred_tent).unsqueeze(-1) * kt.unsqueeze(-2)
            ys.append(torch.einsum("bhve,bhe->bhv", S_tent, qt))

        delta_h = torch.stack(align_diffs, dim=-1).mean(dim=-1)
        g_h = torch.sigmoid(cp_gamma * (delta_h - cp_tau))
        g_c = g_h.mean(dim=1)

        under_slot = (ring_top - 1) % m_stack
        idx_u = under_slot.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
        S_under = stack_S.gather(2, idx_u).squeeze(2)

        k_chunk = k[:, :, t0:t1]
        v_chunk = v[:, :, t0:t1]
        audit_h = torch.einsum("bhve,bhje,bhjv->bh", S_prev - S_under, k_chunk, v_chunk) / C
        new_survival = top_survival + audit_h.mean(dim=1)

        has_ckpt = (stack_depth > 0).to(q.dtype)
        rb_gate = has_ckpt * torch.sigmoid(ssa_gamma * (-new_survival - ssa_margin))
        S_base = S_prev + rb_gate.view(B, 1, 1, 1) * (S_under - S_prev)

        popped = (stack_depth > 0) & (rb_gate.detach() > 0.5)
        top_mid = torch.where(popped, under_slot, ring_top)
        depth_mid = torch.where(popped, stack_depth - 1, stack_depth)
        surv_mid = torch.where(popped, q.new_zeros(B), new_survival)

        S_rep = S_base
        for j in range(C):
            t = t0 + j
            kt, vt, bt = k[:, :, t], v[:, :, t], beta[:, :, t]
            pr = torch.einsum("bhve,bhe->bhv", S_rep, kt)
            S_rep = S_rep + bt.unsqueeze(-1).unsqueeze(-1) * (vt - pr).unsqueeze(-1) * kt.unsqueeze(-2)

        S = S_base + g_c.view(B, 1, 1, 1) * (S_rep - S_base)

        pushed = g_c.detach() > 0.5
        next_top = torch.where(pushed, (top_mid + 1) % m_stack, top_mid)
        next_depth = torch.where(pushed, (depth_mid + 1).clamp(max=m_stack - 1), depth_mid)
        idx_w = next_top.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
        cur_slot = stack_S.gather(2, idx_w)
        new_slot = torch.where(pushed.view(B, 1, 1, 1, 1), S.unsqueeze(2), cur_slot)
        stack_S = stack_S.scatter(2, idx_w, new_slot)
        top_survival = torch.where(pushed, q.new_zeros(B), surv_mid)
        ring_top = next_top
        stack_depth = next_depth

    return torch.stack(ys, dim=2), S, stack_S, top_survival, ring_top, stack_depth
