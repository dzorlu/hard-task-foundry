"""Baseline per-expert Python loop for Shared-Outer Routed MoE LoRA."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def capped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gamma: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    sig = torch.sigmoid(gate)
    if gate_cap > 0.0:
        gate = gate_cap * torch.tanh(gate / gate_cap)
    if up_cap > 0.0:
        up = up_cap * torch.tanh(up / up_cap)
    return gate * sig * up * gamma


def routed_gate_up_delta(
    *,
    h: torch.Tensor,
    b: torch.Tensor,
    acc: torch.Tensor,
    dst2src: torch.Tensor,
    offsets: torch.Tensor,
    top_k: int,
    global_experts: int,
    nvfp4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Add per-expert gate/up LoRA delta into interleaved `acc` [rows, 2*F] in place.

    Args:
        h: [T, 2*R] (bf16 or fp32) token rank activations (gate | up halves of x @ A_gate_up^T).
        b: [E_local, 2*F, R] (bf16) per-expert LoRA B weights ([:F] gate, [F:] up).
        acc: [rows, 2*F] (fp32 when nvfp4_scales is set, else bf16) interleaved [gate_0, up_0, gate_1, up_1, ...].
        dst2src: [rows] (int32) routed row -> source index (token = dst2src[r] // top_k).
        offsets: [E_local + 1] (int32) cumulative row boundaries per local expert.
        top_k: choices per token.
        global_experts: total experts across EP group.
        nvfp4_scales: optional (x_amax [rows], w_amax [E_local], w_denom [1]) fp32 tensors.
    """
    local_experts, two_f, rank = b.shape
    f_dim = two_f // 2
    offs = offsets.cpu().tolist()
    if nvfp4_scales is not None:
        x_amax, w_amax, w_denom = nvfp4_scales
        denom = 1536.0 * w_denom.float()

    for e in range(local_experts):
        start, end = int(offs[e]), int(offs[e + 1])
        if start >= end:
            continue
        tok_idx = (dst2src[start:end].long() // top_k)
        h_tok = h[tok_idx].float()
        b_e = b[e].float()
        gate_delta = h_tok[:, :rank] @ b_e[:f_dim].t()
        up_delta = h_tok[:, rank:] @ b_e[f_dim:].t()
        if nvfp4_scales is not None:
            scale = (x_amax[start:end].float() * w_amax[e].float()) / denom
            inv_scale = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale)).unsqueeze(-1)
            gate_delta = gate_delta * inv_scale
            up_delta = up_delta * inv_scale
        acc[start:end, 0::2] = (acc[start:end, 0::2].float() + gate_delta).to(acc.dtype)
        acc[start:end, 1::2] = (acc[start:end, 1::2].float() + up_delta).to(acc.dtype)


def routed_down_inner(
    *,
    acc: torch.Tensor,
    gammas: torch.Tensor,
    a: torch.Tensor,
    offsets: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    global_experts: int,
    nvfp4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute [rows, R] fp32 per-expert down-projection rank activations A_down[e] @ swiglu(acc[r])."""
    local_experts, rank, _ = a.shape
    rows = acc.shape[0]
    inner = torch.zeros((rows, rank), dtype=torch.float32, device=acc.device)
    offs = offsets.cpu().tolist()
    if nvfp4_scales is not None:
        x_amax, w_amax, w_denom = nvfp4_scales
        denom = 1536.0 * w_denom.float()

    for e in range(local_experts):
        start, end = int(offs[e]), int(offs[e + 1])
        if start >= end:
            continue
        gate = acc[start:end, 0::2].float()
        up = acc[start:end, 1::2].float()
        if nvfp4_scales is not None:
            scale = ((x_amax[start:end].float() * w_amax[e].float()) / denom).unsqueeze(-1)
            gate = (gate * scale).to(torch.bfloat16).float()
            up = (up * scale).to(torch.bfloat16).float()
        act = capped_swiglu(
            gate,
            up,
            gammas[start:end].float().unsqueeze(-1),
            gate_cap,
            up_cap,
        ).to(torch.bfloat16)
        inner[start:end] = act.float() @ a[e].float().t()
    return inner


def routed_token_rank(
    *,
    inner: torch.Tensor,
    src2dst: torch.Tensor,
    offsets: torch.Tensor,
    mask: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Gather and sum each token's local routed rows [offsets[0], offsets[-1]) into [T, R] fp32."""
    tokens = src2dst.numel() // top_k
    rank = inner.shape[1]
    out = torch.zeros((tokens, rank), dtype=torch.float32, device=inner.device)
    offs = offsets.cpu().tolist()
    lo, hi = int(offs[0]), int(offs[-1])
    s2d = src2dst.cpu().tolist()
    for t in range(tokens):
        for k in range(top_k):
            row = int(s2d[t * top_k + k])
            if lo <= row < hi:
                out[t] = out[t] + inner[row].float()
        out[t] = out[t] * mask[t].float()
    return out


def shared_outer_moe_lora_forward(
    *,
    x: torch.Tensor,
    acc: torch.Tensor,
    gammas: torch.Tensor,
    gate_up_lora_a: torch.Tensor,
    gate_up_lora_b: torch.Tensor,
    down_lora_a: torch.Tensor,
    down_lora_b: torch.Tensor,
    dst2src: torch.Tensor,
    src2dst: torch.Tensor,
    offsets: torch.Tensor,
    token_mask: torch.Tensor,
    top_k: int,
    global_experts: int,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    nvfp4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """End-to-end Shared-Outer MoE LoRA forward step.

    Updates `acc` in-place with gate/up LoRA deltas and returns `(acc, down_delta)`
    where `down_delta` has shape `[T, D]` and dtype `x.dtype`.
    """
    if x.shape[0] == 0:
        return acc, torch.zeros_like(x)
    h = F.linear(x, gate_up_lora_a.to(x.dtype)) * token_mask.to(x.dtype).unsqueeze(-1)
    routed_gate_up_delta(
        h=h.contiguous(),
        b=gate_up_lora_b,
        acc=acc,
        dst2src=dst2src,
        offsets=offsets,
        top_k=top_k,
        global_experts=global_experts,
        nvfp4_scales=nvfp4_scales,
    )
    inner = routed_down_inner(
        acc=acc,
        gammas=gammas,
        a=down_lora_a,
        offsets=offsets,
        gate_cap=gate_cap,
        up_cap=up_cap,
        global_experts=global_experts,
        nvfp4_scales=nvfp4_scales,
    )
    ranks = routed_token_rank(
        inner=inner,
        src2dst=src2dst,
        offsets=offsets,
        mask=token_mask,
        top_k=top_k,
    )
    down_delta = F.linear(ranks.to(torch.bfloat16), down_lora_b.to(torch.bfloat16)).to(x.dtype)
    return acc, down_delta
