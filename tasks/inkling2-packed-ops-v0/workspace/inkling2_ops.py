"""Eager PyTorch training baseline for packed Inkling-2 custom ops (Halo reference)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Inkling2OpsConfig:
    num_heads: int = 24
    head_dim: int = 64
    d_ff: int = 4608
    conv_kernel_size: int = 4
    qk_clip_tau: float = 8.0
    qk_clip_eps: float = 1e-6
    gate_cap: float = 4.0
    up_cap: float = 25.0
    seed: int = 0


def dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Packed 4-tap causal DynamicShortConv stopping at document starts (eager `.unfold()` baseline).

    Allocates `[N, H, D_h, 4]` float32 unfolded window and weight tensors (~5x expansion).
    """
    n_tokens, num_heads, head_dim = x.shape
    kernel_size = static_weight.shape[-1]
    if n_tokens == 0:
        return x.clone()

    idx = torch.arange(n_tokens, device=x.device, dtype=cu_seqlens.dtype)
    doc_id = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    positions = idx - cu_seqlens[doc_id]  # [N] position within each packed document

    # [N, H, D_h, 4] float32 dynamic + static tap weights zeroed across document starts
    reach = positions[:, None] >= torch.arange(kernel_size, device=x.device)  # [N, 4]
    weights = static_weight.float().unsqueeze(0) + dynamic_weight.float().unsqueeze(2)
    weights = weights * reach[:, None, None, :]

    residual = x.float()
    flat = residual.reshape(1, n_tokens, num_heads * head_dim).transpose(1, 2)  # [1, D, N]
    padded = F.pad(flat, (kernel_size - 1, 0))
    windows = padded.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)  # [1, N, D, 4]
    windows = windows.reshape(n_tokens, num_heads, head_dim, kernel_size)

    conv_out = (windows * weights).sum(dim=-1)
    scale = 1.0 / math.sqrt(2 * kernel_size + 1)
    return ((conv_out + residual) * scale).to(x.dtype)


def qk_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor,
    tau: float = 8.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Eager per-head L2 norm clipping `u * min(1, tau / sqrt(||u||^2 + eps))`."""
    u = x.float() * scale.float().unsqueeze(0)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    coeff = (tau / norm).clamp_max(1.0)
    return (u * coeff).to(x.dtype)


def softcapped_swiglu(
    gate_up: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Eager SoftcappedSwiGLU `.chunk(2)` baseline (`4 * tanh(g/4) * sigmoid(g) * 25 * tanh(u/25)`)."""
    gate, up = gate_up.float().chunk(2, dim=-1)
    g_capped = gate_cap * torch.tanh(gate / gate_cap)
    u_capped = up_cap * torch.tanh(up / up_cap)
    return (g_capped * torch.sigmoid(gate) * u_capped).to(gate_up.dtype)


class Inkling2PackedBlock(nn.Module):
    """Packed non-GEMM custom-op pipeline of an Inkling-2 decoder layer."""

    def __init__(self, cfg: Inkling2OpsConfig):
        super().__init__()
        self.cfg = cfg
        H, dh, K = cfg.num_heads, cfg.head_dim, cfg.conv_kernel_size
        if cfg.seed:
            torch.manual_seed(cfg.seed)

        self.q_scale = nn.Parameter(torch.ones(H, dh))
        self.k_scale = nn.Parameter(torch.ones(H, dh))
        self.k_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)
        self.v_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)
        self.post_attn_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)
        self.post_mlp_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_out: torch.Tensor,
        mlp_gate_up: torch.Tensor,
        mlp_down_in: torch.Tensor,
        dyn_weights: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_clipped = qk_l2_clip(q, self.q_scale, tau=self.cfg.qk_clip_tau, eps=self.cfg.qk_clip_eps)
        k_conv = dynamic_short_conv(k, self.k_sconv_weight, dyn_weights[:, 0], cu_seqlens)
        k_clipped = qk_l2_clip(k_conv, self.k_scale, tau=self.cfg.qk_clip_tau, eps=self.cfg.qk_clip_eps)
        v_conv = dynamic_short_conv(v, self.v_sconv_weight, dyn_weights[:, 1], cu_seqlens)
        post_attn = dynamic_short_conv(attn_out, self.post_attn_sconv_weight, dyn_weights[:, 2], cu_seqlens)
        ffn_hidden = softcapped_swiglu(mlp_gate_up, gate_cap=self.cfg.gate_cap, up_cap=self.cfg.up_cap)
        post_mlp = dynamic_short_conv(mlp_down_in, self.post_mlp_sconv_weight, dyn_weights[:, 3], cu_seqlens)
        return q_clipped, k_clipped, v_conv, ffn_hidden, post_attn + post_mlp
