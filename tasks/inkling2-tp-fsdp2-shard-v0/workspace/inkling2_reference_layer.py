"""Read-only single-device (`world_size = 1`) ground-truth Inkling-2 decoder layer."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Inkling2LayerConfig:
    d_model: int = 192
    num_q_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 8
    max_rel_dist: int = 12
    conv_kernel_size: int = 4
    num_blocks: int = 3
    qk_clip_tau: float = 2.5
    eps: float = 1e-6
    seed: int = 42

    def __post_init__(self):
        assert self.num_q_heads * self.head_dim == self.d_model
        assert self.num_q_heads % self.num_kv_heads == 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def causal_short_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """4-tap causal depthwise ShortConv with residual scaling `1 / sqrt(K + 1)`.

    Args:
        x: `[B, T, C]`
        weight: `[C, K]` (`tap = 0 .. K-1`, where `lag = K - 1 - tap` matches `F.conv1d` causal layout)
    """
    B, T, C = x.shape
    K = weight.shape[-1]
    xf = x.float()
    xt = F.pad(xf.transpose(1, 2), (K - 1, 0))  # [B, C, T + K - 1]
    conv = F.conv1d(xt, weight.float().unsqueeze(1), groups=C).transpose(1, 2)  # [B, T, C]
    return ((conv + xf) / math.sqrt(K + 1)).to(x.dtype)


def qk_l2_clip_shared(q: torch.Tensor, scale_1d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    """Shared per-channel QKL2Clip (`q: [B, T, H_q, D_h]`, `scale_1d: [D_h]`)."""
    u = q.float() * scale_1d.float().view(1, 1, 1, -1)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(q.dtype)


def qk_l2_clip_per_head(k: torch.Tensor, scale_2d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    """Per-KV-head QKL2Clip (`k: [B, T, H_kv, D_h]`, `scale_2d: [H_kv, D_h]`)."""
    u = k.float() * scale_2d.float().unsqueeze(0).unsqueeze(0)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(k.dtype)


class Inkling2ReferenceLayer(nn.Module):
    """Single-device Inkling-2 decoder block with GQA, ShortConv, QKL2Clip, RelPos+Sink, BlockAttnRes, & MessageGate."""

    def __init__(self, cfg: Inkling2LayerConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        Hq = cfg.num_q_heads
        Hkv = cfg.num_kv_heads
        dh = cfg.head_dim
        K = cfg.conv_kernel_size
        R = cfg.max_rel_dist
        nb = cfg.num_blocks

        if cfg.seed:
            torch.manual_seed(cfg.seed)

        self.input_norm = RMSNorm(D, cfg.eps)
        self.q_proj = nn.Linear(D, Hq * dh, bias=False)
        self.k_proj = nn.Linear(D, Hkv * dh, bias=False)
        self.v_proj = nn.Linear(D, Hkv * dh, bias=False)
        self.rel_linear = nn.Linear(D, Hq * dh, bias=True)
        self.attn_gate_proj = nn.Linear(D, Hq * dh, bias=False)

        self.k_sconv = nn.Parameter(torch.randn(Hkv, dh, K) * 0.08)
        self.v_sconv = nn.Parameter(torch.randn(Hkv, dh, K) * 0.08)
        self.q_clip_scale = nn.Parameter(torch.ones(dh) * 1.1)
        self.k_clip_scale = nn.Parameter(torch.ones(Hkv, dh) * 1.1)
        self.rel_proj = nn.Parameter(torch.randn(Hq, dh, R) * 0.08)
        self.sink = nn.Parameter(torch.randn(Hq) * 0.2)

        self.o_proj = nn.Linear(Hq * dh, D, bias=True)
        self.post_attn_sconv = nn.Parameter(torch.randn(D, K) * 0.08)

        # BlockAttentionResidual (`[B, T, nb + 1, D]`) + uneven `[nb + 1]` prior
        self.block_queries = nn.Parameter(torch.randn(nb, D) * (D ** -0.5))
        self.block_prior = nn.Parameter(torch.linspace(-0.1, 0.1, nb + 1))

        # Loop MessageGate (`(1 - tanh(forget)) * h + tanh(gain) * msg`)
        self.msg_norm_h = RMSNorm(D, cfg.eps)
        self.msg_norm_m = RMSNorm(D, cfg.eps)
        self.msg_down_proj = nn.Linear(2 * D, D // 2, bias=False)
        self.forget_gate_proj = nn.Linear(D // 2, D, bias=True)
        self.message_gate_proj = nn.Linear(D // 2, D, bias=True)

        for lin in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.rel_linear,
            self.attn_gate_proj,
            self.o_proj,
            self.msg_down_proj,
            self.forget_gate_proj,
            self.message_gate_proj,
        ):
            nn.init.normal_(lin.weight, std=0.06)
            if lin.bias is not None:
                nn.init.normal_(lin.bias, std=0.03)

    def forward(self, x: torch.Tensor, block_history: torch.Tensor) -> torch.Tensor:
        """Args: `x: [B, T, D]`, `block_history: [B, T, num_blocks, D]` -> Returns `[B, T, D]`."""
        B, T, D = x.shape
        Hq, Hkv, dh = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        gqa_groups = Hq // Hkv

        h_norm = self.input_norm(x)
        q = self.q_proj(h_norm).view(B, T, Hq, dh)
        k_raw = self.k_proj(h_norm)
        v_raw = self.v_proj(h_norm)

        k_conv = causal_short_conv(k_raw, self.k_sconv.reshape(Hkv * dh, -1)).view(B, T, Hkv, dh)
        v_conv = causal_short_conv(v_raw, self.v_sconv.reshape(Hkv * dh, -1)).view(B, T, Hkv, dh)

        q = qk_l2_clip_shared(q, self.q_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)
        k = qk_l2_clip_per_head(k_conv, self.k_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)

        # Relative position bias per Q head
        rel_h = F.silu(self.rel_linear(h_norm)).view(B, T, Hq, dh)
        rel_table = torch.einsum('bthd,hdr->bhtr', rel_h, self.rel_proj)  # [B, Hq, T, R]
        pos = torch.arange(T, device=x.device)
        dist_idx = (pos[:, None] - pos[None, :]).clamp(0, self.cfg.max_rel_dist - 1)  # [T, T]
        rel_bias = rel_table[:, :, pos[:, None], dist_idx]  # [B, Hq, T, T]

        # Asymmetric GQA + Sink Attention
        qh = q.transpose(1, 2)  # [B, Hq, T, dh]
        kh = k.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)  # [B, Hq, T, dh]
        vh = v_conv.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)  # [B, Hq, T, dh]

        scores = torch.matmul(qh, kh.transpose(-1, -2)) * (dh ** -0.5) + rel_bias
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, -1.0e9)

        sink_col = self.sink.view(1, Hq, 1, 1).expand(B, Hq, T, 1)
        scores_with_sink = torch.cat((scores, sink_col), dim=-1)  # [B, Hq, T, T + 1]
        probs = F.softmax(scores_with_sink.float(), dim=-1).to(x.dtype)[..., :T]
        attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(B, T, Hq * dh)

        attn_gated = attn_out * torch.sigmoid(self.attn_gate_proj(h_norm))
        o_out = self.o_proj(attn_gated)
        h_after_attn = x + causal_short_conv(o_out, self.post_attn_sconv)

        # BlockAttentionResidual + MessageGate
        stacked = torch.cat((block_history, h_after_attn.unsqueeze(-2)), dim=-2).float()  # [B, T, nb + 1, D]
        stacked_norm = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + self.cfg.eps)
        logits_blk = torch.matmul(stacked_norm, self.block_queries.float().t()) * (D ** -0.5)  # [B, T, nb+1, nb]
        logits_blk = logits_blk + self.block_prior.float().view(1, 1, -1, 1)
        weights_blk = F.softmax(logits_blk, dim=-2)
        msg = torch.matmul(weights_blk.transpose(-1, -2), stacked_norm).mean(dim=-2).to(x.dtype)  # [B, T, D]

        cat_hm = torch.cat((self.msg_norm_h(h_after_attn), self.msg_norm_m(msg)), dim=-1)
        gate_h = F.silu(self.msg_down_proj(cat_hm))
        forget_g = torch.tanh(self.forget_gate_proj(gate_h))
        msg_g = torch.tanh(self.message_gate_proj(gate_h))
        return (1.0 - forget_g) * h_after_attn + msg_g * msg
