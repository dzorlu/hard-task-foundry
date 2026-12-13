"""Read-only single-device (`world_size = 1`) packed-document Inkling-2 reference layer."""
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
    d_mlp: int = 320
    max_rel_dist: int = 12
    conv_kernel_size: int = 4
    num_blocks: int = 4
    qk_clip_tau: float = 2.5
    eps: float = 1e-6
    seed: int = 42

    def __post_init__(self) -> None:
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


def cu_seqlens_to_doc_ids(cu_seqlens: list[torch.Tensor], seq_len: int, device: torch.device) -> torch.Tensor:
    """Map per-row boundary offsets `cu_seqlens[b] = [0, d_1, ..., T]` to integer document IDs `[B, T]`."""
    B = len(cu_seqlens)
    doc_ids = torch.zeros((B, seq_len), dtype=torch.long, device=device)
    for b, cu in enumerate(cu_seqlens):
        bounds = cu.tolist()
        assert bounds[0] == 0 and bounds[-1] == seq_len, f"Invalid cu_seqlens[{b}]={bounds} for T={seq_len}"
        for doc_idx in range(len(bounds) - 1):
            start, end = int(bounds[doc_idx]), int(bounds[doc_idx + 1])
            assert start < end, f"Non-increasing cu_seqlens[{b}]={bounds}"
            doc_ids[b, start:end] = doc_idx
    return doc_ids


def packed_causal_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    """Causal depthwise `ShortConv` (`weight` shape `[C, K]`) stopping taps at `cu_seqlens` document starts."""
    B, T, C = x.shape
    K = weight.shape[-1]
    xf = x.float()
    wf = weight.float()

    acc = torch.zeros_like(xf)
    for lag in range(K):
        tap_w = wf[:, K - 1 - lag].view(1, 1, C)
        if lag == 0:
            acc = acc + xf * tap_w
        elif lag < T:
            same_doc = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1).float()
            acc[:, lag:, :] = acc[:, lag:, :] + xf[:, :-lag, :] * tap_w * same_doc

    return ((acc + xf) / math.sqrt(K + 1)).to(x.dtype)


def qk_l2_clip_shared(q: torch.Tensor, scale_1d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    u = q.float() * scale_1d.float().view(1, 1, 1, -1)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(q.dtype)


def qk_l2_clip_per_head(k: torch.Tensor, scale_2d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    u = k.float() * scale_2d.float().unsqueeze(0).unsqueeze(0)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(k.dtype)


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gf = gate.float()
    uf = up.float()
    act = 4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf) * (25.0 * torch.tanh(uf / 25.0))
    return act.to(gate.dtype)


class Inkling2PackedReferenceLayer(nn.Module):
    """Single-device (`world_size = 1`) Inkling-2 decoder block with packed `cu_seqlens` support."""

    def __init__(self, cfg: Inkling2LayerConfig):
        super().__init__()
        self.cfg = cfg
        D, Hq, Hkv, dh = cfg.d_model, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
        M, K, R, nb = cfg.d_mlp, cfg.conv_kernel_size, cfg.max_rel_dist, cfg.num_blocks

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

        self.block_queries = nn.Parameter(torch.randn(nb, D) * (D ** -0.5))
        self.block_prior = nn.Parameter(torch.linspace(-0.1, 0.1, nb + 1))

        self.msg_norm_h = RMSNorm(D, cfg.eps)
        self.msg_norm_m = RMSNorm(D, cfg.eps)
        self.msg_down_proj = nn.Linear(2 * D, D // 2, bias=False)
        self.forget_gate_proj = nn.Linear(D // 2, D, bias=True)
        self.message_gate_proj = nn.Linear(D // 2, D, bias=True)

        self.mlp_norm = RMSNorm(D, cfg.eps)
        self.gate_proj = nn.Linear(D, M, bias=False)
        self.up_proj = nn.Linear(D, M, bias=False)
        self.down_proj = nn.Linear(M, D, bias=True)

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
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ):
            nn.init.normal_(lin.weight, std=0.06)
            if lin.bias is not None:
                nn.init.normal_(lin.bias, std=0.03)

    def forward(
        self,
        x: torch.Tensor,
        block_history: torch.Tensor,
        cu_seqlens: list[torch.Tensor],
    ) -> torch.Tensor:
        B, T, D = x.shape
        Hq, Hkv, dh = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        gqa_groups = Hq // Hkv
        doc_ids = cu_seqlens_to_doc_ids(cu_seqlens, T, x.device)

        h_norm = self.input_norm(x)
        q = self.q_proj(h_norm).view(B, T, Hq, dh)
        k_raw = self.k_proj(h_norm)
        v_raw = self.v_proj(h_norm)

        k_conv = packed_causal_short_conv(k_raw, self.k_sconv.reshape(Hkv * dh, -1), doc_ids).view(B, T, Hkv, dh)
        v_conv = packed_causal_short_conv(v_raw, self.v_sconv.reshape(Hkv * dh, -1), doc_ids).view(B, T, Hkv, dh)

        q = qk_l2_clip_shared(q, self.q_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)
        k = qk_l2_clip_per_head(k_conv, self.k_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)

        rel_h = F.silu(self.rel_linear(h_norm)).view(B, T, Hq, dh)
        rel_table = torch.einsum("bthd,hdr->bhtr", rel_h, self.rel_proj)
        pos = torch.arange(T, device=x.device)
        dist_idx = (pos[:, None] - pos[None, :]).clamp(0, self.cfg.max_rel_dist - 1)
        rel_bias = rel_table[:, :, pos[:, None], dist_idx]

        qh = q.transpose(1, 2)
        kh = k.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)
        vh = v_conv.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)

        scores = torch.matmul(qh, kh.transpose(-1, -2)) * (dh ** -0.5) + rel_bias
        causal_ok = pos[:, None] >= pos[None, :]
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
        valid_mask = causal_ok.unsqueeze(0) & same_doc
        scores = scores.masked_fill(~valid_mask.unsqueeze(1), -1.0e9)

        sink_col = self.sink.view(1, Hq, 1, 1).expand(B, Hq, T, 1)
        probs = F.softmax(torch.cat((scores, sink_col), dim=-1).float(), dim=-1).to(x.dtype)[..., :T]
        attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(B, T, Hq * dh)

        attn_gated = attn_out * torch.sigmoid(self.attn_gate_proj(h_norm))
        o_out = self.o_proj(attn_gated)
        h_after_attn = x + packed_causal_short_conv(o_out, self.post_attn_sconv, doc_ids)

        stacked = torch.cat((block_history, h_after_attn.unsqueeze(-2)), dim=-2).float()
        stacked_norm = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + self.cfg.eps)
        logits_blk = torch.matmul(stacked_norm, self.block_queries.float().t()) * (D ** -0.5)
        logits_blk = logits_blk + self.block_prior.float().view(1, 1, -1, 1)
        weights_blk = F.softmax(logits_blk, dim=-2)
        msg = torch.matmul(weights_blk.transpose(-1, -2), stacked_norm).mean(dim=-2).to(x.dtype)

        cat_hm = torch.cat((self.msg_norm_h(h_after_attn), self.msg_norm_m(msg)), dim=-1)
        gate_h = F.silu(self.msg_down_proj(cat_hm))
        forget_g = torch.tanh(self.forget_gate_proj(gate_h))
        msg_g = torch.tanh(self.message_gate_proj(gate_h))
        h_mid = (1.0 - forget_g) * h_after_attn + msg_g * msg

        mlp_in = self.mlp_norm(h_mid)
        mlp_act = softcapped_swiglu(self.gate_proj(mlp_in), self.up_proj(mlp_in))
        return h_mid + self.down_proj(mlp_act)
