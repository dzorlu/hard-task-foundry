"""Exact 2-stage coupled WY chunkwise parallel scan for DeltaTTT (arXiv:2610.08553)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeltaTTTConfig:
    d_model: int = 512
    num_heads: int = 8
    head_dim: int = 64
    init_rank: int = 32
    seed: int = 0

    def __post_init__(self):
        if self.num_heads * self.head_dim != self.d_model:
            raise ValueError('num_heads * head_dim must equal d_model')


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


_MASK_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_chunk_masks(device: torch.device, c_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, c_size)
    cached = _MASK_CACHE.get(key)
    if cached is None:
        eye = torch.eye(c_size, device=device, dtype=torch.float32)
        strict_neg = ~torch.tril(torch.ones(c_size, c_size, device=device, dtype=torch.bool), diagonal=-1)
        causal_neg = ~torch.tril(torch.ones(c_size, c_size, device=device, dtype=torch.bool), diagonal=0)
        cached = (eye, strict_neg, causal_neg)
        _MASK_CACHE[key] = cached
    return cached


def deltattt_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    sa0: torch.Tensor,
    sb0: torch.Tensor,
    *,
    return_final_state: bool = False,
    chunk_size: int | None = None,
):
    """Exact two-stage coupled WY chunkwise scan for DeltaTTT-Pre."""
    B, H, T, D = q.shape
    BH = B * H
    if T == 0:
        empty = torch.empty_like(q)
        if return_final_state:
            sa_init = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sa0.ndim == 3 else sa0.float().clone()
            sb_init = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sb0.ndim == 3 else sb0.float().clone()
            return empty, (sa_init, sb_init)
        return empty

    if chunk_size is None:
        chunk_size = 64 if T >= 128 else 32
    C = min(chunk_size, max(16, 1 << (T - 1).bit_length())) if T < chunk_size else chunk_size

    with torch.autocast(device_type=q.device.type, enabled=False):
        pad = (C - (T % C)) % C
        if pad:
            qf_in = F.pad(q.float(), (0, 0, 0, pad))
            kf_in = F.pad(k.float(), (0, 0, 0, pad))
            vf_in = F.pad(v.float(), (0, 0, 0, pad))
            af_in = F.pad(alpha.float(), (0, pad))
            bf_in = F.pad(beta.float(), (0, pad))
        else:
            qf_in = q.float()
            kf_in = k.float()
            vf_in = v.float()
            af_in = alpha.float()
            bf_in = beta.float()

        Tp = qf_in.shape[2]
        N = Tp // C
        BHN = BH * N

        eye_c, strict_neg, causal_neg = _get_chunk_masks(q.device, C)

        qf = qf_in.reshape(BHN, C, D)
        kf = kf_in.reshape(BHN, C, D)
        vf = vf_in.reshape(BHN, C, D)
        af = af_in.reshape(BHN, C, 1)
        bf = bf_in.reshape(BHN, C, 1)

        if sa0.ndim == 3:
            sa = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone()
        else:
            sa = sa0.float().reshape(BH, D, D).clone()
        if sb0.ndim == 3:
            sb = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone()
        else:
            sb = sb0.float().reshape(BH, D, D).clone()

        # ------------------------------------------------------------------
        # Stage 1: Exact parallel WY precompute + inter-chunk scan over SA
        # ------------------------------------------------------------------
        kkt = torch.bmm(kf, kf.transpose(1, 2))
        kkt_strict = kkt.masked_fill(strict_neg, 0.0)
        L_a = eye_c + af * kkt_strict
        rhs_a = af * torch.cat((vf, kf), dim=-1)  # [BHN, C, 2*D]
        sol_a = torch.linalg.solve_triangular(L_a, rhs_a, upper=False, unitriangular=True)
        wv_a = sol_a[:, :, :D].view(BH, N, C, D)
        wk_a = sol_a[:, :, D:].view(BH, N, C, D)
        kf_4d = kf.view(BH, N, C, D)

        sa_prevs: list[torch.Tensor] = []
        u_a_list: list[torch.Tensor] = []
        for c in range(N):
            sa_prevs.append(sa)
            uc = wv_a[:, c] - torch.bmm(wk_a[:, c], sa)
            u_a_list.append(uc)
            sa = sa + torch.bmm(kf_4d[:, c].transpose(1, 2), uc)

        sa_prev_flat = torch.stack(sa_prevs, dim=1).reshape(BHN, D, D)
        u_a_flat = torch.stack(u_a_list, dim=1).reshape(BHN, C, D)

        # Pre-update layer-2 keys H and post-update hidden queries R across all chunks in parallel
        h_flat = F.silu(torch.bmm(kf, sa_prev_flat) + torch.bmm(kkt_strict, u_a_flat))
        qkt_causal = torch.bmm(qf, kf.transpose(1, 2)).masked_fill(causal_neg, 0.0)
        r_flat = F.silu(torch.bmm(qf, sa_prev_flat) + torch.bmm(qkt_causal, u_a_flat))

        # ------------------------------------------------------------------
        # Stage 2: Exact parallel WY precompute + inter-chunk scan over SB
        # ------------------------------------------------------------------
        hht = torch.bmm(h_flat, h_flat.transpose(1, 2))
        hht_strict = hht.masked_fill(strict_neg, 0.0)
        L_b = eye_c + bf * hht_strict
        rhs_b = bf * torch.cat((vf, h_flat), dim=-1)  # [BHN, C, 2*D]
        sol_b = torch.linalg.solve_triangular(L_b, rhs_b, upper=False, unitriangular=True)
        wv_b = sol_b[:, :, :D].view(BH, N, C, D)
        wh_b = sol_b[:, :, D:].view(BH, N, C, D)
        hf_4d = h_flat.view(BH, N, C, D)

        sb_prevs: list[torch.Tensor] = []
        u_b_list: list[torch.Tensor] = []
        for c in range(N):
            sb_prevs.append(sb)
            ub = wv_b[:, c] - torch.bmm(wh_b[:, c], sb)
            u_b_list.append(ub)
            sb = sb + torch.bmm(hf_4d[:, c].transpose(1, 2), ub)

        sb_prev_flat = torch.stack(sb_prevs, dim=1).reshape(BHN, D, D)
        u_b_flat = torch.stack(u_b_list, dim=1).reshape(BHN, C, D)

        rht_causal = torch.bmm(r_flat, h_flat.transpose(1, 2)).masked_fill(causal_neg, 0.0)
        o_flat = torch.bmm(r_flat, sb_prev_flat) + torch.bmm(rht_causal, u_b_flat)
        out = o_flat.view(B, H, Tp, D)[:, :, :T].to(q.dtype)

    if return_final_state:
        return out, (sa.view(B, H, D, D), sb.view(B, H, D, D))
    return out


class DeltaTTTLayer(nn.Module):
    """Multi-head two-layer nonlinear fast-weight memory layer with fused input GEMM."""

    def __init__(self, cfg: DeltaTTTConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        H = cfg.num_heads
        dh = cfg.head_dim
        r = cfg.init_rank

        if cfg.seed:
            torch.manual_seed(cfg.seed)

        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wa = nn.Linear(D, H, bias=True)
        self.wb = nn.Linear(D, H, bias=True)
        self.wo = nn.Linear(D, D, bias=False)

        nn.init.normal_(self.wq.weight, std=D ** -0.5)
        nn.init.normal_(self.wk.weight, std=D ** -0.5)
        nn.init.normal_(self.wv.weight, std=D ** -0.5)
        nn.init.zeros_(self.wa.weight)
        nn.init.constant_(self.wa.bias, -1.5)
        nn.init.zeros_(self.wb.weight)
        nn.init.constant_(self.wb.bias, -2.0)
        nn.init.normal_(self.wo.weight, std=D ** -0.5)

        self.sa0 = nn.Parameter(torch.randn(H, dh, dh) * 0.02)
        self.sb0_l = nn.Parameter(torch.randn(H, dh, r) * (0.02 / math.sqrt(r)))
        self.sb0_r = nn.Parameter(torch.randn(H, r, dh) * (0.02 / math.sqrt(r)))
        self.register_buffer('eye_dh', torch.eye(dh), persistent=False)

    def initial_states(self) -> tuple[torch.Tensor, torch.Tensor]:
        sb0 = torch.bmm(self.sb0_l.float(), self.sb0_r.float()) + 0.5 * self.eye_dh.unsqueeze(0)
        return self.sa0.float(), sb0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H = self.cfg.num_heads
        dh = self.cfg.head_dim

        # Single fused GEMM for [wq; wk; wv; wa; wb]
        w_cat = torch.cat(
            (self.wq.weight, self.wk.weight, self.wv.weight, self.wa.weight, self.wb.weight), dim=0
        )
        proj = F.linear(x, w_cat)
        q_raw = proj[:, :, :D].view(B, T, H, dh).transpose(1, 2)
        k_raw = proj[:, :, D : 2 * D].view(B, T, H, dh).transpose(1, 2)
        v = proj[:, :, 2 * D : 3 * D].view(B, T, H, dh).transpose(1, 2)
        ab_raw = proj[:, :, 3 * D :]

        q = F.normalize(q_raw.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k_raw.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        alpha = torch.sigmoid((ab_raw[:, :, :H] + self.wa.bias.to(ab_raw.dtype)).float()).transpose(1, 2)
        beta = torch.sigmoid((ab_raw[:, :, H:] + self.wb.bias.to(ab_raw.dtype)).float()).transpose(1, 2)

        sa0, sb0 = self.initial_states()
        o = deltattt_forward(q, k, v, alpha, beta, sa0, sb0, return_final_state=False)
        o_merged = rms_norm(o.transpose(1, 2).contiguous()).reshape(B, T, D)
        return self.wo(o_merged)
