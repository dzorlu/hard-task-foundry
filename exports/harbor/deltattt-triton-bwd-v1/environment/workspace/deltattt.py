"""Sequential tokenwise baseline for Decayed 2-Layer SiLU DeltaTTT-Pre."""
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


def deltattt_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    sa0: torch.Tensor,
    sb0: torch.Tensor,
    *,
    return_final_state: bool = False,
):
    """Exact tokenwise Decayed DeltaTTT-Pre recurrence in float32 fast-weight state.

    Args:
        q: [B, H, T, D] L2-normalized query vectors (bf16 or fp32).
        k: [B, H, T, D] L2-normalized key vectors (bf16 or fp32).
        v: [B, H, T, D] target value vectors (bf16 or fp32).
        alpha: [B, H, T] layer-1 delta write step sizes in (0, 1).
        beta:  [B, H, T] layer-2 delta write step sizes in (0, 1).
        g_a:   [B, H, T] layer-1 per-head log-decay gates in [-0.25, -0.001].
        g_b:   [B, H, T] layer-2 per-head log-decay gates in [-0.25, -0.001].
        sa0: [H, D, D] or [B, H, D, D] initial layer-1 fast-weight matrix.
        sb0: [H, D, D] or [B, H, D, D] initial layer-2 fast-weight matrix.
        return_final_state: if True, return `(out, (sa_T, sb_T))` where `sa_T, sb_T` are `[B, H, D, D]` fp32.
    """
    B, H, T, D = q.shape
    if T == 0:
        empty = torch.empty_like(q)
        if return_final_state:
            sa_init = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sa0.ndim == 3 else sa0.float().clone()
            sb_init = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sb0.ndim == 3 else sb0.float().clone()
            return empty, (sa_init, sb_init)
        return empty

    with torch.autocast(device_type=q.device.type, enabled=False):
        qf = q.float()
        kf = k.float()
        vf = v.float()
        af = alpha.float()
        bf = beta.float()
        gaf = g_a.float()
        gbf = g_b.float()

        if sa0.ndim == 3:
            sa = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).clone()
        else:
            sa = sa0.float().clone()
        if sb0.ndim == 3:
            sb = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).clone()
        else:
            sb = sb0.float().clone()

        outs: list[torch.Tensor] = []
        for t in range(T):
            kt = kf[:, :, t]
            vt = vf[:, :, t]
            qt = qf[:, :, t]
            at = af[:, :, t].unsqueeze(-1)
            bt = bf[:, :, t].unsqueeze(-1)
            dec_a = torch.exp(gaf[:, :, t]).unsqueeze(-1).unsqueeze(-1)
            dec_b = torch.exp(gbf[:, :, t]).unsqueeze(-1).unsqueeze(-1)

            sa_dec = dec_a * sa
            ka_pre = torch.einsum('bhd,bhde->bhe', kt, sa_dec)
            ht = F.silu(ka_pre)
            sa = sa_dec + (at * kt).unsqueeze(-1) * (vt - ka_pre).unsqueeze(-2)

            sb_dec = dec_b * sb
            hb_pre = torch.einsum('bhd,bhde->bhe', ht, sb_dec)
            sb = sb_dec + (bt * ht).unsqueeze(-1) * (vt - hb_pre).unsqueeze(-2)

            qa_post = torch.einsum('bhd,bhde->bhe', qt, sa)
            rt = F.silu(qa_post)
            ot = torch.einsum('bhd,bhde->bhe', rt, sb)
            outs.append(ot)

        out = torch.stack(outs, dim=2).to(q.dtype)
    if return_final_state:
        return out, (sa, sb)
    return out


class DeltaTTTLayer(nn.Module):
    """Multi-head decayed two-layer nonlinear fast-weight memory layer."""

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
        self.wga = nn.Linear(D, H, bias=True)
        self.wgb = nn.Linear(D, H, bias=True)
        self.wo = nn.Linear(D, D, bias=False)

        nn.init.normal_(self.wq.weight, std=D ** -0.5)
        nn.init.normal_(self.wk.weight, std=D ** -0.5)
        nn.init.normal_(self.wv.weight, std=D ** -0.5)
        nn.init.normal_(self.wa.weight, std=0.02)
        nn.init.constant_(self.wa.bias, -1.5)
        nn.init.normal_(self.wb.weight, std=0.02)
        nn.init.constant_(self.wb.bias, -2.0)
        nn.init.normal_(self.wga.weight, std=0.02)
        nn.init.constant_(self.wga.bias, -1.2)
        nn.init.normal_(self.wgb.weight, std=0.02)
        nn.init.constant_(self.wgb.bias, -1.6)
        nn.init.normal_(self.wo.weight, std=D ** -0.5)

        self.sa0 = nn.Parameter(torch.randn(H, dh, dh) * 0.02)
        self.sb0_l = nn.Parameter(torch.randn(H, dh, r) * (0.02 / math.sqrt(r)))
        self.sb0_r = nn.Parameter(torch.randn(H, r, dh) * (0.02 / math.sqrt(r)))
        self.register_buffer('eye_dh', torch.eye(dh), persistent=False)

    def initial_states(self) -> tuple[torch.Tensor, torch.Tensor]:
        sb0 = torch.bmm(self.sb0_l.float(), self.sb0_r.float()) + 0.5 * self.eye_dh.unsqueeze(0)
        return self.sa0.float(), sb0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, T, d_model] -> Returns: [B, T, d_model]."""
        B, T, D = x.shape
        H = self.cfg.num_heads
        dh = self.cfg.head_dim

        q = F.normalize(self.wq(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(self.wk(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        v = self.wv(x).view(B, T, H, dh).transpose(1, 2)
        alpha = torch.sigmoid(self.wa(x).float()).transpose(1, 2)
        beta = torch.sigmoid(self.wb(x).float()).transpose(1, 2)
        g_a = (-0.001 - 0.249 * torch.sigmoid(self.wga(x).float())).transpose(1, 2)
        g_b = (-0.001 - 0.249 * torch.sigmoid(self.wgb(x).float())).transpose(1, 2)

        sa0, sb0 = self.initial_states()
        o = deltattt_forward(q, k, v, alpha, beta, g_a, g_b, sa0, sb0, return_final_state=False)
        o_merged = rms_norm(o.transpose(1, 2).contiguous()).reshape(B, T, D)
        return self.wo(o_merged)
