from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling_hs.layers import unit_rms_norm


class HC4Mixer(nn.Module):
    """
    Unconstrained 4-lane Hyper-Connection mixer.

    - Lane 0: Input / Prelude anchor (re-anchored to H_prelude[:, 0] at the start of every loop pass p > 0).
    - Lane 1: Active residual carry lane (persists across passes p = 0..P-1).
    - Lanes 2, 3: Asymmetric scratch lanes breaking step-0 symmetry.
    """

    def __init__(self, dim: int, n_lanes: int = 4, n_reads: int = 1):
        super().__init__()
        assert n_lanes == 4, "HC4 asymmetric anchor+carry+scratch layout expects n_lanes == 4"
        self.dim = dim
        self.n_lanes = n_lanes
        self.n_reads = n_reads

        a_init = torch.tensor([[0.5, 0.5, 0.02, -0.02]], dtype=torch.float32).repeat(n_reads, 1)
        self.a_base = nn.Parameter(a_init)
        self.s_a = nn.Parameter(torch.zeros(n_reads, n_lanes, dtype=torch.float32))
        self.W_a = nn.Parameter(torch.empty(n_reads, n_lanes, dim, dtype=torch.float32))

        self.M_base = nn.Parameter(torch.eye(n_lanes, dtype=torch.float32))
        self.s_m = nn.Parameter(torch.zeros(n_lanes, n_lanes, dtype=torch.float32))
        self.W_m = nn.Parameter(torch.empty(n_lanes, dim, dtype=torch.float32))

        self.b_base = nn.Parameter(torch.tensor([0.0, 0.35, 0.04, -0.04], dtype=torch.float32))
        self.s_b = nn.Parameter(torch.zeros(n_lanes, dtype=torch.float32))
        self.W_b = nn.Parameter(torch.empty(n_lanes, dim, dtype=torch.float32))

        self.reset_dynamic_weights()

    def reset_dynamic_weights(self) -> None:
        nn.init.normal_(self.W_a, std=0.02 / math.sqrt(self.dim))
        nn.init.normal_(self.W_m, std=0.02 / math.sqrt(self.dim))
        nn.init.normal_(self.W_b, std=0.02 / math.sqrt(self.dim))

    def read(self, H: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        with torch.amp.autocast(device_type=H.device.type, enabled=False):
            Hn = unit_rms_norm(H.float())
            dot_a = torch.einsum("tnd,rnd->trn", Hn, self.W_a.float())
            a = self.a_base.float().unsqueeze(0) + (0.01 + self.s_a.float().unsqueeze(0)) * torch.tanh(dot_a)
            mixed = torch.einsum("trn,tnd->trd", a, Hn)
            xs = [unit_rms_norm(mixed[:, r, :]).to(H.dtype) for r in range(self.n_reads)]
        return xs, Hn

    def write(self, H: torch.Tensor, Hn: torch.Tensor, x_ctx: torch.Tensor, u_out: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=H.device.type, enabled=False):
            xn = unit_rms_norm(x_ctx.float())
            un = u_out.float()
            Hf = H.float()

            m_dyn = torch.tanh(torch.einsum("tnd,md->tnm", Hn.float(), self.W_m.float()))
            M = self.M_base.float().unsqueeze(0) + (0.01 + self.s_m.float().unsqueeze(0)) * m_dyn

            b_dyn = torch.tanh(F.linear(xn, self.W_b.float()))
            b = self.b_base.float().unsqueeze(0) + (0.01 + self.s_b.float().unsqueeze(0)) * b_dyn

            H_next = torch.einsum("tij,tjd->tid", M, Hf) + b.unsqueeze(-1) * un.unsqueeze(1)
            out = unit_rms_norm(H_next)
        return out.to(H.dtype)


class BottleneckedGatedDelta(nn.Module):
    """
    Query-decoupled fp32 Gated-Delta cell operating per token on [T, delta_rows, delta_dim].

    Strictly token-wise (zero cross-token or cross-document bleed) and preserves exact fp32
    memory table precision even inside `bfloat16` / `float16` autocast contexts.
    """

    def __init__(self, dim: int, delta_rows: int = 8, delta_dim: int = 256):
        super().__init__()
        self.dim = dim
        self.delta_rows = delta_rows
        self.delta_dim = delta_dim

        self.w_down = nn.Linear(dim, delta_dim, bias=False)
        self.w_up = nn.Linear(delta_dim, dim, bias=False)

        self.w_k = nn.Linear(dim, delta_rows, bias=False)
        self.w_q = nn.Linear(dim, delta_rows, bias=False)
        self.w_alpha = nn.Linear(dim, delta_rows, bias=True)
        self.w_beta = nn.Linear(dim, 1, bias=True)
        self.w_g = nn.Linear(dim, 1, bias=True)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.w_down.weight, gain=1.0)
        nn.init.orthogonal_(self.w_up.weight, gain=0.1)
        nn.init.normal_(self.w_k.weight, std=0.02 / math.sqrt(self.dim))
        nn.init.normal_(self.w_q.weight, std=0.02 / math.sqrt(self.dim))
        nn.init.zeros_(self.w_alpha.weight)
        nn.init.constant_(self.w_alpha.bias, 1.5)
        nn.init.zeros_(self.w_beta.weight)
        nn.init.constant_(self.w_beta.bias, -0.5)
        nn.init.zeros_(self.w_g.weight)
        nn.init.constant_(self.w_g.bias, 0.05)

    def forward(
        self,
        v_out: torch.Tensor,
        q_ctx: torch.Tensor,
        S_fp32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=v_out.device.type, enabled=False):
            vf = v_out.float()
            qf = q_ctx.float()
            sf = S_fp32.float()

            vn = unit_rms_norm(vf)
            qn = unit_rms_norm(qf)

            v_small = F.linear(vf, self.w_down.weight.float())
            k = F.normalize(F.linear(vn, self.w_k.weight.float()), p=2, dim=-1)
            q = F.normalize(F.linear(qn, self.w_q.weight.float()), p=2, dim=-1)

            alpha = torch.sigmoid(F.linear(vn, self.w_alpha.weight.float(), self.w_alpha.bias.float()))
            beta = torch.sigmoid(F.linear(vn, self.w_beta.weight.float(), self.w_beta.bias.float()))

            S_dec = alpha.unsqueeze(-1) * sf
            pred = torch.einsum("tr,trd->td", k, S_dec)
            err = v_small - pred
            S_new = S_dec + (beta * k).unsqueeze(-1) * err.unsqueeze(1)

            mem_small = torch.einsum("tr,trd->td", q, S_new)
            mem_full = F.linear(mem_small, self.w_up.weight.float())
            g = torch.tanh(F.linear(qn, self.w_g.weight.float(), self.w_g.bias.float()))
            u_out = (vf + g * mem_full).to(v_out.dtype)
        return u_out, S_new


def token_delta_s(
    S_attn_now: torch.Tensor,
    S_mlp_now: torch.Tensor,
    S_attn_prev: torch.Tensor,
    S_mlp_prev: torch.Tensor,
) -> torch.Tensor:
    """
    Strictly per-token relative Frobenius table change ΔS_t in [0, inf), shape [T] (fp32).
    """
    with torch.amp.autocast(device_type=S_attn_now.device.type, enabled=False):
        sa_n, sa_p = S_attn_now.float(), S_attn_prev.float()
        sm_n, sm_p = S_mlp_now.float(), S_mlp_prev.float()
        da_num = (sa_n - sa_p).flatten(1).norm(dim=-1)
        da_den = sa_n.flatten(1).norm(dim=-1).clamp_min(1e-6)
        dm_num = (sm_n - sm_p).flatten(1).norm(dim=-1)
        dm_den = sm_n.flatten(1).norm(dim=-1).clamp_min(1e-6)
        return 0.5 * (da_num / da_den + dm_num / dm_den)
