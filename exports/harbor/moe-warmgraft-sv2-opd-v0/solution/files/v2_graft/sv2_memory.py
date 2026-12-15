"""Oracle S-v2: Per-layer private multi-head pass-conditioned Gated-Delta memory."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_hs_core import ParentMoEHS, unit_rms_norm


class MultiHeadPassGatedDelta(nn.Module):
    """Per-layer private multi-head fp32 Gated-Delta cell with pass-step conditioning."""

    def __init__(
        self,
        dim: int,
        n_heads: int = 4,
        n_rows: int = 4,
        total_dim: int = 32,
        max_passes: int = 32,
        pass_emb_dim: int = 16,
        gate_rank: int = 16,
        zero_init_gate: bool = True,
    ):
        super().__init__()
        if total_dim % n_heads != 0:
            raise ValueError("total_dim must be divisible by n_heads")
        self.dim = dim
        self.n_heads = n_heads
        self.n_rows = n_rows
        self.total_dim = total_dim
        self.head_dim = total_dim // n_heads
        self.max_passes = max_passes
        self.pass_emb_dim = pass_emb_dim
        self.gate_rank = gate_rank

        ctx_dim = dim + pass_emb_dim + n_heads

        self.pass_emb = nn.Embedding(max_passes, pass_emb_dim)
        self.w_down = nn.Linear(dim, total_dim, bias=False)
        self.w_up = nn.Linear(total_dim, dim, bias=False)

        self.w_k = nn.Linear(dim + pass_emb_dim, n_heads * n_rows, bias=False)
        self.w_q = nn.Linear(ctx_dim, n_heads * n_rows, bias=False)
        self.w_alpha = nn.Linear(ctx_dim, n_heads * n_rows, bias=True)
        self.w_beta = nn.Linear(ctx_dim, n_heads, bias=True)

        self.w_g1 = nn.Linear(ctx_dim, gate_rank, bias=True)
        self.w_g2 = nn.Linear(gate_rank, dim, bias=True)

        self.reset_parameters(zero_init_gate=zero_init_gate)

    def reset_parameters(self, zero_init_gate: bool = True) -> None:
        # Smooth sinusoidal pass embeddings so deep unseen passes (8..15) extrapolate cleanly
        with torch.no_grad():
            pos = torch.arange(self.max_passes, dtype=torch.float32).clamp_max(7.0).unsqueeze(1)
            half = self.pass_emb_dim // 2
            freqs = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(16.0) / max(1, half)))
            angles = pos * freqs.unsqueeze(0)
            self.pass_emb.weight[:, :half].copy_(0.15 * torch.sin(angles))
            self.pass_emb.weight[:, half : 2 * half].copy_(0.15 * torch.cos(angles))
        nn.init.orthogonal_(self.w_down.weight, gain=1.0)
        nn.init.orthogonal_(self.w_up.weight, gain=0.25)

        nn.init.normal_(self.w_k.weight, std=0.02 / math.sqrt(self.dim))
        nn.init.normal_(self.w_q.weight, std=0.02 / math.sqrt(self.dim))

        nn.init.zeros_(self.w_alpha.weight)
        nn.init.constant_(self.w_alpha.bias, 2.4)
        nn.init.zeros_(self.w_beta.weight)
        nn.init.constant_(self.w_beta.bias, -0.2)

        nn.init.orthogonal_(self.w_g1.weight, gain=0.5)
        nn.init.zeros_(self.w_g1.bias)
        if zero_init_gate:
            nn.init.zeros_(self.w_g2.weight)
            nn.init.zeros_(self.w_g2.bias)
        else:
            nn.init.normal_(self.w_g2.weight, std=0.02 / math.sqrt(self.gate_rank))
            nn.init.constant_(self.w_g2.bias, 0.05)

    def forward(
        self,
        v_out: torch.Tensor,
        q_ctx: torch.Tensor,
        s_fp32: torch.Tensor,
        pass_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = v_out.shape
        h_s, r_s, d_h = self.n_heads, self.n_rows, self.head_dim

        vn = unit_rms_norm(v_out.float())
        qn = unit_rms_norm(q_ctx.float())

        p_clamped = min(max(int(pass_idx), 0), 7)
        ep = self.pass_emb.weight[p_clamped].float().view(1, 1, -1).expand(bsz, seq_len, -1)

        vk_in = torch.cat([vn, ep], dim=-1)
        k = F.normalize(
            F.linear(vk_in, self.w_k.weight.float()).view(bsz, seq_len, h_s, r_s),
            p=2,
            dim=-1,
        )
        v_heads = F.linear(v_out.float(), self.w_down.weight.float()).view(bsz, seq_len, h_s, d_h)

        raw_pred = torch.einsum("bthr,bthrd->bthd", k, s_fp32)
        surprise = torch.tanh((v_heads - raw_pred).norm(dim=-1) / (math.sqrt(d_h) + 1e-6))

        ctx = torch.cat([qn, ep, surprise], dim=-1)
        q = F.normalize(
            F.linear(ctx, self.w_q.weight.float()).view(bsz, seq_len, h_s, r_s),
            p=2,
            dim=-1,
        )
        alpha = torch.sigmoid(
            F.linear(ctx, self.w_alpha.weight.float(), self.w_alpha.bias.float())
        ).view(bsz, seq_len, h_s, r_s, 1)
        beta = torch.sigmoid(
            F.linear(ctx, self.w_beta.weight.float(), self.w_beta.bias.float())
        ).view(bsz, seq_len, h_s, 1, 1)

        s_dec = alpha * s_fp32
        pred = torch.einsum("bthr,bthrd->bthd", k, s_dec)
        err = v_heads - pred
        s_new = s_dec + (beta * k.unsqueeze(-1)) * err.unsqueeze(-2)

        mem_heads = torch.einsum("bthr,bthrd->bthd", q, s_new).reshape(bsz, seq_len, self.total_dim)
        mem_full = F.linear(mem_heads, self.w_up.weight.float())
        g_hid = F.silu(F.linear(ctx, self.w_g1.weight.float(), self.w_g1.bias.float()))
        g = torch.tanh(F.linear(g_hid, self.w_g2.weight.float(), self.w_g2.bias.float()))

        u_out = (v_out.float() + g * mem_full).to(v_out.dtype)
        return u_out, s_new


class SV2MemoryModel(nn.Module):
    """Wraps `ParentMoEHS` with private per-layer multi-head S-v2 gated-delta memory."""

    def __init__(self, backbone: ParentMoEHS):
        super().__init__()
        self.backbone = backbone
        self.dim = backbone.dim
        self.num_core_layers = backbone.num_core_layers
        self.n_heads = 4
        self.n_rows = 4
        self.total_dim = 32
        self.head_dim = self.total_dim // self.n_heads

        # Per-layer private S-v2 cells: 2 layers * 2 sublayers * 4 * 4 * 8 = 512 fp32 floats = 2048 B/tok
        self.delta_attn = nn.ModuleList(
            [
                MultiHeadPassGatedDelta(
                    self.dim,
                    n_heads=self.n_heads,
                    n_rows=self.n_rows,
                    total_dim=self.total_dim,
                    zero_init_gate=True,
                )
                for _ in range(self.num_core_layers)
            ]
        )
        self.delta_mlp = nn.ModuleList(
            [
                MultiHeadPassGatedDelta(
                    self.dim,
                    n_heads=self.n_heads,
                    n_rows=self.n_rows,
                    total_dim=self.total_dim,
                    zero_init_gate=True,
                )
                for _ in range(self.num_core_layers)
            ]
        )

    @property
    def core(self) -> nn.ModuleList:
        return self.backbone.core

    @property
    def prelude(self) -> nn.ModuleList:
        return self.backbone.prelude

    @property
    def final_norm(self) -> nn.Module:
        return self.backbone.final_norm

    @property
    def lm_head(self) -> nn.Linear:
        return self.backbone.lm_head

    def forward_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_prelude(input_ids)

    def init_state(self, x_prelude: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = x_prelude.shape
        s_a = torch.zeros(
            self.num_core_layers,
            bsz,
            seq_len,
            self.n_heads,
            self.n_rows,
            self.head_dim,
            dtype=torch.float32,
            device=x_prelude.device,
        )
        s_m = torch.zeros_like(s_a)
        return {"x": x_prelude, "s_attn": s_a, "s_mlp": s_m}

    def run_one_pass(
        self,
        state: dict[str, torch.Tensor],
        x_prelude: torch.Tensor,
        pass_idx: int,
    ) -> dict[str, torch.Tensor]:
        del x_prelude
        x = state["x"]
        s_a_prev = state["s_attn"]
        s_m_prev = state["s_mlp"]
        s_a_next = []
        s_m_next = []
        for l_idx, blk in enumerate(self.backbone.core):
            q_a = blk.attn_norm(x)
            v_a = blk.attn(q_a)
            u_a, sa_l = self.delta_attn[l_idx](v_a, q_a, s_a_prev[l_idx], pass_idx=pass_idx)
            x = x + u_a
            s_a_next.append(sa_l)

            q_m = blk.mlp_norm(x)
            v_m = blk.ffn(q_m)
            u_m, sm_l = self.delta_mlp[l_idx](v_m, q_m, s_m_prev[l_idx], pass_idx=pass_idx)
            x = x + u_m
            s_m_next.append(sm_l)
        return {
            "x": x,
            "s_attn": torch.stack(s_a_next, dim=0),
            "s_mlp": torch.stack(s_m_next, dim=0),
        }

    def readout_logits(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.backbone.forward_coda(state["x"])

    def forward_logits(self, input_ids: torch.Tensor, num_passes: int | None = None) -> torch.Tensor:
        passes = self.backbone.default_passes if num_passes is None else int(num_passes)
        x_pre = self.forward_prelude(input_ids)
        state = self.init_state(x_pre)
        for p_idx in range(passes):
            state = self.run_one_pass(state, x_pre, p_idx)
        return self.readout_logits(state)

    @staticmethod
    def delta_s_mean(state_now: dict[str, torch.Tensor], state_prev: dict[str, torch.Tensor]) -> float:
        sa_n = state_now["s_attn"].float().permute(1, 2, 0, 3, 4, 5).flatten(2)
        sa_p = state_prev["s_attn"].float().permute(1, 2, 0, 3, 4, 5).flatten(2)
        sm_n = state_now["s_mlp"].float().permute(1, 2, 0, 3, 4, 5).flatten(2)
        sm_p = state_prev["s_mlp"].float().permute(1, 2, 0, 3, 4, 5).flatten(2)
        da = (sa_n - sa_p).norm(dim=-1) / sa_n.norm(dim=-1).clamp_min(1e-6)
        dm = (sm_n - sm_p).norm(dim=-1) / sm_n.norm(dim=-1).clamp_min(1e-6)
        return float((0.5 * (da + dm)).mean().item())


def build_sv2_wrapped_model(core_model: ParentMoEHS) -> nn.Module:
    """Wraps `core_model` with private per-layer multi-head S-v2 gated-delta memory."""
    dev = next(core_model.parameters()).device
    return SV2MemoryModel(core_model).to(dev)
