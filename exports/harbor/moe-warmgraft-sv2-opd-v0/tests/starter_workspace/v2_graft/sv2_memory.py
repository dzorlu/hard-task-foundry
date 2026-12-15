"""Starter baseline: v1 single-head shared BottleneckedGatedDelta memory wrapper."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_hs_core import ParentMoEHS, unit_rms_norm


class SharedV1GatedDelta(nn.Module):
    """Single-head fp32 Gated-Delta cell shared across all core layers."""

    def __init__(self, dim: int, delta_rows: int = 8, delta_dim: int = 32):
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
        s_fp32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vn = unit_rms_norm(v_out.float())
        qn = unit_rms_norm(q_ctx.float())

        v_small = F.linear(v_out.float(), self.w_down.weight.float())
        k = F.normalize(F.linear(vn, self.w_k.weight.float()), p=2, dim=-1)
        q = F.normalize(F.linear(qn, self.w_q.weight.float()), p=2, dim=-1)

        alpha = torch.sigmoid(F.linear(vn, self.w_alpha.weight.float(), self.w_alpha.bias.float()))
        beta = torch.sigmoid(F.linear(vn, self.w_beta.weight.float(), self.w_beta.bias.float()))

        s_dec = alpha.unsqueeze(-1) * s_fp32
        pred = torch.einsum("btr,btrd->btd", k, s_dec)
        err = v_small - pred
        s_new = s_dec + (beta * k).unsqueeze(-1) * err.unsqueeze(-2)

        mem_small = torch.einsum("btr,btrd->btd", q, s_new)
        mem_full = F.linear(mem_small, self.w_up.weight.float())
        g = torch.tanh(F.linear(qn, self.w_g.weight.float(), self.w_g.bias.float()))
        u_out = (v_out.float() + g * mem_full).to(v_out.dtype)
        return u_out, s_new


class SharedV1MemoryModel(nn.Module):
    """Wraps `ParentMoEHS` with a shared v1 single-head gated-delta memory."""

    def __init__(self, backbone: ParentMoEHS):
        super().__init__()
        self.backbone = backbone
        self.dim = backbone.dim
        self.num_core_layers = backbone.num_core_layers
        self.delta_rows = 8
        self.delta_dim = 32
        self.delta_attn = SharedV1GatedDelta(self.dim, delta_rows=self.delta_rows, delta_dim=self.delta_dim)
        self.delta_mlp = SharedV1GatedDelta(self.dim, delta_rows=self.delta_rows, delta_dim=self.delta_dim)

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
            bsz,
            seq_len,
            self.delta_rows,
            self.delta_dim,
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
        del x_prelude, pass_idx
        x = state["x"]
        s_a = state["s_attn"]
        s_m = state["s_mlp"]
        for blk in self.backbone.core:
            q_a = blk.attn_norm(x)
            v_a = blk.attn(q_a)
            u_a, s_a = self.delta_attn(v_a, q_a, s_a)
            x = x + u_a

            q_m = blk.mlp_norm(x)
            v_m = blk.ffn(q_m)
            u_m, s_m = self.delta_mlp(v_m, q_m, s_m)
            x = x + u_m
        return {"x": x, "s_attn": s_a, "s_mlp": s_m}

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
        sa_n = state_now["s_attn"].float().flatten(1)
        sa_p = state_prev["s_attn"].float().flatten(1)
        sm_n = state_now["s_mlp"].float().flatten(1)
        sm_p = state_prev["s_mlp"].float().flatten(1)
        da = (sa_n - sa_p).norm(dim=-1) / sa_n.norm(dim=-1).clamp_min(1e-6)
        dm = (sm_n - sm_p).norm(dim=-1) / sm_n.norm(dim=-1).clamp_min(1e-6)
        return float((0.5 * (da + dm)).mean().item())


def build_sv2_wrapped_model(core_model: ParentMoEHS) -> nn.Module:
    """Wraps `core_model` with the baseline shared v1 gated-delta memory."""
    dev = next(core_model.parameters()).device
    return SharedV1MemoryModel(core_model).to(dev)
