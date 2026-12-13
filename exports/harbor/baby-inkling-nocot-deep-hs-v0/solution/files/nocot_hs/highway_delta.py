"""Reference `+H +S` 4-lane cross-pass highway + selective Gated-Delta memory retrofit.

Surgically wraps frozen `AnchorLoopLM` within `< 1%` added parameters and `512`
carried floats per token (`H: [B, T, 4, 64]` + `S: [B, T, 4, 64]`) while
preserving exact `0.0` step-0 functional equivalence before adaptation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_core import AnchorLoopLM, unit_rms_norm


class _MultiLaneMixer(nn.Module):
    """Zero-initialized 4-lane highway reader/writer separating anchor KV from active carry."""

    def __init__(self, n_lanes: int = 4, n_reads: int = 1):
        super().__init__()
        self.n_lanes = n_lanes
        self.n_reads = n_reads
        self.w = nn.Parameter(torch.zeros(n_reads, n_lanes))

        b_init = torch.tensor([0.0, 1.0, 0.35, -0.35])
        self.register_buffer("b_init", b_init)
        self.db = nn.Parameter(torch.zeros(n_lanes))

        scales = [[0.0, 0.0, 0.20, 0.20]]
        if n_reads > 1:
            scales.append([1.0, 0.0, 0.15, 0.15])
        self.register_buffer("read_scale", torch.tensor(scales))

    def read(self, h_lanes: torch.Tensor) -> list[torch.Tensor]:
        w = (self.read_scale * torch.tanh(2.5 * self.w)).view(1, 1, self.n_reads, self.n_lanes)
        h_carry = h_lanes[:, :, 1:2, :].float()
        mixed = h_carry + torch.matmul(w, h_lanes.float() - h_carry)
        return [mixed[:, :, r, :].to(h_lanes.dtype) for r in range(self.n_reads)]

    def write(self, h_lanes: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:
        mask = torch.tensor([0.0, 1.0, 1.0, 1.0], device=h_lanes.device)
        b = self.b_init + 0.04 * mask * torch.tanh(self.db)
        return (h_lanes.float() + b.view(1, 1, 4, 1) * sublayer_out.float().unsqueeze(2)).to(h_lanes.dtype)


class _PassGatedDeltaMemory(nn.Module):
    """Selective 4-slot Gated-Delta pass memory canceling active drift and locking settled fixed points."""

    def __init__(self, dim: int, rows: int = 4):
        super().__init__()
        self.dim = dim
        self.rows = rows
        ctx_d = dim * 2 + 1

        self.w_k = nn.Linear(ctx_d, rows, bias=True)
        self.w_q = nn.Linear(ctx_d, rows, bias=True)
        self.w_alpha = nn.Linear(ctx_d, rows, bias=True)
        self.w_beta = nn.Linear(ctx_d, 1, bias=True)
        self.hop_shift = nn.Parameter(torch.zeros(1))

        self.g_settle = nn.Parameter(torch.zeros(1))
        self.g_mem = nn.Parameter(torch.zeros(1))
        self.drift_vec = nn.Parameter(torch.zeros(dim))

        gen = torch.Generator(device="cpu").manual_seed(1337)
        w_init = torch.randn(rows, ctx_d, generator=gen) * (0.06 / math.sqrt(ctx_d))
        b_slot = torch.tensor([1.4, 0.2, -0.2, 0.0])
        with torch.no_grad():
            self.w_k.weight.copy_(w_init)
            self.w_q.weight.copy_(w_init)
            self.w_k.bias.copy_(b_slot)
            self.w_q.bias.copy_(b_slot)
        nn.init.zeros_(self.w_alpha.weight)
        nn.init.constant_(self.w_alpha.bias, -1.0)
        nn.init.zeros_(self.w_beta.weight)
        nn.init.constant_(self.w_beta.bias, 1.5)

    def forward(
        self,
        delta_pass: torch.Tensor,
        x_prev: torch.Tensor,
        mem_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        df = delta_pass.float()
        d_rms = (df.pow(2).mean(-1, keepdim=True) + 1e-8).sqrt()
        tok_on = ((d_rms - 1e-3) * 40.0).clamp(0.0, 1.0)
        thresh = 0.125 + 0.015 * torch.tanh(self.hop_shift)
        hop_on = tok_on * torch.sigmoid(36.0 * (d_rms - thresh))
        settled_on = tok_on * (1.0 - hop_on)

        xn = unit_rms_norm(x_prev.float())
        ctx = torch.cat([xn, df, d_rms * 4.0], dim=-1)
        k = F.normalize(self.w_k(ctx), p=2, dim=-1, eps=1e-6)
        q = F.normalize(self.w_q(ctx), p=2, dim=-1, eps=1e-6)

        mem_prev = torch.matmul(q.unsqueeze(2), mem_state).squeeze(2)
        settle_damp = torch.tanh(8.0 * self.g_settle)
        mem_damp = 0.35 * torch.tanh(2.0 * self.g_mem)

        corr = hop_on * (self.drift_vec.view(1, 1, -1) + mem_damp * mem_prev) - settled_on * settle_damp * df
        df_clean = df + corr

        alpha = torch.sigmoid(self.w_alpha(ctx))
        beta = hop_on * torch.sigmoid(self.w_beta(ctx))
        s_dec = (1.0 - hop_on.unsqueeze(-1) * (1.0 - alpha.unsqueeze(-1))) * mem_state
        pred = torch.matmul(k.unsqueeze(2), s_dec).squeeze(2)
        s_new = s_dec + (beta * k).unsqueeze(-1) * (df_clean - pred).unsqueeze(2)
        return corr.to(delta_pass.dtype), s_new


class RetrofittedLoopLM(nn.Module):
    """4-lane cross-pass highway + selective Gated-Delta memory over frozen `AnchorLoopLM`."""

    def __init__(self, anchor: AnchorLoopLM):
        super().__init__()
        self.anchor = anchor
        self.dim = anchor.dim
        self.n_lanes = 4
        self.mem_rows = 4

        n_blocks = len(anchor.core)
        self.hc_attn = nn.ModuleList([_MultiLaneMixer(4, 2) for _ in range(n_blocks)])
        self.hc_mlp = nn.ModuleList([_MultiLaneMixer(4, 1) for _ in range(n_blocks)])
        self.coda_mixer = _MultiLaneMixer(4, 1)
        self.delta_pass = _PassGatedDeltaMemory(self.dim, self.mem_rows)

    def forward_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.anchor.forward_prelude(input_ids)

    def init_state(self, x_prelude: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, seq_len, dim = x_prelude.shape
        return {
            "H": x_prelude.unsqueeze(2).expand(bsz, seq_len, self.n_lanes, dim).clone(),
            "S": torch.zeros(bsz, seq_len, self.mem_rows, dim, device=x_prelude.device, dtype=torch.float32),
        }

    def run_one_pass(
        self,
        state: dict[str, torch.Tensor],
        x_prelude: torch.Tensor,
        pass_idx: int,
    ) -> dict[str, torch.Tensor]:
        h_lanes = state["H"]
        if pass_idx > 0:
            h_lanes = torch.cat([x_prelude.unsqueeze(2), h_lanes[:, :, 1:, :]], dim=2)
        x_prev = h_lanes[:, :, 1, :]

        for idx, blk in enumerate(self.anchor.core):
            xs = self.hc_attn[idx].read(h_lanes)
            va = blk.attn(blk.attn_norm(xs[0]), blk.attn_norm(xs[1]), blk.attn_norm(xs[1]))
            h_lanes = self.hc_attn[idx].write(h_lanes, va)

            xm = self.hc_mlp[idx].read(h_lanes)
            vm = blk.mlp(blk.mlp_norm(xm[0]))
            h_lanes = self.hc_mlp[idx].write(h_lanes, vm)

        dp = h_lanes[:, :, 1, :] - x_prev
        corr, s_new = self.delta_pass(dp, x_prev, state["S"])
        c_scale = torch.tensor([0.0, 1.0, 0.35, -0.35], device=h_lanes.device, dtype=h_lanes.dtype).view(1, 1, 4, 1)
        h_lanes = h_lanes + c_scale * corr.unsqueeze(2)
        return {"H": h_lanes, "S": s_new}

    def readout_logits(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        x_out = self.coda_mixer.read(state["H"])[0]
        return self.anchor.forward_coda(x_out)

    def forward_logits(self, input_ids: torch.Tensor, num_passes: int = 3) -> torch.Tensor:
        x_pre = self.forward_prelude(input_ids)
        state = self.init_state(x_pre)
        for pass_idx in range(int(num_passes)):
            state = self.run_one_pass(state, x_pre, pass_idx)
        return self.readout_logits(state)


def build_retrofitted_model(anchor: AnchorLoopLM) -> RetrofittedLoopLM:
    """Wrap frozen `anchor` in the `+H +S` retrofitted looped model."""
    for param in anchor.parameters():
        param.requires_grad_(False)
    return RetrofittedLoopLM(anchor)
