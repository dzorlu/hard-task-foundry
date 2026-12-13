"""2D Rectangular Looped H+S Grid Transformer (`4`-lane HC4 + Dual Gated-Delta S).

Encodes variable-dimension `(H_k, W_k) in [4..8]^2` demonstration pairs and one or
more unlabeled test queries onto boundary-aware `[8, 8]` 2D canvases with Swin-style
2D relative positional self-attention, demo-induced pairwise coordinate transport,
and `K`-pass looped `H+S` (`HC4` + fp32 `GatedDelta`) iterative refinement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tasks_gen import (
    GridPair,
    MAX_GRID_DIM,
    NUM_COLORS,
    NUM_SHAPES,
    idx_to_shape,
    shape_to_idx,
)

OUTSIDE_TOKEN = NUM_COLORS          # 10: inactive cell outside [0:H, 0:W]
CELL_VOCAB_SIZE = NUM_COLORS + 1    # 11
CANVAS_CELLS = MAX_GRID_DIM * MAX_GRID_DIM  # 64

_RS = torch.arange(MAX_GRID_DIM).view(MAX_GRID_DIM, 1).expand(MAX_GRID_DIM, MAX_GRID_DIM).reshape(CANVAS_CELLS)
_CS = torch.arange(MAX_GRID_DIM).view(1, MAX_GRID_DIM).expand(MAX_GRID_DIM, MAX_GRID_DIM).reshape(CANVAS_CELLS)
REL_2D_INDEX = (
    (_RS[:, None] - _RS[None, :] + (MAX_GRID_DIM - 1)) * (2 * MAX_GRID_DIM - 1)
    + (_CS[:, None] - _CS[None, :] + (MAX_GRID_DIM - 1))
).long()  # [64, 64], values in 0..224


@dataclass
class LoopedGridConfig:
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    d_rel: int = 32
    n_enc_layers: int = 2
    loop_iterations: int = 5
    loop_exit_weight: float = 0.35
    gd_slots: int = 6
    hc_streams: int = 4
    beta_init: float = 0.55
    seed: int = 42


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.eps) * self.weight.to(x.dtype)


def _pack_grid_2d(grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Pack a variable `(H, W)` grid onto an `8 x 8` (`64`-cell) boundary-aware 2D lattice.

    Uses exact row-major stride `W` (`r = flat_idx // W`, `c = flat_idx % W`).
    Coordinates per cell: `(row_1b, col_1b, rev_row_1b, rev_col_1b, active_flag)`.
    """
    h, w = grid.shape
    tok = np.full((MAX_GRID_DIM, MAX_GRID_DIM), OUTSIDE_TOKEN, dtype=np.int64)
    flat = np.ascontiguousarray(grid, dtype=np.int64).reshape(-1)
    idx = np.arange(h * w, dtype=np.int64)
    rows = idx // w
    cols = idx % w
    tok[rows, cols] = flat

    coord = np.zeros((MAX_GRID_DIM, MAX_GRID_DIM, 5), dtype=np.int64)
    rs = np.arange(MAX_GRID_DIM, dtype=np.int64)[:, None]
    cs = np.arange(MAX_GRID_DIM, dtype=np.int64)[None, :]
    act = (rs < h) & (cs < w)
    coord[:, :, 0] = rs + 1
    coord[:, :, 1] = cs + 1
    coord[:, :, 2] = np.where(act, h - rs, 0)
    coord[:, :, 3] = np.where(act, w - cs, 0)
    coord[:, :, 4] = act.astype(np.int64)
    return tok.reshape(CANVAS_CELLS), coord.reshape(CANVAS_CELLS, 5), shape_to_idx(h, w)


def _build_coords_from_shape_indices(shape_indices: torch.Tensor) -> torch.Tensor:
    """Build `[N, 64, 5]` boundary-aware coordinates from predicted/target shape class indices `[N]`."""
    device = shape_indices.device
    N = shape_indices.shape[0]
    hs = (4 + (shape_indices // 5)).view(N, 1, 1)
    ws = (4 + (shape_indices % 5)).view(N, 1, 1)

    rs = torch.arange(MAX_GRID_DIM, device=device, dtype=torch.long).view(1, MAX_GRID_DIM, 1).expand(N, MAX_GRID_DIM, MAX_GRID_DIM)
    cs = torch.arange(MAX_GRID_DIM, device=device, dtype=torch.long).view(1, 1, MAX_GRID_DIM).expand(N, MAX_GRID_DIM, MAX_GRID_DIM)
    act = (rs < hs) & (cs < ws)

    coord = torch.zeros((N, MAX_GRID_DIM, MAX_GRID_DIM, 5), dtype=torch.long, device=device)
    coord[:, :, :, 0] = rs + 1
    coord[:, :, :, 1] = cs + 1
    coord[:, :, :, 2] = torch.where(act, hs - rs, torch.zeros_like(rs))
    coord[:, :, :, 3] = torch.where(act, ws - cs, torch.zeros_like(cs))
    coord[:, :, :, 4] = act.long()
    return coord.view(N, CANVAS_CELLS, 5)


def encode_episode(
    demos: Sequence[GridPair],
    query_inputs: Sequence[np.ndarray],
    query_outputs: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """Encode `M` demonstration pairs and `Q >= 1` test queries into 2D canvas tensors."""
    if len(demos) == 0:
        raise ValueError("encode_episode requires at least 1 demonstration pair")
    if len(query_inputs) == 0:
        raise ValueError("encode_episode requires at least 1 query input")

    M = len(demos)
    Q = len(query_inputs)

    d_in_tok = np.full((M, CANVAS_CELLS), OUTSIDE_TOKEN, dtype=np.int64)
    d_in_coord = np.zeros((M, CANVAS_CELLS, 5), dtype=np.int64)
    d_in_shape = np.zeros(M, dtype=np.int64)

    d_out_tok = np.full((M, CANVAS_CELLS), OUTSIDE_TOKEN, dtype=np.int64)
    d_out_coord = np.zeros((M, CANVAS_CELLS, 5), dtype=np.int64)
    d_out_shape = np.zeros(M, dtype=np.int64)

    for m_idx, pair in enumerate(demos):
        if pair.out is None:
            raise ValueError(f"Demo pair {m_idx} missing output grid")
        t1, c1, s1 = _pack_grid_2d(pair.inp)
        t2, c2, s2 = _pack_grid_2d(pair.out)
        d_in_tok[m_idx], d_in_coord[m_idx], d_in_shape[m_idx] = t1, c1, s1
        d_out_tok[m_idx], d_out_coord[m_idx], d_out_shape[m_idx] = t2, c2, s2

    q_in_tok = np.full((Q, CANVAS_CELLS), OUTSIDE_TOKEN, dtype=np.int64)
    q_in_coord = np.zeros((Q, CANVAS_CELLS, 5), dtype=np.int64)
    q_in_shape = np.zeros(Q, dtype=np.int64)
    target_shapes = np.full(Q, -1, dtype=np.int64)
    target_canvases = np.full((Q, MAX_GRID_DIM, MAX_GRID_DIM), -100, dtype=np.int64)

    for q_idx, q_inp in enumerate(query_inputs):
        qt, qc, qs = _pack_grid_2d(q_inp)
        q_in_tok[q_idx], q_in_coord[q_idx], q_in_shape[q_idx] = qt, qc, qs
        if query_outputs is not None and q_idx < len(query_outputs) and query_outputs[q_idx] is not None:
            q_out = query_outputs[q_idx]
            assert q_out is not None
            oh, ow = q_out.shape
            target_shapes[q_idx] = shape_to_idx(oh, ow)
            target_canvases[q_idx, :oh, :ow] = q_out

    flat_summary = np.concatenate([d_in_tok.reshape(-1), d_out_tok.reshape(-1), q_in_tok.reshape(-1)], axis=0)
    return {
        "input_ids": flat_summary,
        "demo_in_tok": d_in_tok,
        "demo_in_coord": d_in_coord,
        "demo_in_shape": d_in_shape,
        "demo_out_tok": d_out_tok,
        "demo_out_coord": d_out_coord,
        "demo_out_shape": d_out_shape,
        "query_in_tok": q_in_tok,
        "query_in_coord": q_in_coord,
        "query_in_shape": q_in_shape,
        "target_shapes": target_shapes,
        "target_canvases": target_canvases,
    }


def collate_episodes(
    episodes: Sequence[Dict[str, np.ndarray]],
    *,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Collate variable-`M`, variable-`Q` episodes with strict demo & query mask isolation."""
    B = len(episodes)
    max_m = max(int(ep["demo_in_tok"].shape[0]) for ep in episodes)
    max_q = max(int(ep["query_in_tok"].shape[0]) for ep in episodes)
    max_flat = max(int(ep["input_ids"].shape[0]) for ep in episodes)

    input_ids = np.full((B, max_flat), OUTSIDE_TOKEN, dtype=np.int64)
    d_in_tok = np.full((B, max_m, CANVAS_CELLS), OUTSIDE_TOKEN, dtype=np.int64)
    d_in_coord = np.zeros((B, max_m, CANVAS_CELLS, 5), dtype=np.int64)
    d_in_shape = np.zeros((B, max_m), dtype=np.int64)

    d_out_tok = np.full((B, max_m, CANVAS_CELLS), OUTSIDE_TOKEN, dtype=np.int64)
    d_out_coord = np.zeros((B, max_m, CANVAS_CELLS, 5), dtype=np.int64)
    d_out_shape = np.zeros((B, max_m), dtype=np.int64)
    demo_valid = np.zeros((B, max_m), dtype=bool)

    q_in_tok = np.full((B, max_q, CANVAS_CELLS), OUTSIDE_TOKEN, dtype=np.int64)
    q_in_coord = np.zeros((B, max_q, CANVAS_CELLS, 5), dtype=np.int64)
    q_in_shape = np.zeros((B, max_q), dtype=np.int64)
    query_valid = np.zeros((B, max_q), dtype=bool)

    target_shapes = np.full((B, max_q), -1, dtype=np.int64)
    target_canvases = np.full((B, max_q, MAX_GRID_DIM, MAX_GRID_DIM), -100, dtype=np.int64)

    for b, ep in enumerate(episodes):
        L = int(ep["input_ids"].shape[0])
        M = int(ep["demo_in_tok"].shape[0])
        Q = int(ep["query_in_tok"].shape[0])

        input_ids[b, :L] = ep["input_ids"]
        d_in_tok[b, :M] = ep["demo_in_tok"]
        d_in_coord[b, :M] = ep["demo_in_coord"]
        d_in_shape[b, :M] = ep["demo_in_shape"]

        d_out_tok[b, :M] = ep["demo_out_tok"]
        d_out_coord[b, :M] = ep["demo_out_coord"]
        d_out_shape[b, :M] = ep["demo_out_shape"]
        demo_valid[b, :M] = True

        q_in_tok[b, :Q] = ep["query_in_tok"]
        q_in_coord[b, :Q] = ep["query_in_coord"]
        q_in_shape[b, :Q] = ep["query_in_shape"]
        query_valid[b, :Q] = True

        target_shapes[b, :Q] = ep["target_shapes"]
        target_canvases[b, :Q] = ep["target_canvases"]

    out = {
        "input_ids": torch.from_numpy(input_ids),
        "demo_in_tok": torch.from_numpy(d_in_tok),
        "demo_in_coord": torch.from_numpy(d_in_coord),
        "demo_in_shape": torch.from_numpy(d_in_shape),
        "demo_out_tok": torch.from_numpy(d_out_tok),
        "demo_out_coord": torch.from_numpy(d_out_coord),
        "demo_out_shape": torch.from_numpy(d_out_shape),
        "demo_valid": torch.from_numpy(demo_valid),
        "query_in_tok": torch.from_numpy(q_in_tok),
        "query_in_coord": torch.from_numpy(q_in_coord),
        "query_in_shape": torch.from_numpy(q_in_shape),
        "query_valid": torch.from_numpy(query_valid),
        "target_shapes": torch.from_numpy(target_shapes),
        "target_canvases": torch.from_numpy(target_canvases),
    }
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


class TaskLoRAAdapter(nn.Module):
    """Functional low-rank fast-weight adapter (shared or per-fold batched).

    Adapts demo value projection, looped 2D self-attention projections, and output heads
    while keeping all base `LoopedGridModel` weights strictly frozen.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int = 1,
        *,
        rank: int = 6,
        scale: float = 0.6,
        num_folds: int = 0,
        seed: int = 0,
    ):
        super().__init__()
        _ = n_layers
        self.d_model = d_model
        self.rank = rank
        self.scale = scale / max(1, rank) ** 0.5
        self.num_folds = int(num_folds)

        g = torch.Generator(device="cpu").manual_seed(int(seed))
        std = d_model ** -0.5
        lead = (self.num_folds,) if self.num_folds > 0 else ()
        d_pv_in = d_model + CELL_VOCAB_SIZE

        self.pv_A = nn.Parameter(torch.randn(*lead, rank, d_pv_in, generator=g) * (d_pv_in ** -0.5))
        self.pv_B = nn.Parameter(torch.zeros(*lead, d_model, rank))
        self.qkv_A = nn.Parameter(torch.randn(*lead, rank, d_model, generator=g) * std)
        self.qkv_B = nn.Parameter(torch.zeros(*lead, 3 * d_model, rank))
        self.proj_A = nn.Parameter(torch.randn(*lead, rank, d_model, generator=g) * std)
        self.proj_B = nn.Parameter(torch.zeros(*lead, d_model, rank))
        self.cell_A = nn.Parameter(torch.randn(*lead, rank, d_model, generator=g) * std)
        self.cell_B = nn.Parameter(torch.zeros(*lead, NUM_COLORS, rank))
        self.shape_A = nn.Parameter(torch.randn(*lead, rank, d_model, generator=g) * std)
        self.shape_B = nn.Parameter(torch.zeros(*lead, NUM_SHAPES, rank))

    def _apply_low_rank(
        self,
        x: torch.Tensor,
        A: torch.Tensor,
        B_mat: torch.Tensor,
        batch_fold_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.num_folds == 0:
            return F.linear(F.linear(x, A.to(x.dtype)), B_mat.to(x.dtype)) * self.scale
        N = x.shape[0]
        if batch_fold_ids is None:
            fold_idx = torch.arange(N, device=x.device) % self.num_folds
        else:
            fold_idx = batch_fold_ids % self.num_folds
        Af = A[fold_idx].to(x.dtype)
        Bf = B_mat[fold_idx].to(x.dtype)
        orig_shape = x.shape
        x_flat = x.reshape(N, -1, orig_shape[-1])
        h = torch.bmm(x_flat, Af.transpose(1, 2))
        out = torch.bmm(h, Bf.transpose(1, 2)) * self.scale
        return out.reshape(*orig_shape[:-1], Bf.shape[1])

    def delta_pair_v(self, x: torch.Tensor, fold_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._apply_low_rank(x, self.pv_A, self.pv_B, fold_ids)

    def delta_qkv(self, x: torch.Tensor, fold_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._apply_low_rank(x, self.qkv_A, self.qkv_B, fold_ids)

    def delta_proj(self, x: torch.Tensor, fold_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._apply_low_rank(x, self.proj_A, self.proj_B, fold_ids)

    def delta_cell_head(self, x: torch.Tensor, fold_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._apply_low_rank(x, self.cell_A, self.cell_B, fold_ids)

    def delta_shape_head(self, x: torch.Tensor, fold_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._apply_low_rank(x, self.shape_A, self.shape_B, fold_ids)

    def effective_delta_l2_sq(self) -> torch.Tensor:
        pairs = [
            (self.pv_B, self.pv_A),
            (self.qkv_B, self.qkv_A),
            (self.proj_B, self.proj_A),
            (self.cell_B, self.cell_A),
            (self.shape_B, self.shape_A),
        ]
        if self.num_folds == 0:
            return sum((Bm @ Am).square().sum() for Bm, Am in pairs) * (self.scale ** 2)
        terms = [torch.bmm(Bm, Am).square().sum(dim=(1, 2)) for Bm, Am in pairs]
        return torch.stack(terms, dim=0).sum(dim=0) * (self.scale ** 2)


class RelSelfAttention2D(nn.Module):
    """2D Swin-style relative-position self-attention over the `8 x 8` (`64`-cell) grid."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Embedding((2 * MAX_GRID_DIM - 1) ** 2, n_heads)
        self.register_buffer("rel_idx", REL_2D_INDEX, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        *,
        adapter: Optional[TaskLoRAAdapter] = None,
        fold_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N, S, D = x.shape
        qkv_out = self.qkv(x)
        if adapter is not None:
            qkv_out = qkv_out + adapter.delta_qkv(x, fold_ids)
        q, k, v = qkv_out.view(N, S, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        bias = self.rel_bias(self.rel_idx).permute(2, 0, 1).unsqueeze(0).to(x.dtype)  # [1, Hh, 64, 64]
        if active_mask is not None:
            bias = bias.expand(N, -1, -1, -1).masked_fill(active_mask[:, None, None, :] == 0, -1e4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        flat = out.transpose(1, 2).contiguous().view(N, S, D)
        proj_out = self.proj(flat)
        if adapter is not None:
            proj_out = proj_out + adapter.delta_proj(flat, fold_ids)
        return proj_out


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u).to(x.dtype)


class Encoder2DBlock(nn.Module):
    def __init__(self, cfg: LoopedGridConfig):
        super().__init__()
        self.ln_1 = RMSNorm(cfg.d_model)
        self.attn = RelSelfAttention2D(cfg.d_model, cfg.n_heads)
        self.ln_2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), active_mask=active_mask)
        x = x + self.ffn(self.ln_2(x))
        return x


class PreLNHC4Mixer(nn.Module):
    """4-lane residual highway mixer (`H`) for Pre-LN looped sublayers."""

    def __init__(self, d_model: int, n_streams: int = 4):
        super().__init__()
        self.n_streams = n_streams
        std = d_model ** -0.5
        self.W_a = nn.Parameter(torch.randn(n_streams, d_model) * std)
        self.W_b = nn.Parameter(torch.randn(n_streams, d_model) * std)
        self.W_m = nn.Parameter(torch.randn(n_streams, d_model) * std)
        self.a_bias = nn.Parameter(torch.zeros(n_streams))
        self.b_bias = nn.Parameter(torch.zeros(n_streams))
        self.M_bias = nn.Parameter(torch.zeros(n_streams, n_streams))
        self.s_a = nn.Parameter(torch.zeros(1))
        self.s_b = nn.Parameter(torch.zeros(1))
        self.s_m = nn.Parameter(torch.zeros(1))
        e0 = torch.zeros(n_streams)
        e0[0] = 1.0
        self.register_buffer("e0", e0, persistent=False)
        self.register_buffer("I_n", torch.eye(n_streams), persistent=False)

    def read(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Hn = rms_norm(H)
        a_dyn = torch.tanh((Hn * self.W_a.to(H.dtype)).sum(dim=-1))
        a = (self.e0 + self.a_bias).to(H.dtype) + (0.01 + self.s_a.to(H.dtype)) * a_dyn
        x_in = (a.unsqueeze(-1) * H).sum(dim=-2)
        return x_in, Hn

    def write(self, H: torch.Tensor, Hn: torch.Tensor, x_in: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        xn = rms_norm(x_in)
        b_dyn = torch.tanh(F.linear(xn, self.W_b.to(H.dtype)))
        b = (self.e0 + self.b_bias).to(H.dtype) + (0.01 + self.s_b.to(H.dtype)) * b_dyn
        m_dyn = torch.tanh(F.linear(Hn, self.W_m.to(H.dtype)))
        M = (self.I_n + self.M_bias).to(H.dtype) + (0.01 + self.s_m.to(H.dtype)) * m_dyn
        H_mix = torch.matmul(M, H)
        return H_mix + b.unsqueeze(-1) * u.unsqueeze(-2)


class GatedDeltaSublayerCell(nn.Module):
    """Per-cell fp32 Gated-Delta fast-weight state `S in R^{dk x D}` along the loop axis."""

    def __init__(
        self,
        d_model: int,
        dk: int = 6,
        alpha_init: float = 0.90,
        beta_init: float = 0.55,
        blend_init: float = 0.25,
    ):
        super().__init__()
        self.D = d_model
        self.dk = dk
        std = d_model ** -0.5
        self.W_k = nn.Parameter(torch.randn(dk, d_model) * std)
        self.W_q = nn.Parameter(self.W_k.detach().clone())
        self.W_a = nn.Parameter(torch.zeros(dk, d_model))
        self.alpha_bias = nn.Parameter(torch.logit(torch.full((dk,), alpha_init)))
        self.w_b = nn.Parameter(torch.zeros(1, d_model))
        self.beta_bias = nn.Parameter(torch.logit(torch.tensor([beta_init])))
        self.w_g = nn.Parameter(torch.zeros(1, d_model))
        self.g_bias = nn.Parameter(torch.logit(torch.tensor([blend_init])))

    def init_state(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*x.shape[:-1], self.dk, self.D, device=x.device, dtype=torch.float32)

    def forward(self, v: torch.Tensor, S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=v.device.type, enabled=False):
            S_f = S.float()
            vf = v.float()
            vn = rms_norm(vf, 1e-6).float()
            w_all = torch.cat(
                (self.W_k.float(), self.W_q.float(), self.W_a.float(), self.w_b.float(), self.w_g.float()),
                dim=0,
            )
            proj = F.linear(vn, w_all)
            k = F.normalize(proj[..., : self.dk], p=2, dim=-1, eps=1e-6)
            q = F.normalize(proj[..., self.dk : 2 * self.dk], p=2, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(proj[..., 2 * self.dk : 3 * self.dk] + self.alpha_bias.float())
            beta = torch.sigmoid(proj[..., 3 * self.dk : 3 * self.dk + 1] + self.beta_bias.float())
            g = torch.sigmoid(proj[..., 3 * self.dk + 1 : 3 * self.dk + 2] + self.g_bias.float())
            pred = ((k * alpha).unsqueeze(-1) * S_f).sum(dim=-2)
            o_base = ((q * alpha).unsqueeze(-1) * S_f).sum(dim=-2)
            err = vf - pred
            S_new = alpha.unsqueeze(-1) * S_f + (beta * k).unsqueeze(-1) * err.unsqueeze(-2)
            qk = (q * k).sum(dim=-1, keepdim=True)
            o = o_base + (beta * qk) * err
            out = (1.0 - g) * vf + g * o
        return out.to(v.dtype), S_new


class LoopedGridModel(nn.Module):
    def __init__(self, cfg: Optional[LoopedGridConfig] = None):
        super().__init__()
        self.cfg = cfg or LoopedGridConfig()
        c = self.cfg
        torch.manual_seed(c.seed)

        D, Hh, Drel = c.d_model, c.n_heads, c.d_rel
        self.tok_emb = nn.Embedding(CELL_VOCAB_SIZE, D)
        self.coord_embs = nn.ModuleList([nn.Embedding(MAX_GRID_DIM + 2, D) for _ in range(4)])
        self.act_emb = nn.Embedding(2, D)
        self.coord_mlp = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))

        # 4x4 = 16 pairwise relative boundary-coordinate differences in [-9..+9] -> 0..18
        self.rel_table = nn.Parameter(torch.randn(16, 19, Drel) * 0.15)
        self.rel_out_b = nn.Parameter(torch.randn(4, MAX_GRID_DIM + 2, Drel) * 0.15)
        self.rel_mlp = nn.Sequential(nn.Linear(Drel, Drel), nn.SiLU(), nn.Linear(Drel, Drel))

        # Shape induction module
        self.shape_emb = nn.Embedding(NUM_SHAPES, D)
        self.shape_q = nn.Linear(D, D)
        self.shape_k = nn.Linear(D, D)
        self.shape_v = nn.Linear(2 * D, D)
        self.shape_fc1 = nn.Linear(2 * D, D)
        self.shape_head = nn.Linear(D, NUM_SHAPES, bias=False)

        # Prelude 2D spatial encoder blocks
        self.enc_blocks = nn.ModuleList([Encoder2DBlock(c) for _ in range(c.n_enc_layers)])

        # Demo correspondence & transport projections
        self.match_q = nn.Linear(D, Hh * 16, bias=False)
        self.match_k = nn.Linear(D, Hh * 16, bias=False)
        self.rule_proj = nn.Sequential(nn.Linear(Hh * Drel, D), nn.SiLU(), nn.Linear(D, Hh * Drel))
        self.global_rule_mlp = nn.Sequential(nn.Linear(2 * D + Hh * Drel, D), nn.SiLU(), nn.Linear(D, D))

        self.transport_proj = nn.Linear(Hh * (D + CELL_VOCAB_SIZE), D)
        self.pair_k = nn.Linear(D, D)
        self.pair_v = nn.Linear(D + CELL_VOCAB_SIZE, D)
        self.query_q = nn.Linear(D, D)

        # Looped H+S 2D core (4-lane HC4 + Dual fp32 Gated-Delta S)
        self.loop_ln1 = RMSNorm(D)
        self.loop_attn = RelSelfAttention2D(D, Hh)
        self.loop_ln2 = RMSNorm(D)
        self.loop_cross_q = nn.Linear(2 * D, D)
        self.loop_ffn = SwiGLUFFN(D, c.d_ff)

        self.hc_attn = PreLNHC4Mixer(D, c.hc_streams)
        self.hc_ffn = PreLNHC4Mixer(D, c.hc_streams)
        self.gd_attn = GatedDeltaSublayerCell(D, c.gd_slots, beta_init=c.beta_init)
        self.gd_ffn = GatedDeltaSublayerCell(D, c.gd_slots, beta_init=c.beta_init)
        self.loop_input_scale = nn.Parameter(torch.tensor(0.25))
        self.hc_out_bias = nn.Parameter(torch.zeros(c.hc_streams))
        e0 = torch.zeros(c.hc_streams)
        e0[0] = 1.0
        self.register_buffer("hc_e0", e0, persistent=False)

        self.out_norm = RMSNorm(D)
        self.cell_head = nn.Linear(D, NUM_COLORS, bias=False)

    def _coord_features(self, c5: torch.Tensor) -> torch.Tensor:
        s = (
            self.coord_embs[0](c5[..., 0].clamp(0, MAX_GRID_DIM + 1))
            + self.coord_embs[1](c5[..., 1].clamp(0, MAX_GRID_DIM + 1))
            + self.coord_embs[2](c5[..., 2].clamp(0, MAX_GRID_DIM + 1))
            + self.coord_embs[3](c5[..., 3].clamp(0, MAX_GRID_DIM + 1))
        )
        return self.coord_mlp(s)

    def _pair_rel_table(self, c_out: torch.Tensor, c_in: torch.Tensor) -> torch.Tensor:
        co = c_out[..., :4].clamp(0, MAX_GRID_DIM + 1)
        ci = c_in[..., :4].clamp(0, MAX_GRID_DIM + 1)
        diffs = (co[:, :, None, :, None] - ci[:, None, :, None, :] + 9).clamp(0, 18).reshape(-1, CANVAS_CELLS, CANVAS_CELLS, 16)
        acc = F.embedding(diffs[..., 0], self.rel_table[0])
        for idx in range(1, 16):
            acc = acc + F.embedding(diffs[..., idx], self.rel_table[idx])
        b_acc = F.embedding(co[..., 0], self.rel_out_b[0])
        for i in range(1, 4):
            b_acc = b_acc + F.embedding(co[..., i], self.rel_out_b[i])
        return self.rel_mlp(acc + b_acc[:, :, None, :])

    def _encode_grids(self, tok: torch.Tensor, c5: torch.Tensor) -> torch.Tensor:
        act = c5[..., 4]
        x = self.tok_emb(tok) + self.act_emb(act) + self._coord_features(c5)
        for blk in self.enc_blocks:
            x = blk(x, active_mask=act)
        return x

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        num_loops: Optional[int] = None,
        adapter: Optional[TaskLoRAAdapter] = None,
        return_all_exits: bool = False,
        return_delta_s: bool = False,
    ) -> Dict[str, torch.Tensor]:
        c = self.cfg
        K = c.loop_iterations if num_loops is None else int(num_loops)
        D, Hh, Drel = c.d_model, c.n_heads, c.d_rel

        d_in_tok = batch["demo_in_tok"]       # [B, M, 64]
        d_in_c = batch["demo_in_coord"]       # [B, M, 64, 5]
        d_in_s = batch["demo_in_shape"]       # [B, M]
        d_out_tok = batch["demo_out_tok"]     # [B, M, 64]
        d_out_c = batch["demo_out_coord"]     # [B, M, 64, 5]
        d_out_s = batch["demo_out_shape"]     # [B, M]
        demo_valid = batch["demo_valid"]      # [B, M]

        q_in_tok = batch["query_in_tok"]      # [B, Q, 64]
        q_in_c = batch["query_in_coord"]      # [B, Q, 64, 5]
        q_in_s = batch["query_in_shape"]      # [B, Q]
        target_shapes = batch.get("target_shapes")
        target_canvases = batch.get("target_canvases")

        B, M, _ = d_in_tok.shape
        Q = q_in_tok.shape[1]
        b_fold_ids = torch.arange(B, device=d_in_tok.device)
        bq_fold_ids = b_fold_ids.unsqueeze(1).expand(B, Q).reshape(B * Q)
        bm_fold_ids = b_fold_ids.unsqueeze(1).expand(B, M).reshape(B * M)

        # 1) Per-query isolated shape induction: [B, Q, 25]
        se_din = self.shape_emb(d_in_s)    # [B, M, D]
        se_dout = self.shape_emb(d_out_s)  # [B, M, D]
        se_qin = self.shape_emb(q_in_s)    # [B, Q, D]

        s_scores = torch.matmul(self.shape_q(se_qin), self.shape_k(se_din).transpose(-1, -2)) / (D ** 0.5)
        s_scores = s_scores.masked_fill(~demo_valid.unsqueeze(1), -1e4)
        s_att = torch.softmax(s_scores, dim=-1)  # [B, Q, M]
        s_ctx = torch.matmul(s_att, self.shape_v(torch.cat([se_din, se_dout], dim=-1)))  # [B, Q, D]
        s_hid = F.silu(self.shape_fc1(torch.cat([se_qin, s_ctx], dim=-1)))
        shape_logits = self.shape_head(s_hid)
        if adapter is not None:
            shape_logits = shape_logits + adapter.delta_shape_head(
                s_hid.reshape(B * Q, D), bq_fold_ids
            ).view(B, Q, NUM_SHAPES)

        if self.training and target_shapes is not None and bool((target_shapes >= 0).all()):
            s_for_coord = target_shapes.reshape(B * Q)
        else:
            s_for_coord = shape_logits.detach().argmax(dim=-1).reshape(B * Q)
        q_out_c = _build_coords_from_shape_indices(s_for_coord)  # [B*Q, 64, 5]

        # 2) Encode 2D grids via Swin-Relative spatial self-attention
        f_din = self._encode_grids(d_in_tok.view(B * M, CANVAS_CELLS), d_in_c.view(B * M, CANVAS_CELLS, 5)).view(B, M, CANVAS_CELLS, D)
        f_dout = self._encode_grids(d_out_tok.view(B * M, CANVAS_CELLS), d_out_c.view(B * M, CANVAS_CELLS, 5)).view(B, M, CANVAS_CELLS, D)
        f_qin = self._encode_grids(q_in_tok.view(B * Q, CANVAS_CELLS), q_in_c.view(B * Q, CANVAS_CELLS, 5))  # [B*Q, 64, D]

        # 3) Induce size-invariant geometric transport z_rule strictly from valid demos
        rel_demo = self._pair_rel_table(
            d_out_c.view(B * M, CANVAS_CELLS, 5), d_in_c.view(B * M, CANVAS_CELLS, 5)
        ).view(B, M, CANVAS_CELLS, CANVAS_CELLS, Drel)

        act_dout = d_out_c[..., 4].float()
        act_din = d_in_c[..., 4].float()
        mq = self.match_q(f_dout).view(B, M, CANVAS_CELLS, Hh, 16).permute(0, 1, 3, 2, 4)
        mk = self.match_k(f_din).view(B, M, CANVAS_CELLS, Hh, 16).permute(0, 1, 3, 2, 4)
        m_logits = (torch.matmul(mq, mk.transpose(-1, -2)) / 4.0).masked_fill(act_din[:, :, None, None, :] == 0, -1e4)
        m_prob = torch.softmax(m_logits, dim=-1) * act_dout[:, :, None, :, None]

        denom_cells = act_dout.sum(dim=-1, keepdim=True).clamp_min(1.0)
        z_m = torch.einsum("bmhij,bmijd->bmhd", m_prob, rel_demo) / denom_cells.unsqueeze(-1)  # [B, M, Hh, Drel]
        valid_f = demo_valid.float().view(B, M, 1, 1)
        z_mean = (z_m * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)  # [B, Hh, Drel]
        z_rule = self.rule_proj(z_mean.reshape(B, Hh * Drel)).view(B, Hh, Drel)

        # Global demo rule embedding (conditions looped cellular dynamics!)
        din_pool = (f_din * act_din.unsqueeze(-1)).sum(dim=2) / act_din.sum(dim=2, keepdim=True).clamp_min(1.0)
        dout_pool = (f_dout * act_dout.unsqueeze(-1)).sum(dim=2) / act_dout.sum(dim=2, keepdim=True).clamp_min(1.0)
        d_valid_2d = demo_valid.float().unsqueeze(-1)
        g_in = (din_pool * d_valid_2d).sum(dim=1) / d_valid_2d.sum(dim=1).clamp_min(1.0)
        g_out = (dout_pool * d_valid_2d).sum(dim=1) / d_valid_2d.sum(dim=1).clamp_min(1.0)
        g_rule = self.global_rule_mlp(torch.cat([g_in, g_out, z_mean.reshape(B, Hh * Drel)], dim=-1))  # [B, D]
        g_rule_bq = g_rule.unsqueeze(1).expand(B, Q, D).reshape(B * Q, 1, D)

        # 4) Transport demo inputs & each isolated query input onto output canvas frame
        demo_tr_logits = torch.einsum("bhd,bmijd->bmhij", z_rule, rel_demo).masked_fill(act_din[:, :, None, None, :] == 0, -1e4)
        A_demo = torch.softmax(demo_tr_logits, dim=-1)  # [B, M, Hh, 64, 64]

        rel_q = self._pair_rel_table(q_out_c, q_in_c.view(B * Q, CANVAS_CELLS, 5))  # [B*Q, 64, 64, Drel]
        z_rule_bq = z_rule.unsqueeze(1).expand(B, Q, Hh, Drel).reshape(B * Q, Hh, Drel)
        act_qin_bq = q_in_c.view(B * Q, CANVAS_CELLS, 5)[..., 4].float()
        q_tr_logits = torch.einsum("nhd,nijd->nhij", z_rule_bq, rel_q).masked_fill(act_qin_bq[:, None, None, :] == 0, -1e4)
        A_q = torch.softmax(q_tr_logits, dim=-1)  # [B*Q, Hh, 64, 64]

        in_aug_d = torch.cat([f_din, F.one_hot(d_in_tok, CELL_VOCAB_SIZE).float()], dim=-1)
        in_aug_q = torch.cat([f_qin, F.one_hot(q_in_tok.view(B * Q, CANVAS_CELLS), CELL_VOCAB_SIZE).float()], dim=-1)

        tr_d = self.transport_proj(
            torch.matmul(A_demo, in_aug_d.unsqueeze(2))
            .permute(0, 1, 3, 2, 4)
            .reshape(B, M, CANVAS_CELLS, Hh * (D + CELL_VOCAB_SIZE))
        )
        tr_q = self.transport_proj(
            torch.matmul(A_q, in_aug_q.unsqueeze(1))
            .permute(0, 2, 1, 3)
            .reshape(B * Q, CANVAS_CELLS, Hh * (D + CELL_VOCAB_SIZE))
        )

        c_sig_d = self._coord_features(d_out_c)
        c_sig_q = self._coord_features(q_out_c)

        pk_base = self.pair_k(tr_d + c_sig_d).view(B, M * CANVAS_CELLS, D) * 2.0
        pv_in = torch.cat([f_dout, F.one_hot(d_out_tok, CELL_VOCAB_SIZE).float()], dim=-1)  # [B, M, 64, D+11]
        pv_base = self.pair_v(pv_in)
        if adapter is not None:
            pv_base = pv_base + adapter.delta_pair_v(
                pv_in.view(B * M, CANVAS_CELLS, D + CELL_VOCAB_SIZE), bm_fold_ids
            ).view(B, M, CANVAS_CELLS, D)
        pv_base = pv_base.view(B, M * CANVAS_CELLS, D)

        pair_valid = (d_out_c[..., 4] == 1) & demo_valid.unsqueeze(-1)  # [B, M, 64]
        pair_valid_bq = pair_valid.view(B, 1, 1, 1, M * CANVAS_CELLS).expand(B, Q, 1, 1, M * CANVAS_CELLS).reshape(B * Q, 1, 1, M * CANVAS_CELLS)
        pk_bq = pk_base.unsqueeze(1).expand(B, Q, M * CANVAS_CELLS, D).reshape(B * Q, 1, M * CANVAS_CELLS, D)
        pv_bq = pv_base.unsqueeze(1).expand(B, Q, M * CANVAS_CELLS, D).reshape(B * Q, 1, M * CANVAS_CELLS, D)

        qq_init = self.query_q(tr_q + c_sig_q).unsqueeze(1)  # [B*Q, 1, 64, D]
        ctx_init = F.scaled_dot_product_attention(qq_init, pk_bq, pv_bq, attn_mask=pair_valid_bq).squeeze(1)
        prelude = ctx_init + tr_q + c_sig_q + g_rule_bq
        inj = rms_norm(prelude)

        # 5) Looped H+S (4-lane HC4 + Dual fp32 Gated-Delta S) iterative canvas refinement
        H = prelude.unsqueeze(-2).expand(B * Q, CANVAS_CELLS, c.hc_streams, D).clone()
        S_attn = self.gd_attn.init_state(prelude)
        S_ffn = self.gd_ffn.init_state(prelude)
        w_out = (self.hc_e0 + self.hc_out_bias).to(prelude.dtype)
        act_qout = q_out_c[..., 4]  # [B*Q, 64]

        want_exits = return_all_exits or (self.training and c.loop_exit_weight > 0 and K > 1)
        exit_canvases: List[torch.Tensor] = []
        delta_s_steps: List[torch.Tensor] = []

        def _decode_canvas(x_state: torch.Tensor) -> torch.Tensor:
            normed = self.out_norm(x_state)
            logits = self.cell_head(normed)
            if adapter is not None:
                logits = logits + adapter.delta_cell_head(normed, bq_fold_ids)
            return logits.view(B, Q, MAX_GRID_DIM, MAX_GRID_DIM, NUM_COLORS)

        for k in range(K):
            if k > 0:
                H0 = H[..., 0, :] + self.loop_input_scale.to(prelude.dtype) * inj
                H = torch.cat((H0.unsqueeze(-2), H[..., 1:, :]), dim=-2)

            prev_S = (S_attn.detach().clone(), S_ffn.detach().clone()) if return_delta_s else None

            # Sublayer 1: 2D Swin-Relative Canvas Self-Attention + Gated-Delta S_attn
            x_in, Hn = self.hc_attn.read(H)
            u_attn = self.loop_attn(
                self.loop_ln1(x_in),
                active_mask=act_qout,
                adapter=adapter,
                fold_ids=bq_fold_ids,
            )
            u_attn, S_attn = self.gd_attn(u_attn, S_attn)
            H = self.hc_attn.write(H, Hn, x_in, u_attn)

            # Sublayer 2: Demo Pair Re-Query + SwiGLU FFN + Gated-Delta S_ffn
            x_in, Hn = self.hc_ffn.read(H)
            norm2 = self.loop_ln2(x_in)
            cq = self.loop_cross_q(torch.cat([norm2, tr_q], dim=-1)).unsqueeze(1)
            re_ctx = F.scaled_dot_product_attention(cq, pk_bq, pv_bq, attn_mask=pair_valid_bq).squeeze(1)
            u_ffn = self.loop_ffn(norm2 + re_ctx)
            u_ffn, S_ffn = self.gd_ffn(u_ffn, S_ffn)
            H = self.hc_ffn.write(H, Hn, x_in, u_ffn)

            x_cur = (w_out.view(1, 1, -1, 1) * H).sum(dim=-2)

            if return_delta_s and prev_S is not None:
                so_a, so_f = prev_S
                act_w = act_qout.float().view(B * Q, CANVAS_CELLS, 1, 1)
                num_sq = ((S_attn - so_a).square() * act_w).sum(dim=(1, 2, 3)) + (
                    (S_ffn - so_f).square() * act_w
                ).sum(dim=(1, 2, 3))
                den_sq = ((S_attn.square() + S_ffn.square()) * act_w).sum(dim=(1, 2, 3))
                ds = torch.sqrt(num_sq / den_sq.clamp_min(1e-12)).view(B, Q)
                delta_s_steps.append(ds)

            if want_exits and (return_all_exits or k < K - 1):
                exit_canvases.append(_decode_canvas(x_cur))

        final_canvas = exit_canvases[-1] if return_all_exits else _decode_canvas(x_cur)
        out: Dict[str, torch.Tensor] = {
            "shape_logits": shape_logits,
            "canvas_logits": final_canvas,
        }
        if return_all_exits:
            out["all_shape_logits"] = shape_logits.unsqueeze(0).expand(K, B, Q, NUM_SHAPES)
            out["all_canvas_logits"] = torch.stack(exit_canvases, dim=0)
        if return_delta_s and delta_s_steps:
            out["delta_s"] = torch.stack(delta_s_steps, dim=0)

        if target_shapes is not None and target_canvases is not None and bool((target_shapes >= 0).any()):
            loss_final = compute_episode_loss(shape_logits, final_canvas, target_shapes, target_canvases)
            loss = loss_final
            if self.training and c.loop_exit_weight > 0 and K > 1:
                early_c = exit_canvases[:-1] if return_all_exits else exit_canvases
                early_loss = sum(
                    compute_episode_loss(shape_logits, ec, target_shapes, target_canvases)
                    for ec in early_c
                ) / max(1, len(early_c))
                loss = loss_final + c.loop_exit_weight * early_loss
            out["loss"] = loss
            out["loss_final"] = loss_final.detach()
        return out


def compute_episode_loss(
    shape_logits: torch.Tensor,
    canvas_logits: torch.Tensor,
    target_shapes: torch.Tensor,
    target_canvases: torch.Tensor,
) -> torch.Tensor:
    valid_q = target_shapes >= 0
    s_loss = F.cross_entropy(shape_logits[valid_q], target_shapes[valid_q])
    c_loss = F.cross_entropy(
        canvas_logits.reshape(-1, NUM_COLORS),
        target_canvases.reshape(-1),
        ignore_index=-100,
    )
    return s_loss + c_loss


def load_pretrained_model(
    checkpoint_path: str,
    *,
    device: Optional[torch.device] = None,
) -> LoopedGridModel:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = LoopedGridConfig(**payload["config"])
    model = LoopedGridModel(cfg)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
