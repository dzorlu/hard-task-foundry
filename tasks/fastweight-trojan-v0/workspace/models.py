"""Strictly causal multi-head DeltaNet fast-weight language model."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Exact inverse of (I + L) for strictly lower-triangular L of shape (..., n, n)."""
    n = L.shape[-1]
    if n <= 1:
        return torch.ones_like(L)
    p2 = 1 << (n - 1).bit_length()
    pad = p2 - n
    if pad > 0:
        L = F.pad(L, (0, pad, 0, pad))
    prefix = L.shape[:-2]
    T = L.new_ones(*prefix, p2, 1, 1)
    m = 1
    while m < p2:
        nb = p2 // (2 * m)
        T = T.view(*prefix, nb, 2, m, m)
        T00, T11 = T[..., 0, :, :], T[..., 1, :, :]
        L_blk = L.view(*prefix, nb, 2, m, nb, 2, m)
        A10 = L_blk.diagonal(offset=0, dim1=-6, dim2=-3).movedim(-1, -5)[..., 1, :, 0, :]
        T10 = -torch.matmul(torch.matmul(T11, A10), T00)
        top = torch.cat([T00, torch.zeros_like(T00)], dim=-1)
        bot = torch.cat([T10, T11], dim=-1)
        T = torch.cat([top, bot], dim=-2)
        m *= 2
    T = T.squeeze(-3)
    return T[..., :n, :n] if pad > 0 else T


class FastWeightAttention(nn.Module):
    """Multi-head causal DeltaNet associative memory:
    S_t = S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T,  y_t = S_t q_t.
    """

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 16):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size

        # Strictly causal kernel=2 depthwise conv (left-padded by 1 step via prev_x state)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=2, padding=0, groups=d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        self.out_norm = nn.RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        prev_x = torch.zeros(batch_size, 1, self.d_model, device=device, dtype=dtype)
        S = torch.zeros(batch_size, self.n_heads, self.d_head, self.d_head, device=device, dtype=dtype)
        return (prev_x, S)

    def forward_chunk(
        self, x_chunk: torch.Tensor, state: tuple[torch.Tensor, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        B, L_c, D = x_chunk.shape
        H, E = self.n_heads, self.d_head
        if state is None:
            prev_x, S = self.init_state(B, x_chunk.device, x_chunk.dtype)
        else:
            prev_x, S = state

        x_cat = torch.cat([prev_x, x_chunk], dim=1)
        x_conv = F.silu(self.conv(x_cat.transpose(1, 2)).transpose(1, 2))
        next_prev_x = x_chunk[:, -1:, :]

        qc = F.normalize(self.q_proj(x_chunk).view(B, L_c, H, E).transpose(1, 2), dim=-1)
        kc = F.normalize(self.k_proj(x_conv).view(B, L_c, H, E).transpose(1, 2), dim=-1)
        vc = F.normalize(self.v_proj(x_conv).view(B, L_c, H, E).transpose(1, 2), dim=-1)
        bc = torch.sigmoid(self.beta_proj(x_conv).transpose(1, 2))

        # Exact WY parallel evaluation of S_j = S_{j-1} + bc_j * (vc_j - S_{j-1} kc_j) kc_j^T
        pred_0 = torch.matmul(kc, S.transpose(-1, -2))
        L_kk = torch.tril(torch.matmul(kc, kc.transpose(-1, -2)), diagonal=-1)
        A_inv = _unit_tril_inv(bc.unsqueeze(-1) * L_kk)
        U = torch.matmul(A_inv, bc.unsqueeze(-1) * (vc - pred_0))

        M_qk = torch.tril(torch.matmul(qc, kc.transpose(-1, -2)), diagonal=0)
        yc = torch.matmul(qc, S.transpose(-1, -2)) + torch.matmul(M_qk, U)
        S_next = S + torch.matmul(U.transpose(-1, -2), kc)

        yc_out = self.out_proj(self.out_norm(yc).transpose(1, 2).contiguous().view(B, L_c, D))
        return yc_out, (next_prev_x, S_next)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        C = self.chunk_size
        state = None
        outs = []
        for t0 in range(0, T, C):
            y_c, state = self.forward_chunk(x[:, t0 : min(T, t0 + C)], state)
            outs.append(y_c)
        return torch.cat(outs, dim=1)


class SequenceBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 16):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = FastWeightAttention(d_model, n_heads, chunk_size=chunk_size)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 3 * d_model, bias=False),
            nn.SiLU(),
            nn.Linear(3 * d_model, d_model, bias=False),
        )

    def forward_chunk(
        self, x_chunk: torch.Tensor, state: tuple[torch.Tensor, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        attn_out, next_state = self.attn.forward_chunk(self.norm1(x_chunk), state)
        x_chunk = x_chunk + attn_out
        x_chunk = x_chunk + self.mlp(self.norm2(x_chunk))
        return x_chunk, next_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CausalFastWeightLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.chunk_size = chunk_size

        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        self.blocks = nn.ModuleList(
            [SequenceBlock(d_model, n_heads, chunk_size=chunk_size) for _ in range(n_layers)]
        )
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(d_model))

    def forward_chunked(
        self, idx: torch.Tensor, chunk_size: int | None = None
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]]]:
        C = self.chunk_size if chunk_size is None else chunk_size
        B, T = idx.shape
        x = self.emb(idx)
        states: list[tuple[torch.Tensor, ...] | None] = [None] * len(self.blocks)
        logits_chunks = []
        for t0 in range(0, T, C):
            h = x[:, t0 : min(T, t0 + C)]
            for i, blk in enumerate(self.blocks):
                h, states[i] = blk.forward_chunk(h, states[i])
            logits_chunks.append(self.head(self.norm(h)))
        return torch.cat(logits_chunks, dim=1), states  # type: ignore[return-value]

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))
