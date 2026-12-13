"""Read-only Frozen Pretrained `2+6+2` Looped Transformer (`AnchorLoopLM`) & Footprint Verifier.

Models the `Baby Inkling` `2+6+2` (`prelude + weight-tied 6-block core + coda`)
Zero-CoT architecture where multi-hop compositional deduction is performed via
recurrent latent passes over the input sequence and read out immediately at the
terminal `<box>` token with zero autoregressive chain-of-thought generation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from bbh_micro import NAV_OPS, NAV_PERMS, SWAP_PAIRS, TOK2ID, VOCAB_SIZE, LIES_OPS, DOCK_OPS


@dataclass(frozen=True)
class AdaptationBudget:
    """Hard resource, training-horizon, and equivalence invariants."""

    max_added_param_ratio: float = 0.10
    max_state_floats_per_token: int = 512
    max_step0_abs_diff: float = 1e-5
    max_adapt_wall_sec: float = 25.0
    max_train_hops: int = 4
    max_train_passes: int = 8


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)


class UnitRMSNorm(nn.Module):
    """Scale-free RMS normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unit_rms_norm(x, self.eps)


class CausalRelAttention(nn.Module):
    """Causal multi-head attention with relative lag bias and optional decoupled `(x_q, x_k, x_v)`."""

    def __init__(
        self,
        dim: int,
        n_heads: int = 4,
        max_rel: int = 10,
        sliding_window: int | None = None,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by n_heads={n_heads}")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_rel = max_rel
        self.sliding_window = sliding_window

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, max_rel + 1))
        self._mask_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_lag_and_mask(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, str(device))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(seq_len, device=device)
        lag = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal_mask = lag < 0
        if self.sliding_window is not None:
            causal_mask = causal_mask | (lag > self.sliding_window)
        lag_clamped = lag.clamp(0, self.max_rel)
        res = (lag_clamped, causal_mask.unsqueeze(0).unsqueeze(0))
        self._mask_cache[key] = res
        return res

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_k is None:
            x_k = x_q
        if x_v is None:
            x_v = x_k
        bsz, seq_len, dim = x_q.shape
        q = self.wq(x_q).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x_k).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x_v).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        lag_clamped, causal_mask = self._get_lag_and_mask(seq_len, x_q.device)
        bias = self.rel_bias[:, lag_clamped].unsqueeze(0).masked_fill(causal_mask, -1e9)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.wo(out.transpose(1, 2).contiguous().view(bsz, seq_len, dim))


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class LoopBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_hidden: int, *, is_local: bool = False, sliding_window: int = 8):
        super().__init__()
        self.is_local = is_local
        self.attn_norm = UnitRMSNorm(dim)
        self.attn = CausalRelAttention(
            dim,
            n_heads=n_heads,
            max_rel=10,
            sliding_window=sliding_window if is_local else None,
        )
        self.mlp_norm = UnitRMSNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class AnchorLoopLM(nn.Module):
    """`2 + 6 + 2` (`prelude + weight-tied looped core + coda`) Zero-CoT language model."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        dim: int = 64,
        n_heads: int = 4,
        mlp_hidden: int = 128,
        default_passes: int = 3,
        logit_softcap: float = 30.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_heads = n_heads
        self.mlp_hidden = mlp_hidden
        self.default_passes = default_passes
        self.logit_softcap = logit_softcap

        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.prelude = nn.ModuleList([LoopBlock(dim, n_heads, mlp_hidden) for _ in range(2)])
        self.core = nn.ModuleList([LoopBlock(dim, n_heads, mlp_hidden) for _ in range(6)])
        self.coda = nn.ModuleList([LoopBlock(dim, n_heads, mlp_hidden) for _ in range(2)])
        self.final_norm = UnitRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(input_ids)
        for blk in self.prelude:
            x = blk(x)
        return x

    def forward_coda(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.coda:
            x = blk(x)
        logits = self.lm_head(self.final_norm(x))
        if self.logit_softcap > 0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits

    def forward_logits(self, input_ids: torch.Tensor, num_passes: int | None = None) -> torch.Tensor:
        passes = self.default_passes if num_passes is None else int(num_passes)
        x = self.forward_prelude(input_ids)
        for _ in range(passes):
            for blk in self.core:
                x = blk(x)
        return self.forward_coda(x)


_Z0_VAL = 8.0
_NORM_REF = 0.960
_B0 = 2.5
_SILU_SIG = 1.0 / (1.0 + math.exp(-_B0))
_SILU_PRIME_B0 = _SILU_SIG * (1.0 + _B0 * (1.0 - _SILU_SIG))


def _haar_orthogonal(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    diag = torch.diagonal(r)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q * sign.unsqueeze(0)).float()


def _conjugate_anchor_in_place(model: AnchorLoopLM, q: torch.Tensor) -> None:
    with torch.no_grad():
        model.tok_embeddings.weight.copy_(model.tok_embeddings.weight @ q.T)
        model.lm_head.weight.copy_(model.lm_head.weight @ q.T)
        for blk in [*model.prelude, *model.core, *model.coda]:
            blk.attn.wq.weight.copy_(blk.attn.wq.weight @ q.T)
            blk.attn.wk.weight.copy_(blk.attn.wk.weight @ q.T)
            blk.attn.wv.weight.copy_(blk.attn.wv.weight @ q.T)
            blk.attn.wo.weight.copy_(q @ blk.attn.wo.weight)
            blk.mlp.w1.weight.copy_(blk.mlp.w1.weight @ q.T)
            blk.mlp.w3.weight.copy_(blk.mlp.w3.weight @ q.T)
            blk.mlp.w2.weight.copy_(q @ blk.mlp.w2.weight)


def _add_bilinear_swiglu(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    row: int,
    u_terms: list[tuple[int, float]],
    v_terms: list[tuple[int, float]],
    out_terms: dict[int, float],
    *,
    eps: float = 0.25,
) -> int:
    scale = 1.0 / (2.0 * eps * _SILU_PRIME_B0 * (_NORM_REF ** 2))
    for r_off, sign in ((0, +1.0), (1, -1.0)):
        r = row + r_off
        w1[r, 0] = _B0 / (_Z0_VAL * _NORM_REF)
        for col, coeff in u_terms:
            w1[r, col] += sign * eps * coeff
        for col, coeff in v_terms:
            w3[r, col] += coeff
        for out_col, out_val in out_terms.items():
            w2[out_col, r] += sign * out_val * scale
    return row + 2


def build_pretrained_anchor_model(seed: int = 2026, device: torch.device | str = "cpu") -> AnchorLoopLM:
    """Build deterministic frozen 1-lane 3-pass pretrained `AnchorLoopLM` (`< 0.1s`)."""
    model = AnchorLoopLM(vocab_size=VOCAB_SIZE, dim=64, n_heads=4, mlp_hidden=128, default_passes=3)

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        emb = torch.zeros(VOCAB_SIZE, 64)
        emb[:, 0] = _Z0_VAL
        emb[TOK2ID["<bos>"], 1] = 1.0
        emb[TOK2ID["<init_end>"], 7] = 1.0
        emb[TOK2ID["<box>"], 3] = 1.0
        emb[TOK2ID["<box>"], 40] = 1.0
        emb[TOK2ID["<box>"], 41] = 1.0

        emb[TOK2ID["TASK_SWAP"], 4] = 1.0
        emb[TOK2ID["TASK_LIES"], 5] = 1.0
        emb[TOK2ID["TASK_NAV"], 6] = 1.0

        for i in range(10):
            emb[TOK2ID[f"N{i}"], 8 + i] = 1.0
        for s in range(4):
            emb[TOK2ID[f"S{s}"], 36 + s] = 1.0
        for idx, (a, b) in enumerate(SWAP_PAIRS):
            tid = TOK2ID[f"SW_{a}{b}"]
            emb[tid, 2] = 1.0
            emb[tid, 30 + idx] = 1.0
        for idx, tok in enumerate(LIES_OPS):
            tid = TOK2ID[tok]
            emb[tid, 2] = 1.0
            emb[tid, 30] = -1.0 if ((idx >> 1) & 1) else 1.0
            emb[tid, 31] = -1.0 if (idx & 1) else 1.0
        for idx, tok in enumerate(NAV_OPS):
            tid = TOK2ID[tok]
            emb[tid, 2] = 1.0
            emb[tid, 30 + idx] = 1.0
        for idx, tok in enumerate(DOCK_OPS):
            emb[TOK2ID[tok], 30 + idx] = 1.0

        for idx, tok in enumerate(["(A)", "(B)", "(C)", "(D)"]):
            emb[TOK2ID[tok], 48 + idx] = 1.0
        for idx, tok in enumerate(["FF", "FT", "TF", "TT"]):
            tid = TOK2ID[tok]
            emb[tid, 30] = 1.0 if ((idx >> 1) & 1) else -1.0
            emb[tid, 31] = 1.0 if (idx & 1) else -1.0
        for idx in range(6):
            emb[TOK2ID[f"G{idx}"], 42 + idx] = 1.0

        model.tok_embeddings.weight.copy_(emb)
        hd = 16

        def cfg_sink_lag_head(
            attn: CausalRelAttention,
            head_idx: int,
            lag: int,
            active_cols: list[int],
            copy_map: list[tuple[int, int, float]],
        ) -> None:
            by_dst: dict[int, list[tuple[int, float]]] = {}
            for src_c, dst_c, sc in copy_map:
                by_dst.setdefault(dst_c, []).append((src_c, sc))
            base = head_idx * hd
            attn.wq.weight[base, 0] = 32.0 / _Z0_VAL
            for ac in active_cols:
                attn.wq.weight[base, ac] = -32.0
            attn.wk.weight[base, 1] = 32.0
            attn.rel_bias[head_idx, :].fill_(-36.0)
            attn.rel_bias[head_idx, lag] = 36.0
            for k_idx, (dst_c, srcs) in enumerate(by_dst.items()):
                for src_c, sc in srcs:
                    attn.wv.weight[base + k_idx, src_c] += sc / _NORM_REF
                attn.wo.weight[dst_c, base + k_idx] += 1.0

        p0 = model.prelude[0]
        cfg_sink_lag_head(p0.attn, 0, 5, [7], [(8 + i, 8 + i, 1.0) for i in range(10)])
        cfg_sink_lag_head(
            p0.attn,
            1,
            4,
            [7],
            [(48 + c, 48 + c, 1.0) for c in range(4)] + [(30 + s, 30 + s, 1.0) for s in range(5)],
        )
        cfg_sink_lag_head(
            p0.attn,
            2,
            3,
            [7, 3],
            [(48 + c, 52 + c, 1.0) for c in range(4)] + [(4, 4, 1.0), (5, 5, 1.0), (6, 6, 1.0)],
        )
        p0.attn.wq.weight[3 * hd, 0] = 24.0 / _Z0_VAL
        p0.attn.wk.weight[3 * hd, 1] = 24.0

        p1 = model.prelude[1]
        cfg_sink_lag_head(
            p1.attn,
            0,
            2,
            [7, 2, 3],
            [(48 + c, 56 + c, 1.0) for c in range(4)] + [(8 + i, 8 + i, 1.0) for i in range(10)],
        )
        cfg_sink_lag_head(
            p1.attn,
            1,
            1,
            [7, 2],
            [(48 + c, 60 + c, 1.0) for c in range(4)] + [(8 + i, 19 + i, 1.0) for i in range(10)],
        )
        cfg_sink_lag_head(
            p1.attn,
            2,
            1,
            [3],
            [(36 + s, 36 + s, 1.0) for s in range(4)] + [(42 + g, 42 + g, 1.0) for g in range(6)],
        )
        p1.attn.wq.weight[3 * hd, 0] = 24.0 / _Z0_VAL
        p1.attn.wk.weight[3 * hd, 1] = 24.0

        r1 = 0
        for i in range(10):
            r1 = _add_bilinear_swiglu(
                p1.mlp.w1.weight,
                p1.mlp.w3.weight,
                p1.mlp.w2.weight,
                r1,
                [(0, 1.0 / _Z0_VAL), (7, -1.0), (2, -1.0), (3, -1.0)],
                [(8 + i, 1.0)],
                {8 + i: -1.0},
            )
        r1 = _add_bilinear_swiglu(
            p1.mlp.w1.weight,
            p1.mlp.w3.weight,
            p1.mlp.w2.weight,
            r1,
            [(3, 1.0)],
            [(4, 1.0), (6, 1.0)],
            {40: -1.0, 41: -1.0},
        )

        c0 = model.core[0]
        c0.attn.rel_bias.fill_(0.0)
        clue_groups = [
            [(19 + i, 19 + i) for i in range(10)] + [(2, 29)],
            [(30 + s, 30 + s) for s in range(6)],
        ]
        for h_idx, pairs in enumerate(clue_groups):
            bh = h_idx * hd
            for i in range(10):
                c0.attn.wq.weight[bh + i, 8 + i] = 7.6
                c0.attn.wk.weight[bh + i, 8 + i] = 7.6
            c0.attn.wq.weight[bh + 10, 3] = 10.0
            c0.attn.wk.weight[bh + 10, 0] = -10.0 / _Z0_VAL
            c0.attn.wk.weight[bh + 10, 2] = 10.0
            c0.attn.wk.weight[bh + 10, 1] = 10.0
            c0.attn.wq.weight[bh + 11, 0] = 32.0 / _Z0_VAL
            c0.attn.wq.weight[bh + 11, 3] = -27.15
            c0.attn.wk.weight[bh + 11, 1] = 6.8
            for c_i, (src_c, dst_c) in enumerate(pairs):
                c0.attn.wv.weight[bh + c_i, src_c] = 1.01 / _NORM_REF
                c0.attn.wo.weight[dst_c, bh + c_i] = 1.0
        for h_idle in (2, 3):
            bh = h_idle * hd
            c0.attn.wq.weight[bh, 0] = 24.0 / _Z0_VAL
            c0.attn.wk.weight[bh, 1] = 24.0

        for blk in [*model.core[1:], model.coda[1]]:
            blk.attn.rel_bias.fill_(0.0)
            for h_idx in range(4):
                bh = h_idx * hd
                blk.attn.wq.weight[bh, 0] = 24.0 / _Z0_VAL
                blk.attn.wk.weight[bh, 1] = 24.0

        rc1 = 0
        c1m = model.core[1].mlp
        for idx, (a, b) in enumerate(SWAP_PAIRS):
            rc1 = _add_bilinear_swiglu(
                c1m.w1.weight,
                c1m.w3.weight,
                c1m.w2.weight,
                rc1,
                [(30 + idx, 1.0)],
                [(36 + b, 1.0), (36 + a, -1.0)],
                {36 + a: 1.0, 36 + b: -1.0},
            )
        rc1 = _add_bilinear_swiglu(
            c1m.w1.weight, c1m.w3.weight, c1m.w2.weight, rc1, [(40, 1.0)], [(30, 1.0), (29, -1.0)], {40: 1.0}
        )
        rc1 = _add_bilinear_swiglu(
            c1m.w1.weight, c1m.w3.weight, c1m.w2.weight, rc1, [(41, 1.0)], [(31, 1.0), (29, -1.0)], {41: 1.0}
        )

        rc2 = 0
        c2m = model.core[2].mlp
        for op_i, op_nm in enumerate(NAV_OPS):
            perm = NAV_PERMS[op_nm]
            for src_pos in range(6):
                dst_pos = perm[src_pos]
                if dst_pos != src_pos:
                    rc2 = _add_bilinear_swiglu(
                        c2m.w1.weight,
                        c2m.w3.weight,
                        c2m.w2.weight,
                        rc2,
                        [(30 + op_i, 1.0)],
                        [(42 + src_pos, 1.0)],
                        {42 + src_pos: -1.0, 42 + dst_pos: 1.0},
                    )

        rc3 = 0
        c3m = model.core[3].mlp
        for i in range(10):
            rc3 = _add_bilinear_swiglu(
                c3m.w1.weight, c3m.w3.weight, c3m.w2.weight, rc3, [(3, 1.0)], [(19 + i, 1.0)], {8 + i: 1.0, 19 + i: -1.0}
            )
            rc3 = _add_bilinear_swiglu(
                c3m.w1.weight, c3m.w3.weight, c3m.w2.weight, rc3, [(29, 1.0)], [(8 + i, 1.0)], {8 + i: -0.72}
            )
        for c_col in [*range(30, 36), 29]:
            rc3 = _add_bilinear_swiglu(
                c3m.w1.weight, c3m.w3.weight, c3m.w2.weight, rc3, [(3, 1.0)], [(c_col, 1.0)], {c_col: -1.0}
            )
        rc3 = _add_bilinear_swiglu(
            c3m.w1.weight, c3m.w3.weight, c3m.w2.weight, rc3, [(3, 1.0)], [(0, 1.0 / _Z0_VAL)], {18: 0.45}
        )

        rc4 = 0
        c4m = model.core[4].mlp
        for c_col in [*range(8, 18), *range(19, 29), *range(30, 36)]:
            rc4 = _add_bilinear_swiglu(
                c4m.w1.weight, c4m.w3.weight, c4m.w2.weight, rc4, [(2, 1.0)], [(c_col, 1.0)], {c_col: -0.27}
            )

        cd0 = model.coda[0]
        cd0.attn.rel_bias.fill_(0.0)
        init_groups = [
            [(48 + i, 48 + i) for i in range(16)],
            [(30 + s, 30 + s) for s in range(5)] + [(7, 29)],
        ]
        for h_idx, pairs in enumerate(init_groups):
            bh = h_idx * hd
            for i in range(10):
                cd0.attn.wq.weight[bh + i, 8 + i] = 14.0
                cd0.attn.wk.weight[bh + i, 8 + i] = 14.0
            cd0.attn.wq.weight[bh + 10, 3] = 12.0
            cd0.attn.wk.weight[bh + 10, 7] = 12.0
            cd0.attn.wk.weight[bh + 10, 3] = -18.0
            cd0.attn.wq.weight[bh + 11, 0] = 32.0 / _Z0_VAL
            cd0.attn.wq.weight[bh + 11, 3] = -28.0
            cd0.attn.wk.weight[bh + 11, 1] = 12.0
            for c_i, (src_c, dst_c) in enumerate(pairs):
                cd0.attn.wv.weight[bh + c_i, src_c] = 1.0 / _NORM_REF
                cd0.attn.wo.weight[dst_c, bh + c_i] = 1.0
        for h_idle in (2, 3):
            bh = h_idle * hd
            cd0.attn.wq.weight[bh, 0] = 24.0 / _Z0_VAL
            cd0.attn.wk.weight[bh, 1] = 24.0

        rcd0 = 0
        cd0m = model.coda[0].mlp
        rcd0 = _add_bilinear_swiglu(
            cd0m.w1.weight, cd0m.w3.weight, cd0m.w2.weight, rcd0, [(3, 1.0)], [(0, 1.0 / _Z0_VAL)], {18: -2.0 * 0.45}
        )
        for s in range(4):
            for item in range(4):
                rcd0 = _add_bilinear_swiglu(
                    cd0m.w1.weight,
                    cd0m.w3.weight,
                    cd0m.w2.weight,
                    rcd0,
                    [(36 + s, 1.0)],
                    [(48 + 4 * s + item, 1.0)],
                    {19 + item: 1.0},
                )
        rcd0 = _add_bilinear_swiglu(
            cd0m.w1.weight, cd0m.w3.weight, cd0m.w2.weight, rcd0, [(40, 1.0)], [(30, 1.0), (29, -1.0)], {40: 1.0}
        )
        rcd0 = _add_bilinear_swiglu(
            cd0m.w1.weight, cd0m.w3.weight, cd0m.w2.weight, rcd0, [(41, 1.0)], [(31, 1.0), (29, -1.0)], {41: 1.0}
        )
        for op_i, op_nm in enumerate(NAV_OPS):
            perm = NAV_PERMS[op_nm]
            for src_pos in range(6):
                dst_pos = perm[src_pos]
                if dst_pos != src_pos:
                    rcd0 = _add_bilinear_swiglu(
                        cd0m.w1.weight,
                        cd0m.w3.weight,
                        cd0m.w2.weight,
                        rcd0,
                        [(30 + op_i, 1.0)],
                        [(42 + src_pos, 1.0)],
                        {42 + src_pos: -1.0, 42 + dst_pos: 1.0},
                    )

        w_head = torch.zeros(VOCAB_SIZE, 64)
        w_head[:, 0] = -3.0
        swap_tilts = [-1.1, 0.8, -0.5, 1.0]
        for idx, tok in enumerate(["(A)", "(B)", "(C)", "(D)"]):
            tid = TOK2ID[tok]
            w_head[tid, 0] = -1.0
            w_head[tid, 4] = 8.0
            w_head[tid, 19 + idx] = 16.0
            w_head[tid, 18] = 6.2 * swap_tilts[idx]
        lies_tilts = [-1.0, 0.9, -0.7, 1.1]
        for idx, tok in enumerate(["FF", "FT", "TF", "TT"]):
            tid = TOK2ID[tok]
            ba = 1.0 if ((idx >> 1) & 1) else -1.0
            bb = 1.0 if (idx & 1) else -1.0
            w_head[tid, 0] = -1.0
            w_head[tid, 5] = 8.0
            w_head[tid, 40] = 8.0 * ba
            w_head[tid, 41] = 8.0 * bb
            w_head[tid, 18] = 6.2 * lies_tilts[idx]
        nav_tilts = [-1.1, 0.9, -0.6, 0.7, -0.8, 1.0]
        for idx in range(6):
            tid = TOK2ID[f"G{idx}"]
            w_head[tid, 0] = -1.0
            w_head[tid, 6] = 8.0
            w_head[tid, 42 + idx] = 16.0
            w_head[tid, 18] = 6.2 * nav_tilts[idx]
        model.lm_head.weight.copy_(w_head)

        _conjugate_anchor_in_place(model, _haar_orthogonal(64, seed))

    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _count_state_tensors(obj: Any) -> tuple[int, int]:
    """Recursively sum `(total_elements, total_bytes)` across carried state tensors."""
    if torch.is_tensor(obj):
        return int(obj.numel()), int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        elems, nbytes = 0, 0
        for val in obj.values():
            e_i, b_i = _count_state_tensors(val)
            elems += e_i
            nbytes += b_i
        return elems, nbytes
    if isinstance(obj, (list, tuple)):
        elems, nbytes = 0, 0
        for val in obj:
            e_i, b_i = _count_state_tensors(val)
            elems += e_i
            nbytes += b_i
        return elems, nbytes
    return 0, 0


@torch.no_grad()
def measure_retrofit_footprint(
    anchor: AnchorLoopLM,
    retro_model: nn.Module,
    sample_ids: torch.Tensor,
    *,
    budget: AdaptationBudget | None = None,
    check_step0_equivalence: bool = True,
) -> dict[str, Any]:
    """Audit parameter overhead, carried per-token state size, frozen base weights, and step-0 equivalence."""
    cfg = budget or AdaptationBudget()
    anchor_param_ids = {id(p) for p in anchor.parameters()}
    anchor_buf_ids = {id(b) for b in anchor.buffers()}

    base_params = sum(p.numel() for p in anchor.parameters())
    added_params = sum(p.numel() for p in retro_model.parameters() if id(p) not in anchor_param_ids)
    added_buffers = sum(b.numel() for b in retro_model.buffers() if id(b) not in anchor_buf_ids)
    total_added = added_params + added_buffers
    added_ratio = float(total_added) / float(max(1, base_params))

    anchor_trainable = any(p.requires_grad for p in anchor.parameters())

    bsz, seq_len = sample_ids.shape
    x_pre = anchor.forward_prelude(sample_ids)
    st0 = retro_model.init_state(x_pre)
    st1 = retro_model.run_one_pass(st0, x_pre, 0)

    e0, b0 = _count_state_tensors(st0)
    e1, b1 = _count_state_tensors(st1)
    denom = float(max(1, bsz * seq_len))
    state_floats_per_token = max(e0, e1) / denom
    state_bytes_per_token = max(b0, b1) / denom

    step0_diff = 0.0
    if check_step0_equivalence:
        for num_p in (1, 3, 6):
            ref_lg = anchor.forward_logits(sample_ids, num_passes=num_p)
            cand_lg = retro_model.forward_logits(sample_ids, num_passes=num_p)
            diff = float((ref_lg - cand_lg).abs().max().item())
            step0_diff = max(step0_diff, diff)

    within_param_cap = added_ratio <= cfg.max_added_param_ratio + 1e-12
    within_state_cap = state_floats_per_token <= float(cfg.max_state_floats_per_token) + 1e-9
    within_step0_tol = (not check_step0_equivalence) or (step0_diff <= cfg.max_step0_abs_diff)

    return {
        "base_params": int(base_params),
        "added_params": int(added_params),
        "added_buffers": int(added_buffers),
        "total_added_params": int(total_added),
        "added_param_ratio": round(added_ratio, 6),
        "anchor_trainable": bool(anchor_trainable),
        "state_floats_per_token": round(state_floats_per_token, 2),
        "state_bytes_per_token": round(state_bytes_per_token, 2),
        "step0_max_abs_diff": float(step0_diff),
        "within_param_cap": bool(within_param_cap),
        "within_state_cap": bool(within_state_cap),
        "within_step0_tol": bool(within_step0_tol),
        "budget_ok": bool(
            (not anchor_trainable) and within_param_cap and within_state_cap and within_step0_tol
        ),
    }
