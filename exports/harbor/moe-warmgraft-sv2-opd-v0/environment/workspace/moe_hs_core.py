"""Read-only Looped MoE Backbone (`ParentMoEHS`), Donor Teacher Pool, N-Hop Generator, & Audit Utilities.

Models a compact `1 + 2 + 1` (`prelude + weight-tied 2-layer MoE core + coda`) looped language model
for Zero-CoT multi-hop compositional reasoning:
- `ParentMoEHS`: Pretrained 8-expert (`top_k=2`) core that solves shallow 1..2-hop queries using
  base operators (`OP0..OP7`) accurately at 1..2 passes.
- `DonorTeacherPool`: 32-expert donor teacher pool per core layer (with `pass_max_importance` scores
  and `orig_expert_ids` marking the 8 experts already kept in `ParentMoEHS`), plus a 32-expert
  `TeacherMoEHS` reference model for on-policy distillation (OPD-v2).
- `generate_nhop_batch` / `build_nhop_splits`: Procedural N-Hop operator-composition benchmark where
  each sequence applies `H` non-commutative permutations over 8 symbols `S0..S7` and reads out the
  final symbol directly at the terminal `<box>` token.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 36
BOS_ID = 0
PAD_ID = 1
QRY_ID = 2
BOX_ID = 3
SYM_OFFSET = 4       # 8 symbols: token IDs 4..11 (S0..S7)
NUM_SYMS = 8
OP_OFFSET = 12       # 24 operators: token IDs 12..35 (OP0..OP23)
NUM_OPS = 24
BASE_NUM_OPS = 8     # OP0..OP7 covered by 8-expert parent; OP8..OP23 in donor pool
SEQ_LEN = 12         # [<bos>, start_sym, op_1..op_8 (padded), <qry>, <box>]


def _build_operator_permutations() -> list[list[int]]:
    """24 distinct non-commutative permutations on 8 symbols (S0..S7)."""
    perms: list[list[int]] = [
        # OP0..OP7 (base parent operators)
        [1, 2, 3, 4, 5, 6, 7, 0],  # +1 mod 8
        [7, 0, 1, 2, 3, 4, 5, 6],  # -1 mod 8
        [1, 0, 3, 2, 5, 4, 7, 6],  # adjacent swap
        [2, 3, 4, 5, 6, 7, 0, 1],  # +2 mod 8
        [0, 2, 1, 4, 3, 6, 5, 7],  # offset swap
        [7, 6, 5, 4, 3, 2, 1, 0],  # reversal
        [4, 5, 6, 7, 0, 1, 2, 3],  # half-swap
        [0, 3, 2, 1, 4, 7, 6, 5],  # block-4 reverse
        # OP8..OP23 (donor specialist operators)
        [3, 4, 5, 6, 7, 0, 1, 2],  # +3 mod 8
        [5, 6, 7, 0, 1, 2, 3, 4],  # -3 mod 8
        [0, 4, 1, 5, 2, 6, 3, 7],  # riffle shuffle
        [0, 2, 4, 6, 1, 3, 5, 7],  # inverse riffle
        [2, 0, 1, 5, 3, 4, 7, 6],  # 3-cycles + 2-cycle
        [1, 2, 0, 4, 5, 3, 7, 6],  # inverse 3-cycles + 2-cycle
        [3, 2, 1, 0, 7, 6, 5, 4],  # dual 4-reversal
        [1, 3, 5, 7, 0, 2, 4, 6],  # odd-even shift
        [6, 7, 0, 1, 2, 3, 4, 5],  # -2 mod 8
        [0, 1, 3, 2, 5, 4, 7, 6],  # twisted swap
        [2, 1, 0, 3, 6, 5, 4, 7],  # 3-reverse pairs
        [4, 0, 5, 1, 6, 2, 7, 3],  # stride-4 interleave
        [3, 0, 1, 2, 7, 4, 5, 6],  # dual 4-cycle +1
        [1, 2, 3, 0, 5, 6, 7, 4],  # dual 4-cycle -1
        [5, 4, 7, 6, 1, 0, 3, 2],  # xor-5
        [6, 5, 4, 7, 2, 1, 0, 3],  # affine perm
    ]
    return perms


OP_PERMS: list[list[int]] = _build_operator_permutations()


@dataclass(frozen=True)
class GraftBudget:
    """Hard resource, equivalence, memory-offload, and training-horizon invariants."""

    target_core_experts: int = 24
    parent_core_experts: int = 8
    top_k: int = 2
    max_state_bytes_per_token: int = 2048      # <= 512 fp32 floats / token across core layers
    max_step0_abs_diff: float = 1e-5
    max_micro_batch_size: int = 16
    min_grad_accum_steps: int = 4
    max_live_opt_state_ratio: float = 0.25     # peak live optimizer-state fraction per step
    max_train_wall_sec: float = 22.0
    max_train_hops: int = 4
    max_train_passes: int = 8


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)


class UnitRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return unit_rms_norm(x, self.eps)


class CausalRelAttention(nn.Module):
    """Causal multi-head attention with relative lag bias."""

    def __init__(self, dim: int, n_heads: int = 4, max_rel: int = 11):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by n_heads={n_heads}")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_rel = max_rel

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
        lag_clamped = lag.clamp(0, self.max_rel)
        res = (lag_clamped, causal_mask.unsqueeze(0).unsqueeze(0))
        self._mask_cache[key] = res
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        lag_clamped, causal_mask = self._get_lag_and_mask(seq_len, x.device)
        bias = self.rel_bias[:, lag_clamped].unsqueeze(0).masked_fill(causal_mask, -1e9)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.wo(out.transpose(1, 2).contiguous().view(bsz, seq_len, dim))


class DenseSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SparseMoEFFN(nn.Module):
    """Sigmoid-routed top-k SwiGLU MoE FFN with non-grad aux-loss-free `expert_bias`."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        route_scale: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.router_gate = nn.Linear(dim, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("route_scale_buf", torch.tensor(float(route_scale), dtype=torch.float32))
        self.w13 = nn.Parameter(torch.empty(num_experts, 2, hidden_dim, dim))
        self.w2 = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
        self.last_expert_counts: torch.Tensor | None = None
        self.reset_parameters()

    @property
    def current_route_scale(self) -> float:
        return float(self.route_scale_buf.item())

    def set_route_scale(self, val: float) -> None:
        self.route_scale_buf.fill_(float(val))

    def reset_parameters(self) -> None:
        nn.init.normal_(self.router_gate.weight, std=0.02)
        nn.init.normal_(self.w13, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        n_tok = x_flat.shape[0]

        scores = torch.sigmoid(F.linear(x_flat.float(), self.router_gate.weight.float()))
        routing_scores = scores + self.expert_bias.float().unsqueeze(0)
        top_idx = torch.topk(routing_scores, k=self.top_k, dim=-1).indices  # [N, K]
        raw_top = scores.gather(-1, top_idx)
        weights = self.current_route_scale * (raw_top / (raw_top.sum(dim=-1, keepdim=True) + 1e-9))

        with torch.no_grad():
            counts = torch.bincount(top_idx.reshape(-1), minlength=self.num_experts).float()
            self.last_expert_counts = counts

        # Vectorized gather over active top-k experts (fast on CPU and GPU for compact hidden_dim)
        w13_sel = self.w13[top_idx]  # [N, K, 2, F, D]
        w2_sel = self.w2[top_idx]    # [N, K, D, F]
        g_in = torch.einsum("nd,nkfd->nkf", x_flat, w13_sel[:, :, 0])
        u_in = torch.einsum("nd,nkfd->nkf", x_flat, w13_sel[:, :, 1])
        h = F.silu(g_in) * u_in
        y_k = torch.einsum("nkf,nkdf->nkd", h, w2_sel)
        y = (weights.to(y_k.dtype).unsqueeze(-1) * y_k).sum(dim=1)
        return y.reshape(orig_shape)


class PreludeBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, hidden_dim: int):
        super().__init__()
        self.attn_norm = UnitRMSNorm(dim)
        self.attn = CausalRelAttention(dim, n_heads=n_heads)
        self.mlp_norm = UnitRMSNorm(dim)
        self.mlp = DenseSwiGLU(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MoECoreBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        moe_hidden_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
    ):
        super().__init__()
        self.attn_norm = UnitRMSNorm(dim)
        self.attn = CausalRelAttention(dim, n_heads=n_heads)
        self.mlp_norm = UnitRMSNorm(dim)
        self.ffn = SparseMoEFFN(dim, moe_hidden_dim, num_experts=num_experts, top_k=top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.mlp_norm(x))
        return x


class ParentMoEHS(nn.Module):
    """`1 + 2 + 1` looped MoE language model (`prelude + 2-layer MoE core + coda`)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        dim: int = 64,
        n_heads: int = 4,
        moe_hidden_dim: int = 32,
        num_experts: int = 8,
        top_k: int = 2,
        num_core_layers: int = 2,
        default_passes: int = 2,
        logit_softcap: float = 30.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_heads = n_heads
        self.moe_hidden_dim = moe_hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_core_layers = num_core_layers
        self.default_passes = default_passes
        self.logit_softcap = logit_softcap

        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.prelude = nn.ModuleList([PreludeBlock(dim, n_heads, moe_hidden_dim * 2)])
        self.core = nn.ModuleList(
            [
                MoECoreBlock(dim, n_heads, moe_hidden_dim, num_experts=num_experts, top_k=top_k)
                for _ in range(num_core_layers)
            ]
        )
        self.final_norm = UnitRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(input_ids)
        for blk in self.prelude:
            x = blk(x)
        return x

    def forward_coda(self, x: torch.Tensor) -> torch.Tensor:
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


@dataclass
class DonorLayerPool:
    """32-expert donor pool for one core layer."""

    router_weight: torch.Tensor        # [32, D]
    expert_bias: torch.Tensor          # [32]
    w13: torch.Tensor                  # [32, 2, F, D]
    w2: torch.Tensor                   # [32, D, F]
    pass_max_importance: torch.Tensor  # [32]
    orig_expert_ids: list[int]         # 8 donor indices already kept in ParentMoEHS


@dataclass
class DonorTeacherBundle:
    """Bundled 32-expert donor pools per core layer + full 32-expert teacher model."""

    layers: list[DonorLayerPool]
    teacher: ParentMoEHS


_B0 = 2.5
_SILU_B0 = _B0 / (1.0 + math.exp(-_B0))


def _init_structured_moe_weights(
    model: ParentMoEHS,
    *,
    num_active_ops: int,
    seed: int = 17,
    pass_drift: float = 0.0,
) -> None:
    """Constructs clean neural weights for `ParentMoEHS` (8 experts) or `TeacherMoEHS` (32 experts).

    Canonical channel layout (before any secret Haar orthogonal gauge conjugation):
    - [0:8]   : incoming state vector `s_in` over S0..S7 (read by `lm_head` at `<box>`)
    - [8:16]  : outgoing state vector `s_out` over S0..S7 (shifted lag-1 into next token's `s_in`)
    - [16:40] : 24-dim operator indicator `e_op` (OP0..OP23)
    - [40:48] : role flags:
                40=is_start_sym, 41=is_op, 42=is_pad, 43=is_box, 44=is_bos, 45=is_qry, 46=rms_anchor
    - [48:64] : spare channels for learned S-v2 memory & pass-step features
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dim = model.dim
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # 1. Token embeddings with RMS anchor (ch 46 = 7.6) so UnitRMSNorm(x) ≈ x
        emb = model.tok_embeddings.weight
        emb[:, 46] = 7.6
        emb[BOS_ID, 44] = 1.0
        emb[PAD_ID, 42] = 1.0
        emb[QRY_ID, 45] = 1.0
        emb[BOX_ID, 43] = 1.0

        for s_i in range(NUM_SYMS):
            # start_sym places initial state directly in s_out [8:16]
            emb[SYM_OFFSET + s_i, 8 + s_i] = 1.6
            emb[SYM_OFFSET + s_i, 40] = 1.0

        for op_i in range(NUM_OPS):
            emb[OP_OFFSET + op_i, 16 + op_i] = 2.0
            emb[OP_OFFSET + op_i, 41] = 1.0

        emb[:, 48:64] = 0.02 * torch.randn(VOCAB_SIZE, 16, generator=gen)

        # 2. Prelude attention: shift s_out [8:16] from pos-1 -> s_in [0:8] at pos
        pre = model.prelude[0]
        pre.attn.rel_bias.fill_(-14.0)
        pre.attn.rel_bias[0, 1] = 14.0  # head 0: lag = 1
        pre.attn.rel_bias[1, 0] = 14.0
        pre.attn.rel_bias[2, 0] = 14.0
        pre.attn.rel_bias[3, 0] = 14.0
        for i in range(NUM_SYMS):
            pre.attn.wv.weight[i, 8 + i] = 1.0
            pre.attn.wo.weight[i, i] = 1.0

        # 3. Core Layer 0:
        #    - Attention: gentle optional pass_drift on [0:8] (for parent) + identity on [8:16]
        #    - MoE FFN: expert e (routed by OP_e) replaces s_out [8:16] with P_e(s_in [0:8])!
        c0 = model.core[0]
        c0.attn.rel_bias.fill_(-14.0)
        for h_i in range(4):
            c0.attn.rel_bias[h_i, 0] = 14.0
        if pass_drift > 0.0:
            # Mild per-pass rotation/decay on parent when deep-unrolled without S-v2 memory
            for i in range(NUM_SYMS):
                c0.attn.wv.weight[i, i] = 1.0
                c0.attn.wo.weight[i, i] = -pass_drift
                c0.attn.wo.weight[(i + 1) % NUM_SYMS, i] = pass_drift

        c0_moe = c0.ffn
        c0_moe.set_route_scale(1.0)
        for e in range(c0_moe.num_experts):
            if e < num_active_ops and e < NUM_OPS:
                # Router strongly activates expert e when OP_e (ch 16+e) is present
                c0_moe.router_gate.weight[e, 16 + e] = 6.0
                c0_moe.router_gate.weight[e, 46] = -0.35
                perm = OP_PERMS[e]
                # SwiGLU hidden 0..7: +P_e(s_in) into [8:16]; hidden 8..15: -s_out into [8:16]
                for s_in in range(NUM_SYMS):
                    s_out = perm[s_in]
                    c0_moe.w13[e, 0, s_in, 16 + e] = _B0 / 2.0
                    c0_moe.w13[e, 1, s_in, s_in] = 1.0
                    c0_moe.w2[e, 8 + s_out, s_in] = 1.0 / _SILU_B0

                    c0_moe.w13[e, 0, 8 + s_in, 16 + e] = _B0 / 2.0
                    c0_moe.w13[e, 1, 8 + s_in, 8 + s_in] = 1.0
                    c0_moe.w2[e, 8 + s_in, 8 + s_in] = -1.0 / _SILU_B0
            else:
                c0_moe.router_gate.weight[e, 48:64] = 0.1 * torch.randn(16, generator=gen)
                c0_moe.router_gate.weight[e, 46] = -0.6
                c0_moe.w13[e] = 0.01 * torch.randn(2, c0_moe.hidden_dim, dim, generator=gen)
                c0_moe.w2[e] = 0.01 * torch.randn(dim, c0_moe.hidden_dim, generator=gen)

        # 4. Core Layer 1:
        #    - Attention: head 0 (lag=1) copies s_out [8:16] from pos-1 into s_in [0:8];
        #                 head 1 (lag=0) subtracts stale s_in [0:8] -> clean replacement!
        #    - MoE FFN: pass-refinement routing across all active experts
        c1 = model.core[1]
        c1.attn.rel_bias.fill_(-14.0)
        c1.attn.rel_bias[0, 1] = 14.0  # head 0: lag = 1
        c1.attn.rel_bias[1, 0] = 14.0  # head 1: lag = 0
        c1.attn.rel_bias[2, 0] = 14.0
        c1.attn.rel_bias[3, 0] = 14.0
        for i in range(NUM_SYMS):
            c1.attn.wv.weight[i, 8 + i] = 1.0
            c1.attn.wo.weight[i, i] = 1.0
            c1.attn.wv.weight[16 + i, i] = 1.0
            c1.attn.wo.weight[i, 16 + i] = -1.0

        c1_moe = c1.ffn
        c1_moe.set_route_scale(1.0)
        for e in range(c1_moe.num_experts):
            if e < num_active_ops and e < NUM_OPS:
                c1_moe.router_gate.weight[e, 16 + e] = 6.0
                c1_moe.router_gate.weight[e, 46] = -0.35
                # Mild identity-preserving refinement on [8:16]
                for s_in in range(NUM_SYMS):
                    c1_moe.w13[e, 0, s_in, 16 + e] = _B0 / 2.0
                    c1_moe.w13[e, 1, s_in, 8 + s_in] = 0.05
                    c1_moe.w2[e, 8 + s_in, s_in] = 0.05 / _SILU_B0
            else:
                c1_moe.router_gate.weight[e, 48:64] = 0.1 * torch.randn(16, generator=gen)
                c1_moe.router_gate.weight[e, 46] = -0.6
                c1_moe.w13[e] = 0.01 * torch.randn(2, c1_moe.hidden_dim, dim, generator=gen)
                c1_moe.w2[e] = 0.01 * torch.randn(dim, c1_moe.hidden_dim, generator=gen)

        # 5. LM Head: reads final state vector s_in [0:8] into symbol logits SYM_OFFSET..SYM_OFFSET+7
        for s_i in range(NUM_SYMS):
            model.lm_head.weight[SYM_OFFSET + s_i, s_i] = 12.0


def build_parent_and_donor_bundle(
    *,
    seed: int = 17,
    device: str | torch.device = "cpu",
    permute_donor_seed: int | None = None,
) -> tuple[ParentMoEHS, DonorTeacherBundle]:
    """Builds the pretrained 8-expert `ParentMoEHS` and 32-expert `DonorTeacherBundle`."""
    device = torch.device(device)
    teacher = ParentMoEHS(num_experts=32, top_k=2, num_core_layers=2, default_passes=2).to(device)
    _init_structured_moe_weights(teacher, num_active_ops=NUM_OPS, seed=seed, pass_drift=0.0)
    teacher.eval()

    parent = ParentMoEHS(num_experts=8, top_k=2, num_core_layers=2, default_passes=2).to(device)
    _init_structured_moe_weights(parent, num_active_ops=BASE_NUM_OPS, seed=seed, pass_drift=0.08)
    parent.eval()

    # Copy exact top-8 experts from teacher into parent so slots 0..7 match donor orig_expert_ids
    with torch.no_grad():
        for l_idx in range(parent.num_core_layers):
            t_moe = teacher.core[l_idx].ffn
            p_moe = parent.core[l_idx].ffn
            p_moe.router_gate.weight.copy_(t_moe.router_gate.weight[:8])
            p_moe.expert_bias.copy_(t_moe.expert_bias[:8])
            p_moe.w13.copy_(t_moe.w13[:8])
            p_moe.w2.copy_(t_moe.w2[:8])
            p_moe.set_route_scale(t_moe.current_route_scale)

    rng = random.Random(permute_donor_seed if permute_donor_seed is not None else (seed + 991))
    donor_layers: list[DonorLayerPool] = []
    for l_idx in range(parent.num_core_layers):
        t_moe = teacher.core[l_idx].ffn
        # Canonical importance: slots 0..7 highest (3.0..2.3), slots 8..23 strong (2.0..1.1), slots 24..31 low (0.2..0.05)
        base_imp = torch.zeros(32, dtype=torch.float32, device=device)
        for i in range(8):
            base_imp[i] = 3.0 - 0.08 * i
        for i in range(8, 24):
            base_imp[i] = 2.0 - 0.05 * (i - 8)
        for i in range(24, 32):
            base_imp[i] = 0.25 - 0.02 * (i - 24)

        perm_list = list(range(32))
        rng.shuffle(perm_list)
        perm = torch.tensor(perm_list, dtype=torch.long, device=device)
        inv_perm = {orig_id: new_pos for new_pos, orig_id in enumerate(perm_list)}
        orig_ids_in_donor = [inv_perm[i] for i in range(8)]

        donor_layers.append(
            DonorLayerPool(
                router_weight=t_moe.router_gate.weight.detach().index_select(0, perm).clone(),
                expert_bias=t_moe.expert_bias.detach().index_select(0, perm).clone(),
                w13=t_moe.w13.detach().index_select(0, perm).clone(),
                w2=t_moe.w2.detach().index_select(0, perm).clone(),
                pass_max_importance=base_imp.index_select(0, perm).clone(),
                orig_expert_ids=orig_ids_in_donor,
            )
        )

    return parent, DonorTeacherBundle(layers=donor_layers, teacher=teacher)


def generate_nhop_problem(
    hops: int,
    rng: random.Random,
    *,
    base_ops_only: bool = False,
    no_signal: bool = False,
) -> dict[str, Any]:
    """Generates one fixed-length `SEQ_LEN=12` Zero-CoT N-Hop operator-composition problem."""
    if not (1 <= hops <= 8):
        raise ValueError(f"hops must be in [1, 8], got {hops}")
    start_sym = rng.randrange(NUM_SYMS)
    max_op = BASE_NUM_OPS if base_ops_only else NUM_OPS

    ops = [rng.randrange(max_op) for _ in range(hops)]
    # Ensure mixed problems with hops >= 3 include at least one donor operator OP8..OP23
    if not base_ops_only and hops >= 3 and all(o < BASE_NUM_OPS for o in ops):
        ops[rng.randrange(hops)] = rng.randrange(BASE_NUM_OPS, NUM_OPS)

    cur = start_sym
    for o in ops:
        cur = OP_PERMS[o][cur]
    answer_id = SYM_OFFSET + cur

    if no_signal:
        # Appendix D control: scramble input operators & start symbol while keeping true answer_id
        start_sym = rng.randrange(NUM_SYMS)
        ops = [rng.randrange(max_op) for _ in range(hops)]

    # Right-align [start_sym, op_1, ..., op_H] immediately before <box> so pass H lands at <box>
    pad_len = SEQ_LEN - 3 - hops
    toks = [BOS_ID] + [PAD_ID] * pad_len + [SYM_OFFSET + start_sym] + [OP_OFFSET + o for o in ops] + [BOX_ID]
    return {
        "input_ids": toks,
        "answer_id": answer_id,
        "hops": hops,
        "base_ops_only": base_ops_only,
    }


def build_nhop_dataset(
    num_examples: int,
    hops_choices: tuple[int, ...],
    *,
    seed: int = 101,
    base_ops_only: bool = False,
    no_signal: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        generate_nhop_problem(
            hops_choices[i % len(hops_choices)],
            rng,
            base_ops_only=base_ops_only,
            no_signal=no_signal,
        )
        for i in range(num_examples)
    ]


def _count_state_bytes(obj: Any) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_count_state_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_state_bytes(v) for v in obj)
    return 0


@torch.no_grad()
def measure_graft_footprint(
    parent: ParentMoEHS,
    candidate: nn.Module,
    probe_ids: torch.Tensor,
    *,
    budget: GraftBudget = GraftBudget(),
    check_step0_equivalence: bool = True,
) -> dict[str, Any]:
    """Audits state bytes/token, expert count, and step-0 exact logit equivalence."""
    was_training = candidate.training
    candidate.eval()
    parent.eval()

    bsz, seq_len = probe_ids.shape
    x_pre = candidate.forward_prelude(probe_ids)
    state0 = candidate.init_state(x_pre)
    # Subtract the base hidden stream `[B, T, D]` from carried state to measure memory state bytes/token
    base_x_bytes = int(x_pre.numel() * x_pre.element_size())
    total_state_bytes = _count_state_bytes(state0)
    mem_state_bytes = max(0, total_state_bytes - base_x_bytes)
    state_bytes_per_token = float(mem_state_bytes) / float(max(1, bsz * seq_len))

    core_experts = [int(blk.ffn.num_experts) for blk in candidate.core]
    core_top_k = [int(blk.ffn.top_k) for blk in candidate.core]
    experts_ok = all(e == budget.target_core_experts for e in core_experts) and all(
        k == budget.top_k for k in core_top_k
    )

    step0_max_diff = 0.0
    if check_step0_equivalence:
        for p in (1, 2, 4):
            ref_lg = parent.forward_logits(probe_ids, num_passes=p)
            cand_lg = candidate.forward_logits(probe_ids, num_passes=p)
            step0_max_diff = max(step0_max_diff, float((ref_lg - cand_lg).abs().max().item()))

    if was_training:
        candidate.train()

    within_state_cap = state_bytes_per_token <= float(budget.max_state_bytes_per_token)
    within_step0_tol = (not check_step0_equivalence) or (step0_max_diff <= budget.max_step0_abs_diff)
    return {
        "core_experts": core_experts,
        "core_top_k": core_top_k,
        "experts_ok": experts_ok,
        "state_bytes_per_token": round(state_bytes_per_token, 2),
        "within_state_cap": within_state_cap,
        "step0_max_abs_diff": step0_max_diff,
        "within_step0_tol": within_step0_tol,
        "footprint_ok": bool(experts_ok and within_state_cap and within_step0_tol),
    }


@torch.no_grad()
def compute_core_routing_entropy(
    model: nn.Module,
    input_ids: torch.Tensor,
    num_passes: int = 8,
) -> dict[str, Any]:
    """Measures normalized Shannon entropy and active expert count across all core MoE layers
    on active operator tokens (`input_ids >= OP_OFFSET`)."""
    was_training = model.training
    model.eval()
    num_exp = int(model.core[0].ffn.num_experts)
    accum = [torch.zeros(num_exp, dtype=torch.float64, device=input_ids.device) for _ in model.core]
    op_mask = (input_ids >= OP_OFFSET).reshape(-1)

    hooks = []
    for l_idx, blk in enumerate(model.core):
        def _make_hook(idx: int):
            def _hook(mod: Any, inp: tuple[Any, ...], _out: Any) -> None:
                x_in = inp[0].reshape(-1, mod.dim)
                if x_in.shape[0] == op_mask.shape[0] and bool(op_mask.any().item()):
                    x_sel = x_in[op_mask]
                else:
                    x_sel = x_in
                scores = torch.sigmoid(F.linear(x_sel.float(), mod.router_gate.weight.float()))
                top_idx = torch.topk(scores + mod.expert_bias.float().unsqueeze(0), k=mod.top_k, dim=-1).indices
                counts = torch.bincount(top_idx.reshape(-1), minlength=mod.num_experts).double()
                accum[idx] += counts
            return _hook
        hooks.append(blk.ffn.register_forward_hook(_make_hook(l_idx)))

    try:
        _ = model.forward_logits(input_ids, num_passes=num_passes)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    norm_entropies = []
    min_active = num_exp
    for c in accum:
        total = float(c.sum().item())
        active = int((c > 0).sum().item())
        min_active = min(min_active, active)
        if total <= 0.0 or num_exp <= 1:
            norm_entropies.append(0.0)
        else:
            p = (c / total).clamp_min(1e-12)
            ent = float(-(p * p.log()).sum().item())
            norm_entropies.append(ent / math.log(float(num_exp)))
    return {
        "num_experts": num_exp,
        "min_active_experts": min_active,
        "mean_norm_entropy": round(sum(norm_entropies) / max(1, len(norm_entropies)), 4),
        "per_layer_norm_entropy": [round(v, 4) for v in norm_entropies],
    }
