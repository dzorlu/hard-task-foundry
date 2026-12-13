"""Strictly causal fast-weight LM with Cross-Head Synchronized Compression-Progress
commit and Success-Story ring-stack rollback for 8x subspace-overloaded associative memory.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Exact inverse of (I + L) for strictly lower-triangular L of shape (..., n, n) with n <= 32."""
    n = L.shape[-1]
    if n <= 1:
        return torch.ones_like(L)
    eye = torch.eye(n, device=L.device, dtype=L.dtype)
    L2 = torch.matmul(L, L)
    if n <= 2:
        return eye - L
    L4 = torch.matmul(L2, L2)
    if n <= 4:
        return torch.matmul(eye - L, eye + L2)
    L8 = torch.matmul(L4, L4)
    if n <= 8:
        return torch.matmul(torch.matmul(eye - L, eye + L2), eye + L4)
    if n <= 16:
        return torch.matmul(
            torch.matmul(eye - L, eye + L2),
            torch.matmul(eye + L4, eye + L8),
        )
    L16 = torch.matmul(L8, L8)
    return torch.matmul(
        torch.matmul(torch.matmul(eye - L, eye + L2), torch.matmul(eye + L4, eye + L8)),
        eye + L16,
    )


class FastWeightAttention(nn.Module):
    """Multi-head causal DeltaNet with cross-head synchronized atomic Compression-Progress
    commit and Success-Story ring-stack rollback (`ssa_sync_deltanet`).
    """

    M_STACK = 8

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 16):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size

        self.conv = nn.Conv1d(d_model, d_model, kernel_size=2, padding=0, groups=d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        self.cp_tau = nn.Parameter(torch.full((1, n_heads), 0.04))
        self.cp_log_gamma = nn.Parameter(torch.full((1, n_heads), math.log(25.0)))
        self.ssa_margin = nn.Parameter(torch.full((1, n_heads), -3.5))
        self.ssa_log_gamma = nn.Parameter(torch.full((1, n_heads), math.log(30.0)))

        self.out_norm = nn.RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        H, E = self.n_heads, self.d_head
        prev_x = torch.zeros(batch_size, 1, self.d_model, device=device, dtype=dtype)
        S = torch.zeros(batch_size, H, E, E, device=device, dtype=dtype)
        stack_S = torch.zeros(batch_size, H, self.M_STACK, E, E, device=device, dtype=dtype)
        top_survival = torch.zeros(batch_size, H, device=device, dtype=dtype)
        ring_top = torch.zeros(batch_size, 1, device=device, dtype=torch.long)
        stack_depth = torch.zeros(batch_size, 1, device=device, dtype=torch.long)
        return (prev_x, S, stack_S, top_survival, ring_top, stack_depth)

    def _step_sync_ssa(
        self,
        qc: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
        bc: torch.Tensor,
        L_kk: torch.Tensor,
        A_inv: torch.Tensor,
        M_qk: torch.Tensor,
        core_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, H, L_c, E = qc.shape
        S_prev, stack_S, top_survival, ring_top, stack_depth = core_state

        pred_frozen = torch.matmul(kc, S_prev.transpose(-1, -2))
        U = torch.matmul(A_inv, bc.unsqueeze(-1) * (vc - pred_frozen))
        yc = torch.matmul(qc, S_prev.transpose(-1, -2)) + torch.matmul(M_qk, U)

        if L_c > 1:
            half = max(1, L_c // 2)
            diff_pred = torch.matmul(L_kk[:, :, half:, :], U)
            delta_c = (diff_pred * vc[:, :, half:, :]).sum(dim=-1).mean(dim=-1)
        else:
            delta_c = qc.new_zeros(B, H)

        gamma = self.cp_log_gamma.exp().clamp(max=60.0)
        g_h = torch.sigmoid(gamma * (delta_c - self.cp_tau))

        under_slot = (ring_top - 1) % self.M_STACK
        idx_under = under_slot.view(B, 1, 1, 1, 1).expand(B, H, 1, E, E)
        S_under = stack_S.gather(2, idx_under).squeeze(2)

        audit_h = (torch.matmul(kc, (S_prev - S_under).transpose(-1, -2)) * vc).sum(dim=(-1, -2)) / L_c

        # Synchronize commit & falsification audit across all heads as an atomic layer transaction
        audit_c = audit_h.mean(dim=1, keepdim=True).expand(B, H)
        g_c = g_h.mean(dim=1, keepdim=True).expand(B, H)
        new_survival = top_survival + audit_c

        ssa_gamma = self.ssa_log_gamma.exp().clamp(max=60.0)
        ssa_margin = F.softplus(self.ssa_margin)
        has_ckpt = (stack_depth > 0).to(qc.dtype).expand(B, H)
        rb_gate = (
            has_ckpt
            * torch.sigmoid(ssa_gamma * (-new_survival - ssa_margin)).mean(dim=1, keepdim=True).expand(B, H)
        )

        if self.training:
            S_base = S_prev + rb_gate.unsqueeze(-1).unsqueeze(-1) * (S_under - S_prev)
            top_mid = ring_top
            depth_mid = stack_depth
            surv_mid = new_survival
        else:
            # Synchronize rollback decision across heads via mean margin check
            do_rb_b = (stack_depth > 0) & ((new_survival + ssa_margin).mean(dim=1, keepdim=True) < 0.0)
            S_base = torch.where(do_rb_b.view(B, 1, 1, 1), S_under, S_prev)
            top_mid = torch.where(do_rb_b, under_slot, ring_top)
            depth_mid = torch.where(do_rb_b, stack_depth - 1, stack_depth)
            surv_mid = torch.where(do_rb_b.expand(B, H), qc.new_zeros(B, H), new_survival)

        U_rep = torch.matmul(A_inv, bc.unsqueeze(-1) * (vc - torch.matmul(kc, S_base.transpose(-1, -2))))
        S_replayed = S_base + torch.matmul(U_rep.transpose(-1, -2), kc)
        S_next = S_base + g_c.unsqueeze(-1).unsqueeze(-1) * (S_replayed - S_base)

        pushed_b = g_c[:, :1].detach() > 0.5
        next_top = torch.where(pushed_b, (top_mid + 1) % self.M_STACK, top_mid)
        next_depth = torch.where(pushed_b, (depth_mid + 1).clamp(max=self.M_STACK - 1), depth_mid)
        write_idx = next_top.view(B, 1, 1, 1, 1).expand(B, H, 1, E, E)
        cur_slot = stack_S.gather(2, write_idx)
        new_slot = torch.where(pushed_b.view(B, 1, 1, 1, 1), S_next.detach().unsqueeze(2), cur_slot)
        next_stack_S = stack_S.scatter(2, write_idx, new_slot)
        next_survival = torch.where(pushed_b.expand(B, H), qc.new_zeros(B, H), surv_mid.detach())

        return yc, (S_next, next_stack_S, next_survival, next_top, next_depth)

    def forward_chunk(
        self, x_chunk: torch.Tensor, state: tuple[torch.Tensor, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        B, L_c, D = x_chunk.shape
        H, E = self.n_heads, self.d_head
        if state is None:
            prev_x, S_prev, stack_S, top_survival, ring_top, stack_depth = self.init_state(
                B, x_chunk.device, x_chunk.dtype
            )
        else:
            prev_x, S_prev, stack_S, top_survival, ring_top, stack_depth = state

        x_cat = torch.cat([prev_x, x_chunk], dim=1)
        x_conv = F.silu(self.conv(x_cat.transpose(1, 2)).transpose(1, 2))
        next_prev_x = x_chunk[:, -1:, :]

        qc = F.normalize(self.q_proj(x_chunk).view(B, L_c, H, E).transpose(1, 2), dim=-1)
        kc = F.normalize(self.k_proj(x_conv).view(B, L_c, H, E).transpose(1, 2), dim=-1)
        vc = F.normalize(self.v_proj(x_conv).view(B, L_c, H, E).transpose(1, 2), dim=-1)
        bc = torch.sigmoid(self.beta_proj(x_conv).transpose(1, 2))

        L_kk = torch.tril(torch.matmul(kc, kc.transpose(-1, -2)), diagonal=-1)
        A_inv = _unit_tril_inv(bc.unsqueeze(-1) * L_kk)
        M_qk = torch.tril(torch.matmul(qc, kc.transpose(-1, -2)), diagonal=0)

        yc, next_core = self._step_sync_ssa(
            qc, kc, vc, bc, L_kk, A_inv, M_qk, (S_prev, stack_S, top_survival, ring_top, stack_depth)
        )
        yc_out = self.out_proj(self.out_norm(yc).transpose(1, 2).contiguous().view(B, L_c, D))
        return yc_out, (next_prev_x, *next_core)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, E, C = self.n_heads, self.d_head, self.chunk_size

        x_conv = F.silu(self.conv(F.pad(x.transpose(1, 2), (1, 0))).transpose(1, 2))
        q = F.normalize(self.q_proj(x).view(B, T, H, E).transpose(1, 2), dim=-1)
        k = F.normalize(self.k_proj(x_conv).view(B, T, H, E).transpose(1, 2), dim=-1)
        v = F.normalize(self.v_proj(x_conv).view(B, T, H, E).transpose(1, 2), dim=-1)
        beta = torch.sigmoid(self.beta_proj(x_conv).transpose(1, 2))

        _, S, stack_S, top_survival, ring_top, stack_depth = self.init_state(B, x.device, x.dtype)
        core = (S, stack_S, top_survival, ring_top, stack_depth)

        n_full = T // C
        outs = []
        if n_full > 0:
            T_full = n_full * C
            qf = q[:, :, :T_full].view(B, H, n_full, C, E)
            kf = k[:, :, :T_full].view(B, H, n_full, C, E)
            vf = v[:, :, :T_full].view(B, H, n_full, C, E)
            bf = beta[:, :, :T_full].view(B, H, n_full, C)
            L_kk_f = torch.tril(torch.matmul(kf, kf.transpose(-1, -2)), diagonal=-1)
            A_inv_f = _unit_tril_inv(bf.unsqueeze(-1) * L_kk_f)
            M_qk_f = torch.tril(torch.matmul(qf, kf.transpose(-1, -2)), diagonal=0)
            for c in range(n_full):
                yc, core = self._step_sync_ssa(
                    qf[:, :, c],
                    kf[:, :, c],
                    vf[:, :, c],
                    bf[:, :, c],
                    L_kk_f[:, :, c],
                    A_inv_f[:, :, c],
                    M_qk_f[:, :, c],
                    core,
                )
                outs.append(yc)

        if T > n_full * C:
            t0 = n_full * C
            qt, kt, vt, bt = q[:, :, t0:], k[:, :, t0:], v[:, :, t0:], beta[:, :, t0:]
            L_kk_t = torch.tril(torch.matmul(kt, kt.transpose(-1, -2)), diagonal=-1)
            A_inv_t = _unit_tril_inv(bt.unsqueeze(-1) * L_kk_t)
            M_qk_t = torch.tril(torch.matmul(qt, kt.transpose(-1, -2)), diagonal=0)
            yc, core = self._step_sync_ssa(qt, kt, vt, bt, L_kk_t, A_inv_t, M_qk_t, core)
            outs.append(yc)

        y = torch.cat(outs, dim=2)
        return self.out_proj(self.out_norm(y).transpose(1, 2).contiguous().view(B, T, D))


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
        vocab_size: int = 130,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 8,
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
        _, T = idx.shape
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
