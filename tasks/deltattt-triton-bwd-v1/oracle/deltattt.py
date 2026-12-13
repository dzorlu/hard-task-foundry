"""Fused Triton forward & backward kernels + custom autograd for Decayed 2-Layer SiLU DeltaTTT-Pre."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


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


# ---------------------------------------------------------------------------
# Fused Triton Forward & Backward Kernels (Chunk Size C = 32)
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _invert_unit_tril_32(A):
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        M = (rows[:, None] == cols[None, :]).to(tl.float32)
        for i in range(1, 32):
            a_i = tl.sum(tl.where(rows[:, None] == i, A, 0.0), axis=0)
            m_i = -tl.sum(a_i[:, None] * M, axis=0)
            m_i = tl.where(cols == i, 1.0, m_i)
            M = tl.where(rows[:, None] == i, m_i[None, :], M)
        return M

    @triton.jit
    def _wy_prep_fwd_kernel(
        X,
        V,
        Eta,
        G,
        WV,
        WX,
        XTilde,
        CS,
        T,
        D,
        N,
        x_stride_t,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        offs_t = c * 32 + rows
        offs_d = tl.arange(0, BD)
        mask_t = offs_t < T
        mask_d = offs_d < D
        mask_td = mask_t[:, None] & mask_d[None, :]

        x = tl.load(X + (bh * x_stride_t + offs_t[:, None]) * D + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
        v = tl.load(V + (bh * T + offs_t[:, None]) * D + offs_d[None, :], mask=mask_td, other=0.0).to(tl.float32)
        eta = tl.load(Eta + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)
        g = tl.load(G + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)

        cs = tl.sum(tl.where(rows[:, None] >= cols[None, :], g[None, :], 0.0), axis=1)
        cs_end = tl.sum(tl.where(rows == 31, cs, 0.0), axis=0)
        pi = tl.exp(cs)
        pi_bar = tl.exp(tl.minimum(cs_end - cs, 0.0))

        strict_mask = rows[:, None] > cols[None, :]
        diff_s = tl.where(strict_mask, cs[:, None] - cs[None, :], 0.0)
        gam_s = tl.where(strict_mask, tl.exp(diff_s), 0.0)
        k_strict = gam_s * tl.dot(x, tl.trans(x), allow_tf32=False)
        M = _invert_unit_tril_32(eta[:, None] * k_strict)

        wv = tl.dot(M, eta[:, None] * v, allow_tf32=False)
        wx = tl.dot(M, (eta * pi)[:, None] * x, allow_tf32=False)
        x_tilde = pi_bar[:, None] * x

        chunk_base = ((bh * N + c) * 32 + rows[:, None]) * D + offs_d[None, :]
        tl.store(WV + chunk_base, wv, mask=mask_d[None, :])
        tl.store(WX + chunk_base, wx, mask=mask_d[None, :])
        tl.store(XTilde + chunk_base, x_tilde, mask=mask_d[None, :])
        tl.store(CS + (bh * N + c) * 32 + rows, cs)

    @triton.jit
    def _interchunk_scan_fwd_kernel(
        S0,
        WV,
        WX,
        XTilde,
        CS,
        SPrev,
        U,
        SFinal,
        D,
        N,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        rows = tl.arange(0, 32)
        d_rows = tl.arange(0, BD)
        d_cols = tl.arange(0, BD)
        mask_d = d_cols < D
        mask_dd = (d_rows < D)[:, None] & (d_cols < D)[None, :]

        s = tl.load(S0 + (bh * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)

        for c in range(0, N):
            sp_ptr = SPrev + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :]
            tl.store(sp_ptr, s, mask=mask_dd)

            c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
            wv = tl.load(WV + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)
            wx = tl.load(WX + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)
            xt = tl.load(XTilde + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)
            cs_end = tl.load(CS + (bh * N + c) * 32 + 31).to(tl.float32)

            u = wv - tl.dot(wx, s, allow_tf32=False)
            tl.store(U + c_base, u, mask=mask_d[None, :])
            s = tl.exp(cs_end) * s + tl.dot(tl.trans(xt), u, allow_tf32=False)

        tl.store(SFinal + (bh * D + d_rows[:, None]) * D + d_cols[None, :], s, mask=mask_dd)

    @triton.jit
    def _stage1_readout_silu_fwd_kernel(
        Q,
        K,
        CS_a,
        SAPrev,
        U_a,
        HMid,
        RMid,
        T,
        D,
        N,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        offs_t = c * 32 + rows
        d_rows = tl.arange(0, BD)
        d_cols = tl.arange(0, BD)
        mask_t = offs_t < T
        mask_d = d_cols < D
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_dd = (d_rows < D)[:, None] & (d_cols < D)[None, :]

        q = tl.load(Q + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        k = tl.load(K + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        cs = tl.load(CS_a + (bh * N + c) * 32 + rows).to(tl.float32)
        sa_p = tl.load(SAPrev + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)
        c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
        u_a = tl.load(U_a + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)

        pi = tl.exp(cs)
        strict_mask = rows[:, None] > cols[None, :]
        causal_mask = rows[:, None] >= cols[None, :]
        gam_s = tl.where(strict_mask, tl.exp(tl.where(strict_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)
        gam_c = tl.where(causal_mask, tl.exp(tl.where(causal_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)

        k_strict = gam_s * tl.dot(k, tl.trans(k), allow_tf32=False)
        ka_pre = pi[:, None] * tl.dot(k, sa_p, allow_tf32=False) + tl.dot(k_strict, u_a, allow_tf32=False)
        h_mid = tl.where(mask_td, ka_pre * tl.sigmoid(ka_pre), 0.0)

        q_causal = gam_c * tl.dot(q, tl.trans(k), allow_tf32=False)
        qa_post = pi[:, None] * tl.dot(q, sa_p, allow_tf32=False) + tl.dot(q_causal, u_a, allow_tf32=False)
        r_mid = tl.where(mask_td, qa_post * tl.sigmoid(qa_post), 0.0)

        tl.store(HMid + c_base, h_mid, mask=mask_d[None, :])
        tl.store(RMid + c_base, r_mid, mask=mask_d[None, :])

    @triton.jit
    def _stage2_readout_fwd_kernel(
        RMid,
        HMid,
        CS_b,
        SBPrev,
        U_b,
        Out,
        T,
        D,
        N,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        offs_t = c * 32 + rows
        d_rows = tl.arange(0, BD)
        d_cols = tl.arange(0, BD)
        mask_t = offs_t < T
        mask_d = d_cols < D
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_dd = (d_rows < D)[:, None] & (d_cols < D)[None, :]

        c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
        r_mid = tl.load(RMid + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)
        h_mid = tl.load(HMid + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)
        u_b = tl.load(U_b + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)
        cs = tl.load(CS_b + (bh * N + c) * 32 + rows).to(tl.float32)
        sb_p = tl.load(SBPrev + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)

        pi = tl.exp(cs)
        causal_mask = rows[:, None] >= cols[None, :]
        gam_c = tl.where(causal_mask, tl.exp(tl.where(causal_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)
        r_causal = gam_c * tl.dot(r_mid, tl.trans(h_mid), allow_tf32=False)
        o = pi[:, None] * tl.dot(r_mid, sb_p, allow_tf32=False) + tl.dot(r_causal, u_b, allow_tf32=False)

        tl.store(Out + (bh * T + offs_t[:, None]) * D + d_cols[None, :], o, mask=mask_td)

    @triton.jit
    def _bwd_recompute_stage1_kernel(
        Q,
        K,
        V,
        Alpha,
        G_a,
        SAPrev,
        CS_a,
        M_a,
        U_a,
        KAPre,
        QAPost,
        HMid,
        RMid,
        T,
        D,
        N,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        offs_t = c * 32 + rows
        d_rows = tl.arange(0, BD)
        d_cols = tl.arange(0, BD)
        mask_t = offs_t < T
        mask_d = d_cols < D
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_dd = (d_rows < D)[:, None] & (d_cols < D)[None, :]

        q = tl.load(Q + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        k = tl.load(K + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        v = tl.load(V + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        alpha = tl.load(Alpha + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)
        ga = tl.load(G_a + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)
        sa_p = tl.load(SAPrev + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)

        cs = tl.sum(tl.where(rows[:, None] >= cols[None, :], ga[None, :], 0.0), axis=1)
        pi = tl.exp(cs)
        strict_mask = rows[:, None] > cols[None, :]
        causal_mask = rows[:, None] >= cols[None, :]
        gam_s = tl.where(strict_mask, tl.exp(tl.where(strict_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)
        gam_c = tl.where(causal_mask, tl.exp(tl.where(causal_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)

        k_strict = gam_s * tl.dot(k, tl.trans(k), allow_tf32=False)
        m_mat = _invert_unit_tril_32(alpha[:, None] * k_strict)
        ks0 = tl.dot(k, sa_p, allow_tf32=False)
        rhs = alpha[:, None] * v - (alpha * pi)[:, None] * ks0
        u_a = tl.dot(m_mat, rhs, allow_tf32=False)

        ka_pre = pi[:, None] * ks0 + tl.dot(k_strict, u_a, allow_tf32=False)
        h_mid = tl.where(mask_td, ka_pre * tl.sigmoid(ka_pre), 0.0)

        q_causal = gam_c * tl.dot(q, tl.trans(k), allow_tf32=False)
        qa_post = pi[:, None] * tl.dot(q, sa_p, allow_tf32=False) + tl.dot(q_causal, u_a, allow_tf32=False)
        r_mid = tl.where(mask_td, qa_post * tl.sigmoid(qa_post), 0.0)

        c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
        tl.store(CS_a + (bh * N + c) * 32 + rows, cs)
        tl.store(M_a + ((bh * N + c) * 32 + rows[:, None]) * 32 + cols[None, :], m_mat)
        tl.store(U_a + c_base, u_a, mask=mask_d[None, :])
        tl.store(KAPre + c_base, ka_pre, mask=mask_d[None, :])
        tl.store(QAPost + c_base, qa_post, mask=mask_d[None, :])
        tl.store(HMid + c_base, h_mid, mask=mask_d[None, :])
        tl.store(RMid + c_base, r_mid, mask=mask_d[None, :])

    @triton.jit
    def _bwd_prep_stage2_kernel(
        HMid,
        RMid,
        V,
        Beta,
        G_b,
        SBPrev,
        DO,
        CS_b,
        M_b,
        U_b,
        DUbLoc,
        T,
        D,
        N,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        offs_t = c * 32 + rows
        d_rows = tl.arange(0, BD)
        d_cols = tl.arange(0, BD)
        mask_t = offs_t < T
        mask_d = d_cols < D
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_dd = (d_rows < D)[:, None] & (d_cols < D)[None, :]

        c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
        h_mid = tl.load(HMid + c_base, mask=mask_td, other=0.0).to(tl.float32)
        r_mid = tl.load(RMid + c_base, mask=mask_td, other=0.0).to(tl.float32)
        v = tl.load(V + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        do = tl.load(DO + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        beta = tl.load(Beta + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)
        gb = tl.load(G_b + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)
        sb_p = tl.load(SBPrev + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)

        cs = tl.sum(tl.where(rows[:, None] >= cols[None, :], gb[None, :], 0.0), axis=1)
        pi = tl.exp(cs)
        strict_mask = rows[:, None] > cols[None, :]
        causal_mask = rows[:, None] >= cols[None, :]
        gam_s = tl.where(strict_mask, tl.exp(tl.where(strict_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)
        gam_c = tl.where(causal_mask, tl.exp(tl.where(causal_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)

        h_strict = gam_s * tl.dot(h_mid, tl.trans(h_mid), allow_tf32=False)
        m_mat = _invert_unit_tril_32(beta[:, None] * h_strict)
        rhs = beta[:, None] * v - (beta * pi)[:, None] * tl.dot(h_mid, sb_p, allow_tf32=False)
        u_b = tl.dot(m_mat, rhs, allow_tf32=False)

        r_causal = gam_c * tl.dot(r_mid, tl.trans(h_mid), allow_tf32=False)
        dub_loc = tl.dot(tl.trans(r_causal), do, allow_tf32=False)

        tl.store(CS_b + (bh * N + c) * 32 + rows, cs)
        tl.store(M_b + ((bh * N + c) * 32 + rows[:, None]) * 32 + cols[None, :], m_mat)
        tl.store(U_b + c_base, u_b, mask=mask_d[None, :])
        tl.store(DUbLoc + c_base, dub_loc, mask=mask_d[None, :])

    @triton.jit
    def _stage1_bwd_prep_kernel(
        Q,
        K,
        CS_a,
        KAPre,
        QAPost,
        DHMid,
        DRMid,
        DKAPre,
        DQAPost,
        DUaLoc,
        T,
        D,
        N,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        offs_t = c * 32 + rows
        d_cols = tl.arange(0, BD)
        mask_t = offs_t < T
        mask_d = d_cols < D
        mask_td = mask_t[:, None] & mask_d[None, :]

        q = tl.load(Q + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        k = tl.load(K + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        cs = tl.load(CS_a + (bh * N + c) * 32 + rows).to(tl.float32)

        c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
        ka_pre = tl.load(KAPre + c_base, mask=mask_td, other=0.0).to(tl.float32)
        qa_post = tl.load(QAPost + c_base, mask=mask_td, other=0.0).to(tl.float32)
        dh_mid = tl.load(DHMid + c_base, mask=mask_td, other=0.0).to(tl.float32)
        dr_mid = tl.load(DRMid + c_base, mask=mask_td, other=0.0).to(tl.float32)

        sig_k = tl.sigmoid(ka_pre)
        d_ka_pre = tl.where(mask_td, dh_mid * sig_k * (1.0 + ka_pre * (1.0 - sig_k)), 0.0)
        sig_q = tl.sigmoid(qa_post)
        d_qa_post = tl.where(mask_td, dr_mid * sig_q * (1.0 + qa_post * (1.0 - sig_q)), 0.0)

        strict_mask = rows[:, None] > cols[None, :]
        causal_mask = rows[:, None] >= cols[None, :]
        gam_s = tl.where(strict_mask, tl.exp(tl.where(strict_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)
        gam_c = tl.where(causal_mask, tl.exp(tl.where(causal_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)

        k_strict = gam_s * tl.dot(k, tl.trans(k), allow_tf32=False)
        q_causal = gam_c * tl.dot(q, tl.trans(k), allow_tf32=False)
        dua_loc = tl.dot(tl.trans(k_strict), d_ka_pre, allow_tf32=False) + tl.dot(tl.trans(q_causal), d_qa_post, allow_tf32=False)

        tl.store(DKAPre + c_base, d_ka_pre, mask=mask_d[None, :])
        tl.store(DQAPost + c_base, d_qa_post, mask=mask_d[None, :])
        tl.store(DUaLoc + c_base, dua_loc, mask=mask_d[None, :])

    @triton.jit
    def _interchunk_scan_bwd_kernel(
        DSTerm,
        X,
        Q,
        Eta,
        CS,
        M,
        DULoc,
        DPPre,
        DPPost,
        DSNext,
        Z,
        DS0,
        T,
        D,
        N,
        xq_stride_t,
        dp_stride_t,
        HAS_DP_PRE: tl.constexpr,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        d_rows = tl.arange(0, BD)
        d_cols = tl.arange(0, BD)
        mask_d = d_cols < D
        mask_dd = (d_rows < D)[:, None] & (d_cols < D)[None, :]

        g_s = tl.load(DSTerm + (bh * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)

        for c_rev in range(0, N):
            c = (N - 1) - c_rev
            tl.store(DSNext + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :], g_s, mask=mask_dd)

            offs_t = c * 32 + rows
            mask_t = offs_t < T
            mask_td = mask_t[:, None] & mask_d[None, :]

            x = tl.load(X + (bh * xq_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
            q = tl.load(Q + (bh * xq_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
            eta = tl.load(Eta + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)
            cs = tl.load(CS + (bh * N + c) * 32 + rows).to(tl.float32)
            m_mat = tl.load(M + ((bh * N + c) * 32 + rows[:, None]) * 32 + cols[None, :]).to(tl.float32)

            c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
            du_loc = tl.load(DULoc + c_base, mask=mask_d[None, :], other=0.0).to(tl.float32)
            dp_post = tl.load(DPPost + (bh * dp_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)

            cs_end = tl.sum(tl.where(rows == 31, cs, 0.0), axis=0)
            pi = tl.exp(cs)
            pi_bar = tl.exp(tl.minimum(cs_end - cs, 0.0))

            du = du_loc + tl.dot(pi_bar[:, None] * x, g_s, allow_tf32=False)
            z = tl.dot(tl.trans(m_mat), du, allow_tf32=False)
            tl.store(Z + c_base, z, mask=mask_d[None, :])

            ds_loc = tl.dot(tl.trans(pi[:, None] * q), dp_post, allow_tf32=False)
            if HAS_DP_PRE:
                dp_pre = tl.load(DPPre + (bh * dp_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
                ds_loc = ds_loc + tl.dot(tl.trans(pi[:, None] * x), dp_pre, allow_tf32=False)

            g_s = tl.exp(cs_end) * g_s + ds_loc - tl.dot(tl.trans((eta * pi)[:, None] * x), z, allow_tf32=False)

        tl.store(DS0 + (bh * D + d_rows[:, None]) * D + d_cols[None, :], g_s, mask=mask_dd)

    @triton.jit
    def _stage_grads_bwd_kernel(
        X,
        Q,
        V,
        Eta,
        CS,
        S0Prev,
        U,
        Z,
        DPPre,
        DPPost,
        DSNext,
        DX,
        DQ,
        DVBuf,
        DVOut,
        DEta,
        DG,
        T,
        D,
        N,
        xq_stride_t,
        dp_stride_t,
        HAS_DP_PRE: tl.constexpr,
        ACCUM_DV: tl.constexpr,
        BD: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        rows = tl.arange(0, 32)
        cols = tl.arange(0, 32)
        offs_t = c * 32 + rows
        d_rows = tl.arange(0, BD)
        d_cols = tl.arange(0, BD)
        mask_t = offs_t < T
        mask_d = d_cols < D
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_dd = (d_rows < D)[:, None] & (d_cols < D)[None, :]

        x = tl.load(X + (bh * xq_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        q = tl.load(Q + (bh * xq_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        v = tl.load(V + (bh * T + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
        eta = tl.load(Eta + bh * T + offs_t, mask=mask_t, other=0.0).to(tl.float32)
        cs = tl.load(CS + (bh * N + c) * 32 + rows).to(tl.float32)

        s0 = tl.load(S0Prev + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)
        ds_next = tl.load(DSNext + ((bh * N + c) * D + d_rows[:, None]) * D + d_cols[None, :], mask=mask_dd, other=0.0).to(tl.float32)

        c_base = ((bh * N + c) * 32 + rows[:, None]) * D + d_cols[None, :]
        u = tl.load(U + c_base, mask=mask_td, other=0.0).to(tl.float32)
        z = tl.load(Z + c_base, mask=mask_td, other=0.0).to(tl.float32)
        dp_post = tl.load(DPPost + (bh * dp_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)

        pi = tl.exp(cs)
        cs_end = tl.sum(tl.where(rows == 31, cs, 0.0), axis=0)
        pi_bar = tl.exp(tl.minimum(cs_end - cs, 0.0))
        pi_end = tl.exp(cs_end)

        strict_mask = rows[:, None] > cols[None, :]
        causal_mask = rows[:, None] >= cols[None, :]
        gam_s = tl.where(strict_mask, tl.exp(tl.where(strict_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)
        gam_c = tl.where(causal_mask, tl.exp(tl.where(causal_mask, cs[:, None] - cs[None, :], 0.0)), 0.0)

        g_xx = tl.dot(x, tl.trans(x), allow_tf32=False)
        g_qx = tl.dot(q, tl.trans(x), allow_tf32=False)
        xs0 = tl.dot(x, s0, allow_tf32=False)
        qs0 = tl.dot(q, s0, allow_tf32=False)
        p_pre = pi[:, None] * xs0 + tl.dot(gam_s * g_xx, u, allow_tf32=False)

        dv = eta[:, None] * z
        if HAS_DP_PRE:
            dp_pre = tl.load(DPPre + (bh * dp_stride_t + offs_t[:, None]) * D + d_cols[None, :], mask=mask_td, other=0.0).to(tl.float32)
            f_x = dp_pre - dv
        else:
            f_x = -dv

        d_eta = tl.sum(tl.where(mask_td, z * (v - p_pre), 0.0), axis=1)

        dg_xx = gam_s * tl.dot(f_x, tl.trans(u), allow_tf32=False)
        dg_qx = gam_c * tl.dot(dp_post, tl.trans(u), allow_tf32=False)
        u_dsnt = tl.dot(u, tl.trans(ds_next), allow_tf32=False)

        s0_t = tl.trans(s0)
        dq = pi[:, None] * tl.dot(dp_post, s0_t, allow_tf32=False) + tl.dot(dg_qx, x, allow_tf32=False)
        dx = (
            pi[:, None] * tl.dot(f_x, s0_t, allow_tf32=False)
            + pi_bar[:, None] * u_dsnt
            + tl.dot(dg_xx + tl.trans(dg_xx), x, allow_tf32=False)
            + tl.dot(tl.trans(dg_qx), q, allow_tf32=False)
        )

        dc1 = tl.sum(tl.where(mask_td, pi[:, None] * (f_x * xs0 + dp_post * qs0), 0.0), axis=1)
        w_pair = dg_xx * g_xx + dg_qx * g_qx
        dc2 = tl.sum(w_pair, axis=1) - tl.sum(w_pair, axis=0)
        w_end = tl.sum(tl.where(mask_td, pi_bar[:, None] * x * u_dsnt, 0.0), axis=1)
        s_init_dot = pi_end * tl.sum(tl.sum(tl.where(mask_dd, ds_next * s0, 0.0), axis=1), axis=0)
        end_add = s_init_dot + tl.sum(w_end, axis=0)
        dc = dc1 + dc2 - w_end + tl.where(rows == 31, end_add, 0.0)
        dg = tl.sum(tl.where(rows[:, None] <= cols[None, :], dc[None, :], 0.0), axis=1)

        out_xq_mask = mask_d[None, :] if not HAS_DP_PRE else mask_td
        tl.store(DX + (bh * xq_stride_t + offs_t[:, None]) * D + d_cols[None, :], dx, mask=out_xq_mask)
        tl.store(DQ + (bh * xq_stride_t + offs_t[:, None]) * D + d_cols[None, :], dq, mask=out_xq_mask)

        v_offset = (bh * T + offs_t[:, None]) * D + d_cols[None, :]
        if ACCUM_DV:
            dv_prev = tl.load(DVBuf + v_offset, mask=mask_td, other=0.0).to(tl.float32)
            tl.store(DVOut + v_offset, dv_prev + dv, mask=mask_td)
        else:
            tl.store(DVBuf + v_offset, dv, mask=mask_td)

        tl.store(DEta + bh * T + offs_t, d_eta, mask=mask_t)
        tl.store(DG + bh * T + offs_t, dg, mask=mask_t)


# ---------------------------------------------------------------------------
# CPU Low-Memory Custom Autograd Helpers (for CPU --smoke checks)
# ---------------------------------------------------------------------------
def _cpu_solve_unit_tril_inv(A: torch.Tensor) -> torch.Tensor:
    c_size = A.shape[-1]
    eye = torch.eye(c_size, device=A.device, dtype=torch.float32)
    return torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False, unitriangular=True)


def _cpu_silu_bwd(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    sig = torch.sigmoid(x)
    return dy * sig * (1.0 + x * (1.0 - sig))


def _cpu_stage_bwd(
    X: torch.Tensor,
    Q: torch.Tensor,
    V: torch.Tensor,
    eta: torch.Tensor,
    cs: torch.Tensor,
    S0: torch.Tensor,
    U: torch.Tensor,
    Z: torch.Tensor,
    dP_pre: torch.Tensor | None,
    dP_post: torch.Tensor,
    dS_next_all: torch.Tensor,
):
    c_size = X.shape[1]
    idx = torch.arange(c_size, device=X.device)
    strict_mask = idx[:, None] > idx[None, :]
    causal_mask = idx[:, None] >= idx[None, :]

    pi = torch.exp(cs)
    cs_end = cs[:, -1:]
    pi_bar = torch.exp((cs_end - cs).clamp_max(0.0))
    pi_end = torch.exp(cs_end).unsqueeze(-1)

    gam_s = torch.where(strict_mask, torch.exp(torch.where(strict_mask, cs[:, :, None] - cs[:, None, :], 0.0)), 0.0)
    gam_c = torch.where(causal_mask, torch.exp(torch.where(causal_mask, cs[:, :, None] - cs[:, None, :], 0.0)), 0.0)

    G_xx = torch.bmm(X, X.transpose(1, 2))
    G_qx = torch.bmm(Q, X.transpose(1, 2))
    XS0 = torch.bmm(X, S0)
    QS0 = torch.bmm(Q, S0)
    P_pre = pi.unsqueeze(-1) * XS0 + torch.bmm(gam_s * G_xx, U)

    dV = eta.unsqueeze(-1) * Z
    F_x = (-dV) if dP_pre is None else (dP_pre - dV)
    d_eta = (Z * (V - P_pre)).sum(dim=-1)

    dG_xx = gam_s * torch.bmm(F_x, U.transpose(1, 2))
    dG_qx = gam_c * torch.bmm(dP_post, U.transpose(1, 2))
    U_dSnT = torch.bmm(U, dS_next_all.transpose(1, 2))

    dQ = pi.unsqueeze(-1) * torch.bmm(dP_post, S0.transpose(1, 2)) + torch.bmm(dG_qx, X)
    dX = (
        pi.unsqueeze(-1) * torch.bmm(F_x, S0.transpose(1, 2))
        + pi_bar.unsqueeze(-1) * U_dSnT
        + torch.bmm(dG_xx + dG_xx.transpose(1, 2), X)
        + torch.bmm(dG_qx.transpose(1, 2), Q)
    )

    dc1 = (pi.unsqueeze(-1) * (F_x * XS0 + dP_post * QS0)).sum(dim=-1)
    W_pair = dG_xx * G_xx + dG_qx * G_qx
    dc2 = W_pair.sum(dim=-1) - W_pair.sum(dim=-2)
    w_end = (pi_bar.unsqueeze(-1) * X * U_dSnT).sum(dim=-1)
    s_init_dot = (pi_end * dS_next_all * S0).sum(dim=(-1, -2))
    dc = dc1 + dc2 - w_end
    dc[:, -1] = dc[:, -1] + s_init_dot + w_end.sum(dim=-1)
    dg = torch.flip(torch.cumsum(torch.flip(dc, dims=[-1]), dim=-1), dims=[-1])
    return dX, dQ, dV, d_eta, dg


# ---------------------------------------------------------------------------
# Unified Custom Autograd Function
# ---------------------------------------------------------------------------
class _DeltaTTTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        g_a: torch.Tensor,
        g_b: torch.Tensor,
        sa0: torch.Tensor,
        sb0: torch.Tensor,
    ):
        B, H, T, D = q.shape
        BH = B * H
        C = 32
        N = (T + C - 1) // C
        Tp = N * C
        need_bwd = any(ctx.needs_input_grad)

        use_triton = HAS_TRITON and q.is_cuda and D <= 64
        if use_triton:
            q_c = q.contiguous()
            k_c = k.contiguous()
            v_c = v.contiguous()
            a_c = alpha.contiguous()
            b_c = beta.contiguous()
            ga_c = g_a.contiguous()
            gb_c = g_b.contiguous()

            s0_a = (
                sa0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).contiguous()
                if sa0.ndim == 3
                else sa0.float().reshape(BH, D, D).contiguous()
            )
            s0_b = (
                sb0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).contiguous()
                if sb0.ndim == 3
                else sb0.float().reshape(BH, D, D).contiguous()
            )

            bd = triton.next_power_of_2(max(16, D))
            sa_prev = torch.empty((BH, N, D, D), device=q.device, dtype=torch.float32)
            sb_prev = torch.empty((BH, N, D, D), device=q.device, dtype=torch.float32)
            sa_final = torch.empty((BH, D, D), device=q.device, dtype=torch.float32)
            sb_final = torch.empty((BH, D, D), device=q.device, dtype=torch.float32)

            wv = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            wx = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            x_tilde = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            u_buf = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            cs_buf = torch.empty((BH, N, C), device=q.device, dtype=torch.float32)

            _wy_prep_fwd_kernel[(BH, N)](
                k_c, v_c, a_c, ga_c, wv, wx, x_tilde, cs_buf, T, D, N, T, BD=bd, num_warps=4
            )
            _interchunk_scan_fwd_kernel[(BH,)](
                s0_a, wv, wx, x_tilde, cs_buf, sa_prev, u_buf, sa_final, D, N, BD=bd, num_warps=4
            )

            h_mid = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            r_mid = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            _stage1_readout_silu_fwd_kernel[(BH, N)](
                q_c, k_c, cs_buf, sa_prev, u_buf, h_mid, r_mid, T, D, N, BD=bd, num_warps=4
            )

            _wy_prep_fwd_kernel[(BH, N)](
                h_mid, v_c, b_c, gb_c, wv, wx, x_tilde, cs_buf, T, D, N, Tp, BD=bd, num_warps=4
            )
            _interchunk_scan_fwd_kernel[(BH,)](
                s0_b, wv, wx, x_tilde, cs_buf, sb_prev, u_buf, sb_final, D, N, BD=bd, num_warps=4
            )

            out = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
            _stage2_readout_fwd_kernel[(BH, N)](
                r_mid, h_mid, cs_buf, sb_prev, u_buf, out, T, D, N, BD=bd, num_warps=4
            )

            if need_bwd:
                ctx.save_for_backward(q_c, k_c, v_c, a_c, b_c, ga_c, gb_c, sa0, sb0, sa_prev, sb_prev)
                ctx.meta = (B, H, T, D, C, sa0.ndim, sb0.ndim, True)
            return out, sa_final.view(B, H, D, D), sb_final.view(B, H, D, D)

        # CPU fallback with identical O(N * D^2) checkpointed autograd memory
        pad = Tp - T
        if pad:
            qf = F.pad(q.float(), (0, 0, 0, pad))
            kf = F.pad(k.float(), (0, 0, 0, pad))
            vf = F.pad(v.float(), (0, 0, 0, pad))
            af = F.pad(alpha.float(), (0, pad))
            bf = F.pad(beta.float(), (0, pad))
            gaf = F.pad(g_a.float(), (0, pad))
            gbf = F.pad(g_b.float(), (0, pad))
        else:
            qf, kf, vf = q.float(), k.float(), v.float()
            af, bf, gaf, gbf = alpha.float(), beta.float(), g_a.float(), g_b.float()

        BHN = BH * N
        idx = torch.arange(C, device=q.device)
        strict_mask = idx[:, None] > idx[None, :]
        causal_mask = idx[:, None] >= idx[None, :]

        Q = qf.reshape(BHN, C, D)
        K = kf.reshape(BHN, C, D)
        V = vf.reshape(BHN, C, D)
        A_step = af.reshape(BHN, C)
        B_step = bf.reshape(BHN, C)
        cs_a = gaf.reshape(BHN, C).cumsum(dim=-1)
        cs_b = gbf.reshape(BHN, C).cumsum(dim=-1)

        sa = (
            sa0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone()
            if sa0.ndim == 3
            else sa0.float().reshape(BH, D, D).clone()
        )
        sb = (
            sb0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone()
            if sb0.ndim == 3
            else sb0.float().reshape(BH, D, D).clone()
        )

        gam_sa = torch.where(strict_mask, torch.exp(torch.where(strict_mask, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0)
        K_strict = gam_sa * torch.bmm(K, K.transpose(1, 2))
        M_a = _cpu_solve_unit_tril_inv(A_step.unsqueeze(-1) * K_strict)
        pi_a = torch.exp(cs_a)
        wv_a = torch.bmm(M_a, A_step.unsqueeze(-1) * V).view(BH, N, C, D)
        wk_a = torch.bmm(M_a, (A_step * pi_a).unsqueeze(-1) * K).view(BH, N, C, D)
        pi_bar_a = torch.exp((cs_a[:, -1:] - cs_a).clamp_max(0.0)).view(BH, N, C, 1)
        pi_end_a = torch.exp(cs_a[:, -1]).view(BH, N, 1, 1)
        K_4d = K.view(BH, N, C, D)

        sa_prevs = []
        ua_list = []
        for c in range(N):
            sa_prevs.append(sa)
            uc = wv_a[:, c] - torch.bmm(wk_a[:, c], sa)
            ua_list.append(uc)
            sa = pi_end_a[:, c] * sa + torch.bmm((pi_bar_a[:, c] * K_4d[:, c]).transpose(1, 2), uc)

        sa_prev = torch.stack(sa_prevs, dim=1)
        U_a = torch.stack(ua_list, dim=1).reshape(BHN, C, D)
        sa_prev_flat = sa_prev.reshape(BHN, D, D)

        ka_pre = pi_a.unsqueeze(-1) * torch.bmm(K, sa_prev_flat) + torch.bmm(K_strict, U_a)
        H_mid = F.silu(ka_pre)
        gam_ca = torch.where(causal_mask, torch.exp(torch.where(causal_mask, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0)
        qa_post = pi_a.unsqueeze(-1) * torch.bmm(Q, sa_prev_flat) + torch.bmm(gam_ca * torch.bmm(Q, K.transpose(1, 2)), U_a)
        R_mid = F.silu(qa_post)

        gam_sb = torch.where(strict_mask, torch.exp(torch.where(strict_mask, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0)
        H_strict = gam_sb * torch.bmm(H_mid, H_mid.transpose(1, 2))
        M_b = _cpu_solve_unit_tril_inv(B_step.unsqueeze(-1) * H_strict)
        pi_b = torch.exp(cs_b)
        wv_b = torch.bmm(M_b, B_step.unsqueeze(-1) * V).view(BH, N, C, D)
        wh_b = torch.bmm(M_b, (B_step * pi_b).unsqueeze(-1) * H_mid).view(BH, N, C, D)
        pi_bar_b = torch.exp((cs_b[:, -1:] - cs_b).clamp_max(0.0)).view(BH, N, C, 1)
        pi_end_b = torch.exp(cs_b[:, -1]).view(BH, N, 1, 1)
        H_4d = H_mid.view(BH, N, C, D)

        sb_prevs = []
        ub_list = []
        for c in range(N):
            sb_prevs.append(sb)
            ub = wv_b[:, c] - torch.bmm(wh_b[:, c], sb)
            ub_list.append(ub)
            sb = pi_end_b[:, c] * sb + torch.bmm((pi_bar_b[:, c] * H_4d[:, c]).transpose(1, 2), ub)

        sb_prev = torch.stack(sb_prevs, dim=1)
        U_b = torch.stack(ub_list, dim=1).reshape(BHN, C, D)
        sb_prev_flat = sb_prev.reshape(BHN, D, D)

        gam_cb = torch.where(causal_mask, torch.exp(torch.where(causal_mask, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0)
        O_flat = pi_b.unsqueeze(-1) * torch.bmm(R_mid, sb_prev_flat) + torch.bmm(gam_cb * torch.bmm(R_mid, H_mid.transpose(1, 2)), U_b)
        out = O_flat.view(B, H, Tp, D)[:, :, :T].to(q.dtype)

        if need_bwd:
            ctx.save_for_backward(q, k, v, alpha, beta, g_a, g_b, sa0, sb0, sa_prev, sb_prev)
            ctx.meta = (B, H, T, D, C, sa0.ndim, sb0.ndim, False)
        return out, sa.view(B, H, D, D), sb.view(B, H, D, D)

    @staticmethod
    def backward(ctx, dout: torch.Tensor | None, dsa_T: torch.Tensor | None, dsb_T: torch.Tensor | None):
        q, k, v, alpha, beta, g_a, g_b, sa0, sb0, sa_prev, sb_prev = ctx.saved_tensors
        B, H, T, D, C, sa0_ndim, sb0_ndim, use_triton = ctx.meta
        BH = B * H
        N = (T + C - 1) // C
        Tp = N * C

        do_c = torch.zeros_like(q) if dout is None else dout.contiguous()
        dsa_term = (
            torch.zeros((BH, D, D), device=q.device, dtype=torch.float32)
            if dsa_T is None
            else dsa_T.float().reshape(BH, D, D).contiguous()
        )
        dsb_term = (
            torch.zeros((BH, D, D), device=q.device, dtype=torch.float32)
            if dsb_T is None
            else dsb_T.float().reshape(BH, D, D).contiguous()
        )

        if use_triton:
            bd = triton.next_power_of_2(max(16, D))
            cs_a = torch.empty((BH, N, C), device=q.device, dtype=torch.float32)
            m_a = torch.empty((BH, N, C, C), device=q.device, dtype=torch.float32)
            u_a = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            ka_pre = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            qa_post = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            h_mid = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            r_mid = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)

            _bwd_recompute_stage1_kernel[(BH, N)](
                q, k, v, alpha, g_a, sa_prev, cs_a, m_a, u_a, ka_pre, qa_post, h_mid, r_mid, T, D, N, BD=bd, num_warps=4
            )

            cs_b = torch.empty((BH, N, C), device=q.device, dtype=torch.float32)
            m_b = torch.empty((BH, N, C, C), device=q.device, dtype=torch.float32)
            u_b = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            du_loc = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)

            _bwd_prep_stage2_kernel[(BH, N)](
                h_mid, r_mid, v, beta, g_b, sb_prev, do_c, cs_b, m_b, u_b, du_loc, T, D, N, BD=bd, num_warps=4
            )

            ds_next = torch.empty((BH, N, D, D), device=q.device, dtype=torch.float32)
            z_buf = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            dsb0_bh = torch.empty((BH, D, D), device=q.device, dtype=torch.float32)

            _interchunk_scan_bwd_kernel[(BH,)](
                dsb_term,
                h_mid,
                r_mid,
                beta,
                cs_b,
                m_b,
                du_loc,
                do_c,
                do_c,
                ds_next,
                z_buf,
                dsb0_bh,
                T,
                D,
                N,
                Tp,
                T,
                HAS_DP_PRE=False,
                BD=bd,
                num_warps=4,
            )

            dh_mid = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            dr_mid = torch.empty((BH, N, C, D), device=q.device, dtype=torch.float32)
            dv_f32 = torch.empty((BH, T, D), device=q.device, dtype=torch.float32)
            dv_out = torch.empty_like(v)
            dbeta = torch.empty_like(beta)
            dgb = torch.empty_like(g_b)

            _stage_grads_bwd_kernel[(BH, N)](
                h_mid,
                r_mid,
                v,
                beta,
                cs_b,
                sb_prev,
                u_b,
                z_buf,
                do_c,
                do_c,
                ds_next,
                dh_mid,
                dr_mid,
                dv_f32,
                dv_out,
                dbeta,
                dgb,
                T,
                D,
                N,
                Tp,
                T,
                HAS_DP_PRE=False,
                ACCUM_DV=False,
                BD=bd,
                num_warps=4,
            )
            del cs_b, m_b, u_b, h_mid, r_mid

            # Reuse ka_pre / qa_post buffers in-place for d_ka_pre / d_qa_post
            _stage1_bwd_prep_kernel[(BH, N)](
                q, k, cs_a, ka_pre, qa_post, dh_mid, dr_mid, ka_pre, qa_post, du_loc, T, D, N, BD=bd, num_warps=4
            )
            del dh_mid, dr_mid

            dsa0_bh = torch.empty((BH, D, D), device=q.device, dtype=torch.float32)
            _interchunk_scan_bwd_kernel[(BH,)](
                dsa_term,
                k,
                q,
                alpha,
                cs_a,
                m_a,
                du_loc,
                ka_pre,
                qa_post,
                ds_next,
                z_buf,
                dsa0_bh,
                T,
                D,
                N,
                T,
                Tp,
                HAS_DP_PRE=True,
                BD=bd,
                num_warps=4,
            )

            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dalpha = torch.empty_like(alpha)
            dga = torch.empty_like(g_a)

            _stage_grads_bwd_kernel[(BH, N)](
                k,
                q,
                v,
                alpha,
                cs_a,
                sa_prev,
                u_a,
                z_buf,
                ka_pre,
                qa_post,
                ds_next,
                dk,
                dq,
                dv_f32,
                dv_out,
                dalpha,
                dga,
                T,
                D,
                N,
                T,
                Tp,
                HAS_DP_PRE=True,
                ACCUM_DV=True,
                BD=bd,
                num_warps=4,
            )

            dsa0 = dsa0_bh.view(B, H, D, D).sum(dim=0).to(sa0.dtype) if sa0_ndim == 3 else dsa0_bh.view(B, H, D, D).to(sa0.dtype)
            dsb0 = dsb0_bh.view(B, H, D, D).sum(dim=0).to(sb0.dtype) if sb0_ndim == 3 else dsb0_bh.view(B, H, D, D).to(sb0.dtype)
            return dq, dk, dv_out, dalpha, dbeta, dga, dgb, dsa0, dsb0

        # CPU custom-autograd backward path
        pad = Tp - T
        if pad:
            qf = F.pad(q.float(), (0, 0, 0, pad))
            kf = F.pad(k.float(), (0, 0, 0, pad))
            vf = F.pad(v.float(), (0, 0, 0, pad))
            af = F.pad(alpha.float(), (0, pad))
            bf = F.pad(beta.float(), (0, pad))
            gaf = F.pad(g_a.float(), (0, pad))
            gbf = F.pad(g_b.float(), (0, pad))
            dof = F.pad(do_c.float(), (0, 0, 0, pad))
        else:
            qf, kf, vf, dof = q.float(), k.float(), v.float(), do_c.float()
            af, bf, gaf, gbf = alpha.float(), beta.float(), g_a.float(), g_b.float()

        BHN = BH * N
        idx = torch.arange(C, device=q.device)
        strict_mask = idx[:, None] > idx[None, :]
        causal_mask = idx[:, None] >= idx[None, :]

        Q = qf.reshape(BHN, C, D)
        K = kf.reshape(BHN, C, D)
        V = vf.reshape(BHN, C, D)
        dO = dof.reshape(BHN, C, D)
        A_step = af.reshape(BHN, C)
        B_step = bf.reshape(BHN, C)
        cs_a = gaf.reshape(BHN, C).cumsum(dim=-1)
        cs_b = gbf.reshape(BHN, C).cumsum(dim=-1)

        sa_prev_flat = sa_prev.reshape(BHN, D, D)
        sb_prev_flat = sb_prev.reshape(BHN, D, D)

        gam_sa = torch.where(strict_mask, torch.exp(torch.where(strict_mask, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0)
        K_strict = gam_sa * torch.bmm(K, K.transpose(1, 2))
        M_a = _cpu_solve_unit_tril_inv(A_step.unsqueeze(-1) * K_strict)
        pi_a = torch.exp(cs_a)
        U_a = torch.bmm(M_a, A_step.unsqueeze(-1) * V - (A_step * pi_a).unsqueeze(-1) * torch.bmm(K, sa_prev_flat))
        ka_pre = pi_a.unsqueeze(-1) * torch.bmm(K, sa_prev_flat) + torch.bmm(K_strict, U_a)
        H_mid = F.silu(ka_pre)

        gam_ca = torch.where(causal_mask, torch.exp(torch.where(causal_mask, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0)
        Q_causal_a = gam_ca * torch.bmm(Q, K.transpose(1, 2))
        qa_post = pi_a.unsqueeze(-1) * torch.bmm(Q, sa_prev_flat) + torch.bmm(Q_causal_a, U_a)
        R_mid = F.silu(qa_post)

        gam_sb = torch.where(strict_mask, torch.exp(torch.where(strict_mask, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0)
        H_strict = gam_sb * torch.bmm(H_mid, H_mid.transpose(1, 2))
        M_b = _cpu_solve_unit_tril_inv(B_step.unsqueeze(-1) * H_strict)
        pi_b = torch.exp(cs_b)
        U_b = torch.bmm(M_b, B_step.unsqueeze(-1) * V - (B_step * pi_b).unsqueeze(-1) * torch.bmm(H_mid, sb_prev_flat))
        gam_cb = torch.where(causal_mask, torch.exp(torch.where(causal_mask, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0)
        R_causal_b = gam_cb * torch.bmm(R_mid, H_mid.transpose(1, 2))

        pi_bar_b = torch.exp((cs_b[:, -1:] - cs_b).clamp_max(0.0)).view(BH, N, C, 1)
        pi_end_b = torch.exp(cs_b[:, -1]).view(BH, N, 1, 1)
        dUb_local = torch.bmm(R_causal_b.transpose(1, 2), dO).view(BH, N, C, D)
        dSb_local = torch.bmm((pi_b.unsqueeze(-1) * R_mid).transpose(1, 2), dO).view(BH, N, D, D)
        H_tilde = pi_bar_b * H_mid.view(BH, N, C, D)
        H_beta_pi = (B_step * pi_b).unsqueeze(-1).view(BH, N, C, 1) * H_mid.view(BH, N, C, D)
        Mb_4d = M_b.view(BH, N, C, C)

        dsb_next_list = [None] * N
        Zb_list = [None] * N
        g_sb = dsb_term
        for c in range(N - 1, -1, -1):
            dsb_next_list[c] = g_sb
            dub_c = dUb_local[:, c] + torch.bmm(H_tilde[:, c], g_sb)
            zb_c = torch.bmm(Mb_4d[:, c].transpose(1, 2), dub_c)
            Zb_list[c] = zb_c
            g_sb = pi_end_b[:, c] * g_sb + dSb_local[:, c] - torch.bmm(H_beta_pi[:, c].transpose(1, 2), zb_c)

        dsb0_full = g_sb.view(B, H, D, D)
        dsb_next_all = torch.stack(dsb_next_list, dim=1).reshape(BHN, D, D)
        Z_b = torch.stack(Zb_list, dim=1).reshape(BHN, C, D)

        dH_mid, dR_mid, dV_b, d_beta, dg_b_flat = _cpu_stage_bwd(
            H_mid, R_mid, V, B_step, cs_b, sb_prev_flat, U_b, Z_b, None, dO, dsb_next_all
        )

        d_ka_pre = _cpu_silu_bwd(ka_pre, dH_mid)
        d_qa_post = _cpu_silu_bwd(qa_post, dR_mid)

        pi_bar_a = torch.exp((cs_a[:, -1:] - cs_a).clamp_max(0.0)).view(BH, N, C, 1)
        pi_end_a = torch.exp(cs_a[:, -1]).view(BH, N, 1, 1)
        dUa_local = (torch.bmm(K_strict.transpose(1, 2), d_ka_pre) + torch.bmm(Q_causal_a.transpose(1, 2), d_qa_post)).view(
            BH, N, C, D
        )
        dSa_local = (
            torch.bmm((pi_a.unsqueeze(-1) * K).transpose(1, 2), d_ka_pre)
            + torch.bmm((pi_a.unsqueeze(-1) * Q).transpose(1, 2), d_qa_post)
        ).view(BH, N, D, D)
        K_tilde = pi_bar_a * K.view(BH, N, C, D)
        K_alpha_pi = (A_step * pi_a).unsqueeze(-1).view(BH, N, C, 1) * K.view(BH, N, C, D)
        Ma_4d = M_a.view(BH, N, C, C)

        dsa_next_list = [None] * N
        Za_list = [None] * N
        g_sa = dsa_term
        for c in range(N - 1, -1, -1):
            dsa_next_list[c] = g_sa
            dua_c = dUa_local[:, c] + torch.bmm(K_tilde[:, c], g_sa)
            za_c = torch.bmm(Ma_4d[:, c].transpose(1, 2), dua_c)
            Za_list[c] = za_c
            g_sa = pi_end_a[:, c] * g_sa + dSa_local[:, c] - torch.bmm(K_alpha_pi[:, c].transpose(1, 2), za_c)

        dsa0_full = g_sa.view(B, H, D, D)
        dsa_next_all = torch.stack(dsa_next_list, dim=1).reshape(BHN, D, D)
        Z_a = torch.stack(Za_list, dim=1).reshape(BHN, C, D)

        dK, dQ, dV_a, d_alpha, dg_a_flat = _cpu_stage_bwd(
            K, Q, V, A_step, cs_a, sa_prev_flat, U_a, Z_a, d_ka_pre, d_qa_post, dsa_next_all
        )

        dq = dQ.view(B, H, Tp, D)[:, :, :T].to(q.dtype)
        dk = dK.view(B, H, Tp, D)[:, :, :T].to(k.dtype)
        dv = (dV_a + dV_b).view(B, H, Tp, D)[:, :, :T].to(v.dtype)
        dalpha = d_alpha.view(B, H, Tp)[:, :, :T].to(alpha.dtype)
        dbeta = d_beta.view(B, H, Tp)[:, :, :T].to(beta.dtype)
        dga = dg_a_flat.view(B, H, Tp)[:, :, :T].to(g_a.dtype)
        dgb = dg_b_flat.view(B, H, Tp)[:, :, :T].to(g_b.dtype)
        dsa0 = dsa0_full.sum(dim=0).to(sa0.dtype) if sa0_ndim == 3 else dsa0_full.to(sa0.dtype)
        dsb0 = dsb0_full.sum(dim=0).to(sb0.dtype) if sb0_ndim == 3 else dsb0_full.to(sb0.dtype)
        return dq, dk, dv, dalpha, dbeta, dga, dgb, dsa0, dsb0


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
    B, H, T, D = q.shape
    if T == 0:
        empty = torch.empty_like(q)
        if return_final_state:
            sa_init = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sa0.ndim == 3 else sa0.float().clone()
            sb_init = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sb0.ndim == 3 else sb0.float().clone()
            return empty, (sa_init, sb_init)
        return empty

    out, sa_T, sb_T = _DeltaTTTFn.apply(q, k, v, alpha, beta, g_a, g_b, sa0, sb0)
    if return_final_state:
        return out, (sa_T, sb_T)
    return out


class DeltaTTTLayer(nn.Module):
    """Multi-head decayed two-layer nonlinear fast-weight memory layer with fused input GEMM."""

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
        B, T, D = x.shape
        H = self.cfg.num_heads
        dh = self.cfg.head_dim

        w_cat = torch.cat(
            (
                self.wq.weight,
                self.wk.weight,
                self.wv.weight,
                self.wa.weight,
                self.wb.weight,
                self.wga.weight,
                self.wgb.weight,
            ),
            dim=0,
        )
        proj = F.linear(x, w_cat)
        q_raw = proj[:, :, :D].view(B, T, H, dh).transpose(1, 2)
        k_raw = proj[:, :, D : 2 * D].view(B, T, H, dh).transpose(1, 2)
        v = proj[:, :, 2 * D : 3 * D].view(B, T, H, dh).transpose(1, 2)
        gates_raw = proj[:, :, 3 * D :]

        q = F.normalize(q_raw.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k_raw.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

        a_raw = gates_raw[:, :, :H] + self.wa.bias.to(gates_raw.dtype)
        b_raw = gates_raw[:, :, H : 2 * H] + self.wb.bias.to(gates_raw.dtype)
        ga_raw = gates_raw[:, :, 2 * H : 3 * H] + self.wga.bias.to(gates_raw.dtype)
        gb_raw = gates_raw[:, :, 3 * H : 4 * H] + self.wgb.bias.to(gates_raw.dtype)

        alpha = torch.sigmoid(a_raw.float()).transpose(1, 2)
        beta = torch.sigmoid(b_raw.float()).transpose(1, 2)
        g_a = (-0.001 - 0.249 * torch.sigmoid(ga_raw.float())).transpose(1, 2)
        g_b = (-0.001 - 0.249 * torch.sigmoid(gb_raw.float())).transpose(1, 2)

        sa0, sb0 = self.initial_states()
        o = deltattt_forward(q, k, v, alpha, beta, g_a, g_b, sa0, sb0, return_final_state=False)
        o_merged = rms_norm(o.transpose(1, 2).contiguous()).reshape(B, T, D)
        return self.wo(o_merged)
