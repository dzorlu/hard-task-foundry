"""Fused Triton 4-bit Frozen MoE + Multi-Adapter Variable-Rank Shared-Outer LoRA (Fwd + Bwd + CUDAGraph safe)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


_ADAPTER_META_CACHE: dict[tuple[torch.device, tuple[int, ...], int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_adapter_meta(
    device: torch.device,
    adapter_ranks: tuple[int, ...],
    r_max: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_plain_int = type(r_max) is int
    key = (device, tuple(adapter_ranks), r_max) if is_plain_int else None
    cached = _ADAPTER_META_CACHE.get(key) if key is not None else None
    if cached is None:
        ranks_i32 = torch.tensor(adapter_ranks, dtype=torch.int32, device=device)
        rs = torch.arange(r_max, dtype=torch.int32, device=device).unsqueeze(0)
        rmask = (rs < ranks_i32.unsqueeze(1)).to(torch.float32)  # [A, R_max]
        cached = (ranks_i32, rmask)
        if key is not None:
            _ADAPTER_META_CACHE[key] = cached
    return cached


def _dequant_single_expert(w_q_e: torch.Tensor, w_s_e: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    lo = ((w_q_e & 0x0F).to(torch.int16) - 8).to(torch.bfloat16)
    hi = ((w_q_e >> 4).to(torch.int16) - 8).to(torch.bfloat16)
    unpacked = torch.stack((lo, hi), dim=-1).reshape(w_q_e.shape[0], w_q_e.shape[1] * 2)
    grouped = unpacked.reshape(w_q_e.shape[0], w_s_e.shape[1], 64) * w_s_e.unsqueeze(-1)
    return grouped.reshape(w_q_e.shape[0], w_q_e.shape[1] * 2).to(dtype)


# ---------------------------------------------------------------------------
# Triton GPU Kernels (Forward + Backward, Tensor-Core On-the-Fly Q4 Unpack)
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _q4_w13_lora_fwd_kernel(
        X,
        W13Q,
        W13S,
        HTok,
        GateUpB,
        TokIdx,
        AdapterId,
        AdapterRanks,
        LoraScales,
        Offsets,
        GU,
        d_model,
        f_dim,
        e_local,
        r_max,
        split_m,
        NUM_ADAPTERS: tl.constexpr,
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        R_PAD: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_m = tl.program_id(2).to(tl.int64)

        start = tl.load(Offsets + e).to(tl.int64)
        end = tl.load(Offsets + e + 1).to(tl.int64)
        if start + pid_m * BM >= end:
            return

        two_f = 2 * f_dim
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < two_f
        is_up = tl.where(pid_n * BN >= f_dim, 1, 0).to(tl.int64)
        half_in = d_model // 2
        num_g = d_model // 64
        offs_bh = tl.arange(0, 32)
        offs_k = tl.arange(0, 64)
        rs = tl.arange(0, R_PAD)

        for m_base in range(start + pid_m * BM, end, split_m * BM):
            rows = m_base + tl.arange(0, BM)
            rmask = rows < end
            t_idx = tl.load(TokIdx + rows, mask=rmask, other=0).to(tl.int64)
            acc = tl.zeros([BM, BN], dtype=tl.float32)

            for k_grp in range(0, num_g):
                b0 = k_grp * 32
                k0 = k_grp * 64
                w_ptr = W13Q + (e * two_f + offs_n[:, None]) * half_in + (b0 + offs_bh[None, :])
                packed = tl.load(w_ptr, mask=mask_n[:, None], other=0x88).to(tl.int32)
                lo = (packed & 0x0F) - 8
                hi = (packed >> 4) - 8
                sc = tl.load(W13S + (e * two_f + offs_n) * num_g + k_grp, mask=mask_n, other=0.0)
                w_bf16 = tl.reshape(tl.join(lo, hi), [BN, 64]).to(tl.bfloat16) * sc[:, None]

                x_ptr = X + t_idx[:, None] * d_model + (k0 + offs_k[None, :])
                if IS_FP32:
                    x_tile = tl.load(x_ptr, mask=rmask[:, None], other=0.0).to(tl.float32)
                    acc = tl.dot(x_tile, tl.trans(w_bf16.to(tl.float32)), acc, allow_tf32=False)
                else:
                    x_tile = tl.load(x_ptr, mask=rmask[:, None], other=0.0).to(tl.bfloat16)
                    acc = tl.dot(x_tile, tl.trans(w_bf16), acc)

            aid = tl.load(AdapterId + t_idx, mask=rmask, other=-1)
            for a in tl.static_range(NUM_ADAPTERS):
                amask = rmask & (aid == a)
                if tl.sum(amask.to(tl.int32), axis=0) > 0:
                    r_a = tl.load(AdapterRanks + a)
                    s_a = tl.load(LoraScales + a).to(tl.float32)
                    rk_mask = rs < r_a
                    h_ptr = HTok + t_idx[:, None] * (2 * r_max) + is_up * r_max + rs[None, :]
                    b_ptr = GateUpB + ((a * e_local + e) * two_f + offs_n[:, None]) * r_max + rs[None, :]
                    if IS_FP32:
                        h_t = tl.load(h_ptr, mask=amask[:, None] & rk_mask[None, :], other=0.0).to(tl.float32) * s_a
                        b_t = tl.load(b_ptr, mask=mask_n[:, None] & rk_mask[None, :], other=0.0).to(tl.float32)
                        acc = tl.dot(h_t, tl.trans(b_t), acc, allow_tf32=False)
                    else:
                        h_t = (tl.load(h_ptr, mask=amask[:, None] & rk_mask[None, :], other=0.0).to(tl.float32) * s_a).to(tl.bfloat16)
                        b_t = tl.load(b_ptr, mask=mask_n[:, None] & rk_mask[None, :], other=0.0).to(tl.bfloat16)
                        acc = tl.dot(h_t, tl.trans(b_t), acc)

            tl.store(GU + rows[:, None] * two_f + offs_n[None, :], acc, mask=rmask[:, None] & mask_n[None, :])

    @triton.jit
    def _routed_swiglu_fwd_kernel(
        GU,
        Gamma,
        Offsets,
        Act,
        f_dim,
        e_local,
        gate_cap,
        up_cap,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        n_valid = tl.load(Offsets + e_local).to(tl.int64)
        if pid_m * BM >= n_valid:
            return

        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        mask = (rows < n_valid)[:, None] & (cols < f_dim)[None, :]
        two_f = 2 * f_dim

        g = tl.load(GU + rows[:, None] * two_f + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU + rows[:, None] * two_f + f_dim + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gam = tl.load(Gamma + rows, mask=rows < n_valid, other=0.0).to(tl.float32)

        tg = 2.0 * tl.sigmoid(2.0 * (g / gate_cap)) - 1.0
        tu = 2.0 * tl.sigmoid(2.0 * (u / up_cap)) - 1.0
        sig = tl.sigmoid(g)
        act = (gate_cap * tg) * sig * (up_cap * tu) * gam[:, None]
        tl.store(Act + rows[:, None] * f_dim + cols[None, :], act, mask=mask)

    @triton.jit
    def _q4_w2_fwd_kernel(
        Act,
        W2Q,
        W2S,
        Offsets,
        YRouted,
        d_model,
        f_dim,
        split_m,
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_m = tl.program_id(2).to(tl.int64)

        start = tl.load(Offsets + e).to(tl.int64)
        end = tl.load(Offsets + e + 1).to(tl.int64)
        if start + pid_m * BM >= end:
            return

        offs_d = pid_n * BN + tl.arange(0, BN)
        mask_d = offs_d < d_model
        half_f = f_dim // 2
        num_g = f_dim // 64
        offs_bh = tl.arange(0, 32)
        offs_k = tl.arange(0, 64)

        for m_base in range(start + pid_m * BM, end, split_m * BM):
            rows = m_base + tl.arange(0, BM)
            rmask = rows < end
            acc = tl.zeros([BM, BN], dtype=tl.float32)

            for k_grp in range(0, num_g):
                b0 = k_grp * 32
                k0 = k_grp * 64
                w_ptr = W2Q + (e * d_model + offs_d[:, None]) * half_f + (b0 + offs_bh[None, :])
                packed = tl.load(w_ptr, mask=mask_d[:, None], other=0x88).to(tl.int32)
                lo = (packed & 0x0F) - 8
                hi = (packed >> 4) - 8
                sc = tl.load(W2S + (e * d_model + offs_d) * num_g + k_grp, mask=mask_d, other=0.0)
                w_bf16 = tl.reshape(tl.join(lo, hi), [BN, 64]).to(tl.bfloat16) * sc[:, None]

                a_ptr = Act + rows[:, None] * f_dim + (k0 + offs_k[None, :])
                if IS_FP32:
                    a_tile = tl.load(a_ptr, mask=rmask[:, None], other=0.0).to(tl.float32)
                    acc = tl.dot(a_tile, tl.trans(w_bf16.to(tl.float32)), acc, allow_tf32=False)
                else:
                    a_tile = tl.load(a_ptr, mask=rmask[:, None], other=0.0).to(tl.bfloat16)
                    acc = tl.dot(a_tile, tl.trans(w_bf16), acc)

            tl.store(YRouted + rows[:, None] * d_model + offs_d[None, :], acc, mask=rmask[:, None] & mask_d[None, :])

    @triton.jit
    def _down_lora_a_fwd_kernel(
        Act,
        DownA,
        TokIdx,
        AdapterId,
        AdapterRanks,
        Offsets,
        InnerRouted,
        f_dim,
        e_local,
        r_max,
        split_m,
        NUM_ADAPTERS: tl.constexpr,
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
        R_PAD: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        start = tl.load(Offsets + e).to(tl.int64)
        end = tl.load(Offsets + e + 1).to(tl.int64)
        if start + pid_m * BM >= end:
            return

        rs = tl.arange(0, R_PAD)
        offs_k = tl.arange(0, 64)

        for m_base in range(start + pid_m * BM, end, split_m * BM):
            rows = m_base + tl.arange(0, BM)
            rmask = rows < end
            t_idx = tl.load(TokIdx + rows, mask=rmask, other=0).to(tl.int64)
            aid = tl.load(AdapterId + t_idx, mask=rmask, other=-1)
            total_inner = tl.zeros([BM, R_PAD], dtype=tl.float32)

            for a in tl.static_range(NUM_ADAPTERS):
                amask = rmask & (aid == a)
                if tl.sum(amask.to(tl.int32), axis=0) > 0:
                    r_a = tl.load(AdapterRanks + a)
                    rk_mask = rs < r_a
                    acc_a = tl.zeros([BM, R_PAD], dtype=tl.float32)
                    for k0 in range(0, f_dim, 64):
                        kmask = (k0 + offs_k) < f_dim
                        act_ptr = Act + rows[:, None] * f_dim + (k0 + offs_k[None, :])
                        da_ptr = DownA + ((a * e_local + e) * r_max + rs[:, None]) * f_dim + (k0 + offs_k[None, :])
                        if IS_FP32:
                            at = tl.load(act_ptr, mask=amask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
                            dat = tl.load(da_ptr, mask=rk_mask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
                            acc_a = tl.dot(at, tl.trans(dat), acc_a, allow_tf32=False)
                        else:
                            at = tl.load(act_ptr, mask=amask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
                            dat = tl.load(da_ptr, mask=rk_mask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
                            acc_a = tl.dot(at, tl.trans(dat), acc_a)
                    total_inner += tl.where(amask[:, None] & rk_mask[None, :], acc_a, 0.0)

            tl.store(InnerRouted + rows[:, None] * r_max + rs[None, :], total_inner, mask=rmask[:, None] & (rs < r_max)[None, :])

    @triton.jit
    def _q4_grouped_bwd_dx_kernel(
        DY,
        WQ,
        WS,
        Offsets,
        DX,
        out_dim,
        in_dim,
        split_m,
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
    ):
        """Generic Tensor-Core backward `DX[rows, in] = DY[rows, out] @ dequant(WQ[e, out, in])`."""
        e = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)  # exact 64-col scale group along in_dim!
        pid_m = tl.program_id(2).to(tl.int64)

        start = tl.load(Offsets + e).to(tl.int64)
        end = tl.load(Offsets + e + 1).to(tl.int64)
        if start + pid_m * BM >= end:
            return

        offs_in = pid_n * 64 + tl.arange(0, 64)
        mask_in = offs_in < in_dim
        half_in = in_dim // 2
        num_g = in_dim // 64
        b0 = pid_n * 32
        offs_bh = tl.arange(0, 32)
        offs_bk = tl.arange(0, 32)

        for m_base in range(start + pid_m * BM, end, split_m * BM):
            rows = m_base + tl.arange(0, BM)
            rmask = rows < end
            acc = tl.zeros([BM, 64], dtype=tl.float32)

            for o0 in range(0, out_dim, 32):
                offs_o = o0 + offs_bk
                mask_o = offs_o < out_dim
                w_ptr = WQ + (e * out_dim + offs_o[:, None]) * half_in + (b0 + offs_bh[None, :])
                packed = tl.load(w_ptr, mask=mask_o[:, None], other=0x88).to(tl.int32)
                lo = (packed & 0x0F) - 8
                hi = (packed >> 4) - 8
                sc = tl.load(WS + (e * out_dim + offs_o) * num_g + pid_n, mask=mask_o, other=0.0)
                w_bf16 = tl.reshape(tl.join(lo, hi), [32, 64]).to(tl.bfloat16) * sc[:, None]

                dy_ptr = DY + rows[:, None] * out_dim + offs_o[None, :]
                if IS_FP32:
                    dy_tile = tl.load(dy_ptr, mask=rmask[:, None] & mask_o[None, :], other=0.0).to(tl.float32)
                    acc = tl.dot(dy_tile, w_bf16.to(tl.float32), acc, allow_tf32=False)
                else:
                    dy_tile = tl.load(dy_ptr, mask=rmask[:, None] & mask_o[None, :], other=0.0).to(tl.bfloat16)
                    acc = tl.dot(dy_tile, w_bf16, acc)

            tl.store(DX + rows[:, None] * in_dim + offs_in[None, :], acc, mask=rmask[:, None] & mask_in[None, :])

    @triton.jit
    def _routed_swiglu_bwd_kernel(
        GU,
        Gamma,
        DAct,
        Offsets,
        DGU,
        f_dim,
        e_local,
        gate_cap,
        up_cap,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        n_valid = tl.load(Offsets + e_local).to(tl.int64)
        if pid_m * BM >= n_valid:
            return

        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        mask = (rows < n_valid)[:, None] & (cols < f_dim)[None, :]
        two_f = 2 * f_dim

        g = tl.load(GU + rows[:, None] * two_f + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU + rows[:, None] * two_f + f_dim + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        da = tl.load(DAct + rows[:, None] * f_dim + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gam = tl.load(Gamma + rows, mask=rows < n_valid, other=0.0).to(tl.float32)

        dout = da * gam[:, None]
        tg = 2.0 * tl.sigmoid(2.0 * (g / gate_cap)) - 1.0
        tu = 2.0 * tl.sigmoid(2.0 * (u / up_cap)) - 1.0
        sig = tl.sigmoid(g)
        g_cap = gate_cap * tg
        u_cap = up_cap * tu

        dg = dout * u_cap * ((1.0 - tg * tg) * sig + g_cap * sig * (1.0 - sig))
        du = dout * (g_cap * sig) * (1.0 - tu * tu)
        tl.store(DGU + rows[:, None] * two_f + cols[None, :], dg, mask=mask)
        tl.store(DGU + rows[:, None] * two_f + f_dim + cols[None, :], du, mask=mask)

    @triton.jit
    def _down_lora_a_bwd_kernel(
        DInnerRouted,
        Act,
        DownA,
        TokIdx,
        AdapterId,
        AdapterRanks,
        Offsets,
        DAct,
        DDownA,
        f_dim,
        e_local,
        r_max,
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        R_PAD: tl.constexpr,
    ):
        """Adds LoRA gradient into `DAct[rows, cols]` AND writes `DDownA[a, e, :r_max, cols]`."""
        ae = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        a = ae // e_local
        e = ae % e_local

        cols = pid_n * BN + tl.arange(0, BN)
        mask_c = cols < f_dim
        rs = tl.arange(0, R_PAD)
        r_a = tl.load(AdapterRanks + a)
        rk_mask = rs < r_a

        start = tl.load(Offsets + e).to(tl.int64)
        end = tl.load(Offsets + e + 1).to(tl.int64)
        acc_dw = tl.zeros([R_PAD, BN], dtype=tl.float32)

        if start < end:
            da_ptr = DownA + ((a * e_local + e) * r_max + rs[:, None]) * f_dim + cols[None, :]
            if IS_FP32:
                da_w = tl.load(da_ptr, mask=rk_mask[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            else:
                da_w = tl.load(da_ptr, mask=rk_mask[:, None] & mask_c[None, :], other=0.0).to(tl.bfloat16)

            for m_base in range(start, end, BM):
                rows = m_base + tl.arange(0, BM)
                rmask = rows < end
                t_idx = tl.load(TokIdx + rows, mask=rmask, other=0).to(tl.int64)
                aid = tl.load(AdapterId + t_idx, mask=rmask, other=-1)
                amask = rmask & (aid == a)
                if tl.sum(amask.to(tl.int32), axis=0) > 0:
                    di_ptr = DInnerRouted + rows[:, None] * r_max + rs[None, :]
                    act_ptr = Act + rows[:, None] * f_dim + cols[None, :]
                    if IS_FP32:
                        di = tl.load(di_ptr, mask=amask[:, None] & rk_mask[None, :], other=0.0).to(tl.float32)
                        ac = tl.load(act_ptr, mask=amask[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
                        acc_dw = tl.dot(tl.trans(di), ac, acc_dw, allow_tf32=False)
                        d_add = tl.dot(di, da_w, allow_tf32=False)
                    else:
                        di = tl.load(di_ptr, mask=amask[:, None] & rk_mask[None, :], other=0.0).to(tl.bfloat16)
                        ac = tl.load(act_ptr, mask=amask[:, None] & mask_c[None, :], other=0.0).to(tl.bfloat16)
                        acc_dw = tl.dot(tl.trans(di), ac, acc_dw)
                        d_add = tl.dot(di, da_w)

                    dact_ptr = DAct + rows[:, None] * f_dim + cols[None, :]
                    cur = tl.load(dact_ptr, mask=amask[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
                    tl.store(dact_ptr, cur + d_add, mask=amask[:, None] & mask_c[None, :])

        out_dw = tl.where(rk_mask[:, None] & mask_c[None, :], acc_dw, 0.0)
        ddw_ptr = DDownA + ((a * e_local + e) * r_max + rs[:, None]) * f_dim + cols[None, :]
        tl.store(ddw_ptr, out_dw, mask=(rs < r_max)[:, None] & mask_c[None, :])

    @triton.jit
    def _gu_lora_b_bwd_w_kernel(
        DGU,
        HTok,
        TokIdx,
        AdapterId,
        AdapterRanks,
        LoraScales,
        Offsets,
        DGateUpB,
        f_dim,
        e_local,
        r_max,
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        R_PAD: tl.constexpr,
    ):
        ae = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        a = ae // e_local
        e = ae % e_local

        two_f = 2 * f_dim
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < two_f
        is_up = tl.where(pid_n * BN >= f_dim, 1, 0).to(tl.int64)
        rs = tl.arange(0, R_PAD)
        r_a = tl.load(AdapterRanks + a)
        s_a = tl.load(LoraScales + a).to(tl.float32)
        rk_mask = rs < r_a

        start = tl.load(Offsets + e).to(tl.int64)
        end = tl.load(Offsets + e + 1).to(tl.int64)
        acc_db = tl.zeros([BN, R_PAD], dtype=tl.float32)

        for m_base in range(start, end, BM):
            rows = m_base + tl.arange(0, BM)
            rmask = rows < end
            t_idx = tl.load(TokIdx + rows, mask=rmask, other=0).to(tl.int64)
            aid = tl.load(AdapterId + t_idx, mask=rmask, other=-1)
            amask = rmask & (aid == a)
            if tl.sum(amask.to(tl.int32), axis=0) > 0:
                dgu_ptr = DGU + rows[:, None] * two_f + offs_n[None, :]
                h_ptr = HTok + t_idx[:, None] * (2 * r_max) + is_up * r_max + rs[None, :]
                if IS_FP32:
                    dg = tl.load(dgu_ptr, mask=amask[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
                    ht = tl.load(h_ptr, mask=amask[:, None] & rk_mask[None, :], other=0.0).to(tl.float32) * s_a
                    acc_db = tl.dot(tl.trans(dg), ht, acc_db, allow_tf32=False)
                else:
                    dg = tl.load(dgu_ptr, mask=amask[:, None] & mask_n[None, :], other=0.0).to(tl.bfloat16)
                    ht = (tl.load(h_ptr, mask=amask[:, None] & rk_mask[None, :], other=0.0).to(tl.float32) * s_a).to(tl.bfloat16)
                    acc_db = tl.dot(tl.trans(dg), ht, acc_db)

        out_db = tl.where(mask_n[:, None] & rk_mask[None, :], acc_db, 0.0)
        db_ptr = DGateUpB + ((a * e_local + e) * two_f + offs_n[:, None]) * r_max + rs[None, :]
        tl.store(db_ptr, out_db, mask=mask_n[:, None] & (rs < r_max)[None, :])

    @triton.jit
    def _gu_lora_b_bwd_dh_kernel(
        DGU,
        GateUpB,
        TokIdx,
        AdapterId,
        AdapterRanks,
        LoraScales,
        Offsets,
        DHRouted,
        f_dim,
        e_local,
        r_max,
        split_m,
        NUM_ADAPTERS: tl.constexpr,
        IS_FP32: tl.constexpr,
        BM: tl.constexpr,
        R_PAD: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        is_up = tl.program_id(1).to(tl.int64)
        pid_m = tl.program_id(2).to(tl.int64)

        start = tl.load(Offsets + e).to(tl.int64)
        end = tl.load(Offsets + e + 1).to(tl.int64)
        if start + pid_m * BM >= end:
            return

        two_f = 2 * f_dim
        rs = tl.arange(0, R_PAD)
        offs_k = tl.arange(0, 64)

        for m_base in range(start + pid_m * BM, end, split_m * BM):
            rows = m_base + tl.arange(0, BM)
            rmask = rows < end
            t_idx = tl.load(TokIdx + rows, mask=rmask, other=0).to(tl.int64)
            aid = tl.load(AdapterId + t_idx, mask=rmask, other=-1)
            total_dh = tl.zeros([BM, R_PAD], dtype=tl.float32)

            for a in tl.static_range(NUM_ADAPTERS):
                amask = rmask & (aid == a)
                if tl.sum(amask.to(tl.int32), axis=0) > 0:
                    r_a = tl.load(AdapterRanks + a)
                    s_a = tl.load(LoraScales + a).to(tl.float32)
                    rk_mask = rs < r_a
                    acc_dh = tl.zeros([BM, R_PAD], dtype=tl.float32)
                    for k0 in range(0, f_dim, 64):
                        col_n = is_up * f_dim + k0 + offs_k
                        kmask = (k0 + offs_k) < f_dim
                        dgu_ptr = DGU + rows[:, None] * two_f + col_n[None, :]
                        b_ptr = GateUpB + ((a * e_local + e) * two_f + col_n[:, None]) * r_max + rs[None, :]
                        if IS_FP32:
                            dg = tl.load(dgu_ptr, mask=amask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
                            bt = tl.load(b_ptr, mask=kmask[:, None] & rk_mask[None, :], other=0.0).to(tl.float32)
                            acc_dh = tl.dot(dg, bt, acc_dh, allow_tf32=False)
                        else:
                            dg = tl.load(dgu_ptr, mask=amask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
                            bt = tl.load(b_ptr, mask=kmask[:, None] & rk_mask[None, :], other=0.0).to(tl.bfloat16)
                            acc_dh = tl.dot(dg, bt, acc_dh)
                    total_dh += tl.where(amask[:, None] & rk_mask[None, :], acc_dh * s_a, 0.0)

            dh_ptr = DHRouted + rows[:, None] * (2 * r_max) + is_up * r_max + rs[None, :]
            tl.store(dh_ptr, total_dh, mask=rmask[:, None] & (rs < r_max)[None, :])


# ---------------------------------------------------------------------------
# Differentiable Autograd Wrapper (Triton on GPU + Symbolic-Safe CPU Fallback)
# ---------------------------------------------------------------------------
class _RoutedMoELoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w13_q: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_q: torch.Tensor,
        w2_scales: torch.Tensor,
        gate_up_lora_a: torch.Tensor,
        gate_up_lora_b: torch.Tensor,
        down_lora_a: torch.Tensor,
        down_lora_b: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        adapter_id: torch.Tensor,
        adapter_ranks: tuple[int, ...],
        lora_scales: torch.Tensor,
        ep_rank: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        n_tokens, d_model = x.shape
        if n_tokens == 0:
            ctx.empty = True
            ctx.shapes = (x.shape, gate_up_lora_a.shape, gate_up_lora_b.shape, down_lora_a.shape, down_lora_b.shape)
            ctx.dtypes = (x.dtype, gate_up_lora_a.dtype, gate_up_lora_b.dtype, down_lora_a.dtype, down_lora_b.dtype)
            ctx.device = x.device
            return torch.zeros_like(x)
        ctx.empty = False

        e_local, two_f, _ = w13_q.shape
        f_dim = two_f // 2
        top_k = topk_ids.shape[1]
        m_rows = n_tokens * top_k
        num_adapters = len(adapter_ranks)
        r_max = down_lora_b.shape[-1]
        is_fp32 = x.dtype == torch.float32
        comp_dtype = torch.float32 if is_fp32 else torch.bfloat16

        x_c = x.contiguous()
        gu_a_c = gate_up_lora_a.contiguous()
        gu_b_c = gate_up_lora_b.contiguous()
        dn_a_c = down_lora_a.contiguous()
        dn_b_c = down_lora_b.contiguous()
        aid_c = adapter_id.contiguous().to(torch.int32)
        scales_c = lora_scales.contiguous().float()

        ranks_i32, rmask = _get_adapter_meta(x.device, adapter_ranks, r_max)
        rmask2 = torch.cat((rmask, rmask), dim=1)  # [A, 2 * R_max]

        # Pure device-side routing sort & expert offsets (zero host sync -> CUDAGraph & symbolic-trace safe!)
        flat_e = topk_ids.reshape(-1).to(torch.int32) - ep_rank[0].to(torch.int32) * e_local
        is_local = (flat_e >= 0) & (flat_e < e_local)
        sort_key = torch.where(is_local, flat_e, e_local)
        perm = torch.argsort(sort_key, stable=True)
        sorted_key = sort_key[perm]
        offsets = torch.searchsorted(
            sorted_key, torch.arange(e_local + 1, device=x.device, dtype=sorted_key.dtype)
        ).to(torch.int32)
        tok_idx = (perm // top_k).to(torch.int32).contiguous()
        gamma_sorted = topk_weights.reshape(-1)[perm].float().contiguous()

        # Shared outer input LoRA projection per token: [T, 2 * R_max]
        safe_aid = aid_c.clamp_min(0).long()
        has_lora = (aid_c >= 0).to(comp_dtype).unsqueeze(-1)
        gu_a_masked = (gu_a_c.float() * rmask2.unsqueeze(-1)).to(comp_dtype)
        h_tok = torch.bmm(x_c.to(comp_dtype).unsqueeze(1), gu_a_masked[safe_aid].transpose(1, 2)).squeeze(1) * has_lora
        h_tok = h_tok.contiguous()

        use_triton = HAS_TRITON and x_c.is_cuda and num_adapters == 4 and (d_model % 64 == 0) and (f_dim % 64 == 0)
        if use_triton:
            r_pad = max(32, triton.next_power_of_2(r_max))
            split_m = max(1, min(8, triton.cdiv(m_rows, max(1, e_local) * 32)))
            gu = torch.zeros((m_rows, two_f), device=x.device, dtype=comp_dtype)
            act = torch.zeros((m_rows, f_dim), device=x.device, dtype=comp_dtype)
            y_routed = torch.zeros((m_rows, d_model), device=x.device, dtype=comp_dtype)
            inner_routed = torch.zeros((m_rows, r_max), device=x.device, dtype=torch.float32)

            _q4_w13_lora_fwd_kernel[(e_local, two_f // 64, split_m)](
                x_c,
                w13_q.contiguous(),
                w13_scales.contiguous(),
                h_tok,
                gu_b_c,
                tok_idx,
                aid_c,
                ranks_i32,
                scales_c,
                offsets,
                gu,
                d_model,
                f_dim,
                e_local,
                r_max,
                split_m,
                NUM_ADAPTERS=4,
                IS_FP32=is_fp32,
                BM=32,
                BN=64,
                R_PAD=r_pad,
            )
            _routed_swiglu_fwd_kernel[(triton.cdiv(m_rows, 32), f_dim // 64)](
                gu, gamma_sorted, offsets, act, f_dim, e_local, float(gate_cap), float(up_cap), BM=32, BN=64
            )
            _q4_w2_fwd_kernel[(e_local, d_model // 64, split_m)](
                act,
                w2_q.contiguous(),
                w2_scales.contiguous(),
                offsets,
                y_routed,
                d_model,
                f_dim,
                split_m,
                IS_FP32=is_fp32,
                BM=32,
                BN=64,
            )
            _down_lora_a_fwd_kernel[(e_local, split_m)](
                act,
                dn_a_c,
                tok_idx,
                aid_c,
                ranks_i32,
                offsets,
                inner_routed,
                f_dim,
                e_local,
                r_max,
                split_m,
                NUM_ADAPTERS=4,
                IS_FP32=is_fp32,
                BM=32,
                R_PAD=r_pad,
            )
        else:
            # Low-memory per-expert on-the-fly dequant fallback (zero host sync -> symbolic-trace safe!)
            row_arange = torch.arange(m_rows, device=x.device, dtype=torch.int32)
            x_routed = x_c[tok_idx.long()].to(comp_dtype)
            h_routed = h_tok[tok_idx.long()]
            aid_routed = aid_c[tok_idx.long()]
            gu_f32 = torch.zeros((m_rows, two_f), device=x.device, dtype=torch.float32)

            for e in range(e_local):
                in_e = ((row_arange >= offsets[e]) & (row_arange < offsets[e + 1])).unsqueeze(-1)
                w13_e = _dequant_single_expert(w13_q[e], w13_scales[e], comp_dtype)
                base_gu = F.linear(x_routed, w13_e).float()
                for a in range(num_adapters):
                    r_a = adapter_ranks[a]
                    in_ea = in_e & (aid_routed == a).unsqueeze(-1)
                    s_a = scales_c[a]
                    dg = F.linear(h_routed[:, :r_a], gu_b_c[a, e, :f_dim, :r_a].to(comp_dtype)).float()
                    du = F.linear(h_routed[:, r_max : r_max + r_a], gu_b_c[a, e, f_dim:, :r_a].to(comp_dtype)).float()
                    base_gu = base_gu + torch.where(in_ea, s_a * torch.cat((dg, du), dim=-1), 0.0)
                gu_f32 = gu_f32 + torch.where(in_e, base_gu, 0.0)
                del w13_e

            valid_r = (row_arange < offsets[e_local]).unsqueeze(-1)
            g_part, u_part = gu_f32[:, :f_dim], gu_f32[:, f_dim:]
            act = (
                gate_cap
                * torch.tanh(g_part / gate_cap)
                * torch.sigmoid(g_part)
                * up_cap
                * torch.tanh(u_part / up_cap)
                * gamma_sorted.unsqueeze(-1)
                * valid_r
            ).to(comp_dtype)
            gu = gu_f32.to(comp_dtype)

            y_routed_f = torch.zeros((m_rows, d_model), device=x.device, dtype=torch.float32)
            inner_routed = torch.zeros((m_rows, r_max), device=x.device, dtype=torch.float32)
            for e in range(e_local):
                in_e = ((row_arange >= offsets[e]) & (row_arange < offsets[e + 1])).unsqueeze(-1)
                w2_e = _dequant_single_expert(w2_q[e], w2_scales[e], comp_dtype)
                y_routed_f = y_routed_f + torch.where(in_e, F.linear(act, w2_e).float(), 0.0)
                del w2_e
                for a in range(num_adapters):
                    r_a = adapter_ranks[a]
                    in_ea = in_e & (aid_routed == a).unsqueeze(-1)
                    da_part = F.linear(act, dn_a_c[a, e, :r_a, :].to(comp_dtype)).float()
                    if r_a < r_max:
                        da_part = F.pad(da_part, (0, r_max - r_a))
                    inner_routed = inner_routed + torch.where(in_ea, da_part, 0.0)
            y_routed = y_routed_f.to(comp_dtype)

        tok_idx_long = tok_idx.long()
        y_out = torch.zeros((n_tokens, d_model), device=x.device, dtype=torch.float32)
        y_out.index_add_(0, tok_idx_long, y_routed.float())

        inner_tok = torch.zeros((n_tokens, r_max), device=x.device, dtype=torch.float32)
        inner_tok.index_add_(0, tok_idx_long, inner_routed)

        dn_b_scaled = (dn_b_c.float() * (rmask * scales_c.unsqueeze(-1)).unsqueeze(1)).to(comp_dtype)
        y_lora = torch.bmm(inner_tok.to(comp_dtype).unsqueeze(1), dn_b_scaled[safe_aid].transpose(1, 2)).squeeze(1)
        y_out = y_out + y_lora.float() * (aid_c >= 0).float().unsqueeze(-1)

        if any(ctx.needs_input_grad):
            ctx.save_for_backward(
                x_c,
                w13_q,
                w13_scales,
                w2_q,
                w2_scales,
                gu_a_c,
                gu_b_c,
                dn_a_c,
                dn_b_c,
                h_tok,
                gu,
                act,
                inner_tok.to(comp_dtype),
                tok_idx,
                aid_c,
                offsets,
                gamma_sorted,
                scales_c,
            )
            ctx.adapter_ranks = tuple(adapter_ranks)
            ctx.gate_cap = float(gate_cap)
            ctx.up_cap = float(up_cap)
            ctx.use_triton = use_triton

        return y_out.to(x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if ctx.empty:
            xs, guas, gubs, dnas, dnbs = ctx.shapes
            xd, guad, gubd, dnad, dnbd = ctx.dtypes
            dev = ctx.device
            return (
                torch.zeros(xs, device=dev, dtype=xd),
                None,
                None,
                None,
                None,
                torch.zeros(guas, device=dev, dtype=guad),
                torch.zeros(gubs, device=dev, dtype=gubd),
                torch.zeros(dnas, device=dev, dtype=dnad),
                torch.zeros(dnbs, device=dev, dtype=dnbd),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        (
            x_c,
            w13_q,
            w13_scales,
            w2_q,
            w2_scales,
            gu_a_c,
            gu_b_c,
            dn_a_c,
            dn_b_c,
            h_tok,
            gu,
            act,
            inner_tok,
            tok_idx,
            aid_c,
            offsets,
            gamma_sorted,
            scales_c,
        ) = ctx.saved_tensors

        adapter_ranks = ctx.adapter_ranks
        num_adapters = len(adapter_ranks)
        n_tokens, d_model = x_c.shape
        e_local, two_f, _ = w13_q.shape
        f_dim = two_f // 2
        m_rows = tok_idx.shape[0]
        r_max = dn_b_c.shape[-1]
        is_fp32 = x_c.dtype == torch.float32
        comp_dtype = torch.float32 if is_fp32 else torch.bfloat16

        ranks_i32, rmask = _get_adapter_meta(x_c.device, adapter_ranks, r_max)
        rmask2 = torch.cat((rmask, rmask), dim=1)

        dy_c = dy.contiguous().to(comp_dtype)
        tok_idx_long = tok_idx.long()

        # 1. Shared-outer `down_lora_b` backward & `d_inner_tok`
        d_down_b = torch.zeros_like(dn_b_c, dtype=torch.float32)
        d_inner_tok = torch.zeros((n_tokens, r_max), device=x_c.device, dtype=comp_dtype)
        for a in range(num_adapters):
            r_a = adapter_ranks[a]
            sel = aid_c == a
            s_a = scales_c[a]
            dy_a = dy_c * sel.to(comp_dtype).unsqueeze(-1)
            d_down_b[a, :, :r_a] = s_a * (dy_a.float().t() @ inner_tok[:, :r_a].float())
            d_in_a = s_a * (dy_a @ dn_b_c[a, :, :r_a].to(comp_dtype))
            if r_a < r_max:
                d_in_a = F.pad(d_in_a, (0, r_max - r_a))
            d_inner_tok = d_inner_tok + d_in_a

        row_valid = (torch.arange(m_rows, device=x_c.device, dtype=torch.int32) < offsets[e_local]).to(comp_dtype).unsqueeze(-1)
        dy_routed = (dy_c[tok_idx_long] * row_valid).contiguous()
        d_inner_routed = (d_inner_tok[tok_idx_long] * row_valid).contiguous()

        if ctx.use_triton:
            r_pad = max(32, triton.next_power_of_2(r_max))
            split_m = max(1, min(8, triton.cdiv(m_rows, max(1, e_local) * 32)))

            d_act = torch.zeros((m_rows, f_dim), device=x_c.device, dtype=comp_dtype)
            d_down_a = torch.zeros_like(dn_a_c)
            d_gu = torch.zeros((m_rows, two_f), device=x_c.device, dtype=comp_dtype)
            dx_routed = torch.zeros((m_rows, d_model), device=x_c.device, dtype=comp_dtype)
            d_gu_b = torch.zeros_like(gu_b_c)
            dh_routed = torch.zeros((m_rows, 2 * r_max), device=x_c.device, dtype=comp_dtype)

            _q4_grouped_bwd_dx_kernel[(e_local, f_dim // 64, split_m)](
                dy_routed,
                w2_q.contiguous(),
                w2_scales.contiguous(),
                offsets,
                d_act,
                d_model,
                f_dim,
                split_m,
                IS_FP32=is_fp32,
                BM=32,
            )
            _down_lora_a_bwd_kernel[(num_adapters * e_local, f_dim // 64)](
                d_inner_routed,
                act,
                dn_a_c,
                tok_idx,
                aid_c,
                ranks_i32,
                offsets,
                d_act,
                d_down_a,
                f_dim,
                e_local,
                r_max,
                IS_FP32=is_fp32,
                BM=32,
                BN=64,
                R_PAD=r_pad,
            )
            _routed_swiglu_bwd_kernel[(triton.cdiv(m_rows, 32), f_dim // 64)](
                gu, gamma_sorted, d_act, offsets, d_gu, f_dim, e_local, ctx.gate_cap, ctx.up_cap, BM=32, BN=64
            )
            _q4_grouped_bwd_dx_kernel[(e_local, d_model // 64, split_m)](
                d_gu,
                w13_q.contiguous(),
                w13_scales.contiguous(),
                offsets,
                dx_routed,
                two_f,
                d_model,
                split_m,
                IS_FP32=is_fp32,
                BM=32,
            )
            _gu_lora_b_bwd_w_kernel[(num_adapters * e_local, two_f // 64)](
                d_gu,
                h_tok,
                tok_idx,
                aid_c,
                ranks_i32,
                scales_c,
                offsets,
                d_gu_b,
                f_dim,
                e_local,
                r_max,
                IS_FP32=is_fp32,
                BM=32,
                BN=64,
                R_PAD=r_pad,
            )
            _gu_lora_b_bwd_dh_kernel[(e_local, 2, split_m)](
                d_gu,
                gu_b_c,
                tok_idx,
                aid_c,
                ranks_i32,
                scales_c,
                offsets,
                dh_routed,
                f_dim,
                e_local,
                r_max,
                split_m,
                NUM_ADAPTERS=4,
                IS_FP32=is_fp32,
                BM=32,
                R_PAD=r_pad,
            )
        else:
            row_arange = torch.arange(m_rows, device=x_c.device, dtype=torch.int32)
            aid_routed = aid_c[tok_idx_long]
            h_routed = h_tok[tok_idx_long]

            d_act_f = torch.zeros((m_rows, f_dim), device=x_c.device, dtype=torch.float32)
            d_down_a_f = torch.zeros_like(dn_a_c, dtype=torch.float32)
            for e in range(e_local):
                in_e = (row_arange >= offsets[e]) & (row_arange < offsets[e + 1])
                w2_e = _dequant_single_expert(w2_q[e], w2_scales[e], comp_dtype)
                d_act_f = d_act_f + torch.where(in_e.unsqueeze(-1), (dy_routed @ w2_e).float(), 0.0)
                del w2_e
                for a in range(num_adapters):
                    r_a = adapter_ranks[a]
                    in_ea = (in_e & (aid_routed == a)).float().unsqueeze(-1)
                    di_ea = d_inner_routed[:, :r_a].float() * in_ea
                    ac_ea = act.float() * in_ea
                    d_down_a_f[a, e, :r_a, :] = di_ea.t() @ ac_ea
                    d_act_f = d_act_f + (di_ea.to(comp_dtype) @ dn_a_c[a, e, :r_a, :].to(comp_dtype)).float()

            d_down_a = d_down_a_f.to(dn_a_c.dtype)

            g_f = gu[:, :f_dim].float()
            u_f = gu[:, f_dim:].float()
            dout_sw = d_act_f.to(comp_dtype).float() * gamma_sorted.unsqueeze(-1) * row_valid.float()
            tg = torch.tanh(g_f / ctx.gate_cap)
            tu = torch.tanh(u_f / ctx.up_cap)
            sig = torch.sigmoid(g_f)
            gc = ctx.gate_cap * tg
            uc = ctx.up_cap * tu
            dg_f = dout_sw * uc * ((1.0 - tg * tg) * sig + gc * sig * (1.0 - sig))
            du_f = dout_sw * (gc * sig) * (1.0 - tu * tu)
            d_gu = torch.cat((dg_f, du_f), dim=-1).to(comp_dtype)

            dx_routed_f = torch.zeros((m_rows, d_model), device=x_c.device, dtype=torch.float32)
            d_gu_b_f = torch.zeros_like(gu_b_c, dtype=torch.float32)
            dh_routed_f = torch.zeros((m_rows, 2 * r_max), device=x_c.device, dtype=torch.float32)

            for e in range(e_local):
                in_e = (row_arange >= offsets[e]) & (row_arange < offsets[e + 1])
                w13_e = _dequant_single_expert(w13_q[e], w13_scales[e], comp_dtype)
                dx_routed_f = dx_routed_f + torch.where(in_e.unsqueeze(-1), (d_gu @ w13_e).float(), 0.0)
                del w13_e
                for a in range(num_adapters):
                    r_a = adapter_ranks[a]
                    s_a = scales_c[a]
                    in_ea = (in_e & (aid_routed == a)).float().unsqueeze(-1)
                    dgu_ea = d_gu.float() * in_ea
                    hg_ea = h_routed[:, :r_a].float() * in_ea
                    hu_ea = h_routed[:, r_max : r_max + r_a].float() * in_ea
                    d_gu_b_f[a, e, :f_dim, :r_a] = s_a * (dgu_ea[:, :f_dim].t() @ hg_ea)
                    d_gu_b_f[a, e, f_dim:, :r_a] = s_a * (dgu_ea[:, f_dim:].t() @ hu_ea)

                    dh_g = s_a * (dgu_ea[:, :f_dim].to(comp_dtype) @ gu_b_c[a, e, :f_dim, :r_a].to(comp_dtype)).float()
                    dh_u = s_a * (dgu_ea[:, f_dim:].to(comp_dtype) @ gu_b_c[a, e, f_dim:, :r_a].to(comp_dtype)).float()
                    dh_routed_f[:, :r_a] += dh_g
                    dh_routed_f[:, r_max : r_max + r_a] += dh_u

            dx_routed = dx_routed_f.to(comp_dtype)
            d_gu_b = d_gu_b_f.to(gu_b_c.dtype)
            dh_routed = dh_routed_f.to(comp_dtype)

        dx_tok = torch.zeros((n_tokens, d_model), device=x_c.device, dtype=torch.float32)
        dx_tok.index_add_(0, tok_idx_long, dx_routed.float())

        dh_tok = torch.zeros((n_tokens, 2 * r_max), device=x_c.device, dtype=torch.float32)
        dh_tok.index_add_(0, tok_idx_long, dh_routed.float())

        d_gu_a = torch.zeros_like(gu_a_c, dtype=torch.float32)
        for a in range(num_adapters):
            sel = (aid_c == a).float().unsqueeze(-1)
            dh_a = (dh_tok * sel) * rmask2[a].unsqueeze(0)
            d_gu_a[a] = dh_a.t() @ x_c.float()
            dx_tok = dx_tok + (dh_a.to(comp_dtype) @ gu_a_c[a].to(comp_dtype)).float()

        return (
            dx_tok.to(x_c.dtype),
            None,
            None,
            None,
            None,
            d_gu_a.to(gu_a_c.dtype),
            d_gu_b,
            d_down_a,
            d_down_b.to(dn_b_c.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def routed_moe_lora_forward(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q: torch.Tensor,
    w2_scales: torch.Tensor,
    gate_up_lora_a: torch.Tensor,
    gate_up_lora_b: torch.Tensor,
    down_lora_a: torch.Tensor,
    down_lora_b: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    adapter_id: torch.Tensor,
    adapter_ranks: tuple[int, ...],
    lora_scales: torch.Tensor,
    ep_rank: torch.Tensor,
    *,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    return _RoutedMoELoRAFn.apply(
        x,
        w13_q,
        w13_scales,
        w2_q,
        w2_scales,
        gate_up_lora_a,
        gate_up_lora_b,
        down_lora_a,
        down_lora_b,
        topk_ids,
        topk_weights,
        adapter_id,
        adapter_ranks,
        lora_scales,
        ep_rank,
        float(gate_cap),
        float(up_cap),
    )
