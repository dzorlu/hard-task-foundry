"""Fused Triton + custom autograd training kernels for packed Inkling-2 custom ops."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


@dataclass
class Inkling2OpsConfig:
    num_heads: int = 24
    head_dim: int = 64
    d_ff: int = 4608
    conv_kernel_size: int = 4
    qk_clip_tau: float = 8.0
    qk_clip_eps: float = 1e-6
    gate_cap: float = 4.0
    up_cap: float = 25.0
    seed: int = 0


# ---------------------------------------------------------------------------
# Triton GPU Kernels (Forward + Backward)
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _softcapped_swiglu_fwd_kernel(
        GateUp,
        Out,
        D,
        stride_gu,
        stride_out,
        gate_cap,
        up_cap,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D
        g = tl.load(GateUp + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GateUp + row * stride_gu + D + cols, mask=mask, other=0.0).to(tl.float32)
        tg = 2.0 * tl.sigmoid(2.0 * (g / gate_cap)) - 1.0
        tu = 2.0 * tl.sigmoid(2.0 * (u / up_cap)) - 1.0
        sig = tl.sigmoid(g)
        y = (gate_cap * tg) * sig * (up_cap * tu)
        tl.store(Out + row * stride_out + cols, y, mask=mask)

    @triton.jit
    def _softcapped_swiglu_bwd_kernel(
        GateUp,
        DOut,
        DGateUp,
        D,
        stride_gu,
        stride_dout,
        stride_dgu,
        gate_cap,
        up_cap,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D
        g = tl.load(GateUp + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GateUp + row * stride_gu + D + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(DOut + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)

        tg = 2.0 * tl.sigmoid(2.0 * (g / gate_cap)) - 1.0
        tu = 2.0 * tl.sigmoid(2.0 * (u / up_cap)) - 1.0
        sig = tl.sigmoid(g)
        g_cap = gate_cap * tg
        u_cap = up_cap * tu

        dg = dout * u_cap * ((1.0 - tg * tg) * sig + g_cap * sig * (1.0 - sig))
        du = dout * (g_cap * sig) * (1.0 - tu * tu)
        tl.store(DGateUp + row * stride_dgu + cols, dg, mask=mask)
        tl.store(DGateUp + row * stride_dgu + D + cols, du, mask=mask)

    @triton.jit
    def _qk_l2_clip_fwd_kernel(
        X,
        Scale,
        Y,
        N,
        H,
        D_h,
        tau,
        eps,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        ns = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        h = tl.program_id(1).to(tl.int64)
        ds = tl.arange(0, BLOCK_D)
        mask_n = ns < N
        mask_d = ds < D_h
        mask = mask_n[:, None] & mask_d[None, :]

        sc = tl.load(Scale + h * D_h + ds, mask=mask_d, other=0.0).to(tl.float32)
        xv = tl.load(X + (ns[:, None] * H + h) * D_h + ds[None, :], mask=mask, other=0.0).to(tl.float32)
        u = xv * sc[None, :]
        sq_sum = tl.sum(u * u, axis=1) + eps
        coeff = tl.minimum(1.0, tau / tl.sqrt(sq_sum))
        y = u * coeff[:, None]
        tl.store(Y + (ns[:, None] * H + h) * D_h + ds[None, :], y, mask=mask)

    @triton.jit
    def _qk_l2_clip_bwd_kernel(
        X,
        Scale,
        DY,
        DX,
        PartialDScale,
        N,
        H,
        D_h,
        rows_per_split,
        tau,
        eps,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        ds = tl.arange(0, BLOCK_D)
        mask_d = ds < D_h

        sc = tl.load(Scale + h * D_h + ds, mask=mask_d, other=0.0).to(tl.float32)
        acc_dsc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row_start = split_id * rows_per_split
        row_end = tl.minimum(N, row_start + rows_per_split)
        for row_base in range(row_start, row_end, BLOCK_N):
            ns = row_base + tl.arange(0, BLOCK_N)
            mask_n = ns < row_end
            mask = mask_n[:, None] & mask_d[None, :]

            xv = tl.load(X + (ns[:, None] * H + h) * D_h + ds[None, :], mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + (ns[:, None] * H + h) * D_h + ds[None, :], mask=mask, other=0.0).to(tl.float32)

            u = xv * sc[None, :]
            sq_sum = tl.sum(u * u, axis=1) + eps
            raw_coeff = tau / tl.sqrt(sq_sum)
            clipped = raw_coeff < 1.0
            coeff = tl.minimum(1.0, raw_coeff)
            dot_ug = tl.sum(u * dy, axis=1)
            du_clip = coeff[:, None] * (dy - (dot_ug / sq_sum)[:, None] * u)
            du = tl.where(clipped[:, None], du_clip, dy)

            dx = du * sc[None, :]
            tl.store(DX + (ns[:, None] * H + h) * D_h + ds[None, :], dx, mask=mask)
            acc_dsc += tl.sum(tl.where(mask, du * xv, 0.0), axis=0)

        tl.store(PartialDScale + (split_id * H + h) * D_h + ds, acc_dsc, mask=mask_d)

    @triton.jit
    def _dyn_sconv_fwd_kernel(
        X,
        SW,
        DW,
        Bos,
        Y,
        N,
        H,
        D_h,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        ns = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        h = tl.program_id(1).to(tl.int64)
        ds = tl.arange(0, BLOCK_D)
        mask_n = ns < N
        mask_d = ds < D_h
        mask = mask_n[:, None] & mask_d[None, :]

        sw_base = SW + (h * D_h + ds) * 4
        sw0 = tl.load(sw_base + 0, mask=mask_d, other=0.0).to(tl.float32)
        sw1 = tl.load(sw_base + 1, mask=mask_d, other=0.0).to(tl.float32)
        sw2 = tl.load(sw_base + 2, mask=mask_d, other=0.0).to(tl.float32)
        sw3 = tl.load(sw_base + 3, mask=mask_d, other=0.0).to(tl.float32)

        bos_n = tl.load(Bos + ns, mask=mask_n, other=0).to(tl.int64)
        x0 = tl.load(X + (ns[:, None] * H + h) * D_h + ds[None, :], mask=mask, other=0.0).to(tl.float32)
        dw0 = tl.load(DW + (ns * H + h) * 4 + 0, mask=mask_n, other=0.0).to(tl.float32)
        acc = x0 + (sw0[None, :] + dw0[:, None]) * x0

        src1 = ns - 1
        v1 = mask_n & (src1 >= bos_n)
        s1 = tl.maximum(src1, 0)
        x1 = tl.load(X + (s1[:, None] * H + h) * D_h + ds[None, :], mask=v1[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        dw1 = tl.load(DW + (ns * H + h) * 4 + 1, mask=v1, other=0.0).to(tl.float32)
        acc += tl.where(v1[:, None], (sw1[None, :] + dw1[:, None]) * x1, 0.0)

        src2 = ns - 2
        v2 = mask_n & (src2 >= bos_n)
        s2 = tl.maximum(src2, 0)
        x2 = tl.load(X + (s2[:, None] * H + h) * D_h + ds[None, :], mask=v2[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        dw2 = tl.load(DW + (ns * H + h) * 4 + 2, mask=v2, other=0.0).to(tl.float32)
        acc += tl.where(v2[:, None], (sw2[None, :] + dw2[:, None]) * x2, 0.0)

        src3 = ns - 3
        v3 = mask_n & (src3 >= bos_n)
        s3 = tl.maximum(src3, 0)
        x3 = tl.load(X + (s3[:, None] * H + h) * D_h + ds[None, :], mask=v3[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        dw3 = tl.load(DW + (ns * H + h) * 4 + 3, mask=v3, other=0.0).to(tl.float32)
        acc += tl.where(v3[:, None], (sw3[None, :] + dw3[:, None]) * x3, 0.0)

        out = acc * (1.0 / 3.0)
        tl.store(Y + (ns[:, None] * H + h) * D_h + ds[None, :], out, mask=mask)

    @triton.jit
    def _dyn_sconv_bwd_kernel(
        X,
        SW,
        DW,
        Bos,
        Eos,
        DY,
        DX,
        DDW,
        PartialDSW,
        N,
        H,
        D_h,
        rows_per_split,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        ds = tl.arange(0, BLOCK_D)
        mask_d = ds < D_h

        sw_base = SW + (h * D_h + ds) * 4
        sw0 = tl.load(sw_base + 0, mask=mask_d, other=0.0).to(tl.float32)
        sw1 = tl.load(sw_base + 1, mask=mask_d, other=0.0).to(tl.float32)
        sw2 = tl.load(sw_base + 2, mask=mask_d, other=0.0).to(tl.float32)
        sw3 = tl.load(sw_base + 3, mask=mask_d, other=0.0).to(tl.float32)

        dsw0 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dsw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dsw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dsw3 = tl.zeros([BLOCK_D], dtype=tl.float32)

        inv_scale = 1.0 / 3.0
        row_start = split_id * rows_per_split
        row_end = tl.minimum(N, row_start + rows_per_split)

        for row_base in range(row_start, row_end, BLOCK_N):
            ns = row_base + tl.arange(0, BLOCK_N)
            mask_n = ns < row_end
            mask = mask_n[:, None] & mask_d[None, :]

            bos_n = tl.load(Bos + ns, mask=mask_n, other=0).to(tl.int64)
            eos_n = tl.load(Eos + ns, mask=mask_n, other=0).to(tl.int64)

            gn = tl.load(DY + (ns[:, None] * H + h) * D_h + ds[None, :], mask=mask, other=0.0).to(tl.float32) * inv_scale
            xn = tl.load(X + (ns[:, None] * H + h) * D_h + ds[None, :], mask=mask, other=0.0).to(tl.float32)

            # Weight gradients from output row ns
            p0 = tl.where(mask, gn * xn, 0.0)
            dsw0 += tl.sum(p0, axis=0)
            tl.store(DDW + (ns * H + h) * 4 + 0, tl.sum(p0, axis=1), mask=mask_n)

            vb1 = mask_n & ((ns - 1) >= bos_n)
            s1 = tl.maximum(ns - 1, 0)
            xp1 = tl.load(X + (s1[:, None] * H + h) * D_h + ds[None, :], mask=vb1[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
            p1 = tl.where(vb1[:, None] & mask_d[None, :], gn * xp1, 0.0)
            dsw1 += tl.sum(p1, axis=0)
            tl.store(DDW + (ns * H + h) * 4 + 1, tl.sum(p1, axis=1), mask=mask_n)

            vb2 = mask_n & ((ns - 2) >= bos_n)
            s2 = tl.maximum(ns - 2, 0)
            xp2 = tl.load(X + (s2[:, None] * H + h) * D_h + ds[None, :], mask=vb2[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
            p2 = tl.where(vb2[:, None] & mask_d[None, :], gn * xp2, 0.0)
            dsw2 += tl.sum(p2, axis=0)
            tl.store(DDW + (ns * H + h) * 4 + 2, tl.sum(p2, axis=1), mask=mask_n)

            vb3 = mask_n & ((ns - 3) >= bos_n)
            s3 = tl.maximum(ns - 3, 0)
            xp3 = tl.load(X + (s3[:, None] * H + h) * D_h + ds[None, :], mask=vb3[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
            p3 = tl.where(vb3[:, None] & mask_d[None, :], gn * xp3, 0.0)
            dsw3 += tl.sum(p3, axis=0)
            tl.store(DDW + (ns * H + h) * 4 + 3, tl.sum(p3, axis=1), mask=mask_n)

            # Input gradient dx[ns, h, :] gathered from outputs ns + 0..3 within [bos_n, eos_n)
            dw0 = tl.load(DW + (ns * H + h) * 4 + 0, mask=mask_n, other=0.0).to(tl.float32)
            acc_dx = gn * (1.0 + sw0[None, :] + dw0[:, None])

            vf1 = mask_n & ((ns + 1) < eos_n)
            d1 = tl.minimum(ns + 1, N - 1)
            gn1 = tl.load(DY + (d1[:, None] * H + h) * D_h + ds[None, :], mask=vf1[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * inv_scale
            dw1_f = tl.load(DW + (d1 * H + h) * 4 + 1, mask=vf1, other=0.0).to(tl.float32)
            acc_dx += tl.where(vf1[:, None], gn1 * (sw1[None, :] + dw1_f[:, None]), 0.0)

            vf2 = mask_n & ((ns + 2) < eos_n)
            d2 = tl.minimum(ns + 2, N - 1)
            gn2 = tl.load(DY + (d2[:, None] * H + h) * D_h + ds[None, :], mask=vf2[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * inv_scale
            dw2_f = tl.load(DW + (d2 * H + h) * 4 + 2, mask=vf2, other=0.0).to(tl.float32)
            acc_dx += tl.where(vf2[:, None], gn2 * (sw2[None, :] + dw2_f[:, None]), 0.0)

            vf3 = mask_n & ((ns + 3) < eos_n)
            d3 = tl.minimum(ns + 3, N - 1)
            gn3 = tl.load(DY + (d3[:, None] * H + h) * D_h + ds[None, :], mask=vf3[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * inv_scale
            dw3_f = tl.load(DW + (d3 * H + h) * 4 + 3, mask=vf3, other=0.0).to(tl.float32)
            acc_dx += tl.where(vf3[:, None], gn3 * (sw3[None, :] + dw3_f[:, None]), 0.0)

            tl.store(DX + (ns[:, None] * H + h) * D_h + ds[None, :], acc_dx, mask=mask)

        p_base = PartialDSW + ((split_id * H + h) * D_h + ds) * 4
        tl.store(p_base + 0, dsw0, mask=mask_d)
        tl.store(p_base + 1, dsw1, mask=mask_d)
        tl.store(p_base + 2, dsw2, mask=mask_d)
        tl.store(p_base + 3, dsw3, mask=mask_d)


# ---------------------------------------------------------------------------
# Custom Autograd Functions (Triton on CUDA + Zero-Expansion Fallback on CPU)
# ---------------------------------------------------------------------------
class _SoftcappedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        if gate_up.stride(-1) != 1:
            gate_up = gate_up.contiguous()
        n_rows, two_d = gate_up.shape
        d_ff = two_d // 2
        ctx.save_for_backward(gate_up)
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)

        if n_rows == 0:
            return torch.empty((0, d_ff), device=gate_up.device, dtype=gate_up.dtype)

        if HAS_TRITON and gate_up.is_cuda:
            out = torch.empty((n_rows, d_ff), device=gate_up.device, dtype=gate_up.dtype)
            block_d = 512 if d_ff >= 512 else triton.next_power_of_2(max(16, d_ff))
            grid = (n_rows, triton.cdiv(d_ff, block_d))
            _softcapped_swiglu_fwd_kernel[grid](
                gate_up, out, d_ff, gate_up.stride(0), out.stride(0), ctx.gate_cap, ctx.up_cap, BLOCK_D=block_d
            )
            return out

        # CPU chunked fallback with zero saved intermediate activations
        out = torch.empty((n_rows, d_ff), device=gate_up.device, dtype=gate_up.dtype)
        for s in range(0, n_rows, 256):
            e = min(n_rows, s + 256)
            g = gate_up[s:e, :d_ff].float()
            u = gate_up[s:e, d_ff:].float()
            out[s:e] = (ctx.gate_cap * torch.tanh(g / ctx.gate_cap) * torch.sigmoid(g) * (ctx.up_cap * torch.tanh(u / ctx.up_cap))).to(gate_up.dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (gate_up,) = ctx.saved_tensors
        n_rows, two_d = gate_up.shape
        d_ff = two_d // 2
        if n_rows == 0:
            return torch.empty_like(gate_up), None, None

        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        d_gate_up = torch.empty_like(gate_up)

        if HAS_TRITON and gate_up.is_cuda:
            block_d = 512 if d_ff >= 512 else triton.next_power_of_2(max(16, d_ff))
            grid = (n_rows, triton.cdiv(d_ff, block_d))
            _softcapped_swiglu_bwd_kernel[grid](
                gate_up,
                dout,
                d_gate_up,
                d_ff,
                gate_up.stride(0),
                dout.stride(0),
                d_gate_up.stride(0),
                ctx.gate_cap,
                ctx.up_cap,
                BLOCK_D=block_d,
            )
            return d_gate_up, None, None

        gc, uc = ctx.gate_cap, ctx.up_cap
        for s in range(0, n_rows, 256):
            e = min(n_rows, s + 256)
            g = gate_up[s:e, :d_ff].float()
            u = gate_up[s:e, d_ff:].float()
            dy = dout[s:e].float()
            tg = torch.tanh(g / gc)
            tu = torch.tanh(u / uc)
            sig = torch.sigmoid(g)
            g_cap = gc * tg
            u_cap = uc * tu
            d_gate_up[s:e, :d_ff] = (dy * u_cap * ((1.0 - tg * tg) * sig + g_cap * sig * (1.0 - sig))).to(gate_up.dtype)
            d_gate_up[s:e, d_ff:] = (dy * (g_cap * sig) * (1.0 - tu * tu)).to(gate_up.dtype)
        return d_gate_up, None, None


class _QKL2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
        x_c = x.contiguous()
        sc_c = scale.contiguous()
        n_rows, n_heads, head_dim = x_c.shape
        ctx.save_for_backward(x_c, sc_c)
        ctx.tau = float(tau)
        ctx.eps = float(eps)

        if n_rows == 0:
            return x_c.clone()

        if HAS_TRITON and x_c.is_cuda and head_dim <= 256:
            y = torch.empty_like(x_c)
            block_n = 8
            block_d = triton.next_power_of_2(max(16, head_dim))
            grid = (triton.cdiv(n_rows, block_n), n_heads)
            _qk_l2_clip_fwd_kernel[grid](
                x_c, sc_c, y, n_rows, n_heads, head_dim, ctx.tau, ctx.eps, BLOCK_N=block_n, BLOCK_D=block_d
            )
            return y

        y = torch.empty_like(x_c)
        sc_f = sc_c.float().unsqueeze(0)
        for s in range(0, n_rows, 256):
            e = min(n_rows, s + 256)
            u = x_c[s:e].float() * sc_f
            norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + ctx.eps)
            y[s:e] = (u * (ctx.tau / norm).clamp_max(1.0)).to(x_c.dtype)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, sc_c = ctx.saved_tensors
        n_rows, n_heads, head_dim = x_c.shape
        if n_rows == 0:
            return torch.zeros_like(x_c), torch.zeros_like(sc_c), None, None

        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)

        if HAS_TRITON and x_c.is_cuda and head_dim <= 256:
            block_n = 8
            block_d = triton.next_power_of_2(max(16, head_dim))
            split_n = min(64, max(1, triton.cdiv(n_rows, 16)))
            rows_per_split = triton.cdiv(n_rows, split_n)
            partial_dsc = torch.empty((split_n, n_heads, head_dim), device=x_c.device, dtype=torch.float32)
            _qk_l2_clip_bwd_kernel[(split_n, n_heads)](
                x_c,
                sc_c,
                dy_c,
                dx,
                partial_dsc,
                n_rows,
                n_heads,
                head_dim,
                rows_per_split,
                ctx.tau,
                ctx.eps,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
            )
            dscale = partial_dsc.sum(dim=0).to(sc_c.dtype)
            return dx, dscale, None, None

        sc_f = sc_c.float().unsqueeze(0)
        dsc_acc = torch.zeros((n_heads, head_dim), device=x_c.device, dtype=torch.float32)
        for s in range(0, n_rows, 256):
            e = min(n_rows, s + 256)
            xf = x_c[s:e].float()
            gf = dy_c[s:e].float()
            u = xf * sc_f
            sq = u.square().sum(dim=-1, keepdim=True) + ctx.eps
            raw_c = ctx.tau / torch.sqrt(sq)
            clipped = raw_c < 1.0
            coeff = raw_c.clamp_max(1.0)
            dot_ug = (u * gf).sum(dim=-1, keepdim=True)
            du_clip = coeff * (gf - (dot_ug / sq) * u)
            du = torch.where(clipped, du_clip, gf)
            dx[s:e] = (du * sc_f).to(x_c.dtype)
            dsc_acc += (du * xf).sum(dim=0)
        return dx, dsc_acc.to(sc_c.dtype), None, None


class _DynamicShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weight: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        sw_c = static_weight.contiguous()
        dw_c = dynamic_weight.contiguous()
        n_rows, n_heads, head_dim = x_c.shape

        if n_rows == 0:
            ctx.save_for_backward(x_c, sw_c, dw_c, cu_seqlens[:0], cu_seqlens[:0])
            return x_c.clone()

        idx = torch.arange(n_rows, device=x_c.device, dtype=cu_seqlens.dtype)
        doc_id = torch.searchsorted(cu_seqlens[1:], idx, right=True)
        bos = cu_seqlens[doc_id].to(torch.int32)
        eos = cu_seqlens[doc_id + 1].to(torch.int32)
        ctx.save_for_backward(x_c, sw_c, dw_c, bos, eos)

        if HAS_TRITON and x_c.is_cuda and head_dim <= 256 and sw_c.shape[-1] == 4:
            y = torch.empty_like(x_c)
            block_n = 8
            block_d = triton.next_power_of_2(max(16, head_dim))
            grid = (triton.cdiv(n_rows, block_n), n_heads)
            _dyn_sconv_fwd_kernel[grid](
                x_c, sw_c, dw_c, bos, y, n_rows, n_heads, head_dim, BLOCK_N=block_n, BLOCK_D=block_d
            )
            return y

        # Low-memory tap-loop fallback (no [N, H, D_h, 4] unfolded window allocation)
        K = sw_c.shape[-1]
        inv_scale = 1.0 / math.sqrt(2 * K + 1)
        sw_f = sw_c.float()
        idx_32 = idx.to(torch.int32)
        acc = x_c.float()
        for lag in range(K):
            valid = (idx_32 - lag) >= bos
            src = (idx_32 - lag).clamp_min(0).long()
            x_lag = x_c[src].float() * valid[:, None, None]
            w_lag = sw_f[:, :, lag].unsqueeze(0) + dw_c[:, :, lag].float().unsqueeze(2)
            acc = acc + w_lag * x_lag
        return (acc * inv_scale).to(x_c.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, sw_c, dw_c, bos, eos = ctx.saved_tensors
        n_rows, n_heads, head_dim = x_c.shape
        if n_rows == 0:
            return torch.zeros_like(x_c), torch.zeros_like(sw_c), torch.zeros_like(dw_c), None

        dy_c = dy.contiguous()

        if HAS_TRITON and x_c.is_cuda and head_dim <= 256 and sw_c.shape[-1] == 4:
            dx = torch.empty_like(x_c)
            ddw = torch.empty_like(dw_c)
            block_n = 8
            block_d = triton.next_power_of_2(max(16, head_dim))
            split_n = min(64, max(1, triton.cdiv(n_rows, 16)))
            rows_per_split = triton.cdiv(n_rows, split_n)
            partial_dsw = torch.empty((split_n, n_heads, head_dim, 4), device=x_c.device, dtype=torch.float32)
            _dyn_sconv_bwd_kernel[(split_n, n_heads)](
                x_c,
                sw_c,
                dw_c,
                bos,
                eos,
                dy_c,
                dx,
                ddw,
                partial_dsw,
                n_rows,
                n_heads,
                head_dim,
                rows_per_split,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
            )
            dsw = partial_dsw.sum(dim=0).to(sw_c.dtype)
            return dx, dsw, ddw, None

        K = sw_c.shape[-1]
        inv_scale = 1.0 / math.sqrt(2 * K + 1)
        g = dy_c.float() * inv_scale
        sw_f = sw_c.float()
        idx_32 = torch.arange(n_rows, device=x_c.device, dtype=torch.int32)

        dx_acc = g.clone()
        dsw_acc = torch.empty((n_heads, head_dim, K), device=x_c.device, dtype=torch.float32)
        ddw_acc = torch.empty((n_rows, n_heads, K), device=x_c.device, dtype=torch.float32)

        for lag in range(K):
            valid_b = (idx_32 - lag) >= bos
            src = (idx_32 - lag).clamp_min(0).long()
            x_prev = x_c[src].float() * valid_b[:, None, None]
            prod = g * x_prev
            dsw_acc[:, :, lag] = prod.sum(dim=0)
            ddw_acc[:, :, lag] = prod.sum(dim=2)

            valid_f = (idx_32 + lag) < eos
            dst = (idx_32 + lag).clamp_max(n_rows - 1).long()
            g_next = g[dst] * valid_f[:, None, None]
            w_next = sw_f[:, :, lag].unsqueeze(0) + dw_c[dst, :, lag].float().unsqueeze(2)
            dx_acc = dx_acc + g_next * w_next

        return dx_acc.to(x_c.dtype), dsw_acc.to(sw_c.dtype), ddw_acc.to(dw_c.dtype), None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    return _DynamicShortConvFn.apply(x, static_weight, dynamic_weight, cu_seqlens)


def qk_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor,
    tau: float = 8.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _QKL2ClipFn.apply(x, scale, tau, eps)


def softcapped_swiglu(
    gate_up: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    return _SoftcappedSwiGLUFn.apply(gate_up, gate_cap, up_cap)


class Inkling2PackedBlock(nn.Module):
    """Packed non-GEMM custom-op pipeline of an Inkling-2 decoder layer."""

    def __init__(self, cfg: Inkling2OpsConfig):
        super().__init__()
        self.cfg = cfg
        H, dh, K = cfg.num_heads, cfg.head_dim, cfg.conv_kernel_size
        if cfg.seed:
            torch.manual_seed(cfg.seed)

        self.q_scale = nn.Parameter(torch.ones(H, dh))
        self.k_scale = nn.Parameter(torch.ones(H, dh))
        self.k_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)
        self.v_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)
        self.post_attn_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)
        self.post_mlp_sconv_weight = nn.Parameter(torch.randn(H, dh, K) * 0.05)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_out: torch.Tensor,
        mlp_gate_up: torch.Tensor,
        mlp_down_in: torch.Tensor,
        dyn_weights: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_clipped = qk_l2_clip(q, self.q_scale, tau=self.cfg.qk_clip_tau, eps=self.cfg.qk_clip_eps)
        k_conv = dynamic_short_conv(k, self.k_sconv_weight, dyn_weights[:, 0], cu_seqlens)
        k_clipped = qk_l2_clip(k_conv, self.k_scale, tau=self.cfg.qk_clip_tau, eps=self.cfg.qk_clip_eps)
        v_conv = dynamic_short_conv(v, self.v_sconv_weight, dyn_weights[:, 1], cu_seqlens)
        post_attn = dynamic_short_conv(attn_out, self.post_attn_sconv_weight, dyn_weights[:, 2], cu_seqlens)
        ffn_hidden = softcapped_swiglu(mlp_gate_up, gate_cap=self.cfg.gate_cap, up_cap=self.cfg.up_cap)
        post_mlp = dynamic_short_conv(mlp_down_in, self.post_mlp_sconv_weight, dyn_weights[:, 3], cu_seqlens)
        return q_clipped, k_clipped, v_conv, ffn_hidden, post_attn + post_mlp
