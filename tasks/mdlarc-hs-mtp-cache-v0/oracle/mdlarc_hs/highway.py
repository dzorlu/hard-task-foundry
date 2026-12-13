"""Fused SRAM @triton.jit 8-slot Gated-Delta memory and 4-lane HC highway operations."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from .config import rms_norm_no_weight

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def loop_extension_shapes(config: Any) -> Dict[str, Tuple[int, ...]]:
    """Return state_dict shapes for loop_hs extension parameters."""
    if config.loop_iterations <= 1 or not getattr(config, "loop_hs", False):
        return {}
    width = int(config.d_model)
    span = int(config.loop_end_layer) - int(config.loop_start_layer)
    sub = 2 * span
    return {
        "loop_hs_hc_wa": (sub, 4, width),
        "loop_hs_hc_wb": (sub, 4, width),
        "loop_hs_hc_wm": (sub, 4, width),
        "loop_hs_hc_abias": (sub, 4),
        "loop_hs_hc_bbias": (sub, 4),
        "loop_hs_hc_mbias": (sub, 4, 4),
        "loop_hs_hc_scales": (sub, 3),
        "loop_hs_out_bias": (4,),
        "loop_hs_gd_w": (sub, 26, width),
        "loop_hs_gd_bias": (sub, 10),
        "loop_hs_gd_scale": (sub,),
    }


def init_loop_hs_parameters(config: Any, *, seed: int = 1729) -> Dict[str, torch.Tensor]:
    """Initialize loop_hs parameters for exact step-0 identity and 2-step full gradient flow."""
    shapes = loop_extension_shapes(config)
    if not shapes:
        return {}
    gen = torch.Generator().manual_seed(int(seed))
    std = float(config.d_model) ** -0.5
    params: Dict[str, torch.Tensor] = {}
    for name, shape in shapes.items():
        if name in ("loop_hs_hc_wa", "loop_hs_hc_wb", "loop_hs_hc_wm"):
            val = torch.randn(shape, generator=gen) * std
        elif name == "loop_hs_gd_w":
            val = torch.zeros(shape)
            wk = torch.randn((shape[0], 8, shape[2]), generator=gen) * std
            wq = torch.randn((shape[0], 8, shape[2]), generator=gen) * std
            val[:, 0:8, :] = wk
            val[:, 8:16, :] = wq
        elif name == "loop_hs_gd_bias":
            val = torch.zeros(shape)
            val[:, 0:8] = math.log(0.90 / 0.10)
            val[:, 8] = math.log(0.55 / 0.45)
            val[:, 9] = math.log(0.25 / 0.75)
        else:
            val = torch.zeros(shape)
        params[name] = val
    return params


if HAS_TRITON:

    @triton.jit
    def _gd8_fwd_kernel(
        v_ptr,
        s_ptr,
        k_ptr,
        q_ptr,
        alpha_ptr,
        beta_ptr,
        g_ptr,
        out_ptr,
        snew_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        vd_base = pid * D + offs
        v = tl.load(v_ptr + vd_base, mask=mask, other=0.0).to(tl.float32)

        k_base = pid * 8
        k0 = tl.load(k_ptr + k_base + 0).to(tl.float32)
        k1 = tl.load(k_ptr + k_base + 1).to(tl.float32)
        k2 = tl.load(k_ptr + k_base + 2).to(tl.float32)
        k3 = tl.load(k_ptr + k_base + 3).to(tl.float32)
        k4 = tl.load(k_ptr + k_base + 4).to(tl.float32)
        k5 = tl.load(k_ptr + k_base + 5).to(tl.float32)
        k6 = tl.load(k_ptr + k_base + 6).to(tl.float32)
        k7 = tl.load(k_ptr + k_base + 7).to(tl.float32)

        q0 = tl.load(q_ptr + k_base + 0).to(tl.float32)
        q1 = tl.load(q_ptr + k_base + 1).to(tl.float32)
        q2 = tl.load(q_ptr + k_base + 2).to(tl.float32)
        q3 = tl.load(q_ptr + k_base + 3).to(tl.float32)
        q4 = tl.load(q_ptr + k_base + 4).to(tl.float32)
        q5 = tl.load(q_ptr + k_base + 5).to(tl.float32)
        q6 = tl.load(q_ptr + k_base + 6).to(tl.float32)
        q7 = tl.load(q_ptr + k_base + 7).to(tl.float32)

        a0 = tl.load(alpha_ptr + k_base + 0).to(tl.float32)
        a1 = tl.load(alpha_ptr + k_base + 1).to(tl.float32)
        a2 = tl.load(alpha_ptr + k_base + 2).to(tl.float32)
        a3 = tl.load(alpha_ptr + k_base + 3).to(tl.float32)
        a4 = tl.load(alpha_ptr + k_base + 4).to(tl.float32)
        a5 = tl.load(alpha_ptr + k_base + 5).to(tl.float32)
        a6 = tl.load(alpha_ptr + k_base + 6).to(tl.float32)
        a7 = tl.load(alpha_ptr + k_base + 7).to(tl.float32)

        beta = tl.load(beta_ptr + pid).to(tl.float32)
        g = tl.load(g_ptr + pid).to(tl.float32)

        s_tok = pid * 8 * D + offs
        s0 = tl.load(s_ptr + s_tok + 0 * D, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_ptr + s_tok + 1 * D, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_ptr + s_tok + 2 * D, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_ptr + s_tok + 3 * D, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(s_ptr + s_tok + 4 * D, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(s_ptr + s_tok + 5 * D, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(s_ptr + s_tok + 6 * D, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(s_ptr + s_tok + 7 * D, mask=mask, other=0.0).to(tl.float32)

        d0, d1, d2, d3 = a0 * s0, a1 * s1, a2 * s2, a3 * s3
        d4, d5, d6, d7 = a4 * s4, a5 * s5, a6 * s6, a7 * s7

        pred = k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3 + k4 * d4 + k5 * d5 + k6 * d6 + k7 * d7
        obase = q0 * d0 + q1 * d1 + q2 * d2 + q3 * d3 + q4 * d4 + q5 * d5 + q6 * d6 + q7 * d7
        err = v - pred
        be = beta * err

        s_ty = snew_ptr.dtype.element_ty
        tl.store(snew_ptr + s_tok + 0 * D, (d0 + k0 * be).to(s_ty), mask=mask)
        tl.store(snew_ptr + s_tok + 1 * D, (d1 + k1 * be).to(s_ty), mask=mask)
        tl.store(snew_ptr + s_tok + 2 * D, (d2 + k2 * be).to(s_ty), mask=mask)
        tl.store(snew_ptr + s_tok + 3 * D, (d3 + k3 * be).to(s_ty), mask=mask)
        tl.store(snew_ptr + s_tok + 4 * D, (d4 + k4 * be).to(s_ty), mask=mask)
        tl.store(snew_ptr + s_tok + 5 * D, (d5 + k5 * be).to(s_ty), mask=mask)
        tl.store(snew_ptr + s_tok + 6 * D, (d6 + k6 * be).to(s_ty), mask=mask)
        tl.store(snew_ptr + s_tok + 7 * D, (d7 + k7 * be).to(s_ty), mask=mask)

        qk = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3 + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7
        o = obase + qk * be
        out = (1.0 - g) * v + g * o
        tl.store(out_ptr + vd_base, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gd8_bwd_kernel(
        v_ptr,
        s_ptr,
        k_ptr,
        q_ptr,
        alpha_ptr,
        beta_ptr,
        g_ptr,
        dout_ptr,
        dsnew_ptr,
        dv_ptr,
        ds_ptr,
        dk_ptr,
        dq_ptr,
        dalpha_ptr,
        dbeta_ptr,
        dg_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        vd_base = pid * D + offs
        v = tl.load(v_ptr + vd_base, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + vd_base, mask=mask, other=0.0).to(tl.float32)

        k_base = pid * 8
        k0 = tl.load(k_ptr + k_base + 0).to(tl.float32)
        k1 = tl.load(k_ptr + k_base + 1).to(tl.float32)
        k2 = tl.load(k_ptr + k_base + 2).to(tl.float32)
        k3 = tl.load(k_ptr + k_base + 3).to(tl.float32)
        k4 = tl.load(k_ptr + k_base + 4).to(tl.float32)
        k5 = tl.load(k_ptr + k_base + 5).to(tl.float32)
        k6 = tl.load(k_ptr + k_base + 6).to(tl.float32)
        k7 = tl.load(k_ptr + k_base + 7).to(tl.float32)

        q0 = tl.load(q_ptr + k_base + 0).to(tl.float32)
        q1 = tl.load(q_ptr + k_base + 1).to(tl.float32)
        q2 = tl.load(q_ptr + k_base + 2).to(tl.float32)
        q3 = tl.load(q_ptr + k_base + 3).to(tl.float32)
        q4 = tl.load(q_ptr + k_base + 4).to(tl.float32)
        q5 = tl.load(q_ptr + k_base + 5).to(tl.float32)
        q6 = tl.load(q_ptr + k_base + 6).to(tl.float32)
        q7 = tl.load(q_ptr + k_base + 7).to(tl.float32)

        a0 = tl.load(alpha_ptr + k_base + 0).to(tl.float32)
        a1 = tl.load(alpha_ptr + k_base + 1).to(tl.float32)
        a2 = tl.load(alpha_ptr + k_base + 2).to(tl.float32)
        a3 = tl.load(alpha_ptr + k_base + 3).to(tl.float32)
        a4 = tl.load(alpha_ptr + k_base + 4).to(tl.float32)
        a5 = tl.load(alpha_ptr + k_base + 5).to(tl.float32)
        a6 = tl.load(alpha_ptr + k_base + 6).to(tl.float32)
        a7 = tl.load(alpha_ptr + k_base + 7).to(tl.float32)

        beta = tl.load(beta_ptr + pid).to(tl.float32)
        g = tl.load(g_ptr + pid).to(tl.float32)

        s_tok = pid * 8 * D + offs
        s0 = tl.load(s_ptr + s_tok + 0 * D, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_ptr + s_tok + 1 * D, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_ptr + s_tok + 2 * D, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_ptr + s_tok + 3 * D, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(s_ptr + s_tok + 4 * D, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(s_ptr + s_tok + 5 * D, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(s_ptr + s_tok + 6 * D, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(s_ptr + s_tok + 7 * D, mask=mask, other=0.0).to(tl.float32)

        ds0 = tl.load(dsnew_ptr + s_tok + 0 * D, mask=mask, other=0.0).to(tl.float32)
        ds1 = tl.load(dsnew_ptr + s_tok + 1 * D, mask=mask, other=0.0).to(tl.float32)
        ds2 = tl.load(dsnew_ptr + s_tok + 2 * D, mask=mask, other=0.0).to(tl.float32)
        ds3 = tl.load(dsnew_ptr + s_tok + 3 * D, mask=mask, other=0.0).to(tl.float32)
        ds4 = tl.load(dsnew_ptr + s_tok + 4 * D, mask=mask, other=0.0).to(tl.float32)
        ds5 = tl.load(dsnew_ptr + s_tok + 5 * D, mask=mask, other=0.0).to(tl.float32)
        ds6 = tl.load(dsnew_ptr + s_tok + 6 * D, mask=mask, other=0.0).to(tl.float32)
        ds7 = tl.load(dsnew_ptr + s_tok + 7 * D, mask=mask, other=0.0).to(tl.float32)

        ka0, ka1, ka2, ka3 = k0 * a0, k1 * a1, k2 * a2, k3 * a3
        ka4, ka5, ka6, ka7 = k4 * a4, k5 * a5, k6 * a6, k7 * a7
        qa0, qa1, qa2, qa3 = q0 * a0, q1 * a1, q2 * a2, q3 * a3
        qa4, qa5, qa6, qa7 = q4 * a4, q5 * a5, q6 * a6, q7 * a7
        qk = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3 + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7

        pred = ka0 * s0 + ka1 * s1 + ka2 * s2 + ka3 * s3 + ka4 * s4 + ka5 * s5 + ka6 * s6 + ka7 * s7
        obase = qa0 * s0 + qa1 * s1 + qa2 * s2 + qa3 * s3 + qa4 * s4 + qa5 * s5 + qa6 * s6 + qa7 * s7
        err = v - pred
        o = obase + beta * qk * err

        do = g * dout
        dg = tl.sum(dout * (o - v), axis=0)

        k_ds = k0 * ds0 + k1 * ds1 + k2 * ds2 + k3 * ds3 + k4 * ds4 + k5 * ds5 + k6 * ds6 + k7 * ds7
        derr = beta * (qk * do + k_ds)
        dpred = -derr
        dv_tot = (1.0 - g) * dout + derr

        tl.store(dv_ptr + vd_base, dv_tot.to(dv_ptr.dtype.element_ty), mask=mask)

        ds_ty = ds_ptr.dtype.element_ty
        tl.store(ds_ptr + s_tok + 0 * D, (a0 * ds0 + ka0 * dpred + qa0 * do).to(ds_ty), mask=mask)
        tl.store(ds_ptr + s_tok + 1 * D, (a1 * ds1 + ka1 * dpred + qa1 * do).to(ds_ty), mask=mask)
        tl.store(ds_ptr + s_tok + 2 * D, (a2 * ds2 + ka2 * dpred + qa2 * do).to(ds_ty), mask=mask)
        tl.store(ds_ptr + s_tok + 3 * D, (a3 * ds3 + ka3 * dpred + qa3 * do).to(ds_ty), mask=mask)
        tl.store(ds_ptr + s_tok + 4 * D, (a4 * ds4 + ka4 * dpred + qa4 * do).to(ds_ty), mask=mask)
        tl.store(ds_ptr + s_tok + 5 * D, (a5 * ds5 + ka5 * dpred + qa5 * do).to(ds_ty), mask=mask)
        tl.store(ds_ptr + s_tok + 6 * D, (a6 * ds6 + ka6 * dpred + qa6 * do).to(ds_ty), mask=mask)
        tl.store(ds_ptr + s_tok + 7 * D, (a7 * ds7 + ka7 * dpred + qa7 * do).to(ds_ty), mask=mask)

        ce = tl.sum(do * err, axis=0)
        c0 = tl.sum(ds0 * err, axis=0)
        c1 = tl.sum(ds1 * err, axis=0)
        c2 = tl.sum(ds2 * err, axis=0)
        c3 = tl.sum(ds3 * err, axis=0)
        c4 = tl.sum(ds4 * err, axis=0)
        c5 = tl.sum(ds5 * err, axis=0)
        c6 = tl.sum(ds6 * err, axis=0)
        c7 = tl.sum(ds7 * err, axis=0)

        dbeta = qk * ce + (k0 * c0 + k1 * c1 + k2 * c2 + k3 * c3 + k4 * c4 + k5 * c5 + k6 * c6 + k7 * c7)
        dqk = beta * ce

        p0, b0, m0 = tl.sum(dpred * s0, axis=0), tl.sum(do * s0, axis=0), tl.sum(ds0 * s0, axis=0)
        p1, b1, m1 = tl.sum(dpred * s1, axis=0), tl.sum(do * s1, axis=0), tl.sum(ds1 * s1, axis=0)
        p2, b2, m2 = tl.sum(dpred * s2, axis=0), tl.sum(do * s2, axis=0), tl.sum(ds2 * s2, axis=0)
        p3, b3, m3 = tl.sum(dpred * s3, axis=0), tl.sum(do * s3, axis=0), tl.sum(ds3 * s3, axis=0)
        p4, b4, m4 = tl.sum(dpred * s4, axis=0), tl.sum(do * s4, axis=0), tl.sum(ds4 * s4, axis=0)
        p5, b5, m5 = tl.sum(dpred * s5, axis=0), tl.sum(do * s5, axis=0), tl.sum(ds5 * s5, axis=0)
        p6, b6, m6 = tl.sum(dpred * s6, axis=0), tl.sum(do * s6, axis=0), tl.sum(ds6 * s6, axis=0)
        p7, b7, m7 = tl.sum(dpred * s7, axis=0), tl.sum(do * s7, axis=0), tl.sum(ds7 * s7, axis=0)

        dk_ty = dk_ptr.dtype.element_ty
        tl.store(dk_ptr + k_base + 0, (dqk * q0 + beta * c0 + a0 * p0).to(dk_ty))
        tl.store(dk_ptr + k_base + 1, (dqk * q1 + beta * c1 + a1 * p1).to(dk_ty))
        tl.store(dk_ptr + k_base + 2, (dqk * q2 + beta * c2 + a2 * p2).to(dk_ty))
        tl.store(dk_ptr + k_base + 3, (dqk * q3 + beta * c3 + a3 * p3).to(dk_ty))
        tl.store(dk_ptr + k_base + 4, (dqk * q4 + beta * c4 + a4 * p4).to(dk_ty))
        tl.store(dk_ptr + k_base + 5, (dqk * q5 + beta * c5 + a5 * p5).to(dk_ty))
        tl.store(dk_ptr + k_base + 6, (dqk * q6 + beta * c6 + a6 * p6).to(dk_ty))
        tl.store(dk_ptr + k_base + 7, (dqk * q7 + beta * c7 + a7 * p7).to(dk_ty))

        dq_ty = dq_ptr.dtype.element_ty
        tl.store(dq_ptr + k_base + 0, (dqk * k0 + a0 * b0).to(dq_ty))
        tl.store(dq_ptr + k_base + 1, (dqk * k1 + a1 * b1).to(dq_ty))
        tl.store(dq_ptr + k_base + 2, (dqk * k2 + a2 * b2).to(dq_ty))
        tl.store(dq_ptr + k_base + 3, (dqk * k3 + a3 * b3).to(dq_ty))
        tl.store(dq_ptr + k_base + 4, (dqk * k4 + a4 * b4).to(dq_ty))
        tl.store(dq_ptr + k_base + 5, (dqk * k5 + a5 * b5).to(dq_ty))
        tl.store(dq_ptr + k_base + 6, (dqk * k6 + a6 * b6).to(dq_ty))
        tl.store(dq_ptr + k_base + 7, (dqk * k7 + a7 * b7).to(dq_ty))

        da_ty = dalpha_ptr.dtype.element_ty
        tl.store(dalpha_ptr + k_base + 0, (m0 + k0 * p0 + q0 * b0).to(da_ty))
        tl.store(dalpha_ptr + k_base + 1, (m1 + k1 * p1 + q1 * b1).to(da_ty))
        tl.store(dalpha_ptr + k_base + 2, (m2 + k2 * p2 + q2 * b2).to(da_ty))
        tl.store(dalpha_ptr + k_base + 3, (m3 + k3 * p3 + q3 * b3).to(da_ty))
        tl.store(dalpha_ptr + k_base + 4, (m4 + k4 * p4 + q4 * b4).to(da_ty))
        tl.store(dalpha_ptr + k_base + 5, (m5 + k5 * p5 + q5 * b5).to(da_ty))
        tl.store(dalpha_ptr + k_base + 6, (m6 + k6 * p6 + q6 * b6).to(da_ty))
        tl.store(dalpha_ptr + k_base + 7, (m7 + k7 * p7 + q7 * b7).to(da_ty))

        tl.store(dbeta_ptr + pid, dbeta.to(dbeta_ptr.dtype.element_ty))
        tl.store(dg_ptr + pid, dg.to(dg_ptr.dtype.element_ty))


class _GatedDelta8Fn(torch.autograd.Function):
    """Custom autograd op saving only compact inputs (no 8-slot intermediate autograd tape)."""

    @staticmethod
    def forward(
        ctx,
        v: torch.Tensor,
        S: torch.Tensor,
        k: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, D = v.shape
        vc = v.contiguous()
        Sc = S.contiguous()
        kc = k.contiguous()
        qc = q.contiguous()
        ac = alpha.contiguous()
        betac = beta.contiguous()
        gc = g.contiguous()
        ctx.save_for_backward(vc, Sc, kc, qc, ac, betac, gc)

        if HAS_TRITON and vc.is_cuda:
            out = torch.empty_like(vc)
            S_new = torch.empty_like(Sc)
            BLOCK_D = triton.next_power_of_2(D)
            num_warps = 4 if BLOCK_D <= 512 else 8
            _gd8_fwd_kernel[(N,)](
                vc,
                Sc,
                kc,
                qc,
                ac,
                betac,
                gc,
                out,
                S_new,
                D=D,
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
            )
            return out, S_new

        vf = vc.float()
        Sf = Sc.float()
        kf = kc.float()
        qf = qc.float()
        af = ac.float()
        bf = betac.float()
        gf = gc.float()

        ka = kf * af
        qa = qf * af
        pred = torch.einsum("nm,nmd->nd", ka, Sf)
        o_base = torch.einsum("nm,nmd->nd", qa, Sf)
        err = vf - pred
        S_new = af.unsqueeze(-1) * Sf + (bf * kf).unsqueeze(-1) * err.unsqueeze(1)
        qk = (qf * kf).sum(dim=-1, keepdim=True)
        o = o_base + (bf * qk) * err
        out = (1.0 - gf) * vf + gf * o
        return out.to(vc.dtype), S_new.to(Sc.dtype)

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dsnew: torch.Tensor):
        vc, Sc, kc, qc, ac, betac, gc = ctx.saved_tensors
        N, D = vc.shape
        doutc = torch.zeros_like(vc) if dout is None else dout.contiguous()
        dsnewc = torch.zeros_like(Sc) if dsnew is None else dsnew.contiguous()

        if HAS_TRITON and vc.is_cuda:
            dv = torch.empty_like(vc)
            dS = torch.empty_like(Sc)
            dk = torch.empty_like(kc)
            dq = torch.empty_like(qc)
            dalpha = torch.empty_like(ac)
            dbeta = torch.empty_like(betac)
            dg = torch.empty_like(gc)

            BLOCK_D = triton.next_power_of_2(D)
            num_warps = 4 if BLOCK_D <= 512 else 8
            _gd8_bwd_kernel[(N,)](
                vc,
                Sc,
                kc,
                qc,
                ac,
                betac,
                gc,
                doutc,
                dsnewc,
                dv,
                dS,
                dk,
                dq,
                dalpha,
                dbeta,
                dg,
                D=D,
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
            )
            return dv, dS, dk, dq, dalpha, dbeta, dg

        vf = vc.float()
        Sf = Sc.float()
        kf = kc.float()
        qf = qc.float()
        af = ac.float()
        bf = betac.float()
        gf = gc.float()
        dof = doutc.float()
        dsf = dsnewc.float()

        ka = kf * af
        qa = qf * af
        qk = (qf * kf).sum(dim=-1, keepdim=True)
        pred = torch.einsum("nm,nmd->nd", ka, Sf)
        obase = torch.einsum("nm,nmd->nd", qa, Sf)
        err = vf - pred
        o = obase + (bf * qk) * err

        do = gf * dof
        dg = (dof * (o - vf)).sum(dim=-1, keepdim=True)
        k_ds = torch.einsum("nm,nmd->nd", kf, dsf)
        derr = bf * (qk * do + k_ds)
        dpred = -derr
        dv = (1.0 - gf) * dof + derr
        dS = af.unsqueeze(-1) * dsf + ka.unsqueeze(-1) * dpred.unsqueeze(1) + qa.unsqueeze(-1) * do.unsqueeze(1)

        ce = (do * err).sum(dim=-1, keepdim=True)
        c = torch.einsum("nmd,nd->nm", dsf, err)
        dbeta = qk * ce + (kf * c).sum(dim=-1, keepdim=True)
        dqk = bf * ce

        p = torch.einsum("nd,nmd->nm", dpred, Sf)
        b_s = torch.einsum("nd,nmd->nm", do, Sf)
        m_s = (dsf * Sf).sum(dim=-1)

        dk = dqk * qf + bf * c + af * p
        dq = dqk * kf + af * b_s
        dalpha = m_s + kf * p + qf * b_s
        return (
            dv.to(vc.dtype),
            dS.to(Sc.dtype),
            dk.to(kc.dtype),
            dq.to(qc.dtype),
            dalpha.to(ac.dtype),
            dbeta.to(betac.dtype),
            dg.to(gc.dtype),
        )


def gated_delta_8(
    v: torch.Tensor,
    S: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 8-slot per-token Gated-Delta memory update: (v [..., D], S [..., 8, D]) -> (out, S_new)."""
    orig_shape = v.shape
    D = orig_shape[-1]
    N = v.numel() // D
    out, S_new = _GatedDelta8Fn.apply(
        v.reshape(N, D),
        S.reshape(N, 8, D),
        k.reshape(N, 8),
        q.reshape(N, 8),
        alpha.reshape(N, 8),
        beta.reshape(N, 1),
        g.reshape(N, 1),
    )
    return out.reshape(orig_shape), S_new.reshape(*orig_shape[:-1], 8, D)


def hs_gd_step(
    u_raw: torch.Tensor,
    S: torch.Tensor,
    gd_w: torch.Tensor,
    gd_bias: torch.Tensor,
    gd_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sublayer Gated-Delta projection and 8-slot depth-memory update."""
    with torch.autocast(device_type=u_raw.device.type, enabled=False):
        S_f = S.float()
        vf = u_raw.float()
        vn = rms_norm_no_weight(vf, eps=1e-6)
        proj = F.linear(vn, gd_w.float())
        k = F.normalize(proj[..., :8], p=2, dim=-1, eps=1e-6)
        q = F.normalize(proj[..., 8:16], p=2, dim=-1, eps=1e-6)
        bf = gd_bias.float()
        alpha = torch.sigmoid(proj[..., 16:24] + bf[:8])
        beta = torch.sigmoid(proj[..., 24:25] + bf[8:9])
        g_dyn = torch.sigmoid(proj[..., 25:26] + bf[9:10])
        g = gd_scale.float() * g_dyn
        out, S_new = gated_delta_8(u_raw, S_f, k, q, alpha, beta, g)
    return out.to(u_raw.dtype), S_new


def hs_hc_read(
    H: torch.Tensor,
    wa: torch.Tensor,
    abias: torch.Tensor,
    s_a: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read a lane combination from the 4-lane highway H [..., 4, D]."""
    dtype = H.dtype
    Hn = rms_norm_no_weight(H)
    a_dyn = torch.tanh((Hn * wa.to(dtype)).sum(dim=-1))
    a = (0.25 + abias.to(dtype)) + s_a.to(dtype) * a_dyn
    x_in = (a.unsqueeze(-1) * H).sum(dim=-2)
    return x_in, Hn


def hs_hc_write(
    H: torch.Tensor,
    Hn: torch.Tensor,
    x_in: torch.Tensor,
    u: torch.Tensor,
    wb: torch.Tensor,
    wm: torch.Tensor,
    bbias: torch.Tensor,
    mbias: torch.Tensor,
    s_b: torch.Tensor,
    s_m: torch.Tensor,
) -> torch.Tensor:
    """Mix lanes of H [..., 4, D] and write gated sublayer output u [..., D]."""
    dtype = H.dtype
    xn = rms_norm_no_weight(x_in)
    b_dyn = torch.tanh(F.linear(xn, wb.to(dtype)))
    b = (1.0 + bbias.to(dtype)) + s_b.to(dtype) * b_dyn
    m_dyn = torch.tanh(F.linear(Hn, wm.to(dtype)))
    eye = torch.eye(4, device=H.device, dtype=dtype)
    M = (eye + mbias.to(dtype)) + s_m.to(dtype) * m_dyn
    H_mix = torch.matmul(M, H)
    return H_mix + b.unsqueeze(-1) * u.unsqueeze(-2)
