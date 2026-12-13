"""Fused Triton forward + backward implementation for Synchronized Ring-Stack SSA DeltaNet."""
from __future__ import annotations

import types
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = types.SimpleNamespace(
        jit=lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
    )
    tl = types.SimpleNamespace(constexpr=int)
    _HAS_TRITON = False


@triton.jit
def _wy_prep_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Beta_ptr,
    A_ptr,
    Lkk_ptr,
    Mqk_ptr,
    W_ptr,
    U0_ptr,
    n_chunks,
    C: tl.constexpr,
    D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_c = tl.arange(0, C)
    offs_d = tl.arange(0, D)
    cd_offs = offs_c[:, None] * D + offs_d[None, :]
    cc_offs = offs_c[:, None] * C + offs_c[None, :]

    chunk_idx = pid_bh * n_chunks + pid_c
    base_cd = chunk_idx * (C * D)
    base_cc = chunk_idx * (C * C)
    base_c = chunk_idx * C

    q = tl.load(Q_ptr + base_cd + cd_offs).to(tl.float32)
    k = tl.load(K_ptr + base_cd + cd_offs).to(tl.float32)
    v = tl.load(V_ptr + base_cd + cd_offs).to(tl.float32)
    b = tl.load(Beta_ptr + base_c + offs_c).to(tl.float32)

    strict_tril = offs_c[:, None] > offs_c[None, :]
    incl_tril = offs_c[:, None] >= offs_c[None, :]
    eye = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)

    kk = tl.dot(k, tl.trans(k), input_precision="ieee")
    l_kk = tl.where(strict_tril, kk, 0.0)

    b_mat = b[:, None] * l_kk
    b2 = tl.dot(b_mat, b_mat, input_precision="ieee")
    b4 = tl.dot(b2, b2, input_precision="ieee")
    b8 = tl.dot(b4, b4, input_precision="ieee")
    t1 = tl.dot(eye - b_mat, eye + b2, input_precision="ieee")
    t2 = tl.dot(eye + b4, eye + b8, input_precision="ieee")
    a_inv = tl.dot(t1, t2, input_precision="ieee")
    if C == 32:
        b16 = tl.dot(b8, b8, input_precision="ieee")
        a_inv = tl.dot(a_inv, eye + b16, input_precision="ieee")

    kb = b[:, None] * k
    vb = b[:, None] * v
    w = tl.dot(a_inv, kb, input_precision="ieee")
    u0 = tl.dot(a_inv, vb, input_precision="ieee")

    qk = tl.dot(q, tl.trans(k), input_precision="ieee")
    m_qk = tl.where(incl_tril, qk, 0.0)

    tl.store(A_ptr + base_cc + cc_offs, a_inv)
    tl.store(Lkk_ptr + base_cc + cc_offs, l_kk)
    tl.store(Mqk_ptr + base_cc + cc_offs, m_qk)
    tl.store(W_ptr + base_cd + cd_offs, w)
    tl.store(U0_ptr + base_cd + cd_offs, u0)


@triton.jit
def _ssa_sync_fwd_scan_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    W_ptr,
    U0_ptr,
    Lkk_ptr,
    Mqk_ptr,
    Y_ptr,
    S_ptr,
    Stack_ptr,
    Surv_out_ptr,
    Top_out_ptr,
    Depth_out_ptr,
    S_prev_hist_ptr,
    S_under_hist_ptr,
    gh_hist_ptr,
    gc_hist_ptr,
    has_ckpt_hist_ptr,
    sig_rb_hist_ptr,
    rb_hist_ptr,
    under_hist_ptr,
    next_top_hist_ptr,
    popped_hist_ptr,
    pushed_hist_ptr,
    cp_tau,
    cp_gamma,
    ssa_margin,
    ssa_gamma,
    n_heads,
    n_chunks,
    m_stack,
    C: tl.constexpr,
    D: tl.constexpr,
):
    pid_b = tl.program_id(0)

    offs_c = tl.arange(0, C)
    offs_d = tl.arange(0, D)
    cd_offs = offs_c[:, None] * D + offs_d[None, :]
    cc_offs = offs_c[:, None] * C + offs_c[None, :]
    dd_offs = offs_d[:, None] * D + offs_d[None, :]
    valid_dd = (offs_d[:, None] < D) & (offs_d[None, :] < D)

    half = C // 2
    half_mask = tl.where(offs_c >= half, 1.0 / (C - half), 0.0)[:, None]
    inv_c = 1.0 / C
    inv_h = 1.0 / (n_heads + 0.0)

    surv = tl.load(Surv_out_ptr + pid_b).to(tl.float32)
    top = tl.load(Top_out_ptr + pid_b).to(tl.int32)
    depth = tl.load(Depth_out_ptr + pid_b).to(tl.int32)

    for c in range(0, n_chunks):
        under = (top + m_stack - 1) % m_stack
        g_sum = 0.0
        audit_sum = 0.0

        for h in range(0, n_heads):
            bh = pid_b * n_heads + h
            bhc_cd = (bh * n_chunks + c) * (C * D)
            bhc_cc = (bh * n_chunks + c) * (C * C)
            bch_dd = ((pid_b * n_chunks + c) * n_heads + h) * (D * D)

            s_prev = tl.load(S_ptr + bh * (D * D) + dd_offs).to(tl.float32)
            s_under = tl.load(Stack_ptr + (bh * m_stack + under) * (D * D) + dd_offs).to(tl.float32)

            tl.store(S_prev_hist_ptr + bch_dd + dd_offs, s_prev)
            tl.store(S_under_hist_ptr + bch_dd + dd_offs, s_under)

            q_c = tl.load(Q_ptr + bhc_cd + cd_offs).to(tl.float32)
            k_c = tl.load(K_ptr + bhc_cd + cd_offs).to(tl.float32)
            v_c = tl.load(V_ptr + bhc_cd + cd_offs).to(tl.float32)
            w_c = tl.load(W_ptr + bhc_cd + cd_offs).to(tl.float32)
            u0_c = tl.load(U0_ptr + bhc_cd + cd_offs).to(tl.float32)
            l_kk = tl.load(Lkk_ptr + bhc_cc + cc_offs).to(tl.float32)
            m_qk = tl.load(Mqk_ptr + bhc_cc + cc_offs).to(tl.float32)

            s_prev_t = tl.trans(s_prev)
            u_tent = u0_c - tl.dot(w_c, s_prev_t, input_precision="ieee")
            y_c = tl.dot(q_c, s_prev_t, input_precision="ieee") + tl.dot(m_qk, u_tent, input_precision="ieee")
            tl.store(Y_ptr + bhc_cd + cd_offs, y_c)

            p_diff = tl.dot(l_kk, u_tent, input_precision="ieee")
            delta_h = tl.sum(tl.sum(p_diff * v_c * half_mask, axis=1), axis=0)
            g_h = 1.0 / (1.0 + tl.exp(-(cp_gamma * (delta_h - cp_tau))))
            tl.store(gh_hist_ptr + (pid_b * n_chunks + c) * n_heads + h, g_h)
            g_sum = g_sum + g_h

            aud_pred = tl.dot(k_c, tl.trans(s_prev - s_under), input_precision="ieee")
            audit_h = tl.sum(tl.sum(aud_pred * v_c, axis=1), axis=0) * inv_c
            audit_sum = audit_sum + audit_h

        g_c = g_sum * inv_h
        audit_c = audit_sum * inv_h
        new_surv = surv + audit_c

        has_ckpt_b = depth > 0
        has_ckpt = tl.where(has_ckpt_b, 1.0, 0.0)
        sig_rb = 1.0 / (1.0 + tl.exp(-(ssa_gamma * (-new_surv - ssa_margin))))
        rb = has_ckpt * sig_rb

        popped = has_ckpt_b & (rb > 0.5)
        top_mid = tl.where(popped, under, top)
        depth_mid = tl.where(popped, depth - 1, depth)
        surv_mid = tl.where(popped, 0.0, new_surv)

        pushed = g_c > 0.5
        next_top = tl.where(pushed, (top_mid + 1) % m_stack, top_mid)
        inc_d = depth_mid + 1
        clamped_d = tl.where(inc_d < (m_stack - 1), inc_d, m_stack - 1)
        next_depth = tl.where(pushed, clamped_d, depth_mid)
        surv = tl.where(pushed, 0.0, surv_mid)

        bc_idx = pid_b * n_chunks + c
        tl.store(gc_hist_ptr + bc_idx, g_c)
        tl.store(has_ckpt_hist_ptr + bc_idx, has_ckpt)
        tl.store(sig_rb_hist_ptr + bc_idx, sig_rb)
        tl.store(rb_hist_ptr + bc_idx, rb)
        tl.store(under_hist_ptr + bc_idx, under)
        tl.store(next_top_hist_ptr + bc_idx, next_top)
        tl.store(popped_hist_ptr + bc_idx, tl.where(popped, 1, 0).to(tl.int32))
        tl.store(pushed_hist_ptr + bc_idx, tl.where(pushed, 1, 0).to(tl.int32))

        push_mask_dd = valid_dd & pushed
        for h in range(0, n_heads):
            bh = pid_b * n_heads + h
            bhc_cd = (bh * n_chunks + c) * (C * D)
            bch_dd = ((pid_b * n_chunks + c) * n_heads + h) * (D * D)

            s_prev = tl.load(S_prev_hist_ptr + bch_dd + dd_offs).to(tl.float32)
            s_under = tl.load(S_under_hist_ptr + bch_dd + dd_offs).to(tl.float32)
            s_base = s_prev + rb * (s_under - s_prev)

            k_c = tl.load(K_ptr + bhc_cd + cd_offs).to(tl.float32)
            w_c = tl.load(W_ptr + bhc_cd + cd_offs).to(tl.float32)
            u0_c = tl.load(U0_ptr + bhc_cd + cd_offs).to(tl.float32)

            u_rep = u0_c - tl.dot(w_c, tl.trans(s_base), input_precision="ieee")
            s_next = s_base + g_c * tl.dot(tl.trans(u_rep), k_c, input_precision="ieee")

            tl.store(S_ptr + bh * (D * D) + dd_offs, s_next)
            tl.store(Stack_ptr + (bh * m_stack + next_top) * (D * D) + dd_offs, s_next, mask=push_mask_dd)

        top = next_top
        depth = next_depth

    tl.store(Surv_out_ptr + pid_b, surv)
    tl.store(Top_out_ptr + pid_b, top.to(tl.int64))
    tl.store(Depth_out_ptr + pid_b, depth.to(tl.int64))


@triton.jit
def _ssa_sync_bwd_scan_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    W_ptr,
    U0_ptr,
    Lkk_ptr,
    Mqk_ptr,
    dY_ptr,
    dS_ptr,
    dStack_ptr,
    dSurv_ptr,
    dS_base_buf_ptr,
    S_prev_hist_ptr,
    S_under_hist_ptr,
    gh_hist_ptr,
    gc_hist_ptr,
    has_ckpt_hist_ptr,
    sig_rb_hist_ptr,
    rb_hist_ptr,
    under_hist_ptr,
    next_top_hist_ptr,
    popped_hist_ptr,
    pushed_hist_ptr,
    dU0_ptr,
    dW_ptr,
    dMqk_ptr,
    dLkk_ptr,
    dQ_scan_ptr,
    dK_scan_ptr,
    dV_scan_ptr,
    cp_gamma,
    ssa_gamma,
    n_heads,
    n_chunks,
    m_stack,
    C: tl.constexpr,
    D: tl.constexpr,
):
    pid_b = tl.program_id(0)

    offs_c = tl.arange(0, C)
    offs_d = tl.arange(0, D)
    cd_offs = offs_c[:, None] * D + offs_d[None, :]
    cc_offs = offs_c[:, None] * C + offs_c[None, :]
    dd_offs = offs_d[:, None] * D + offs_d[None, :]
    valid_dd = (offs_d[:, None] < D) & (offs_d[None, :] < D)
    zeros_dd = tl.zeros([D, D], dtype=tl.float32)

    strict_tril = offs_c[:, None] > offs_c[None, :]
    incl_tril = offs_c[:, None] >= offs_c[None, :]

    half = C // 2
    half_mask = tl.where(offs_c >= half, 1.0 / (C - half), 0.0)[:, None]
    inv_h = 1.0 / (n_heads + 0.0)
    inv_hc = 1.0 / ((n_heads + 0.0) * C)

    dsurv = tl.load(dSurv_ptr + pid_b).to(tl.float32)

    for rev_c in range(0, n_chunks):
        c = n_chunks - 1 - rev_c
        bc_idx = pid_b * n_chunks + c

        g_c = tl.load(gc_hist_ptr + bc_idx).to(tl.float32)
        has_ckpt = tl.load(has_ckpt_hist_ptr + bc_idx).to(tl.float32)
        sig_rb = tl.load(sig_rb_hist_ptr + bc_idx).to(tl.float32)
        rb = tl.load(rb_hist_ptr + bc_idx).to(tl.float32)
        under = tl.load(under_hist_ptr + bc_idx).to(tl.int32)
        next_top = tl.load(next_top_hist_ptr + bc_idx).to(tl.int32)
        popped = tl.load(popped_hist_ptr + bc_idx).to(tl.int32) != 0
        pushed = tl.load(pushed_hist_ptr + bc_idx).to(tl.int32) != 0

        dsurv_mid = tl.where(pushed, 0.0, dsurv)
        push_mask_dd = valid_dd & pushed

        dg_c = 0.0
        drb = 0.0

        # Pass 1 across heads: replay & commit adjoints, accumulate dg_c and drb
        for h in range(0, n_heads):
            bh = pid_b * n_heads + h
            bhc_cd = (bh * n_chunks + c) * (C * D)
            bch_dd = ((pid_b * n_chunks + c) * n_heads + h) * (D * D)
            w_slot_off = (bh * m_stack + next_top) * (D * D) + dd_offs

            ds = tl.load(dS_ptr + bh * (D * D) + dd_offs).to(tl.float32)
            dstack_w = tl.load(dStack_ptr + w_slot_off, mask=push_mask_dd, other=0.0).to(tl.float32)
            tl.store(dStack_ptr + w_slot_off, zeros_dd, mask=push_mask_dd)
            ds_next = ds + dstack_w

            s_prev = tl.load(S_prev_hist_ptr + bch_dd + dd_offs).to(tl.float32)
            s_under = tl.load(S_under_hist_ptr + bch_dd + dd_offs).to(tl.float32)
            s_base = s_prev + rb * (s_under - s_prev)

            k_c = tl.load(K_ptr + bhc_cd + cd_offs).to(tl.float32)
            w_c = tl.load(W_ptr + bhc_cd + cd_offs).to(tl.float32)
            u0_c = tl.load(U0_ptr + bhc_cd + cd_offs).to(tl.float32)

            u_rep = u0_c - tl.dot(w_c, tl.trans(s_base), input_precision="ieee")
            delta_s_rep = tl.dot(tl.trans(u_rep), k_c, input_precision="ieee")
            dg_c = dg_c + tl.sum(tl.sum(ds_next * delta_s_rep, axis=1), axis=0)

            du_rep = g_c * tl.dot(k_c, tl.trans(ds_next), input_precision="ieee")
            dk_rep = g_c * tl.dot(u_rep, ds_next, input_precision="ieee")

            tl.store(dU0_ptr + bhc_cd + cd_offs, du_rep)
            tl.store(dW_ptr + bhc_cd + cd_offs, -tl.dot(du_rep, s_base, input_precision="ieee"))
            tl.store(dK_scan_ptr + bhc_cd + cd_offs, dk_rep)

            ds_base = ds_next - tl.dot(tl.trans(du_rep), w_c, input_precision="ieee")
            drb = drb + tl.sum(tl.sum(ds_base * (s_under - s_prev), axis=1), axis=0)
            tl.store(dS_base_buf_ptr + bh * (D * D) + dd_offs, ds_base)

        dnew_surv = tl.where(popped, 0.0, dsurv_mid)
        dnew_surv = dnew_surv + drb * has_ckpt * (-ssa_gamma) * sig_rb * (1.0 - sig_rb)
        dsurv = dnew_surv
        alpha = dnew_surv * inv_hc
        dgc_head = dg_c * inv_h

        # Pass 2 across heads: tentative rollout, progress gate, output readout & audit adjoints
        for h in range(0, n_heads):
            bh = pid_b * n_heads + h
            bhc_cd = (bh * n_chunks + c) * (C * D)
            bhc_cc = (bh * n_chunks + c) * (C * C)
            bch_dd = ((pid_b * n_chunks + c) * n_heads + h) * (D * D)

            s_prev = tl.load(S_prev_hist_ptr + bch_dd + dd_offs).to(tl.float32)
            s_under = tl.load(S_under_hist_ptr + bch_dd + dd_offs).to(tl.float32)
            ds_base = tl.load(dS_base_buf_ptr + bh * (D * D) + dd_offs).to(tl.float32)
            g_h = tl.load(gh_hist_ptr + (pid_b * n_chunks + c) * n_heads + h).to(tl.float32)

            q_c = tl.load(Q_ptr + bhc_cd + cd_offs).to(tl.float32)
            k_c = tl.load(K_ptr + bhc_cd + cd_offs).to(tl.float32)
            v_c = tl.load(V_ptr + bhc_cd + cd_offs).to(tl.float32)
            w_c = tl.load(W_ptr + bhc_cd + cd_offs).to(tl.float32)
            u0_c = tl.load(U0_ptr + bhc_cd + cd_offs).to(tl.float32)
            l_kk = tl.load(Lkk_ptr + bhc_cc + cc_offs).to(tl.float32)
            m_qk = tl.load(Mqk_ptr + bhc_cc + cc_offs).to(tl.float32)
            dy_c = tl.load(dY_ptr + bhc_cd + cd_offs).to(tl.float32)

            u_tent = u0_c - tl.dot(w_c, tl.trans(s_prev), input_precision="ieee")
            p_diff = tl.dot(l_kk, u_tent, input_precision="ieee")

            ddelta_h = dgc_head * cp_gamma * g_h * (1.0 - g_h)
            dp_diff = ddelta_h * half_mask * v_c
            dv_scan = ddelta_h * half_mask * p_diff

            dlkk_raw = tl.dot(dp_diff, tl.trans(u_tent), input_precision="ieee")
            dlkk_s = tl.where(strict_tril, dlkk_raw, 0.0)
            du_tent = (
                tl.dot(tl.trans(l_kk), dp_diff, input_precision="ieee")
                + tl.dot(tl.trans(m_qk), dy_c, input_precision="ieee")
            )

            dq_s = tl.dot(dy_c, s_prev, input_precision="ieee")
            ds_prev_y = tl.dot(tl.trans(dy_c), q_c, input_precision="ieee")
            dmqk_raw = tl.dot(dy_c, tl.trans(u_tent), input_precision="ieee")
            dmqk_s = tl.where(incl_tril, dmqk_raw, 0.0)

            du0_prev = tl.load(dU0_ptr + bhc_cd + cd_offs).to(tl.float32)
            dw_prev = tl.load(dW_ptr + bhc_cd + cd_offs).to(tl.float32)
            tl.store(dU0_ptr + bhc_cd + cd_offs, du0_prev + du_tent)
            tl.store(dW_ptr + bhc_cd + cd_offs, dw_prev - tl.dot(du_tent, s_prev, input_precision="ieee"))

            ds_prev_tent = -tl.dot(tl.trans(du_tent), w_c, input_precision="ieee")
            vk = tl.dot(tl.trans(v_c), k_c, input_precision="ieee")

            ds_prev = ds_base * (1.0 - rb) + ds_prev_y + ds_prev_tent + alpha * vk
            ds_under = ds_base * rb - alpha * vk

            s_diff = s_prev - s_under
            dv_scan = dv_scan + alpha * tl.dot(k_c, tl.trans(s_diff), input_precision="ieee")
            dk_prev = tl.load(dK_scan_ptr + bhc_cd + cd_offs).to(tl.float32)
            dk_scan = dk_prev + alpha * tl.dot(v_c, s_diff, input_precision="ieee")

            tl.store(dQ_scan_ptr + bhc_cd + cd_offs, dq_s)
            tl.store(dK_scan_ptr + bhc_cd + cd_offs, dk_scan)
            tl.store(dV_scan_ptr + bhc_cd + cd_offs, dv_scan)
            tl.store(dMqk_ptr + bhc_cc + cc_offs, dmqk_s)
            tl.store(dLkk_ptr + bhc_cc + cc_offs, dlkk_s)

            tl.store(dS_ptr + bh * (D * D) + dd_offs, ds_prev)
            u_slot_off = (bh * m_stack + under) * (D * D) + dd_offs
            cur_du = tl.load(dStack_ptr + u_slot_off).to(tl.float32)
            tl.store(dStack_ptr + u_slot_off, cur_du + ds_under)


@triton.jit
def _wy_prep_bwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Beta_ptr,
    A_ptr,
    Lkk_ptr,
    dU0_ptr,
    dW_ptr,
    dMqk_ptr,
    dLkk_ptr,
    dQ_scan_ptr,
    dK_scan_ptr,
    dV_scan_ptr,
    dQ_ptr,
    dK_ptr,
    dV_ptr,
    dBeta_ptr,
    n_chunks,
    C: tl.constexpr,
    D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_c = tl.arange(0, C)
    offs_d = tl.arange(0, D)
    cd_offs = offs_c[:, None] * D + offs_d[None, :]
    cc_offs = offs_c[:, None] * C + offs_c[None, :]
    strict_tril = offs_c[:, None] > offs_c[None, :]

    chunk_idx = pid_bh * n_chunks + pid_c
    base_cd = chunk_idx * (C * D)
    base_cc = chunk_idx * (C * C)
    base_c = chunk_idx * C

    q_c = tl.load(Q_ptr + base_cd + cd_offs).to(tl.float32)
    k_c = tl.load(K_ptr + base_cd + cd_offs).to(tl.float32)
    v_c = tl.load(V_ptr + base_cd + cd_offs).to(tl.float32)
    b_c = tl.load(Beta_ptr + base_c + offs_c).to(tl.float32)
    a_inv = tl.load(A_ptr + base_cc + cc_offs).to(tl.float32)
    l_kk = tl.load(Lkk_ptr + base_cc + cc_offs).to(tl.float32)

    du0 = tl.load(dU0_ptr + base_cd + cd_offs).to(tl.float32)
    dw = tl.load(dW_ptr + base_cd + cd_offs).to(tl.float32)
    dmqk = tl.load(dMqk_ptr + base_cc + cc_offs).to(tl.float32)
    dlkk_s = tl.load(dLkk_ptr + base_cc + cc_offs).to(tl.float32)
    dq_s = tl.load(dQ_scan_ptr + base_cd + cd_offs).to(tl.float32)
    dk_s = tl.load(dK_scan_ptr + base_cd + cd_offs).to(tl.float32)
    dv_s = tl.load(dV_scan_ptr + base_cd + cd_offs).to(tl.float32)

    a_t = tl.trans(a_inv)
    dvb = tl.dot(a_t, du0, input_precision="ieee")
    dkb = tl.dot(a_t, dw, input_precision="ieee")

    kb = b_c[:, None] * k_c
    vb = b_c[:, None] * v_c
    da = tl.dot(du0, tl.trans(vb), input_precision="ieee") + tl.dot(dw, tl.trans(kb), input_precision="ieee")
    db_raw = -tl.dot(tl.dot(a_t, da, input_precision="ieee"), a_t, input_precision="ieee")
    db_mat = tl.where(strict_tril, db_raw, 0.0)

    dbeta = (
        tl.sum(db_mat * l_kk, axis=1)
        + tl.sum(dkb * k_c, axis=1)
        + tl.sum(dvb * v_c, axis=1)
    )
    dlkk_tot = tl.where(strict_tril, dlkk_s + b_c[:, None] * db_mat, 0.0)
    sym_dlkk = dlkk_tot + tl.trans(dlkk_tot)

    dq = dq_s + tl.dot(dmqk, k_c, input_precision="ieee")
    dk = (
      dk_s
      + b_c[:, None] * dkb
      + tl.dot(tl.trans(dmqk), q_c, input_precision="ieee")
      + tl.dot(sym_dlkk, k_c, input_precision="ieee")
    )
    dv = dv_s + b_c[:, None] * dvb

    tl.store(dQ_ptr + base_cd + cd_offs, dq)
    tl.store(dK_ptr + base_cd + cd_offs, dk)
    tl.store(dV_ptr + base_cd + cd_offs, dv)
    tl.store(dBeta_ptr + base_c + offs_c, dbeta)


class _SSASyncTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        cp_tau: float,
        cp_gamma: float,
        ssa_margin: float,
        ssa_gamma: float,
        chunk_size: int,
        m_stack: int,
    ):
        B, H, T, D = q.shape
        C = chunk_size
        n_chunks = T // C

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        beta_c = beta.contiguous()

        A = torch.empty((B, H, n_chunks, C, C), device=q.device, dtype=torch.float32)
        Lkk = torch.empty((B, H, n_chunks, C, C), device=q.device, dtype=torch.float32)
        Mqk = torch.empty((B, H, n_chunks, C, C), device=q.device, dtype=torch.float32)
        W = torch.empty((B, H, n_chunks, C, D), device=q.device, dtype=torch.float32)
        U0 = torch.empty((B, H, n_chunks, C, D), device=q.device, dtype=torch.float32)

        _wy_prep_fwd_kernel[(B * H, n_chunks)](
            q_c,
            k_c,
            v_c,
            beta_c,
            A,
            Lkk,
            Mqk,
            W,
            U0,
            n_chunks,
            C=C,
            D=D,
            num_warps=4,
            num_stages=1,
        )

        Y = torch.empty((B, H, T, D), device=q.device, dtype=torch.float32)
        S_final = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
        stack_S = torch.zeros((B, H, m_stack, D, D), device=q.device, dtype=torch.float32)
        top_survival = torch.zeros((B,), device=q.device, dtype=torch.float32)
        ring_top = torch.zeros((B,), device=q.device, dtype=torch.int64)
        stack_depth = torch.zeros((B,), device=q.device, dtype=torch.int64)

        S_prev_hist = torch.empty((B, n_chunks, H, D, D), device=q.device, dtype=torch.float32)
        S_under_hist = torch.empty((B, n_chunks, H, D, D), device=q.device, dtype=torch.float32)
        gh_hist = torch.empty((B, n_chunks, H), device=q.device, dtype=torch.float32)
        gc_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.float32)
        has_ckpt_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.float32)
        sig_rb_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.float32)
        rb_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.float32)
        under_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.int32)
        next_top_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.int32)
        popped_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.int32)
        pushed_hist = torch.empty((B, n_chunks), device=q.device, dtype=torch.int32)

        _ssa_sync_fwd_scan_kernel[(B,)](
            q_c,
            k_c,
            v_c,
            W,
            U0,
            Lkk,
            Mqk,
            Y,
            S_final,
            stack_S,
            top_survival,
            ring_top,
            stack_depth,
            S_prev_hist,
            S_under_hist,
            gh_hist,
            gc_hist,
            has_ckpt_hist,
            sig_rb_hist,
            rb_hist,
            under_hist,
            next_top_hist,
            popped_hist,
            pushed_hist,
            float(cp_tau),
            float(cp_gamma),
            float(ssa_margin),
            float(ssa_gamma),
            H,
            n_chunks,
            m_stack,
            C=C,
            D=D,
            num_warps=4,
            num_stages=1,
        )

        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            beta_c,
            A,
            Lkk,
            Mqk,
            W,
            U0,
            S_prev_hist,
            S_under_hist,
            gh_hist,
            gc_hist,
            has_ckpt_hist,
            sig_rb_hist,
            rb_hist,
            under_hist,
            next_top_hist,
            popped_hist,
            pushed_hist,
        )
        ctx.cp_gamma = float(cp_gamma)
        ctx.ssa_gamma = float(ssa_gamma)
        ctx.chunk_size = C
        ctx.m_stack = m_stack
        ctx.mark_non_differentiable(ring_top, stack_depth)
        return Y, S_final, stack_S, top_survival, ring_top, stack_depth

    @staticmethod
    def backward(ctx, dY, dS_final, dStack_final, dSurv_final, _dTop, _dDepth):
        (
            q_c,
            k_c,
            v_c,
            beta_c,
            A,
            Lkk,
            Mqk,
            W,
            U0,
            S_prev_hist,
            S_under_hist,
            gh_hist,
            gc_hist,
            has_ckpt_hist,
            sig_rb_hist,
            rb_hist,
            under_hist,
            next_top_hist,
            popped_hist,
            pushed_hist,
        ) = ctx.saved_tensors

        B, H, T, D = q_c.shape
        C = ctx.chunk_size
        m_stack = ctx.m_stack
        n_chunks = T // C

        dy_c = dY.contiguous() if dY is not None else torch.zeros_like(q_c)
        ds_buf = (
            dS_final.contiguous().clone()
            if dS_final is not None
            else torch.zeros((B, H, D, D), device=q_c.device, dtype=torch.float32)
        )
        dstack_buf = (
            dStack_final.contiguous().clone()
            if dStack_final is not None
            else torch.zeros((B, H, m_stack, D, D), device=q_c.device, dtype=torch.float32)
        )
        dsurv_buf = (
            dSurv_final.contiguous().clone()
            if dSurv_final is not None
            else torch.zeros((B,), device=q_c.device, dtype=torch.float32)
        )
        ds_base_buf = torch.empty((B, H, D, D), device=q_c.device, dtype=torch.float32)

        dU0 = torch.empty_like(U0)
        dW = torch.empty_like(W)
        dMqk = torch.empty_like(Mqk)
        dLkk = torch.empty_like(Lkk)
        dQ_scan = torch.empty((B, H, n_chunks, C, D), device=q_c.device, dtype=torch.float32)
        dK_scan = torch.empty((B, H, n_chunks, C, D), device=q_c.device, dtype=torch.float32)
        dV_scan = torch.empty((B, H, n_chunks, C, D), device=q_c.device, dtype=torch.float32)

        _ssa_sync_bwd_scan_kernel[(B,)](
            q_c,
            k_c,
            v_c,
            W,
            U0,
            Lkk,
            Mqk,
            dy_c,
            ds_buf,
            dstack_buf,
            dsurv_buf,
            ds_base_buf,
            S_prev_hist,
            S_under_hist,
            gh_hist,
            gc_hist,
            has_ckpt_hist,
            sig_rb_hist,
            rb_hist,
            under_hist,
            next_top_hist,
            popped_hist,
            pushed_hist,
            dU0,
            dW,
            dMqk,
            dLkk,
            dQ_scan,
            dK_scan,
            dV_scan,
            ctx.cp_gamma,
            ctx.ssa_gamma,
            H,
            n_chunks,
            m_stack,
            C=C,
            D=D,
            num_warps=4,
            num_stages=1,
        )

        dQ = torch.empty_like(q_c)
        dK = torch.empty_like(k_c)
        dV = torch.empty_like(v_c)
        dBeta = torch.empty_like(beta_c)

        _wy_prep_bwd_kernel[(B * H, n_chunks)](
            q_c,
            k_c,
            v_c,
            beta_c,
            A,
            Lkk,
            dU0,
            dW,
            dMqk,
            dLkk,
            dQ_scan,
            dK_scan,
            dV_scan,
            dQ,
            dK,
            dV,
            dBeta,
            n_chunks,
            C=C,
            D=D,
            num_warps=4,
            num_stages=1,
        )

        return dQ, dK, dV, dBeta, None, None, None, None, None, None


class _SSASyncCPUFunction(torch.autograd.Function):
    """Exact WY + decoupled reverse-scan autograd fallback used only on non-CUDA tensors."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        cp_tau: float,
        cp_gamma: float,
        ssa_margin: float,
        ssa_gamma: float,
        chunk_size: int,
        m_stack: int,
    ):
        B, H, T, D = q.shape
        C = chunk_size
        nc = T // C
        half = C // 2
        qc = q.contiguous().view(B, H, nc, C, D)
        kc = k.contiguous().view(B, H, nc, C, D)
        vc = v.contiguous().view(B, H, nc, C, D)
        bc = beta.contiguous().view(B, H, nc, C)

        L_kk = torch.tril(kc @ kc.transpose(-1, -2), diagonal=-1)
        B_mat = bc.unsqueeze(-1) * L_kk
        eye = torch.eye(C, device=q.device, dtype=q.dtype)
        B2 = B_mat @ B_mat
        B4 = B2 @ B2
        B8 = B4 @ B4
        A = (eye - B_mat) @ (eye + B2) @ (eye + B4) @ (eye + B8)
        if C == 32:
            A = A @ (eye + B8 @ B8)

        Kb = bc.unsqueeze(-1) * kc
        Vb = bc.unsqueeze(-1) * vc
        W = A @ Kb
        U0 = A @ Vb
        M_qk = torch.tril(qc @ kc.transpose(-1, -2), diagonal=0)

        S = q.new_zeros(B, H, D, D)
        stack_S = q.new_zeros(B, H, m_stack, D, D)
        surv = q.new_zeros(B)
        top = torch.zeros(B, dtype=torch.long, device=q.device)
        depth = torch.zeros(B, dtype=torch.long, device=q.device)
        yc = q.new_zeros(B, H, nc, C, D)

        S_prev_hist = q.new_empty(B, nc, H, D, D)
        S_under_hist = q.new_empty(B, nc, H, D, D)
        gh_hist = q.new_empty(B, nc, H)
        gc_hist = q.new_empty(B, nc)
        has_ckpt_hist = q.new_empty(B, nc)
        sig_rb_hist = q.new_empty(B, nc)
        rb_hist = q.new_empty(B, nc)
        under_hist = torch.empty((B, nc), dtype=torch.long, device=q.device)
        next_top_hist = torch.empty((B, nc), dtype=torch.long, device=q.device)
        popped_hist = torch.empty((B, nc), dtype=torch.bool, device=q.device)
        pushed_hist = torch.empty((B, nc), dtype=torch.bool, device=q.device)

        for c in range(nc):
            under = (top - 1) % m_stack
            idx_u = under.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
            S_under = stack_S.gather(2, idx_u).squeeze(2)

            S_prev_hist[:, c] = S
            S_under_hist[:, c] = S_under

            U_tent = U0[:, :, c] - W[:, :, c] @ S.transpose(-1, -2)
            yc[:, :, c] = qc[:, :, c] @ S.transpose(-1, -2) + M_qk[:, :, c] @ U_tent
            P_diff = L_kk[:, :, c] @ U_tent
            delta_h = (P_diff[:, :, half:, :] * vc[:, :, c, half:, :]).sum(dim=-1).mean(dim=-1)
            g_h = torch.sigmoid(cp_gamma * (delta_h - cp_tau))
            g_c = g_h.mean(dim=1)

            audit_h = ((kc[:, :, c] @ (S - S_under).transpose(-1, -2)) * vc[:, :, c]).sum(dim=(-1, -2)) / C
            audit_c = audit_h.mean(dim=1)
            new_surv = surv + audit_c

            has_ckpt = (depth > 0).to(q.dtype)
            sig_rb = torch.sigmoid(ssa_gamma * (-new_surv - ssa_margin))
            rb = has_ckpt * sig_rb
            S_base = S + rb.view(B, 1, 1, 1) * (S_under - S)

            popped = (depth > 0) & (rb > 0.5)
            top_mid = torch.where(popped, under, top)
            depth_mid = torch.where(popped, depth - 1, depth)
            surv_mid = torch.where(popped, q.new_zeros(B), new_surv)

            U_rep = U0[:, :, c] - W[:, :, c] @ S_base.transpose(-1, -2)
            S_next = S_base + g_c.view(B, 1, 1, 1) * (U_rep.transpose(-1, -2) @ kc[:, :, c])

            pushed = g_c > 0.5
            next_top = torch.where(pushed, (top_mid + 1) % m_stack, top_mid)
            next_depth = torch.where(pushed, (depth_mid + 1).clamp(max=m_stack - 1), depth_mid)
            idx_w = next_top.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
            cur_slot = stack_S.gather(2, idx_w)
            new_slot = torch.where(pushed.view(B, 1, 1, 1, 1), S_next.unsqueeze(2), cur_slot)
            stack_S = stack_S.scatter(2, idx_w, new_slot)
            surv = torch.where(pushed, q.new_zeros(B), surv_mid)

            gh_hist[:, c] = g_h
            gc_hist[:, c] = g_c
            has_ckpt_hist[:, c] = has_ckpt
            sig_rb_hist[:, c] = sig_rb
            rb_hist[:, c] = rb
            under_hist[:, c] = under
            next_top_hist[:, c] = next_top
            popped_hist[:, c] = popped
            pushed_hist[:, c] = pushed

            top = next_top
            depth = next_depth
            S = S_next

        ctx.save_for_backward(
            qc,
            kc,
            vc,
            bc,
            A,
            L_kk,
            M_qk,
            W,
            U0,
            S_prev_hist,
            S_under_hist,
            gh_hist,
            gc_hist,
            has_ckpt_hist,
            sig_rb_hist,
            rb_hist,
            under_hist,
            next_top_hist,
            popped_hist,
            pushed_hist,
        )
        ctx.cp_gamma = float(cp_gamma)
        ctx.ssa_gamma = float(ssa_gamma)
        ctx.chunk_size = C
        ctx.m_stack = m_stack
        ctx.mark_non_differentiable(top, depth)
        return yc.view(B, H, T, D), S, stack_S, surv, top, depth

    @staticmethod
    def backward(ctx, dY, dS_final, dStack_final, dSurv_final, _dTop, _dDepth):
        (
            qc,
            kc,
            vc,
            bc,
            A,
            L_kk,
            M_qk,
            W,
            U0,
            S_prev_hist,
            S_under_hist,
            gh_hist,
            gc_hist,
            has_ckpt_hist,
            sig_rb_hist,
            rb_hist,
            under_hist,
            next_top_hist,
            popped_hist,
            pushed_hist,
        ) = ctx.saved_tensors
        B, H, nc, C, D = qc.shape
        T = nc * C
        half = C // 2
        m_stack = ctx.m_stack

        gyc = dY.contiguous().view(B, H, nc, C, D) if dY is not None else torch.zeros_like(qc)
        dS = dS_final.clone() if dS_final is not None else qc.new_zeros(B, H, D, D)
        dstack = dStack_final.clone() if dStack_final is not None else qc.new_zeros(B, H, m_stack, D, D)
        dsurv = dSurv_final.clone() if dSurv_final is not None else qc.new_zeros(B)

        dU0 = torch.zeros_like(U0)
        dW = torch.zeros_like(W)
        dMqk = torch.zeros_like(M_qk)
        dLkk_scan = torch.zeros_like(L_kk)
        dQ_scan = torch.zeros_like(qc)
        dK_scan = torch.zeros_like(kc)
        dV_scan = torch.zeros_like(vc)

        half_mask = (torch.arange(C, device=qc.device) >= half).to(qc.dtype).view(1, 1, C, 1) / (C - half)

        for c in range(nc - 1, -1, -1):
            S_prev = S_prev_hist[:, c]
            S_under = S_under_hist[:, c]
            g_h = gh_hist[:, c]
            g_c = gc_hist[:, c]
            has_ckpt = has_ckpt_hist[:, c]
            sig_rb = sig_rb_hist[:, c]
            rb = rb_hist[:, c]
            under = under_hist[:, c]
            next_top = next_top_hist[:, c]
            popped = popped_hist[:, c]
            pushed = pushed_hist[:, c]

            S_base = S_prev + rb.view(B, 1, 1, 1) * (S_under - S_prev)
            dsurv_mid = torch.where(pushed, qc.new_zeros(B), dsurv)

            idx_w = next_top.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
            dstack_w = dstack.gather(2, idx_w).squeeze(2)
            dS_next = dS + torch.where(pushed.view(B, 1, 1, 1), dstack_w, qc.new_zeros(B, H, D, D))
            dstack = torch.where(
                pushed.view(B, 1, 1, 1, 1),
                dstack.scatter(2, idx_w, torch.zeros_like(dstack[:, :, :1])),
                dstack,
            )

            U_rep = U0[:, :, c] - W[:, :, c] @ S_base.transpose(-1, -2)
            delta_S_rep = U_rep.transpose(-1, -2) @ kc[:, :, c]
            dg_c = (dS_next * delta_S_rep).sum(dim=(1, 2, 3))
            dU_rep = g_c.view(B, 1, 1, 1) * (kc[:, :, c] @ dS_next.transpose(-1, -2))
            dK_scan[:, :, c] += g_c.view(B, 1, 1, 1) * (U_rep @ dS_next)

            dU0[:, :, c] += dU_rep
            dW[:, :, c] -= dU_rep @ S_base
            dS_base = dS_next - dU_rep.transpose(-1, -2) @ W[:, :, c]

            U_tent = U0[:, :, c] - W[:, :, c] @ S_prev.transpose(-1, -2)
            P_diff = L_kk[:, :, c] @ U_tent
            ddelta_h = (dg_c.unsqueeze(1) / H) * ctx.cp_gamma * g_h * (1.0 - g_h)
            dP_diff = ddelta_h.view(B, H, 1, 1) * half_mask * vc[:, :, c]
            dV_scan[:, :, c] += ddelta_h.view(B, H, 1, 1) * half_mask * P_diff
            dLkk_scan[:, :, c] = torch.tril(dP_diff @ U_tent.transpose(-1, -2), diagonal=-1)
            dU_tent = L_kk[:, :, c].transpose(-1, -2) @ dP_diff

            dy_c = gyc[:, :, c]
            dQ_scan[:, :, c] = dy_c @ S_prev
            dS_prev_y = dy_c.transpose(-1, -2) @ qc[:, :, c]
            dMqk[:, :, c] = torch.tril(dy_c @ U_tent.transpose(-1, -2), diagonal=0)
            dU_tent += M_qk[:, :, c].transpose(-1, -2) @ dy_c

            dU0[:, :, c] += dU_tent
            dW[:, :, c] -= dU_tent @ S_prev
            dS_prev_tent = -dU_tent.transpose(-1, -2) @ W[:, :, c]

            dnew_surv = torch.where(popped, qc.new_zeros(B), dsurv_mid)
            drb = (dS_base * (S_under - S_prev)).sum(dim=(1, 2, 3))
            dS_prev = dS_base * (1.0 - rb.view(B, 1, 1, 1)) + dS_prev_y + dS_prev_tent
            dS_under = dS_base * rb.view(B, 1, 1, 1)

            dnew_surv = dnew_surv + drb * has_ckpt * (-ctx.ssa_gamma) * sig_rb * (1.0 - sig_rb)
            dsurv = dnew_surv
            alpha = (dnew_surv / (H * C)).view(B, 1, 1, 1)
            vk = vc[:, :, c].transpose(-1, -2) @ kc[:, :, c]
            dS_prev += alpha * vk
            dS_under -= alpha * vk
            S_diff = S_prev - S_under
            dV_scan[:, :, c] += alpha * (kc[:, :, c] @ S_diff.transpose(-1, -2))
            dK_scan[:, :, c] += alpha * (vc[:, :, c] @ S_diff)

            idx_u = under.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
            cur_du = dstack.gather(2, idx_u)
            dstack = dstack.scatter(2, idx_u, cur_du + dS_under.unsqueeze(2))
            dS = dS_prev

        Kb = bc.unsqueeze(-1) * kc
        Vb = bc.unsqueeze(-1) * vc
        dVb = A.transpose(-1, -2) @ dU0
        dKb = A.transpose(-1, -2) @ dW
        dA = dU0 @ Vb.transpose(-1, -2) + dW @ Kb.transpose(-1, -2)
        dB_mat = torch.tril(-A.transpose(-1, -2) @ dA @ A.transpose(-1, -2), diagonal=-1)

        dbeta_c = (dB_mat * L_kk).sum(-1) + (dKb * kc).sum(-1) + (dVb * vc).sum(-1)
        dLkk_tot = torch.tril(dLkk_scan + bc.unsqueeze(-1) * dB_mat, diagonal=-1)
        dVc = dV_scan + bc.unsqueeze(-1) * dVb
        dQc = dQ_scan + dMqk @ kc
        dKc = (
            dK_scan
            + bc.unsqueeze(-1) * dKb
            + dMqk.transpose(-1, -2) @ qc
            + (dLkk_tot + dLkk_tot.transpose(-1, -2)) @ kc
        )
        return (
            dQc.view(B, H, T, D),
            dKc.view(B, H, T, D),
            dVc.view(B, H, T, D),
            dbeta_c.view(B, H, T),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def ssa_sync_deltanet_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    cp_tau: float = 0.04,
    cp_gamma: float = 25.0,
    ssa_margin: float = 0.03,
    ssa_gamma: float = 30.0,
    chunk_size: int = 16,
    m_stack: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton forward + backward Synchronized Ring-Stack SSA DeltaNet."""
    assert q.ndim == 4 and k.shape == q.shape and v.shape == q.shape
    B, H, T, D = q.shape
    assert beta.shape == (B, H, T)
    assert T % chunk_size == 0

    if q.is_cuda and _HAS_TRITON:
        return _SSASyncTritonFunction.apply(
            q.float(),
            k.float(),
            v.float(),
            beta.float(),
            cp_tau,
            cp_gamma,
            ssa_margin,
            ssa_gamma,
            chunk_size,
            m_stack,
        )
    return _SSASyncCPUFunction.apply(
        q.float(),
        k.float(),
        v.float(),
        beta.float(),
        cp_tau,
        cp_gamma,
        ssa_margin,
        ssa_gamma,
        chunk_size,
        m_stack,
    )
