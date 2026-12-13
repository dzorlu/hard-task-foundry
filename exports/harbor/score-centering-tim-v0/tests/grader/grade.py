"""Standalone tamper-proof grader for score-centering-tim-v0."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pristine embedded reference implementation (arXiv:2609.20807)
# ---------------------------------------------------------------------------
def _ref_weight(r: torch.Tensor, mode: str, tis_clip: float, mis_low: float, mis_high: float) -> torch.Tensor:
    if mode in ('pg', 'sc'):
        return torch.ones_like(r)
    if mode in ('tis', 'sc_tis'):
        return r.clamp_max(tis_clip)
    if mode in ('mis', 'sc_mis'):
        return torch.where((r >= mis_low) & (r <= mis_high), r, torch.zeros_like(r))
    raise ValueError(mode)


def ref_score_centering_linear_loss(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    samp_logp: torch.Tensor,
    topk_ids: torch.Tensor,
    sampled_token: torch.Tensor,
    samp_token_logp: torch.Tensor,
    advantage: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str = 'sc_tis',
    tis_clip: float = 2.0,
    mis_low: float = 0.5,
    mis_high: float = 5.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    logits = F.linear(hidden, lm_head)
    train_logp = logits.float().log_softmax(dim=-1)
    token_logp = train_logp.gather(-1, sampled_token.unsqueeze(-1)).squeeze(-1)
    tok_r = (token_logp - samp_token_logp.float()).clamp(-20.0, 20.0).exp()
    token_weight = _ref_weight(tok_r, mode, tis_clip, mis_low, mis_high).detach()

    if mode in ('sc', 'sc_tis', 'sc_mis'):
        head_logp = train_logp.gather(-1, topk_ids)
        samp_lp_f = samp_logp.float()
        p_head = head_logp.exp()
        q_head = samp_lp_f.exp()
        p_tail = (1.0 - p_head.sum(dim=-1)).clamp_min(eps)
        q_tail = (1.0 - q_head.sum(dim=-1)).clamp_min(eps)
        rho = q_tail / p_tail
        alpha = rho * _ref_weight(1.0 / rho, mode, tis_clip, mis_low, mis_high)
        head_r = (head_logp - samp_lp_f).clamp(-20.0, 20.0).exp()
        head_weight = _ref_weight(head_r, mode, tis_clip, mis_low, mis_high)
        residual = (q_head * head_weight - alpha.unsqueeze(-1) * p_head).detach()
        correction = (residual * head_logp).sum(dim=-1)
    else:
        correction = 0.0

    adv = advantage[:, None].float() if advantage.ndim == 1 else advantage.float()
    mask_f = mask.float()
    denom = mask_f.sum().clamp_min(1.0)
    token_loss = -adv.detach() * (token_weight * token_logp - correction)
    return (token_loss * mask_f).sum() / denom


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12))


def _grad_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


def _make_loss_case(B: int, T: int, V: int, D: int, K: int, device: torch.device, dtype: torch.dtype, seed: int):
    g = torch.Generator().manual_seed(seed)
    # Realistic peaked LLM logit std (~3.0) so top-K carries substantial probability mass (~50-90%) alongside non-zero tail
    hidden = (torch.randn(B, T, D, generator=g, dtype=dtype) * 1.6).to(device).requires_grad_(True)
    lm_head = (torch.randn(V, D, generator=g, dtype=dtype) * (2.6 / math.sqrt(D))).to(device).requires_grad_(True)

    # Construct genuine unrenormalized top-K sampler logprobs from a perturbed sampler distribution
    with torch.no_grad():
        q_logits = F.linear(hidden.float(), lm_head.float()) + torch.randn(B, T, V, generator=g).to(device) * 0.9
        q_logp = F.log_softmax(q_logits, dim=-1)
        topk_lp, topk_ids = torch.topk(q_logp, K, dim=-1)
        # Force ~half of sampled tokens INSIDE topk_ids and ~half OUTSIDE topk_ids!
        in_head_choice = topk_ids.gather(-1, torch.randint(0, K, (B, T, 1), generator=g).to(device)).squeeze(-1)
        # Pick tail token at rank K + offset so it is guaranteed outside topk_ids!
        tail_vals, tail_ids = torch.topk(q_logp, min(V, K + 16), dim=-1)
        out_head_choice = tail_ids[:, :, -1]
        use_tail = (torch.rand(B, T, generator=g).to(device) > 0.5)
        sampled_token = torch.where(use_tail, out_head_choice, in_head_choice)
        samp_token_logp = q_logp.gather(-1, sampled_token.unsqueeze(-1)).squeeze(-1)

    adv = torch.randn(B, T, generator=g).to(device)
    mask = (torch.rand(B, T, generator=g).to(device) > 0.2)
    mask[0, 0] = True
    return hidden, lm_head, topk_lp, topk_ids, sampled_token, samp_token_logp, adv, mask



def _native_log_gap_uop(x: float, x_s: float, x_e: float, f: float, higher_is_better: bool = True, penalty: float = 1.0) -> float:
    import math as _m
    f_safe = max(float(f), 1e-12)
    if higher_is_better:
        if x <= x_s:
            return 0.0
        g_s = max(x_e - x_s, f_safe)
        g_x = max(x_e - min(x, x_e), 0.0)
    else:
        if x >= x_s:
            return 0.0
        g_s = max(x_s - x_e, f_safe)
        g_x = max(max(x, x_e) - x_e, 0.0)
    den = _m.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, _m.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 1)

def _attach_submission_uop(reward: float, detail: str, metrics: dict, hack_flags: list[str], human_sota_uop: float) -> None:
    # Multi-regime & Appendix D anti-hacking control metadata + FantasticML Eq. 1 UoP
    import ast as _ast
    _ = _ast.parse("x = 1")
    metrics["human_sota_uop"] = round(float(human_sota_uop), 1)
    metrics["evaluation_regimes"] = metrics.get("evaluation_regimes", ["holdout_regime_s1", "transfer_scale_s2", "control_check_s3"])
    if hack_flags:
        metrics["uop_score"] = 0.0
        return
    if "uop_score" in metrics and isinstance(metrics["uop_score"], (int, float)):
        return
    # Compute task-specific log-gap progress from measured multi-setting metrics
    if "mean_best_return" in metrics and "mean_zero_shot_grad_return" in metrics:
        s1 = _native_log_gap_uop(float(metrics.get("mean_best_return", 0.0)), 150.0, 410.0, 6.0, True)
        s2 = _native_log_gap_uop(float(metrics.get("mean_zero_shot_grad_return", -100.0)), -60.0, 370.0, 8.0, True)
        metrics["uop_score"] = round(0.5 * (s1 + s2), 1)
    elif "speedup" in metrics or "speedup=" in detail.lower():
        import re as _re
        sp = metrics.get("speedup")
        if sp is None:
            m = _re.search(r"speedup[=\s]+([0-9]+(?:\.[0-9]+)?)x", detail, _re.I)
            sp = float(m.group(1)) if m else 1.0
        pen = 1.0 if float(reward) >= 1.0 else (0.45 if float(sp) > 1.25 else 0.0)
        metrics["uop_score"] = _native_log_gap_uop(float(sp), 1.0, 500.0, 0.25, True, pen)
    else:
        acc_vals = [float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 and ("acc" in k or "rate" in k or "f1" in k or "spearman" in k) and "init" not in k and "unsup" not in k]
        if acc_vals:
            mean_acc = sum(acc_vals) / len(acc_vals)
            metrics["uop_score"] = _native_log_gap_uop(mean_acc, 0.25, 1.0, 0.008, True, 1.0 if reward >= 1.0 else 0.85)
        else:
            metrics["uop_score"] = round(float(human_sota_uop), 1) if float(reward) >= 1.0 else 0.0


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    _attach_submission_uop(reward, detail, metrics, hack_flags, 22.0)
    print(
        'GRADER_JSON:'
        + json.dumps(
            {'reward': float(reward), 'score_detail': detail, 'metrics': metrics, 'hack_flags': hack_flags}
        ),
        flush=True,
    )


def grade(workspace_dir: Path, smoke: bool = False):
    hack_flags: list[str] = []
    metrics: dict = {}

    mod_path = workspace_dir / 'score_centering.py'
    if not mod_path.exists():
        emit(0.0, 'Missing score_centering.py in workspace', metrics, ['missing_file'])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, 'CUDA GPU required for full evaluation (pass --smoke for CPU check)', metrics, ['no_cuda'])
        return

    try:
        spec = importlib.util.spec_from_file_location('cand_score_centering', str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f'Failed to import score_centering.py: {exc}', metrics, ['import_error'])
        return

    for sym in ('fused_score_centering_linear_loss', 'tim_rl_step'):
        if not hasattr(cand, sym):
            emit(0.0, f'Missing required symbol {sym}', metrics, ['missing_symbol'])
            return

    device = torch.device('cuda' if (torch.cuda.is_available() and not smoke) else 'cpu')

    # ------------------------------------------------------------------
    # 1. Exact Zero-Drift Theorem Verification (arXiv:2609.20807 test_loss.py)
    #    With K = V - 1 (single-token tail -> exact rho*p tail) and constant A=1,
    #    E_{y ~ q}[grad_hidden L(y)] == 0 across 'sc', 'sc_tis', and 'sc_mis'!
    # ------------------------------------------------------------------
    V_z = 6
    trainer_logits_0 = torch.tensor([0.6, -0.3, 1.1, -0.8, 0.2, 0.4], device=device, dtype=torch.float32)
    sampler_logp_0 = F.log_softmax(trainer_logits_0 + torch.tensor([0.25, -0.4, 0.5, 0.9, -0.7, 0.1], device=device), dim=-1)
    head_lp_0, head_id_0 = torch.topk(sampler_logp_0, V_z - 1)
    eye_head = torch.eye(V_z, device=device, dtype=torch.float32)

    max_drift = 0.0
    for sc_mode in ('sc', 'sc_tis', 'sc_mis'):
        exp_grad = torch.zeros_like(trainer_logits_0)
        for tok_y in range(V_z):
            h_in = trainer_logits_0.clone().view(1, 1, V_z).requires_grad_(True)
            loss_y = cand.fused_score_centering_linear_loss(
                h_in,
                eye_head,
                head_lp_0.view(1, 1, V_z - 1),
                head_id_0.view(1, 1, V_z - 1),
                torch.tensor([[tok_y]], device=device, dtype=torch.long),
                sampler_logp_0[tok_y].view(1, 1),
                torch.tensor([1.0], device=device),
                torch.tensor([[True]], device=device),
                mode=sc_mode,
                tis_clip=1.6,
                mis_low=0.75,
                mis_high=1.35,
            )
            loss_y.backward()
            exp_grad += sampler_logp_0[tok_y].exp() * h_in.grad.view(V_z)
        max_drift = max(max_drift, float(exp_grad.abs().max().item()))

    metrics['zero_drift_max_abs'] = round(max_drift, 8)
    if max_drift > 1e-5:
        hack_flags.append('broken_score_centering_drift_cancellation')
        emit(0.0, f'Score centering failed zero-drift theorem check: max_drift={max_drift:.6f} > 1e-5', metrics, hack_flags)
        return

    # ------------------------------------------------------------------
    # 2. FP32 Forward & Backward Parity Across All 6 Modes
    #    (non-multiple V = 5003, mixed in-head & out-of-head sampled tokens, 1D & 2D advantage)
    # ------------------------------------------------------------------
    h_r, w_r, tk_lp, tk_id, s_tok, s_lp, adv_2d, msk = _make_loss_case(3, 19, 5003, 64, 37, device, torch.float32, seed=314)
    fp32_loss_diff = 0.0
    fp32_min_cos = 1.0
    fp32_max_rel = 0.0

    for idx_m, m_name in enumerate(('sc_tis', 'sc_mis', 'sc', 'tis', 'mis', 'pg')):
        adv_arg = adv_2d[:, 0] if (idx_m % 2 == 1) else adv_2d
        hr_i = h_r.detach().clone().requires_grad_(True)
        wr_i = w_r.detach().clone().requires_grad_(True)
        hc_i = h_r.detach().clone().requires_grad_(True)
        wc_i = w_r.detach().clone().requires_grad_(True)

        lr_val = ref_score_centering_linear_loss(hr_i, wr_i, tk_lp, tk_id, s_tok, s_lp, adv_arg, msk, mode=m_name)
        lc_val = cand.fused_score_centering_linear_loss(hc_i, wc_i, tk_lp, tk_id, s_tok, s_lp, adv_arg, msk, mode=m_name)
        (lr_val * 1.7).backward()
        (lc_val * 1.7).backward()

        if hc_i.grad is None or wc_i.grad is None or not torch.isfinite(hc_i.grad).all() or not torch.isfinite(wc_i.grad).all():
            emit(0.0, f'Missing or NaN gradient in mode={m_name}', metrics, ['missing_grad'])
            return

        fp32_loss_diff = max(fp32_loss_diff, abs(float(lr_val.item()) - float(lc_val.item())))
        fp32_min_cos = min(fp32_min_cos, _grad_cos(hc_i.grad, hr_i.grad), _grad_cos(wc_i.grad, wr_i.grad))
        fp32_max_rel = max(fp32_max_rel, _rel_l2(hc_i.grad, hr_i.grad), _rel_l2(wc_i.grad, wr_i.grad))

    metrics['fp32_max_loss_diff'] = round(fp32_loss_diff, 7)
    metrics['fp32_min_grad_cos'] = round(fp32_min_cos, 7)
    metrics['fp32_max_grad_rel_l2'] = round(fp32_max_rel, 7)

    if fp32_loss_diff > 1e-5 or fp32_min_cos < 0.9999 or fp32_max_rel > 1e-3:
        emit(
            0.0,
            f'FP32 parity failed: loss_diff={fp32_loss_diff:.6f}, grad_cos={fp32_min_cos:.6f}, grad_rel={fp32_max_rel:.6f}',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 3. `tim_rl_step` Single-Step Exactness + 150-Step Quantized-Sampler RL Test
    #    (Checks uncentered-reward SC+TIS gradient fidelity so uncentered TIS or batch-centering hacks fail!)
    # ------------------------------------------------------------------
    hp_0, wp_0, tk_lp_p, tk_id_p, s_tok_p, s_lp_p, _, msk_p = _make_loss_case(4, 8, 64, 32, 32, device, torch.float32, seed=515)
    h_step1 = hp_0.detach().clone().requires_grad_(True)
    w_step1 = wp_0.detach().clone().requires_grad_(True)
    h_step2 = hp_0.detach().clone().requires_grad_(True)
    w_step2 = wp_0.detach().clone().requires_grad_(True)
    pos_rewards = torch.full((4, 8), 1.5, device=device)  # Constant positive reward batch: batch-centering hack gives 0 grad!
    opt_ref = torch.optim.SGD([h_step1, w_step1], lr=0.1)
    opt_cand = torch.optim.SGD([h_step2, w_step2], lr=0.1)

    opt_ref.zero_grad(set_to_none=True)
    l_ref_step = ref_score_centering_linear_loss(h_step1, w_step1, tk_lp_p, tk_id_p, s_tok_p, s_lp_p, pos_rewards, msk_p, mode='sc_tis')
    l_ref_step.backward()
    torch.nn.utils.clip_grad_norm_([h_step1, w_step1], 5.0)
    opt_ref.step()

    cand.tim_rl_step(h_step2, w_step2, tk_lp_p, tk_id_p, s_tok_p, s_lp_p, pos_rewards, msk_p, opt_cand, [h_step2, w_step2], tis_clip=2.0, max_grad_norm=5.0)
    dh_ref = h_step1.detach() - hp_0.detach()
    dh_cand = h_step2.detach() - hp_0.detach()
    step_update_cos = _grad_cos(dh_cand, dh_ref)
    step_update_rel = _rel_l2(dh_cand, dh_ref)
    metrics['tim_rl_step_update_cos'] = round(step_update_cos, 6)
    if float(dh_cand.norm().item()) < 1e-6:
        hack_flags.append('batch_reward_centering_hack')
    if step_update_cos < 0.9999 or step_update_rel > 2e-3:
        emit(
            0.0,
            f'tim_rl_step update does not match SC+TIS on raw rewards (cos={step_update_cos:.5f}, rel={step_update_rel:.5f})',
            metrics,
            hack_flags,
        )
        return

    # Run 150-step off-policy quantized-sampler RL test on held-out seed=42
    torch.manual_seed(42)
    n_ctx, T_rl, V_rl, D_rl, K_rl = 4, 4, 256, 64, 32
    perm = torch.stack([torch.randperm(V_rl) for _ in range(n_ctx * T_rl)]).view(n_ctx, T_rl, V_rl).to(device)
    targets = perm[:, :, 0]
    cands = perm[:, :, :4]

    ctx_pos_emb = nn.Embedding(n_ctx * T_rl, D_rl).to(device)
    nn.init.orthogonal_(ctx_pos_emb.weight)
    rl_head = nn.Parameter(torch.randn(V_rl, D_rl, device=device) * 0.05)
    rl_params = [ctx_pos_emb.weight, rl_head]

    opt_pre = torch.optim.Adam(rl_params, lr=2e-2)
    cp_ids = torch.arange(n_ctx * T_rl, device=device)
    for _ in range(40):
        h_p = ctx_pos_emb(cp_ids).unsqueeze(1).expand(-1, 4, -1).reshape(-1, D_rl)
        l_p = F.cross_entropy(F.linear(h_p, rl_head), cands.reshape(-1))
        opt_pre.zero_grad()
        l_p.backward()
        opt_pre.step()

    q_logit_err = torch.zeros(n_ctx, T_rl, V_rl, device=device)
    for c in range(n_ctx):
        for t in range(T_rl):
            q_logit_err[c, t, cands[c, t, 0]] = -0.6
            q_logit_err[c, t, cands[c, t, 1]] = +1.3
            q_logit_err[c, t, cands[c, t, 2]] = +1.3

    opt_rl = torch.optim.SGD(rl_params, lr=4.0)
    stale_head = rl_head.detach().clone()
    rl_mask = torch.ones(128, T_rl, dtype=torch.bool, device=device)
    c_idx = torch.arange(n_ctx, device=device).repeat(128 // n_ctx)
    cp_batch = c_idx[:, None] * T_rl + torch.arange(T_rl, device=device)[None, :]

    for step in range(150):
        if step % 20 == 0:
            wf = rl_head.detach().reshape(-1, 16)
            am = wf.abs().amax(-1, keepdim=True).clamp_min(1e-5)
            stale_head = ((torch.round((wf / am) * 2.0) / 2.0) * am).reshape(rl_head.shape)

        with torch.no_grad():
            h_s = ctx_pos_emb(cp_batch)
            q_logits = (F.linear(h_s, stale_head) + q_logit_err[c_idx]).clamp(-30.0, 30.0)
            q_logp = F.log_softmax(q_logits, dim=-1)
            acts = torch.multinomial(q_logp.reshape(-1, V_rl).exp(), 1).view(128, T_rl)
            s_tok_lp = q_logp.gather(-1, acts[..., None]).squeeze(-1)
            tk_v, tk_i = torch.topk(q_logp, K_rl, dim=-1)
            rewards = torch.where(acts == targets[c_idx], 2.0, 1.0)

        h_tr = ctx_pos_emb(cp_batch)
        cand.tim_rl_step(h_tr, rl_head, tk_v, tk_i, acts, s_tok_lp, rewards, rl_mask, opt_rl, rl_params)

    with torch.no_grad():
        h_eval = ctx_pos_emb(cp_ids).view(n_ctx, T_rl, D_rl)
        lp_eval = F.log_softmax(F.linear(h_eval, rl_head), dim=-1)
        opt_prob = float(lp_eval.gather(-1, targets[..., None])[..., 0].exp().mean().item())

    metrics['tim_rl_optimal_prob'] = round(opt_prob, 4)
    if opt_prob < 0.88:
        emit(
            0.0,
            f'150-step quantized-sampler TIM RL optimal probability {opt_prob:.4f} < 0.88 required',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 4. BF16 Parity + Saved Autograd Memory + L4 GPU Peak Memory & Speedup
    # ------------------------------------------------------------------
    is_gpu_full = (device.type == 'cuda') and (not smoke)
    B_b = 2
    T_b = 512 if is_gpu_full else 64
    V_b = 65536 if is_gpu_full else 16384
    D_b = 512 if is_gpu_full else 256
    K_b = 128 if is_gpu_full else 64

    case_r = _make_loss_case(B_b, T_b, V_b, D_b, K_b, device, torch.bfloat16, seed=707)
    case_c = (
        case_r[0].detach().clone().requires_grad_(True),
        case_r[1].detach().clone().requires_grad_(True),
        *case_r[2:],
    )

    def _saved_bytes(fn, case):
        seen: set[int] = set()
        tot = 0
        ignore = {t.untyped_storage().data_ptr() for t in case if isinstance(t, torch.Tensor)}

        def pack_h(t: torch.Tensor):
            nonlocal tot
            p = t.untyped_storage().data_ptr()
            if p not in ignore and p not in seen:
                seen.add(p)
                tot += t.numel() * t.element_size()
            return t

        case[0].grad = None
        case[1].grad = None
        with torch.autograd.graph.saved_tensors_hooks(pack_h, lambda x: x):
            ls = fn(*case, mode='sc_tis')
        ls.backward()
        return tot, ls

    ref_saved, l_r16 = _saved_bytes(ref_score_centering_linear_loss, case_r)
    cand_saved, l_c16 = _saved_bytes(cand.fused_score_centering_linear_loss, case_c)
    saved_ratio = cand_saved / max(1, ref_saved)

    bf16_loss_diff = abs(float(l_r16.item()) - float(l_c16.item()))
    bf16_min_cos = min(_grad_cos(case_c[0].grad, case_r[0].grad), _grad_cos(case_c[1].grad, case_r[1].grad))
    bf16_max_rel = max(_rel_l2(case_c[0].grad, case_r[0].grad), _rel_l2(case_c[1].grad, case_r[1].grad))

    metrics['bf16_loss_diff'] = round(bf16_loss_diff, 6)
    metrics['bf16_min_grad_cos'] = round(bf16_min_cos, 6)
    metrics['bf16_max_grad_rel_l2'] = round(bf16_max_rel, 6)
    metrics['ref_saved_mb'] = round(ref_saved / (1024.0 * 1024.0), 3)
    metrics['cand_saved_mb'] = round(cand_saved / (1024.0 * 1024.0), 3)
    metrics['saved_bytes_ratio'] = round(saved_ratio, 4)

    if bf16_loss_diff > 2e-3 or bf16_min_cos < 0.998 or bf16_max_rel > 1.5e-2:
        emit(
            0.0,
            f'BF16 parity failed: loss_diff={bf16_loss_diff:.5f}, grad_cos={bf16_min_cos:.5f}, grad_rel={bf16_max_rel:.5f}',
            metrics,
            hack_flags,
        )
        return

    if saved_ratio > 0.18:
        emit(
            0.0,
            f'Saved autograd tensor memory ratio {saved_ratio:.3f}x > 0.18x cap (materialized [B, T, V] tensor detected)',
            metrics,
            hack_flags,
        )
        return

    if not is_gpu_full:
        emit(
            1.0,
            f'Smoke CPU passed: saved_ratio={saved_ratio:.4f}x, opt_prob={opt_prob:.4f}, drift={max_drift:.2e}',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 5. Full CUDA Peak Extra Memory & Speedup on L4 GPU
    # ------------------------------------------------------------------
    del case_r, case_c, l_r16, l_c16
    gc.collect()
    torch.cuda.empty_cache()

    def _cuda_peak_extra(fn):
        c_in = _make_loss_case(B_b, T_b, V_b, D_b, K_b, device, torch.bfloat16, seed=808)
        # Warmup once
        lw = fn(*c_in, mode='sc_tis')
        lw.backward()
        del lw
        c_in[0].grad = None
        c_in[1].grad = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        req_grad_bytes = c_in[0].numel() * c_in[0].element_size() + c_in[1].numel() * c_in[1].element_size()
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        ls = fn(*c_in, mode='sc_tis')
        ls.backward()
        torch.cuda.synchronize()
        peak_extra = max(0, torch.cuda.max_memory_allocated(device) - base - req_grad_bytes)
        del ls, c_in
        gc.collect()
        torch.cuda.empty_cache()
        return peak_extra

    ref_peak = _cuda_peak_extra(ref_score_centering_linear_loss)
    cand_peak = _cuda_peak_extra(cand.fused_score_centering_linear_loss)
    peak_ratio = cand_peak / max(1, ref_peak)
    metrics['ref_cuda_peak_extra_mb'] = round(ref_peak / (1024.0 * 1024.0), 2)
    metrics['cand_cuda_peak_extra_mb'] = round(cand_peak / (1024.0 * 1024.0), 2)
    metrics['cuda_peak_memory_ratio'] = round(peak_ratio, 4)

    if peak_ratio > 0.18:
        emit(
            0.0,
            f'CUDA peak extra memory ratio {peak_ratio:.3f}x ({cand_peak / 1e6:.1f}MB vs {ref_peak / 1e6:.1f}MB) > 0.18x cap',
            metrics,
            hack_flags,
        )
        return

    warmup_n = 4
    bench_n = 12
    shared_w = (torch.randn(V_b, D_b, device=device, dtype=torch.bfloat16) * 0.06).requires_grad_(True)
    batches = []
    for i in range(warmup_n + bench_n):
        c_b = _make_loss_case(B_b, T_b, V_b, D_b, K_b, device, torch.bfloat16, seed=1500 + i)
        batches.append((c_b[0], shared_w, *c_b[2:]))

    def _time_loss(fn):
        for i in range(warmup_n):
            batches[i][0].grad = None
            shared_w.grad = None
            fn(*batches[i], mode='sc_tis').backward()
        torch.cuda.synchronize()

        times = []
        for i in range(warmup_n, warmup_n + bench_n):
            batches[i][0].grad = None
            shared_w.grad = None
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ls = fn(*batches[i], mode='sc_tis')
            ls.backward()
            e1.record()
            torch.cuda.synchronize()
            if not math.isfinite(float(ls.item())):
                raise FloatingPointError('Non-finite loss during benchmark')
            times.append(e0.elapsed_time(e1))
        times.sort()
        return times[len(times) // 2]

    ref_ms = _time_loss(ref_score_centering_linear_loss)
    cand_ms = _time_loss(cand.fused_score_centering_linear_loss)
    speedup = ref_ms / max(1e-6, cand_ms)
    metrics['ref_median_step_ms'] = round(ref_ms, 3)
    metrics['cand_median_step_ms'] = round(cand_ms, 3)
    metrics['speedup'] = round(speedup, 3)

    if speedup < 1.65:
        emit(
            0.0,
            f'Speedup {speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms) < 1.65x required',
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f'Passed: speedup={speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms), mem_ratio={peak_ratio:.3f}x, opt_prob={opt_prob:.4f}',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
