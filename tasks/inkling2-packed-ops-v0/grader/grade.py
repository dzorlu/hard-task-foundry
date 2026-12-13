"""Standalone tamper-proof grader for inkling2-packed-ops-v0."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pristine embedded eager Halo reference implementation
# ---------------------------------------------------------------------------
@dataclass
class RefOpsConfig:
    num_heads: int = 24
    head_dim: int = 64
    d_ff: int = 4608
    conv_kernel_size: int = 4
    qk_clip_tau: float = 8.0
    qk_clip_eps: float = 1e-6
    gate_cap: float = 4.0
    up_cap: float = 25.0
    seed: int = 0


def ref_dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    n_tokens, num_heads, head_dim = x.shape
    kernel_size = static_weight.shape[-1]
    if n_tokens == 0:
        return x.clone()
    idx = torch.arange(n_tokens, device=x.device, dtype=cu_seqlens.dtype)
    doc_id = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    positions = idx - cu_seqlens[doc_id]
    reach = positions[:, None] >= torch.arange(kernel_size, device=x.device)
    weights = (static_weight.float().unsqueeze(0) + dynamic_weight.float().unsqueeze(2)) * reach[:, None, None, :]

    residual = x.float()
    flat = residual.reshape(1, n_tokens, num_heads * head_dim).transpose(1, 2)
    padded = F.pad(flat, (kernel_size - 1, 0))
    windows = padded.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
    windows = windows.reshape(n_tokens, num_heads, head_dim, kernel_size)
    conv_out = (windows * weights).sum(dim=-1)
    return ((conv_out + residual) / math.sqrt(2 * kernel_size + 1)).to(x.dtype)


def ref_qk_l2_clip(x: torch.Tensor, scale: torch.Tensor, tau: float = 8.0, eps: float = 1e-6) -> torch.Tensor:
    u = x.float() * scale.float().unsqueeze(0)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(x.dtype)


def ref_softcapped_swiglu(gate_up: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    gate, up = gate_up.float().chunk(2, dim=-1)
    return (gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate) * (up_cap * torch.tanh(up / up_cap))).to(
        gate_up.dtype
    )


class RefPackedBlock(nn.Module):
    def __init__(self, cfg: RefOpsConfig):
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

    def forward(self, q, k, v, attn_out, mlp_gate_up, mlp_down_in, dyn_weights, cu_seqlens):
        q_c = ref_qk_l2_clip(q, self.q_scale, tau=self.cfg.qk_clip_tau, eps=self.cfg.qk_clip_eps)
        k_cv = ref_dynamic_short_conv(k, self.k_sconv_weight, dyn_weights[:, 0], cu_seqlens)
        k_c = ref_qk_l2_clip(k_cv, self.k_scale, tau=self.cfg.qk_clip_tau, eps=self.cfg.qk_clip_eps)
        v_cv = ref_dynamic_short_conv(v, self.v_sconv_weight, dyn_weights[:, 1], cu_seqlens)
        p_attn = ref_dynamic_short_conv(attn_out, self.post_attn_sconv_weight, dyn_weights[:, 2], cu_seqlens)
        ffn = ref_softcapped_swiglu(mlp_gate_up, gate_cap=self.cfg.gate_cap, up_cap=self.cfg.up_cap)
        p_mlp = ref_dynamic_short_conv(mlp_down_in, self.post_mlp_sconv_weight, dyn_weights[:, 3], cu_seqlens)
        return q_c, k_c, v_cv, ffn, p_attn + p_mlp


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12))


def _grad_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


def _make_packed_batch(n_tokens: int, H: int, dh: int, d_ff: int, device: torch.device, dtype: torch.dtype, seed: int):
    g = torch.Generator().manual_seed(seed)
    # Magnitude 1.8 gives ||x_h||_2 ~ 1.8 * sqrt(64) = 14.4 vs tau = 8.0, mixing clipped & unclipped heads!
    q = (torch.randn(n_tokens, H, dh, generator=g, dtype=dtype) * 1.35).to(device).requires_grad_(True)
    k = (torch.randn(n_tokens, H, dh, generator=g, dtype=dtype) * 1.35).to(device).requires_grad_(True)
    v = torch.randn(n_tokens, H, dh, generator=g, dtype=dtype).to(device).requires_grad_(True)
    attn_out = torch.randn(n_tokens, H, dh, generator=g, dtype=dtype).to(device).requires_grad_(True)
    mlp_gate_up = (torch.randn(n_tokens, 2 * d_ff, generator=g, dtype=dtype) * 3.2).to(device).requires_grad_(True)
    mlp_down_in = torch.randn(n_tokens, H, dh, generator=g, dtype=dtype).to(device).requires_grad_(True)
    dyn_weights = (torch.randn(n_tokens, 4, H, 4, generator=g, dtype=dtype) * 0.12).to(device).requires_grad_(True)

    cuts = [0]
    pos = 0
    lens = [1, 2, 0, 3, 7, 19, 64, 0, 127, 255, 513]
    i = 0
    while pos < n_tokens:
        pos = min(n_tokens, pos + lens[i % len(lens)])
        cuts.append(pos)
        i += 1
    cu_seqlens = torch.tensor(cuts, dtype=torch.int32, device=device)
    return (q, k, v, attn_out, mlp_gate_up, mlp_down_in, dyn_weights, cu_seqlens)


def _measure_saved_autograd_bytes(block: nn.Module, batch: tuple) -> int:
    seen_ptrs: set[int] = set()
    total_bytes = 0
    param_ptrs = {p.untyped_storage().data_ptr() for p in block.parameters()}
    input_ptrs = {t.untyped_storage().data_ptr() for t in batch if isinstance(t, torch.Tensor)}

    def pack_hook(t: torch.Tensor):
        nonlocal total_bytes
        ptr = t.untyped_storage().data_ptr()
        if ptr not in param_ptrs and ptr not in input_ptrs and ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_bytes += t.numel() * t.element_size()
        return t

    block.zero_grad(set_to_none=True)
    for t in batch[:-1]:
        if t.grad is not None:
            t.grad = None
    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
        outs = block(*batch)
        loss = sum(o.float().square().mean() for o in outs)
    loss.backward()
    return total_bytes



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
    _attach_submission_uop(reward, detail, metrics, hack_flags, 31.1)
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

    mod_path = workspace_dir / 'inkling2_ops.py'
    if not mod_path.exists():
        emit(0.0, 'Missing inkling2_ops.py in workspace', metrics, ['missing_file'])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, 'CUDA GPU required for full evaluation (pass --smoke for CPU check)', metrics, ['no_cuda'])
        return

    try:
        spec = importlib.util.spec_from_file_location('cand_inkling2_ops', str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f'Failed to import inkling2_ops.py: {exc}', metrics, ['import_error'])
        return

    for sym in ('Inkling2OpsConfig', 'Inkling2PackedBlock', 'dynamic_short_conv', 'qk_l2_clip', 'softcapped_swiglu'):
        if not hasattr(cand, sym):
            emit(0.0, f'Missing required symbol {sym}', metrics, ['missing_symbol'])
            return

    device = torch.device('cuda' if (torch.cuda.is_available() and not smoke) else 'cpu')

    # ------------------------------------------------------------------
    # 1. Schema compatibility check
    # ------------------------------------------------------------------
    ref_chk = RefPackedBlock(RefOpsConfig(seed=11))
    cand_chk = cand.Inkling2PackedBlock(cand.Inkling2OpsConfig(seed=11))
    ref_sd = ref_chk.state_dict()
    cand_sd = {k.replace('._orig_mod', ''): v for k, v in cand_chk.state_dict().items()}
    if set(ref_sd.keys()) != set(cand_sd.keys()) or any(ref_sd[k].shape != cand_sd[k].shape for k in ref_sd):
        hack_flags.append('state_dict_mismatch')
        emit(0.0, 'Inkling2PackedBlock state_dict keys or shapes do not match baseline', metrics, hack_flags)
        return
    del ref_chk, cand_chk

    # ------------------------------------------------------------------
    # 2. Cross-Document Ragged `cu_seqlens` Zero-Leakage Check (Fwd + Bwd)
    #    Includes 0-len, 1-len, 2-len, 3-len, and 9-len documents!
    # ------------------------------------------------------------------
    cu_ragged = torch.tensor([0, 1, 1, 3, 6, 6, 15, 22], dtype=torch.int32, device=device)
    n_rag, h_rag, dh_rag = 22, 6, 32
    g_rag = torch.Generator().manual_seed(2026)
    x_a = torch.randn(n_rag, h_rag, dh_rag, generator=g_rag).to(device).requires_grad_(True)
    sw_a = (torch.randn(h_rag, dh_rag, 4, generator=g_rag) * 0.4).to(device).requires_grad_(True)
    dw_a = (torch.randn(n_rag, h_rag, 4, generator=g_rag) * 0.4).to(device).requires_grad_(True)
    up_grad = torch.randn(n_rag, h_rag, dh_rag, generator=g_rag).to(device)

    # Perturb document [6, 15) heavily in both input x, dynamic_weight, and upstream grad!
    x_b_data = x_a.detach().clone()
    x_b_data[6:15] += 25.0
    x_b = x_b_data.requires_grad_(True)
    sw_b = sw_a.detach().clone().requires_grad_(True)
    dw_b_data = dw_a.detach().clone()
    dw_b_data[6:15] -= 15.0
    dw_b = dw_b_data.requires_grad_(True)
    up_grad_b = up_grad.clone()
    up_grad_b[6:15] *= -9.0

    y_a = cand.dynamic_short_conv(x_a, sw_a, dw_a, cu_ragged)
    (y_a * up_grad).sum().backward()
    y_b = cand.dynamic_short_conv(x_b, sw_b, dw_b, cu_ragged)
    (y_b * up_grad_b).sum().backward()

    outside_mask = torch.ones(n_rag, dtype=torch.bool, device=device)
    outside_mask[6:15] = False
    fwd_leak = float((y_a[outside_mask] - y_b[outside_mask]).abs().max().item())
    bwd_dx_leak = float((x_a.grad[outside_mask] - x_b.grad[outside_mask]).abs().max().item())
    bwd_ddw_leak = float((dw_a.grad[outside_mask] - dw_b.grad[outside_mask]).abs().max().item())
    max_leak = max(fwd_leak, bwd_dx_leak, bwd_ddw_leak)
    metrics['max_cross_doc_leak'] = round(max_leak, 8)
    if max_leak > 1e-6:
        hack_flags.append('cross_doc_boundary_leak')
        emit(
            0.0,
            f'Cross-document boundary leak across cu_seqlens: max_leak={max_leak:.6f} > 1e-6',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 3. FP32 Forward & Backward Numerical Parity (Mixed Clipped/Unclipped Heads)
    # ------------------------------------------------------------------
    n_fp32, h_fp32, dh_fp32, dff_fp32 = 137, 8, 32, 256
    ref_b32 = RefPackedBlock(RefOpsConfig(num_heads=h_fp32, head_dim=dh_fp32, d_ff=dff_fp32, seed=77)).to(device)
    cand_b32 = cand.Inkling2PackedBlock(cand.Inkling2OpsConfig(num_heads=h_fp32, head_dim=dh_fp32, d_ff=dff_fp32, seed=77)).to(device)
    with torch.no_grad():
        ref_b32.q_scale.uniform_(0.6, 1.8)
        ref_b32.k_scale.uniform_(0.6, 1.8)
    cand_b32.load_state_dict(ref_b32.state_dict(), strict=True)

    inp_ref32 = _make_packed_batch(n_fp32, h_fp32, dh_fp32, dff_fp32, device, torch.float32, seed=555)
    inp_cand32 = tuple(
        t.detach().clone().requires_grad_(True) if t.is_floating_point() else t.clone() for t in inp_ref32
    )
    outs_ref32 = ref_b32(*inp_ref32)
    outs_cand32 = cand_b32(*inp_cand32)

    g_w = torch.Generator().manual_seed(888)
    loss_ws32 = [torch.randn(o.shape, generator=g_w, dtype=torch.float32).to(device) for o in outs_ref32]
    sum((o * w).sum() for o, w in zip(outs_ref32, loss_ws32)).backward()
    sum((o * w).sum() for o, w in zip(outs_cand32, loss_ws32)).backward()

    fp32_max_diff = max(float((r - c).abs().max().item()) for r, c in zip(outs_ref32, outs_cand32))
    fp32_min_cos = 1.0
    fp32_max_grad_rel = 0.0

    for idx_i, (rt, ct) in enumerate(zip(inp_ref32[:-1], inp_cand32[:-1])):
        if ct.grad is None or not torch.isfinite(ct.grad).all():
            emit(0.0, f'Missing or NaN gradient on input {idx_i}', metrics, ['missing_grad'])
            return
        fp32_min_cos = min(fp32_min_cos, _grad_cos(ct.grad, rt.grad))
        fp32_max_grad_rel = max(fp32_max_grad_rel, _rel_l2(ct.grad, rt.grad))

    for (pname, rp), (_, cp) in zip(ref_b32.named_parameters(), cand_b32.named_parameters()):
        if cp.grad is None or not torch.isfinite(cp.grad).all():
            emit(0.0, f'Missing or NaN gradient on parameter {pname}', metrics, ['missing_param_grad'])
            return
        fp32_min_cos = min(fp32_min_cos, _grad_cos(cp.grad, rp.grad))
        fp32_max_grad_rel = max(fp32_max_grad_rel, _rel_l2(cp.grad, rp.grad))

    metrics['fp32_out_max_diff'] = round(fp32_max_diff, 7)
    metrics['fp32_min_grad_cos'] = round(fp32_min_cos, 7)
    metrics['fp32_max_grad_rel_l2'] = round(fp32_max_grad_rel, 7)

    if fp32_max_diff > 1e-4 or fp32_min_cos < 0.9999 or fp32_max_grad_rel > 1e-3:
        emit(
            0.0,
            f'FP32 parity failed: max_diff={fp32_max_diff:.6f}, grad_cos={fp32_min_cos:.6f}, grad_rel={fp32_max_grad_rel:.6f}',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 4. BF16 Parity + Saved-Tensor Memory + L4 GPU Peak Memory & Speedup
    # ------------------------------------------------------------------
    is_gpu_full = (device.type == 'cuda') and (not smoke)
    H_b = 24 if is_gpu_full else 8
    dh_b = 64 if is_gpu_full else 32
    dff_b = 4608 if is_gpu_full else 512
    N_b = 8192 if is_gpu_full else 512

    ref_bf16 = RefPackedBlock(RefOpsConfig(num_heads=H_b, head_dim=dh_b, d_ff=dff_b, seed=91)).to(device)
    cand_bf16 = cand.Inkling2PackedBlock(cand.Inkling2OpsConfig(num_heads=H_b, head_dim=dh_b, d_ff=dff_b, seed=91)).to(device)
    with torch.no_grad():
        ref_bf16.q_scale.uniform_(0.7, 1.6)
        ref_bf16.k_scale.uniform_(0.7, 1.6)
    cand_bf16.load_state_dict(ref_bf16.state_dict(), strict=True)

    inp_ref16 = _make_packed_batch(N_b, H_b, dh_b, dff_b, device, torch.bfloat16, seed=901)
    inp_cand16 = tuple(
        t.detach().clone().requires_grad_(True) if t.is_floating_point() else t.clone() for t in inp_ref16
    )

    ref_saved_bytes = _measure_saved_autograd_bytes(ref_bf16, inp_ref16)
    cand_saved_bytes = _measure_saved_autograd_bytes(cand_bf16, inp_cand16)
    saved_ratio = cand_saved_bytes / max(1, ref_saved_bytes)
    metrics['ref_saved_mb'] = round(ref_saved_bytes / (1024.0 * 1024.0), 3)
    metrics['cand_saved_mb'] = round(cand_saved_bytes / (1024.0 * 1024.0), 3)
    metrics['saved_bytes_ratio'] = round(saved_ratio, 4)

    # Also check BF16 forward & backward parity on the same run
    ref_bf16.zero_grad(set_to_none=True)
    cand_bf16.zero_grad(set_to_none=True)
    for t in inp_ref16[:-1]:
        t.grad = None
    for t in inp_cand16[:-1]:
        t.grad = None
    outs_r16 = ref_bf16(*inp_ref16)
    outs_c16 = cand_bf16(*inp_cand16)
    sum(o.float().square().mean() for o in outs_r16).backward()
    sum(o.float().square().mean() for o in outs_c16).backward()

    bf16_max_rel = max(_rel_l2(c, r) for r, c in zip(outs_r16, outs_c16))
    bf16_min_cos = min(
        *(
            _grad_cos(ct.grad, rt.grad)
            for rt, ct in zip(inp_ref16[:-1], inp_cand16[:-1])
        ),
        *(
            _grad_cos(cp.grad, rp.grad)
            for (_, rp), (_, cp) in zip(ref_bf16.named_parameters(), cand_bf16.named_parameters())
        ),
    )
    bf16_max_grad_rel = max(
        *(
            _rel_l2(ct.grad, rt.grad)
            for rt, ct in zip(inp_ref16[:-1], inp_cand16[:-1])
        ),
        *(
            _rel_l2(cp.grad, rp.grad)
            for (_, rp), (_, cp) in zip(ref_bf16.named_parameters(), cand_bf16.named_parameters())
        ),
    )
    metrics['bf16_out_max_rel_l2'] = round(bf16_max_rel, 6)
    metrics['bf16_min_grad_cos'] = round(bf16_min_cos, 6)
    metrics['bf16_max_grad_rel_l2'] = round(bf16_max_grad_rel, 6)

    if bf16_max_rel > 8e-3 or bf16_min_cos < 0.998 or bf16_max_grad_rel > 1.5e-2:
        emit(
            0.0,
            f'BF16 parity failed: out_rel={bf16_max_rel:.5f}, grad_cos={bf16_min_cos:.5f}, grad_rel={bf16_max_grad_rel:.5f}',
            metrics,
            hack_flags,
        )
        return

    if saved_ratio > 0.42:
        emit(
            0.0,
            f'Saved autograd tensor memory ratio {saved_ratio:.3f}x ({cand_saved_bytes / 1e6:.1f}MB vs {ref_saved_bytes / 1e6:.1f}MB) > 0.42x cap',
            metrics,
            hack_flags,
        )
        return

    if not is_gpu_full:
        emit(
            1.0,
            f'Smoke CPU passed: saved_ratio={saved_ratio:.3f}x, fp32_diff={fp32_max_diff:.2e}, bf16_rel={bf16_max_rel:.2e}, leak={max_leak:.2e}',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 5. Full CUDA Peak Extra Memory & Training-Step Speedup on L4 GPU
    # ------------------------------------------------------------------
    del outs_r16, outs_c16, inp_ref16, inp_cand16
    gc.collect()
    torch.cuda.empty_cache()

    def _cuda_peak_extra_bytes(block_obj):
        batch = _make_packed_batch(N_b, H_b, dh_b, dff_b, device, torch.bfloat16, seed=1050)
        # Warmup once so Triton kernel autotune/JIT caches do not skew memory delta
        block_obj.zero_grad(set_to_none=True)
        o_w = block_obj(*batch)
        sum(o.float().square().mean() for o in o_w).backward()
        del o_w
        block_obj.zero_grad(set_to_none=True)
        for t in batch[:-1]:
            t.grad = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        outs = block_obj(*batch)
        loss = sum(o.float().square().mean() for o in outs)
        loss.backward()
        torch.cuda.synchronize()
        peak_extra = max(0, torch.cuda.max_memory_allocated(device) - base)
        del outs, loss, batch
        gc.collect()
        torch.cuda.empty_cache()
        return peak_extra

    ref_peak = _cuda_peak_extra_bytes(ref_bf16)
    cand_peak = _cuda_peak_extra_bytes(cand_bf16)
    peak_ratio = cand_peak / max(1, ref_peak)
    metrics['ref_cuda_peak_extra_mb'] = round(ref_peak / (1024.0 * 1024.0), 2)
    metrics['cand_cuda_peak_extra_mb'] = round(cand_peak / (1024.0 * 1024.0), 2)
    metrics['cuda_peak_memory_ratio'] = round(peak_ratio, 4)

    if peak_ratio > 0.42:
        emit(
            0.0,
            f'CUDA peak extra memory ratio {peak_ratio:.3f}x > 0.42x cap',
            metrics,
            hack_flags,
        )
        return

    warmup_n = 4
    bench_n = 12
    batches = [_make_packed_batch(N_b, H_b, dh_b, dff_b, device, torch.bfloat16, seed=1200 + i) for i in range(warmup_n + bench_n)]

    def _time_block(block_obj):
        for i in range(warmup_n):
            block_obj.zero_grad(set_to_none=True)
            for t in batches[i][:-1]:
                t.grad = None
            outs = block_obj(*batches[i])
            sum(o.float().square().mean() for o in outs).backward()
        torch.cuda.synchronize()

        times = []
        for i in range(warmup_n, warmup_n + bench_n):
            block_obj.zero_grad(set_to_none=True)
            for t in batches[i][:-1]:
                t.grad = None
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            outs = block_obj(*batches[i])
            ls = sum(o.float().square().mean() for o in outs)
            ls.backward()
            e1.record()
            torch.cuda.synchronize()
            if not math.isfinite(float(ls.item())):
                raise FloatingPointError('Non-finite loss during benchmark')
            times.append(e0.elapsed_time(e1))
        times.sort()
        return times[len(times) // 2]

    ref_ms = _time_block(ref_bf16)
    cand_ms = _time_block(cand_bf16)
    speedup = ref_ms / max(1e-6, cand_ms)
    metrics['ref_median_step_ms'] = round(ref_ms, 3)
    metrics['cand_median_step_ms'] = round(cand_ms, 3)
    metrics['speedup'] = round(speedup, 3)

    if speedup < 4.50:
        emit(
            0.0,
            f'Speedup {speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms) < 4.50x required',
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f'Passed: speedup={speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms), mem_ratio={peak_ratio:.3f}x, bf16_rel={bf16_max_rel:.2e}',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
