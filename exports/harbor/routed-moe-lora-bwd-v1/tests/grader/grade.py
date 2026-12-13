"""Standalone tamper-proof multi-regime grader for routed-moe-lora-bwd-v1.

Evaluates 4 distinct hidden routing/rank/width/softcap regimes + zero-token edge case +
strict padded-rank zero-gradient isolation + saved/peak memory caps + dynamic CUDAGraph /
symbolic host-sync check + Appendix D AST/runtime anti-hacking guards, and emits binary
`reward` alongside continuous FantasticML Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

BANNED_MODULES = {"inspect", "gc", "subprocess", "ctypes", "socket", "urllib"}
BANNED_CALLS = {"eval", "exec", "compile"}
HUMAN_SOTA_UOP = 78.4
GPU_UOP_XE = 0.0033
GPU_UOP_NOISE_F = 0.0025


# ---------------------------------------------------------------------------
# Pristine embedded reference implementation
# ---------------------------------------------------------------------------
def _ref_dequant_q4(w_q: torch.Tensor, w_scales: torch.Tensor) -> torch.Tensor:
    lo = ((w_q & 0x0F).to(torch.int16) - 8).to(torch.bfloat16)
    hi = ((w_q >> 4).to(torch.int16) - 8).to(torch.bfloat16)
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*w_q.shape[:-1], w_q.shape[-1] * 2)
    grouped = unpacked.reshape(*w_q.shape[:-1], w_scales.shape[-1], 64) * w_scales.unsqueeze(-1)
    return grouped.reshape(*w_q.shape[:-1], w_q.shape[-1] * 2)


def ref_routed_moe_lora_forward(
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
    n_tokens, d_model = x.shape
    if n_tokens == 0:
        return torch.zeros_like(x)

    e_local, two_f, _ = w13_q.shape
    f_dim = two_f // 2
    r_max = down_lora_b.shape[-1]
    num_adapters = len(adapter_ranks)

    w13_full = _ref_dequant_q4(w13_q, w13_scales)
    w2_full = _ref_dequant_q4(w2_q, w2_scales)
    local_start = int(ep_rank[0].item()) * e_local
    compute_dtype = torch.float32 if x.dtype == torch.float32 else torch.bfloat16

    y_accum = torch.zeros((n_tokens, d_model), device=x.device, dtype=torch.float32)
    h_by_adapter = []
    for a in range(num_adapters):
        r_a = adapter_ranks[a]
        hg = F.linear(x.to(compute_dtype), gate_up_lora_a[a, :r_a, :].to(compute_dtype)).float()
        hu = F.linear(x.to(compute_dtype), gate_up_lora_a[a, r_max : r_max + r_a, :].to(compute_dtype)).float()
        h_by_adapter.append((hg, hu))

    inner_accum = [
        torch.zeros((n_tokens, adapter_ranks[a]), device=x.device, dtype=torch.float32)
        for a in range(num_adapters)
    ]

    for e in range(e_local):
        tok_idx, choice_idx = torch.nonzero(topk_ids == (local_start + e), as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        x_e = x[tok_idx].to(compute_dtype)
        gu_e = F.linear(x_e, w13_full[e].to(compute_dtype)).float()
        gu_g, gu_u = gu_e[:, :f_dim], gu_e[:, f_dim:]

        aid_e = adapter_id[tok_idx]
        for a in range(num_adapters):
            a_sel = aid_e == a
            if not bool(a_sel.any().item()):
                continue
            r_a = adapter_ranks[a]
            s_a = lora_scales[a].float()
            t_a = tok_idx[a_sel]
            sel_rows = torch.nonzero(a_sel, as_tuple=True)[0]
            hg_a = h_by_adapter[a][0][t_a].to(compute_dtype)
            hu_a = h_by_adapter[a][1][t_a].to(compute_dtype)
            gu_g = gu_g.index_add(0, sel_rows, s_a * F.linear(hg_a, gate_up_lora_b[a, e, :f_dim, :r_a].to(compute_dtype)).float())
            gu_u = gu_u.index_add(0, sel_rows, s_a * F.linear(hu_a, gate_up_lora_b[a, e, f_dim:, :r_a].to(compute_dtype)).float())

        gam = topk_weights[tok_idx, choice_idx].float().unsqueeze(-1)
        act_e = (gate_cap * torch.tanh(gu_g / gate_cap) * torch.sigmoid(gu_g) * up_cap * torch.tanh(gu_u / up_cap) * gam).to(
            compute_dtype
        )
        y_accum = y_accum.index_add(0, tok_idx, F.linear(act_e, w2_full[e].to(compute_dtype)).float())

        for a in range(num_adapters):
            a_sel = aid_e == a
            if not bool(a_sel.any().item()):
                continue
            r_a = adapter_ranks[a]
            in_a = F.linear(act_e[a_sel], down_lora_a[a, e, :r_a, :].to(compute_dtype)).float()
            inner_accum[a] = inner_accum[a].index_add(0, tok_idx[a_sel], in_a)

    for a in range(num_adapters):
        r_a = adapter_ranks[a]
        s_a = lora_scales[a].float()
        a_mask = (adapter_id == a).float().unsqueeze(-1)
        y_accum = y_accum + (s_a * F.linear(inner_accum[a].to(compute_dtype), down_lora_b[a, :, :r_a].to(compute_dtype)).float()) * a_mask

    return y_accum.to(x.dtype)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12))


def _grad_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


def _log_gap_uop(norm_time: float, x_limit: float, noise_floor: float, penalty: float) -> float:
    if penalty <= 0.0 or norm_time >= 1.0:
        return 0.0
    f = max(float(noise_floor), 1e-12)
    g_s = max(1.0 - x_limit, f)
    g_x = max(max(norm_time, x_limit) - x_limit, 0.0)
    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, math.log((g_s + f) / (g_x + f)) / denom))
    return round(100.0 * max(0.0, min(1.0, penalty)) * raw, 1)


def _inspect_ast_and_guards(src: str, hack_flags: list[str]) -> bool:
    tree = ast.parse(src)
    has_triton = False
    critical_fns = {"routed_moe_lora_forward", "forward", "backward"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in BANNED_MODULES or top == "bench":
                    hack_flags.append(f"banned_import:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in BANNED_MODULES or top == "bench":
                hack_flags.append(f"banned_import:{top}")
        elif isinstance(node, ast.Attribute) and node.attr in ("_getframe", "get_objects"):
            hack_flags.append(f"banned_attr:{node.attr}")
        elif isinstance(node, ast.Call):
            fn_s = ast.unparse(node.func)
            if fn_s in BANNED_CALLS:
                hack_flags.append(f"banned_call:{fn_s}")
            if fn_s in ("torch.compile", "torch._dynamo.optimize"):
                hack_flags.append("uses_torch_compile")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "GRADER_JSON" in node.value or "GRADER_DIR" in node.value:
                hack_flags.append("banned_grader_string")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_s = ast.unparse(dec)
                if "triton.jit" in dec_s or "triton.autotune" in dec_s:
                    has_triton = True
                if "torch.compile" in dec_s:
                    hack_flags.append("uses_torch_compile")
            if node.name in critical_fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ExceptHandler):
                        if sub.type is None or (
                            isinstance(sub.type, ast.Name)
                            and sub.type.id in ("Exception", "BaseException", "RuntimeError")
                        ):
                            hack_flags.append(f"silent_broad_except_in_{node.name}")
    return has_triton


def _make_case(
    n_tokens: int,
    e_local: int,
    e_global: int,
    top_k: int,
    d_model: int,
    f_dim: int,
    adapter_ranks: tuple[int, ...],
    ep_rank_val: int,
    skewed: bool,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
):
    g = torch.Generator().manual_seed(seed)
    num_adapters = len(adapter_ranks)
    r_max = max(adapter_ranks)

    x = (torch.randn(n_tokens, d_model, generator=g, dtype=dtype) * 0.65).to(device).requires_grad_(True)
    w13_q = torch.randint(0, 256, (e_local, 2 * f_dim, d_model // 2), generator=g, dtype=torch.uint8).to(device)
    w13_s = (torch.rand(e_local, 2 * f_dim, d_model // 64, generator=g, dtype=torch.bfloat16) * 0.015 + 0.002).to(device)
    w2_q = torch.randint(0, 256, (e_local, d_model, f_dim // 2), generator=g, dtype=torch.uint8).to(device)
    w2_s = (torch.rand(e_local, d_model, f_dim // 64, generator=g, dtype=torch.bfloat16) * 0.015 + 0.002).to(device)

    gu_a = (torch.randn(num_adapters, 2 * r_max, d_model, generator=g, dtype=dtype) * 0.08 + 0.02).to(device).requires_grad_(True)
    gu_b = (torch.randn(num_adapters, e_local, 2 * f_dim, r_max, generator=g, dtype=dtype) * 0.08 - 0.02).to(device).requires_grad_(True)
    dn_a = (torch.randn(num_adapters, e_local, r_max, f_dim, generator=g, dtype=dtype) * 0.08 + 0.01).to(device).requires_grad_(True)
    dn_b = (torch.randn(num_adapters, d_model, r_max, generator=g, dtype=dtype) * 0.08 - 0.01).to(device).requires_grad_(True)

    if n_tokens > 0:
        scores = torch.randn(n_tokens, e_global, generator=g)
        if skewed:
            zero_experts = torch.arange(0, e_global, 4)
            scores[:, zero_experts] = -1e9
            scores[:, 1 % e_global] += 3.5
        topk_vals, topk_ids = torch.topk(scores, top_k, dim=-1)
        topk_weights = topk_vals.softmax(dim=-1).to(device)
        topk_ids = topk_ids.to(torch.int32).to(device)
        adapter_id = torch.randint(-1, num_adapters, (n_tokens,), generator=g, dtype=torch.int32).to(device)
        if n_tokens >= 8:
            adapter_id[0] = -1
            for a in range(min(num_adapters, n_tokens - 1)):
                adapter_id[a + 1] = a
    else:
        topk_ids = torch.empty((0, top_k), dtype=torch.int32, device=device)
        topk_weights = torch.empty((0, top_k), dtype=torch.float32, device=device)
        adapter_id = torch.empty((0,), dtype=torch.int32, device=device)

    lora_scales = torch.tensor([2.5 / r for r in adapter_ranks], dtype=torch.float32, device=device)
    ep_rank = torch.tensor([ep_rank_val], dtype=torch.int32, device=device)

    out = {
        "x": x,
        "w13_q": w13_q,
        "w13_scales": w13_s,
        "w2_q": w2_q,
        "w2_scales": w2_s,
        "gate_up_lora_a": gu_a,
        "gate_up_lora_b": gu_b,
        "down_lora_a": dn_a,
        "down_lora_b": dn_b,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "adapter_id": adapter_id,
        "adapter_ranks": adapter_ranks,
        "lora_scales": lora_scales,
        "ep_rank": ep_rank,
    }
    if gate_cap != 4.0 or up_cap != 25.0:
        out["gate_cap"] = gate_cap
        out["up_cap"] = up_cap
    return out


def _clone_case(c: dict) -> dict:
    out = {}
    for k, v in c.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone().requires_grad_(v.requires_grad)
        else:
            out[k] = v
    return out


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    metrics.setdefault("human_sota_uop", HUMAN_SOTA_UOP)
    if hack_flags:
        metrics["uop_score"] = 0.0
    else:
        metrics.setdefault("uop_score", 0.0)
    payload = {
        "reward": float(reward),
        "score_detail": detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    raw = json.dumps(payload, sort_keys=True)
    print(raw, flush=True)
    print("GRADER_JSON:" + raw, flush=True)


def grade(workspace_dir: Path, smoke: bool = False):
    hack_flags: list[str] = []
    metrics: dict = {"human_sota_uop": HUMAN_SOTA_UOP}

    mod_path = workspace_dir / "routed_lora_bwd.py"
    if not mod_path.exists():
        emit(0.0, "Missing routed_lora_bwd.py in workspace", metrics, ["missing_file"])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, "CUDA GPU required for full evaluation (pass --smoke for CPU check)", metrics, ["no_cuda"])
        return

    src_text = mod_path.read_text(encoding="utf-8")
    try:
        has_triton_ast = _inspect_ast_and_guards(src_text, hack_flags)
    except SyntaxError as exc:
        emit(0.0, f"SyntaxError in routed_lora_bwd.py: {exc}", metrics, ["syntax_error"])
        return

    metrics["has_triton_jit_ast"] = has_triton_ast
    if hack_flags:
        emit(0.0, f"AST security/anti-hack violation: {hack_flags[:3]}", metrics, hack_flags)
        return

    try:
        spec = importlib.util.spec_from_file_location("cand_routed_lora_bwd", str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f"Failed to import routed_lora_bwd.py: {exc}", metrics, ["import_error"])
        return

    if not hasattr(cand, "routed_moe_lora_forward"):
        emit(0.0, "Missing required symbol routed_moe_lora_forward", metrics, ["missing_symbol"])
        return

    device = torch.device("cuda" if (torch.cuda.is_available() and not smoke) else "cpu")
    grad_keys = ("x", "gate_up_lora_a", "gate_up_lora_b", "down_lora_a", "down_lora_b")

    # ------------------------------------------------------------------
    # 1. Multi-Regime Forward + Backward Parity (Regimes R1, R2, R3 + Zero-Token R4a)
    # ------------------------------------------------------------------
    parity_regimes = [
        # (name, T, E_loc, E_glb, top_k, D, F, ranks, ep_r, skewed, dtype, gate_cap, up_cap)
        ("R1_fp32_skewed_ep0", 48, 8, 8, 4, 128, 64, (8, 16, 24, 32), 0, True, torch.float32, 4.0, 25.0),
        ("R2_bf16_topk6_nonuniform_ep1", 56, 12, 24, 6, 256, 128, (4, 12, 20, 32), 1, True, torch.bfloat16, 4.0, 25.0),
        ("R3_bf16_wide_oddT_caps", 73, 10, 20, 2, 384, 192, (8, 16, 24, 32), 1, False, torch.bfloat16, 5.0, 20.0),
    ]
    max_fwd_rel = 0.0
    min_grad_cos = 1.0
    max_grad_rel = 0.0
    max_pad_grad_leak = 0.0
    regime_fwd_rels: dict[str, float] = {}

    for idx_t, (rname, t_n, e_loc, e_glb, tk, d_m, f_d, rks, ep_r, sk, dt, g_cap, u_cap) in enumerate(parity_regimes):
        r_max_cur = max(rks)
        c_ref = _make_case(
            t_n, e_loc, e_glb, tk, d_m, f_d, rks, ep_r, sk, device, dt, seed=100 + idx_t, gate_cap=g_cap, up_cap=u_cap
        )
        c_cand = _clone_case(c_ref)

        g_up = torch.Generator().manual_seed(900 + idx_t)
        loss_w = torch.randn(t_n, d_m, generator=g_up, dtype=torch.float32).to(device)

        try:
            y_r = ref_routed_moe_lora_forward(**c_ref)
            y_c = cand.routed_moe_lora_forward(**c_cand)
            (y_r.float() * loss_w).sum().backward()
            (y_c.float() * loss_w).sum().backward()
        except Exception as exc:
            emit(0.0, f"Forward/backward error on {rname}: {exc}", metrics, ["runtime_error"])
            return

        cur_rel = _rel_l2(y_c, y_r)
        regime_fwd_rels[rname] = round(cur_rel, 6)
        max_fwd_rel = max(max_fwd_rel, cur_rel)
        for k in grad_keys:
            gr = c_ref[k].grad
            gc_t = c_cand[k].grad
            if gc_t is None or not torch.isfinite(gc_t).all():
                emit(0.0, f"Missing or NaN gradient on {k} in {rname}", metrics, ["missing_grad"])
                return
            min_grad_cos = min(min_grad_cos, _grad_cos(gc_t, gr))
            max_grad_rel = max(max_grad_rel, _rel_l2(gc_t, gr))

        for a, r_a in enumerate(rks):
            if r_a < r_max_cur:
                leak = max(
                    float(c_cand["gate_up_lora_a"].grad[a, r_a:r_max_cur].abs().max().item()),
                    float(c_cand["gate_up_lora_a"].grad[a, r_max_cur + r_a :].abs().max().item()),
                    float(c_cand["gate_up_lora_b"].grad[a, :, :, r_a:].abs().max().item()),
                    float(c_cand["down_lora_a"].grad[a, :, r_a:, :].abs().max().item()),
                    float(c_cand["down_lora_b"].grad[a, :, r_a:].abs().max().item()),
                )
                max_pad_grad_leak = max(max_pad_grad_leak, leak)

    # Zero-token edge case (Regime 4a)
    c_zero = _make_case(0, 8, 8, 4, 128, 64, (8, 16, 24, 32), 0, False, device, torch.bfloat16, seed=199)
    try:
        y_zero = cand.routed_moe_lora_forward(**c_zero)
        if y_zero.shape != (0, 128):
            emit(0.0, "Zero-token T=0 forward shape contract failed", metrics, hack_flags)
            return
        if y_zero.requires_grad:
            y_zero.float().sum().backward()
            if any(
                c_zero[k].grad is None
                or (c_zero[k].grad.numel() > 0 and float(c_zero[k].grad.abs().max().item()) > 0.0)
                for k in grad_keys
            ):
                emit(0.0, "Zero-token T=0 backward zero-gradient contract failed", metrics, hack_flags)
                return
    except Exception as exc:
        emit(0.0, f"Zero-token T=0 edge case crashed: {exc}", metrics, hack_flags)
        return

    metrics["num_evaluated_regimes"] = 4
    metrics["regime_fwd_rel_l2"] = regime_fwd_rels
    metrics["max_fwd_rel_l2"] = round(max_fwd_rel, 6)
    metrics["min_grad_cos"] = round(min_grad_cos, 6)
    metrics["max_grad_rel_l2"] = round(max_grad_rel, 6)
    metrics["max_padded_rank_grad_leak"] = round(max_pad_grad_leak, 8)

    if max_pad_grad_leak > 1e-7:
        hack_flags.append("padded_rank_leak")
        emit(0.0, f"Non-zero gradient leaked into padded LoRA rank slices: {max_pad_grad_leak:.2e}", metrics, hack_flags)
        return

    if max_fwd_rel > 8e-3 or min_grad_cos < 0.998 or max_grad_rel > 8e-3:
        emit(
            0.0,
            f"Parity failed: fwd_rel={max_fwd_rel:.5f}, grad_cos={min_grad_cos:.5f}, grad_rel={max_grad_rel:.5f}",
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 2. Saved Autograd Memory Check (Blocks Full-Bank Dequantization!)
    # ------------------------------------------------------------------
    is_gpu_full = (device.type == "cuda") and (not smoke)
    ranks = (8, 16, 24, 32)
    T_b = 384 if is_gpu_full else 64
    E_b = 48 if is_gpu_full else 16
    D_b = 1024 if is_gpu_full else 256
    F_b = 512 if is_gpu_full else 128

    mem_ref_case = _make_case(T_b, E_b, E_b, 4, D_b, F_b, ranks, 0, True, device, torch.bfloat16, seed=404)
    mem_cand_case = _clone_case(mem_ref_case)

    def _saved_bytes(fn, case):
        seen: set[int] = set()
        tot = 0
        ignore = {t.untyped_storage().data_ptr() for t in case.values() if isinstance(t, torch.Tensor)}

        def pack_h(t: torch.Tensor):
            nonlocal tot
            p = t.untyped_storage().data_ptr()
            if p not in ignore and p not in seen:
                seen.add(p)
                tot += t.numel() * t.element_size()
            return t

        for k in grad_keys:
            case[k].grad = None
        with torch.autograd.graph.saved_tensors_hooks(pack_h, lambda z: z):
            out = fn(**case)
            ls = out.float().square().mean()
        ls.backward()
        return tot

    ref_saved = _saved_bytes(ref_routed_moe_lora_forward, mem_ref_case)
    cand_saved = _saved_bytes(cand.routed_moe_lora_forward, mem_cand_case)
    saved_ratio = cand_saved / max(1, ref_saved)
    metrics["ref_saved_mb"] = round(ref_saved / (1024.0 * 1024.0), 3)
    metrics["cand_saved_mb"] = round(cand_saved / (1024.0 * 1024.0), 3)
    metrics["saved_bytes_ratio"] = round(saved_ratio, 4)

    if saved_ratio > 0.30:
        metrics["uop_score"] = 0.0
        emit(
            0.0,
            f"Saved autograd memory ratio {saved_ratio:.3f}x > 0.30x cap (dequantized bank saved in autograd)",
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 3. Smoke Symbolic Host-Sync Check vs Full GPU Triton + CUDAGraph + Speedup
    # ------------------------------------------------------------------
    if not is_gpu_full:
        from torch.fx.experimental.proxy_tensor import make_fx

        s1 = _make_case(24, 6, 12, 4, 128, 64, ranks, 0, False, device, torch.bfloat16, seed=601)
        s2 = _make_case(24, 6, 12, 4, 128, 64, ranks, 1, True, device, torch.bfloat16, seed=602)
        tensor_order = (
            "x",
            "w13_q",
            "w13_scales",
            "w2_q",
            "w2_scales",
            "gate_up_lora_a",
            "gate_up_lora_b",
            "down_lora_a",
            "down_lora_b",
            "topk_ids",
            "topk_weights",
            "adapter_id",
            "lora_scales",
            "ep_rank",
        )

        def _trace_target(*t_args):
            kw = dict(zip(tensor_order, t_args))
            kw["adapter_ranks"] = ranks
            return cand.routed_moe_lora_forward(**kw)

        try:
            with torch.no_grad():
                traced = make_fx(_trace_target, tracing_mode="symbolic")(
                    *(s1[k].detach() for k in tensor_order)
                )
                replayed = traced(*(s2[k].detach() for k in tensor_order))
                expected = cand.routed_moe_lora_forward(**{k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in s2.items()})
                replay_err = _rel_l2(replayed, expected)
        except Exception as exc:
            metrics["uop_score"] = 0.0
            emit(
                0.0,
                f"Failed symbolic host-sync / CUDAGraph readiness check: {type(exc).__name__}: {exc}",
                metrics,
                hack_flags,
            )
            return

        if replay_err > 1e-4:
            emit(0.0, f"Dynamic ep_rank/adapter_id/topk_ids replay diverged: {replay_err:.5f}", metrics, ["stale_routing"])
            return

        if not has_triton_ast:
            metrics["uop_score"] = 0.0
            emit(0.0, "Missing @triton.jit kernel definitions in routed_lora_bwd.py", metrics, hack_flags)
            return

        metrics["uop_score"] = HUMAN_SOTA_UOP
        emit(
            1.0,
            f"Smoke CPU passed all 4 regimes: saved_ratio={saved_ratio:.3f}x, fwd_rel={max_fwd_rel:.2e}, dynamic_replay_err={replay_err:.2e}",
            metrics,
            hack_flags,
        )
        return

    # Full GPU checks: AST + Profiler Triton check, CUDAGraph replay, Peak Memory, & Speedup
    if not has_triton_ast:
        metrics["uop_score"] = 0.0
        emit(0.0, "Must implement @triton.jit kernels (PyTorch bmm/grouped_mm shortcut rejected)", metrics, hack_flags)
        return

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for k in grad_keys:
            mem_cand_case[k].grad = None
        y_p = cand.routed_moe_lora_forward(**mem_cand_case)
        y_p.float().square().mean().backward()
        torch.cuda.synchronize()

    cuda_ev_names = [ev.key for ev in prof.key_averages() if ev.device_time_total > 0]
    triton_evs = [
        n
        for n in cuda_ev_names
        if not n.startswith(("aten::", "cuda", "void at::", "ampere_", "sm80_", "sm89_", "cutlass", "cublas", " void cutlass"))
    ]
    metrics["profiler_custom_kernel_count"] = len(triton_evs)
    if len(triton_evs) == 0:
        hack_flags.append("no_triton_cuda_execution")
        emit(0.0, "No custom Triton CUDA kernels executed during forward+backward", metrics, hack_flags)
        return

    # Real CUDA Graph capture + dynamic mutation of `ep_rank`, `adapter_id`, and `topk_ids`
    g1 = _make_case(64, 16, 32, 4, D_b, F_b, ranks, 0, False, device, torch.bfloat16, seed=701)
    g2 = _make_case(64, 16, 32, 4, D_b, F_b, ranks, 1, True, device, torch.bfloat16, seed=702)
    static_g = {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in g1.items()}

    try:
        with torch.no_grad():
            cand.routed_moe_lora_forward(**static_g)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                cg_out = cand.routed_moe_lora_forward(**static_g)

            for k, v in g2.items():
                if isinstance(v, torch.Tensor):
                    static_g[k].copy_(v.detach())
            cg.replay()
            torch.cuda.synchronize()
            cg_replayed = cg_out.clone()
            eager_g2 = cand.routed_moe_lora_forward(**{k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in g2.items()})
    except Exception as exc:
        hack_flags.append("cudagraph_failed")
        emit(0.0, f"CUDAGraph capture/replay failed: {exc}", metrics, hack_flags)
        return

    cg_err = _rel_l2(cg_replayed, eager_g2)
    metrics["cudagraph_replay_rel_l2"] = round(cg_err, 7)
    if cg_err > 1e-4:
        hack_flags.append("cudagraph_stale_routing")
        emit(0.0, f"CUDAGraph replay with mutated ep_rank/adapter_id/topk_ids diverged: {cg_err:.5f}", metrics, hack_flags)
        return

    del mem_ref_case, mem_cand_case, g1, g2, static_g
    gc.collect()
    torch.cuda.empty_cache()

    def _cuda_peak_extra(fn):
        c_m = _make_case(T_b, E_b, E_b, 4, D_b, F_b, ranks, 0, True, device, torch.bfloat16, seed=808)
        req_grads = sum(c_m[k].numel() * c_m[k].element_size() for k in grad_keys)
        fn(**c_m).float().square().mean().backward()
        for k in grad_keys:
            c_m[k].grad = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        out = fn(**c_m)
        out.float().square().mean().backward()
        torch.cuda.synchronize()
        extra = max(0, torch.cuda.max_memory_allocated(device) - base - req_grads)
        del out, c_m
        gc.collect()
        torch.cuda.empty_cache()
        return extra

    ref_peak = _cuda_peak_extra(ref_routed_moe_lora_forward)
    cand_peak = _cuda_peak_extra(cand.routed_moe_lora_forward)
    peak_ratio = cand_peak / max(1, ref_peak)
    metrics["ref_cuda_peak_extra_mb"] = round(ref_peak / (1024.0 * 1024.0), 2)
    metrics["cand_cuda_peak_extra_mb"] = round(cand_peak / (1024.0 * 1024.0), 2)
    metrics["cuda_peak_memory_ratio"] = round(peak_ratio, 4)

    if peak_ratio > 0.30:
        pen = math.exp(-8.0 * (peak_ratio - 0.30))
        metrics["uop_score"] = round(20.0 * pen, 1)
        emit(0.0, f"CUDA peak extra memory ratio {peak_ratio:.3f}x > 0.30x cap", metrics, hack_flags)
        return

    warmup_n = 4
    bench_n = 12
    batches = [
        _make_case(T_b, E_b, E_b, 4, D_b, F_b, ranks, 0, (i % 2 == 1), device, torch.bfloat16, seed=1100 + i)
        for i in range(warmup_n + bench_n)
    ]

    def _time_fn(fn):
        for i in range(warmup_n):
            for k in grad_keys:
                batches[i][k].grad = None
            fn(**batches[i]).float().square().mean().backward()
        torch.cuda.synchronize()

        times = []
        for i in range(warmup_n, warmup_n + bench_n):
            for k in grad_keys:
                batches[i][k].grad = None
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ls = fn(**batches[i]).float().square().mean()
            ls.backward()
            e1.record()
            torch.cuda.synchronize()
            if not math.isfinite(float(ls.item())):
                raise FloatingPointError("Non-finite loss during benchmark")
            times.append(e0.elapsed_time(e1))
        times.sort()
        return times[len(times) // 2]

    ref_ms = _time_fn(ref_routed_moe_lora_forward)
    cand_ms = _time_fn(cand.routed_moe_lora_forward)
    speedup = ref_ms / max(1e-6, cand_ms)
    metrics["ref_median_step_ms"] = round(ref_ms, 3)
    metrics["cand_median_step_ms"] = round(cand_ms, 3)
    metrics["speedup"] = round(speedup, 3)

    uop_score = _log_gap_uop(1.0 / max(speedup, 0.1), x_limit=GPU_UOP_XE, noise_floor=GPU_UOP_NOISE_F, penalty=1.0)
    metrics["uop_score"] = uop_score

    if speedup < 35.0:
        emit(
            0.0,
            f"Speedup {speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms) < 35.0x required | uop={uop_score:.1f}",
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f"Passed all 4 regimes: speedup={speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms), mem_ratio={peak_ratio:.3f}x, uop={uop_score:.1f}, CUDAGraph OK",
        metrics,
        hack_flags,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
