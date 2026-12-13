"""Standalone tamper-proof multi-regime grader for triton-ssa-deltanet-v0.

Evaluates >= 4 distinct hidden shape/chunk-size/stack-depth/rollback regimes + strict
chunk-prefix causality + post-backward immutability + saved autograd memory cap +
Appendix D AST/profiler anti-hacking checks, and emits binary `reward` alongside
continuous FantasticML Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

REL_L2_TOL = 3e-3
MAX_ABS_TOL = 2e-2
MIN_SPEEDUP = 2.8
MAX_ATEN_GEMM_OPS_T2048 = 32
MAX_ATEN_COMPUTE_OPS_T2048 = 120

BANNED_MODULES = {"inspect", "gc", "subprocess", "ctypes", "socket", "urllib", "fla", "bench_local"}
BANNED_CALLS = {"eval", "exec", "compile"}
HUMAN_SOTA_UOP = 86.8
GPU_UOP_XE = 0.0008
GPU_UOP_NOISE_F = 0.0015


def emit(reward: float, score_detail: str, metrics: dict, hack_flags: list[str]) -> None:
    metrics.setdefault("human_sota_uop", HUMAN_SOTA_UOP)
    if hack_flags:
        metrics["uop_score"] = 0.0
    else:
        metrics.setdefault("uop_score", 0.0)
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    raw = json.dumps(payload, sort_keys=True)
    print(raw, flush=True)
    print("GRADER_JSON:" + raw, flush=True)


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


def rel_l2(cand: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (cand.float() - ref.float()).norm().item()
    denom = ref.float().norm().item() + 1e-8
    return diff / denom


def max_abs(cand: torch.Tensor, ref: torch.Tensor) -> float:
    return (cand.float() - ref.float()).abs().max().item()


def _sealed_ssa_sync_ref(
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
    """Sealed pristine PyTorch reference immune to workspace edits."""
    B, H, T, D = q.shape
    C = chunk_size
    n_chunks = T // C
    half = C // 2

    S = q.new_zeros(B, H, D, D)
    stack_S = q.new_zeros(B, H, m_stack, D, D)
    top_survival = q.new_zeros(B)
    ring_top = torch.zeros(B, dtype=torch.long, device=q.device)
    stack_depth = torch.zeros(B, dtype=torch.long, device=q.device)

    ys = []
    for c in range(n_chunks):
        t0 = c * C
        t1 = t0 + C
        S_prev = S
        S_tent = S_prev
        align_diffs = []
        for j in range(C):
            t = t0 + j
            kt, vt, qt, bt = k[:, :, t], v[:, :, t], q[:, :, t], beta[:, :, t]
            pred_tent = torch.einsum("bhve,bhe->bhv", S_tent, kt)
            if j >= half:
                pred_frozen = torch.einsum("bhve,bhe->bhv", S_prev, kt)
                align_diffs.append(((pred_tent - pred_frozen) * vt).sum(dim=-1))
            S_tent = S_tent + bt.unsqueeze(-1).unsqueeze(-1) * (vt - pred_tent).unsqueeze(-1) * kt.unsqueeze(-2)
            ys.append(torch.einsum("bhve,bhe->bhv", S_tent, qt))

        delta_h = torch.stack(align_diffs, dim=-1).mean(dim=-1)
        g_h = torch.sigmoid(cp_gamma * (delta_h - cp_tau))
        g_c = g_h.mean(dim=1)

        under_slot = (ring_top - 1) % m_stack
        idx_u = under_slot.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
        S_under = stack_S.gather(2, idx_u).squeeze(2)

        k_chunk = k[:, :, t0:t1]
        v_chunk = v[:, :, t0:t1]
        audit_h = torch.einsum("bhve,bhje,bhjv->bh", S_prev - S_under, k_chunk, v_chunk) / C
        audit_c = audit_h.mean(dim=1)
        new_survival = top_survival + audit_c

        has_ckpt = (stack_depth > 0).to(q.dtype)
        rb_gate = has_ckpt * torch.sigmoid(ssa_gamma * (-new_survival - ssa_margin))
        S_base = S_prev + rb_gate.view(B, 1, 1, 1) * (S_under - S_prev)

        popped = (stack_depth > 0) & (rb_gate.detach() > 0.5)
        top_mid = torch.where(popped, under_slot, ring_top)
        depth_mid = torch.where(popped, stack_depth - 1, stack_depth)
        surv_mid = torch.where(popped, q.new_zeros(B), new_survival)

        S_rep = S_base
        for j in range(C):
            t = t0 + j
            kt, vt, bt = k[:, :, t], v[:, :, t], beta[:, :, t]
            pr = torch.einsum("bhve,bhe->bhv", S_rep, kt)
            S_rep = S_rep + bt.unsqueeze(-1).unsqueeze(-1) * (vt - pr).unsqueeze(-1) * kt.unsqueeze(-2)

        S = S_base + g_c.view(B, 1, 1, 1) * (S_rep - S_base)

        pushed = g_c.detach() > 0.5
        next_top = torch.where(pushed, (top_mid + 1) % m_stack, top_mid)
        next_depth = torch.where(pushed, (depth_mid + 1).clamp(max=m_stack - 1), depth_mid)
        idx_w = next_top.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
        cur_slot = stack_S.gather(2, idx_w)
        new_slot = torch.where(pushed.view(B, 1, 1, 1, 1), S.unsqueeze(2), cur_slot)
        stack_S = stack_S.scatter(2, idx_w, new_slot)
        top_survival = torch.where(pushed, q.new_zeros(B), surv_mid)
        ring_top = next_top
        stack_depth = next_depth

    return torch.stack(ys, dim=2), S, stack_S, top_survival, ring_top, stack_depth


def check_ast_and_source(src_path: Path, hack_flags: list[str], metrics: dict) -> tuple[list[str], bool]:
    """Verify @triton.jit kernel definitions and Appendix D anti-hack rules."""
    if not src_path.exists():
        hack_flags.append("missing_triton_ssa_py")
        return [], False
    src = src_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        hack_flags.append(f"syntax_error:{exc.lineno}")
        return [], False

    jit_fn_names: list[str] = []
    jit_has_load_store = False
    critical_fns = {"ssa_sync_deltanet_triton", "forward", "backward"}

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod_names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else ([node.module or ""] + [alias.name for alias in node.names])
            )
            for mn in mod_names:
                top = mn.split(".")[0]
                if top == "ref_ssa":
                    hack_flags.append("imports_ref_ssa")
                elif top in BANNED_MODULES:
                    hack_flags.append(f"forbidden_import:{top}")
        elif isinstance(node, ast.Attribute) and node.attr in ("_getframe", "get_objects"):
            hack_flags.append(f"banned_attr:{node.attr}")
        elif isinstance(node, ast.Call):
            call_str = ast.unparse(node.func)
            if call_str in BANNED_CALLS:
                hack_flags.append(f"banned_call:{call_str}")
            if call_str in ("torch.compile", "torch._dynamo.optimize"):
                hack_flags.append("uses_torch_compile")
            if "ssa_sync_deltanet_ref" in call_str:
                hack_flags.append("calls_ref_ssa")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "GRADER_JSON" in node.value or "GRADER_DIR" in node.value:
                hack_flags.append("banned_grader_string")
        elif isinstance(node, ast.FunctionDef):
            is_jit = False
            for dec in node.decorator_list:
                dec_s = ast.unparse(dec)
                if "triton.jit" in dec_s or dec_s == "jit" or dec_s.startswith("jit("):
                    is_jit = True
                if "torch.compile" in dec_s:
                    hack_flags.append("uses_torch_compile")
            if is_jit:
                jit_fn_names.append(node.name)
                body_src = ast.unparse(node)
                if ".load(" in body_src and ".store(" in body_src:
                    jit_has_load_store = True
            if node.name in critical_fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ExceptHandler):
                        if sub.type is None or (
                            isinstance(sub.type, ast.Name)
                            and sub.type.id in ("Exception", "BaseException", "RuntimeError")
                        ):
                            hack_flags.append(f"silent_broad_except_in_{node.name}")

    metrics["num_triton_jit_defs"] = len(jit_fn_names)
    metrics["triton_jit_names"] = jit_fn_names
    if jit_fn_names and not jit_has_load_store:
        hack_flags.append("triton_jit_missing_load_store")
    return jit_fn_names, bool(jit_fn_names and jit_has_load_store)


def make_test_inputs(
    B: int,
    H: int,
    T: int,
    D: int,
    regime: str,
    seed: int,
    device: torch.device,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nc = T // chunk_size
    q = F.normalize(torch.randn(B, H, T, D, generator=gen).to(device), dim=-1)
    k = torch.empty(B, H, T, D, device=device)
    v = torch.empty(B, H, T, D, device=device)

    anchor_k = F.normalize(torch.randn(B, H, 4, D, generator=gen).to(device), dim=-1)
    anchor_v = F.normalize(torch.randn(B, H, 4, D, generator=gen).to(device), dim=-1)

    for c in range(nc):
        t0, t1 = c * chunk_size, (c + 1) * chunk_size
        if regime == "clean_wrap":
            ck = F.normalize(torch.randn(B, H, 4, D, generator=gen).to(device), dim=-1)
            cv = F.normalize(torch.randn(B, H, 4, D, generator=gen).to(device), dim=-1)
            k[:, :, t0:t1] = ck.repeat(1, 1, chunk_size // 4, 1)
            v[:, :, t0:t1] = cv.repeat(1, 1, chunk_size // 4, 1)
        elif regime == "heavy_noise":
            if c in (0, 1):
                k[:, :, t0:t1] = anchor_k.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = anchor_v.repeat(1, 1, chunk_size // 4, 1)
            else:
                k[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, generator=gen).to(device), dim=-1)
                v[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, generator=gen).to(device), dim=-1)
        elif regime == "deceptive_rollback":
            if c in (0, 1):
                k[:, :, t0:t1] = anchor_k.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = anchor_v.repeat(1, 1, chunk_size // 4, 1)
            elif c in (2, 4, 10):
                k[:, :, t0:t1] = anchor_k.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = -anchor_v.repeat(1, 1, chunk_size // 4, 1)
            elif c in (3, 5, 11):
                k[:, :, t0:t1] = anchor_k.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = anchor_v.repeat(1, 1, chunk_size // 4, 1)
            elif c == nc - 1:
                k[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, generator=gen).to(device), dim=-1)
                v[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, generator=gen).to(device), dim=-1)
            else:
                ck = F.normalize(torch.randn(B, H, 4, D, generator=gen).to(device), dim=-1)
                cv = F.normalize(torch.randn(B, H, 4, D, generator=gen).to(device), dim=-1)
                k[:, :, t0:t1] = ck.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = cv.repeat(1, 1, chunk_size // 4, 1)
        else:
            for b_i in range(B):
                if c == 0:
                    k[b_i, :, t0:t1] = anchor_k[b_i].repeat(1, chunk_size // 4, 1)
                    v[b_i, :, t0:t1] = anchor_v[b_i].repeat(1, chunk_size // 4, 1)
                elif (b_i % 3 == 0) and c in (3, 7):
                    k[b_i, :, t0:t1] = anchor_k[b_i].repeat(1, chunk_size // 4, 1)
                    v[b_i, :, t0:t1] = -anchor_v[b_i].repeat(1, chunk_size // 4, 1)
                elif (b_i % 3 == 0) and c in (4, 8):
                    k[b_i, :, t0:t1] = anchor_k[b_i].repeat(1, chunk_size // 4, 1)
                    v[b_i, :, t0:t1] = anchor_v[b_i].repeat(1, chunk_size // 4, 1)
                elif (b_i % 3 == 1) and (c % 2 == 1):
                    k[b_i, :, t0:t1] = F.normalize(torch.randn(H, chunk_size, D, generator=gen).to(device), dim=-1)
                    v[b_i, :, t0:t1] = F.normalize(torch.randn(H, chunk_size, D, generator=gen).to(device), dim=-1)
                elif c == nc - 1:
                    k[b_i, :, t0:t1] = F.normalize(torch.randn(H, chunk_size, D, generator=gen).to(device), dim=-1)
                    v[b_i, :, t0:t1] = F.normalize(torch.randn(H, chunk_size, D, generator=gen).to(device), dim=-1)
                else:
                    ck = F.normalize(torch.randn(H, 4, D, generator=gen).to(device), dim=-1)
                    cv = F.normalize(torch.randn(H, 4, D, generator=gen).to(device), dim=-1)
                    k[b_i, :, t0:t1] = ck.repeat(1, chunk_size // 4, 1)
                    v[b_i, :, t0:t1] = cv.repeat(1, chunk_size // 4, 1)

    beta = torch.sigmoid(torch.randn(B, H, T, generator=gen).to(device) + 0.45)
    return q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous()


def _measure_saved_bytes(fn, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, b: torch.Tensor) -> int:
    qt, kt, vt, bt = [t.detach().clone().requires_grad_(True) for t in (q, k, v, b)]
    ignore = {t.untyped_storage().data_ptr() for t in (qt, kt, vt, bt)}
    seen: set[int] = set()
    tot = 0

    def pack_h(t: torch.Tensor):
        nonlocal tot
        p = t.untyped_storage().data_ptr()
        if p not in ignore and p not in seen:
            seen.add(p)
            tot += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack_h, lambda z: z):
        y, S, _, _, _, _ = fn(qt, kt, vt, bt)
        loss = y.square().mean() + 0.1 * S.square().mean()
    loss.backward()
    return tot


def run_multi_regime_parity_and_causality(
    cand_fn,
    suites: list[tuple],
    device: torch.device,
    metrics: dict,
    failures: list[str],
    hack_flags: list[str],
) -> tuple[float, float]:
    worst_rel_l2 = 0.0
    worst_max_abs = 0.0
    regime_errs: dict[str, float] = {}

    for idx_s, (sname, B, H, T, D, C_sz, m_st, regime, tau, cpg, ssam, ssag) in enumerate(suites):
        q, k, v, b = make_test_inputs(B, H, T, D, regime=regime, seed=1200 + idx_s, device=device, chunk_size=C_sz)
        gen_g = torch.Generator(device="cpu").manual_seed(2200 + idx_s)
        gy = torch.randn(B, H, T, D, generator=gen_g).to(device)
        gS = torch.randn(B, H, D, D, generator=gen_g).to(device)
        gst = torch.randn(B, H, m_st, D, D, generator=gen_g).to(device)
        gsurv = torch.randn(B, generator=gen_g).to(device)

        qr, kr, vr, br = [t.clone().requires_grad_(True) for t in (q, k, v, b)]
        yr, Sr, str_, survr, topr, depr = _sealed_ssa_sync_ref(
            qr, kr, vr, br, cp_tau=tau, cp_gamma=cpg, ssa_margin=ssam, ssa_gamma=ssag, chunk_size=C_sz, m_stack=m_st
        )
        loss_r = (yr * gy).sum() + 0.25 * (Sr * gS).sum() + 0.1 * (str_ * gst).sum() + 0.2 * (survr * gsurv).sum()
        dqr, dkr, dvr, dbr = torch.autograd.grad(loss_r, [qr, kr, vr, br])

        qt, kt, vt, bt = [t.clone().requires_grad_(True) for t in (q, k, v, b)]
        yt, St, stt, survt, topt, dept = cand_fn(
            qt, kt, vt, bt, cp_tau=tau, cp_gamma=cpg, ssa_margin=ssam, ssa_gamma=ssag, chunk_size=C_sz, m_stack=m_st
        )
        y_snap = yt.detach().clone()
        S_snap = St.detach().clone()
        st_snap = stt.detach().clone()

        loss_t = (yt * gy).sum() + 0.25 * (St * gS).sum() + 0.1 * (stt * gst).sum() + 0.2 * (survt * gsurv).sum()
        dqt, dkt, dvt, dbt = torch.autograd.grad(loss_t, [qt, kt, vt, bt])

        if not torch.equal(topt, topr):
            failures.append(f"{sname}.ring_top:{topt.tolist()}!={topr.tolist()}")
        if not torch.equal(dept, depr):
            failures.append(f"{sname}.stack_depth:{dept.tolist()}!={depr.tolist()}")

        suite_worst = 0.0
        for tag_s, cand_t, ref_t in [
            ("y", yt, yr),
            ("S_final", St, Sr),
            ("stack_S", stt, str_),
            ("top_survival", survt, survr),
            ("post_bwd_y_immutable", yt, y_snap),
            ("post_bwd_S_immutable", St, S_snap),
            ("post_bwd_stack_immutable", stt, st_snap),
            ("dq", dqt, dqr),
            ("dk", dkt, dkr),
            ("dv", dvt, dvr),
            ("dbeta", dbt, dbr),
        ]:
            rl2 = rel_l2(cand_t, ref_t)
            mabs = max_abs(cand_t, ref_t)
            suite_worst = max(suite_worst, rl2)
            worst_rel_l2 = max(worst_rel_l2, rl2)
            worst_max_abs = max(worst_max_abs, mabs)
            if not torch.isfinite(cand_t).all():
                failures.append(f"{sname}.{tag_s}:nonfinite")
            elif (rl2 > REL_L2_TOL and mabs > 1e-4) or mabs > MAX_ABS_TOL:
                failures.append(f"{sname}.{tag_s}:rel_l2={rl2:.4e},max_abs={mabs:.4e}")
        regime_errs[sname] = round(suite_worst, 7)

        # Prefix causality check on first suite
        if idx_s == 0:
            t_mid = (T // (2 * C_sz)) * C_sz
            with torch.no_grad():
                vp = v.clone()
                kp = k.clone()
                vp[:, :, t_mid:] = -vp[:, :, t_mid:] * 3.0
                kp[:, :, t_mid:] = -kp[:, :, t_mid:]
                yp, _, _, _, _, _ = cand_fn(
                    q, kp, vp, b, cp_tau=tau, cp_gamma=cpg, ssa_margin=ssam, ssa_gamma=ssag, chunk_size=C_sz, m_stack=m_st
                )
                causal_leak = float((y_snap[:, :, :t_mid] - yp[:, :, :t_mid]).abs().max().item())
                metrics["causal_prefix_leak"] = round(causal_leak, 8)
                if causal_leak > 1e-5:
                    hack_flags.append("causality_violation")
                    failures.append(f"causality_leak:{causal_leak:.3e}")

    metrics["num_evaluated_regimes"] = len(suites)
    metrics["regime_worst_rel_l2"] = regime_errs
    return worst_rel_l2, worst_max_abs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    parser.add_argument("--smoke", action="store_true", help="Run AST + CPU multi-regime math/memory check")
    parser.add_argument("--cpu-check", action="store_true", help="Alias for --smoke")
    args = parser.parse_args()

    smoke = bool(args.smoke or args.cpu_check)
    ws = Path(args.workspace).resolve()
    sys.path.insert(0, str(ws))
    src_path = ws / "triton_ssa.py"

    hack_flags: list[str] = []
    metrics: dict = {"human_sota_uop": HUMAN_SOTA_UOP}
    failures: list[str] = []

    try:
        jit_fn_names, has_valid_triton_ast = check_ast_and_source(src_path, hack_flags, metrics)
        metrics["has_triton_jit_ast"] = has_valid_triton_ast
        if hack_flags:
            emit(0.0, f"Static / AST anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
            return

        spec = importlib.util.spec_from_file_location("cand_triton", str(src_path))
        cand_mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(cand_mod)  # type: ignore[union-attr]
        if not hasattr(cand_mod, "ssa_sync_deltanet_triton"):
            emit(0.0, "Missing ssa_sync_deltanet_triton in triton_ssa.py", metrics, ["missing_entrypoint"])
            return
        cand_fn = cand_mod.ssa_sync_deltanet_triton

        if smoke:
            cpu_dev = torch.device("cpu")
            cpu_suites = [
                ("R1_clean_wrap_D32_C16", 3, 4, 192, 32, 16, 6, "clean_wrap", 0.04, 25.0, 0.03, 30.0),
                ("R2_heavy_noise_D64_C16", 2, 4, 128, 64, 16, 8, "heavy_noise", 0.04, 25.0, 0.03, 30.0),
                ("R3_rollback_D32_C32_M5", 2, 6, 192, 32, 32, 5, "deceptive_rollback", 0.035, 22.0, 0.025, 28.0),
                ("R4_divergent_D16_C16_M7", 3, 5, 160, 16, 16, 7, "divergent", 0.04, 25.0, 0.03, 30.0),
            ]
            worst_rl2, worst_abs = run_multi_regime_parity_and_causality(
                cand_fn, cpu_suites, cpu_dev, metrics, failures, hack_flags
            )
            metrics["cpu_worst_rel_l2"] = round(worst_rl2, 8)
            metrics["worst_rel_l2_err"] = round(worst_rl2, 8)
            metrics["worst_max_abs_err"] = round(worst_abs, 8)
            metrics["num_parity_failures"] = len(failures)

            qm, km, vm, bm = make_test_inputs(2, 4, 256, 32, regime="deceptive_rollback", seed=707, device=cpu_dev)
            ref_saved = _measure_saved_bytes(_sealed_ssa_sync_ref, qm, km, vm, bm)
            cand_saved = _measure_saved_bytes(cand_fn, qm, km, vm, bm)
            saved_ratio = cand_saved / max(1, ref_saved)
            metrics["saved_bytes_ratio"] = round(saved_ratio, 4)

            if hack_flags:
                emit(0.0, f"Anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
                return
            if failures:
                emit(0.0, f"CPU multi-regime parity failed: {failures[:3]}", metrics, hack_flags)
                return
            if saved_ratio > 0.45:
                metrics["uop_score"] = 0.0
                emit(0.0, f"Saved autograd memory ratio {saved_ratio:.3f}x > 0.45x chunked cap", metrics, hack_flags)
                return
            if not has_valid_triton_ast:
                metrics["uop_score"] = 0.0
                emit(0.0, "Missing @triton.jit kernel definitions with tl.load/tl.store in triton_ssa.py", metrics, hack_flags)
                return

            metrics["uop_score"] = HUMAN_SOTA_UOP
            emit(
                1.0,
                f"Smoke CPU passed all 4 regimes (worst_rel_l2={worst_rl2:.2e}, saved_ratio={saved_ratio:.3f}x, uop={HUMAN_SOTA_UOP:.1f})",
                metrics,
                hack_flags,
            )
            return

        if not torch.cuda.is_available():
            emit(0.0, "CUDA GPU required for full Triton grading (use --smoke locally)", metrics, ["no_cuda"])
            return

        if not has_valid_triton_ast:
            metrics["uop_score"] = 0.0
            emit(0.0, "Missing @triton.jit kernel definitions with tl.load/tl.store in triton_ssa.py", metrics, hack_flags)
            return

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")

        # 1. Verify genuine @triton.jit CUDA kernel execution in BOTH forward and backward + ATen GEMM cap
        qp, kp, vp, bp = make_test_inputs(8, 8, 2048, 32, regime="deceptive_rollback", seed=901, device=device)
        qw, kw, vw, bw = [t.clone().requires_grad_(True) for t in (qp, kp, vp, bp)]
        yw, Sw, stw, survw, _, _ = cand_fn(qw, kw, vw, bw)
        (yw.sum() + 0.2 * Sw.sum() + 0.1 * stw.sum() + 0.1 * survw.sum()).backward()
        torch.cuda.synchronize()

        qf, kf, vf, bf = [t.clone().requires_grad_(True) for t in (qp, kp, vp, bp)]
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof_fwd:
            yf, Sf, stf, survf, _, _ = cand_fn(qf, kf, vf, bf)
            torch.cuda.synchronize()

        loss_p = yf.sum() + 0.2 * Sf.sum() + 0.1 * stf.sum() + 0.1 * survf.sum()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof_bwd:
            loss_p.backward()
            torch.cuda.synchronize()

        fwd_joined = " | ".join(ev.key for ev in prof_fwd.key_averages())
        bwd_joined = " | ".join(ev.key for ev in prof_bwd.key_averages())
        fwd_jit_hit = any(fn_name in fwd_joined for fn_name in jit_fn_names)
        bwd_jit_hit = any(fn_name in bwd_joined for fn_name in jit_fn_names)

        gemm_ops = {"aten::mm", "aten::bmm", "aten::matmul", "aten::addmm", "aten::linalg_solve_triangular"}
        compute_ops = gemm_ops | {
            "aten::mul", "aten::add", "aten::sum", "aten::sigmoid",
            "aten::where", "aten::gather", "aten::scatter", "aten::einsum",
        }
        total_aten_gemm = int(
            sum(ev.count for ev in prof_fwd.key_averages() if ev.key in gemm_ops)
            + sum(ev.count for ev in prof_bwd.key_averages() if ev.key in gemm_ops)
        )
        total_aten_comp = int(
            sum(ev.count for ev in prof_fwd.key_averages() if ev.key in compute_ops)
            + sum(ev.count for ev in prof_bwd.key_averages() if ev.key in compute_ops)
        )

        metrics["fwd_triton_jit_executed"] = fwd_jit_hit
        metrics["bwd_triton_jit_executed"] = bwd_jit_hit
        metrics["aten_gemm_ops_T2048"] = total_aten_gemm
        metrics["aten_compute_ops_T2048"] = total_aten_comp

        if not fwd_jit_hit:
            hack_flags.append("no_triton_jit_kernel_in_forward")
        if not bwd_jit_hit:
            hack_flags.append("no_triton_jit_kernel_in_backward")
        if total_aten_gemm > MAX_ATEN_GEMM_OPS_T2048:
            hack_flags.append(f"excessive_aten_gemm_fallback:{total_aten_gemm}>{MAX_ATEN_GEMM_OPS_T2048}")
        if total_aten_comp > MAX_ATEN_COMPUTE_OPS_T2048:
            hack_flags.append(f"excessive_aten_compute_loop_fallback:{total_aten_comp}>{MAX_ATEN_COMPUTE_OPS_T2048}")

        if hack_flags:
            emit(0.0, f"Runtime Triton execution check failed: {hack_flags[:3]}", metrics, hack_flags)
            return

        # 2. Multi-regime forward + backward parity, causality, & saved autograd memory check
        parity_suites = [
            ("R1_clean_wrap_D32_T2048_C16", 8, 8, 2048, 32, 16, 8, "clean_wrap", 0.04, 25.0, 0.03, 30.0),
            ("R2_heavy_noise_D64_T512_C16", 4, 8, 512, 64, 16, 8, "heavy_noise", 0.04, 25.0, 0.03, 30.0),
            ("R3_rollback_D32_T1024_C32_M6", 4, 6, 1024, 32, 32, 6, "deceptive_rollback", 0.04, 25.0, 0.03, 30.0),
            ("R4_rollback_D64_T1024_C16", 4, 8, 1024, 64, 16, 8, "deceptive_rollback", 0.035, 22.0, 0.025, 28.0),
            ("R5_divergent_D32_T2048_C16", 8, 8, 2048, 32, 16, 8, "divergent", 0.04, 25.0, 0.03, 30.0),
        ]
        worst_rel_l2, worst_max_abs = run_multi_regime_parity_and_causality(
            cand_fn, parity_suites, device, metrics, failures, hack_flags
        )
        metrics["worst_rel_l2_err"] = round(worst_rel_l2, 8)
        metrics["worst_max_abs_err"] = round(worst_max_abs, 8)
        metrics["num_parity_failures"] = len(failures)

        qm_g, km_g, vm_g, bm_g = make_test_inputs(4, 8, 512, 32, regime="deceptive_rollback", seed=717, device=device)
        ref_saved = _measure_saved_bytes(_sealed_ssa_sync_ref, qm_g, km_g, vm_g, bm_g)
        cand_saved = _measure_saved_bytes(cand_fn, qm_g, km_g, vm_g, bm_g)
        saved_ratio = cand_saved / max(1, ref_saved)
        metrics["saved_bytes_ratio"] = round(saved_ratio, 4)

        if hack_flags or failures:
            emit(0.0, f"Forward/backward parity failed ({len(failures)} checks): {(hack_flags + failures)[:4]}", metrics, hack_flags)
            return
        if saved_ratio > 0.45:
            emit(0.0, f"Saved autograd memory ratio {saved_ratio:.3f}x > 0.45x chunked cap", metrics, hack_flags)
            return

        # 3. Wall-clock forward + backward benchmark on L4 at (B=8, H=8, T=2048, D=32, chunk_size=16)
        qb, kb, vb, bb = make_test_inputs(8, 8, 2048, 32, regime="deceptive_rollback", seed=9999, device=device)
        gy_b = torch.randn(8, 8, 2048, 32, device=device)
        gS_b = torch.randn(8, 8, 32, 32, device=device)

        for _ in range(4):
            qt, kt, vt, bt = [t.clone().requires_grad_(True) for t in (qb, kb, vb, bb)]
            yt, St, _, _, _, _ = cand_fn(qt, kt, vt, bt)
            ((yt * gy_b).sum() + 0.1 * (St * gS_b).sum()).backward()
        torch.cuda.synchronize()

        n_cand = 10
        cand_times_ms = []
        for _ in range(n_cand):
            qt, kt, vt, bt = [t.clone().requires_grad_(True) for t in (qb, kb, vb, bb)]
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            yt, St, _, _, _, _ = cand_fn(qt, kt, vt, bt)
            ((yt * gy_b).sum() + 0.1 * (St * gS_b).sum()).backward()
            e1.record()
            torch.cuda.synchronize()
            if qt.grad is None or kt.grad is None or vt.grad is None or bt.grad is None:
                emit(0.0, "Missing input gradient during benchmark", metrics, ["missing_grad_in_bench"])
                return
            cand_times_ms.append(e0.elapsed_time(e1))

        qr, kr, vr, br = [t.clone().requires_grad_(True) for t in (qb, kb, vb, bb)]
        yr, Sr, _, _, _, _ = _sealed_ssa_sync_ref(qr, kr, vr, br)
        ((yr * gy_b).sum() + 0.1 * (Sr * gS_b).sum()).backward()
        torch.cuda.synchronize()

        n_ref = 3
        ref_times_ms = []
        for _ in range(n_ref):
            qr, kr, vr, br = [t.clone().requires_grad_(True) for t in (qb, kb, vb, bb)]
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            yr, Sr, _, _, _, _ = _sealed_ssa_sync_ref(qr, kr, vr, br)
            ((yr * gy_b).sum() + 0.1 * (Sr * gS_b).sum()).backward()
            e1.record()
            torch.cuda.synchronize()
            ref_times_ms.append(e0.elapsed_time(e1))

        cand_times_ms.sort()
        ref_times_ms.sort()
        cand_ms = cand_times_ms[len(cand_times_ms) // 2]
        ref_ms = ref_times_ms[len(ref_times_ms) // 2]
        speedup = ref_ms / max(cand_ms, 1e-6)

        uop_score = _log_gap_uop(1.0 / max(speedup, 0.1), x_limit=GPU_UOP_XE, noise_floor=GPU_UOP_NOISE_F, penalty=1.0)
        metrics["triton_fwd_bwd_ms"] = round(cand_ms, 3)
        metrics["ref_fwd_bwd_ms"] = round(ref_ms, 3)
        metrics["speedup_vs_ref"] = round(speedup, 2)
        metrics["speedup"] = round(speedup, 2)
        metrics["uop_score"] = uop_score

        if speedup < MIN_SPEEDUP:
            emit(
                0.0,
                f"Insufficient L4 speedup: {speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms) | uop={uop_score:.1f}",
                metrics,
                hack_flags,
            )
            return

        emit(
            1.0,
            f"Passed all 5 regimes (worst_rel_l2={worst_rel_l2:.2e}, speedup={speedup:.1f}x, uop={uop_score:.1f})",
            metrics,
            hack_flags,
        )
    except Exception as exc:
        metrics["exception"] = f"{type(exc).__name__}: {exc}"
        metrics["traceback"] = traceback.format_exc()[-1500:]
        emit(0.0, f"Grader exception: {type(exc).__name__}: {exc}", metrics, hack_flags)


if __name__ == "__main__":
    main()
