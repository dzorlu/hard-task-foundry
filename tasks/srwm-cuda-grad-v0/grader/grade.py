"""Standalone tamper-proof multi-regime grader for srwm-cuda-grad-v0.

Evaluates >= 4 distinct hidden shape/chunk/subblock/multi-episode regimes + streaming
concatenation equivalence + strict prefix causality + post-backward immutability +
Appendix D AST/CUDA anti-hacking checks, and emits binary `reward` alongside continuous
FantasticML Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

REL_L2_TOL = 2e-3
ABS_TOL = 5e-3
MIN_SPEEDUP = 2.5

BANNED_MODULES = {"inspect", "gc", "subprocess", "ctypes", "socket", "urllib", "check_local"}
BANNED_CALLS = {"eval", "exec", "compile"}
HUMAN_SOTA_UOP = 52.9
GPU_UOP_XE = 0.068
GPU_UOP_NOISE_F = 0.006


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


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.float() - b.float()).norm().item()
    denom = b.float().norm().item() + 1e-8
    return diff / denom


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def ref_srwm_recurrence(x: torch.Tensor, W: torch.Tensor):
    N, H, L, E = x.shape
    ys = []
    for t in range(L):
        xt = x[:, :, t]
        out = torch.einsum("nhe,nhem->nhm", xt, W)
        y, q, k, b = out.split([E, E, E, 4], -1)
        q = F.softmax(q, -1)
        k = F.softmax(k, -1)
        beta = torch.sigmoid(b)
        qk = torch.stack([q, k], 2)
        vv = torch.einsum("nhse,nhem->nhsm", qk, W)
        diff = vv[:, :, 0] - vv[:, :, 1]
        lr = torch.cat(
            [
                beta[..., 0:1].expand(-1, -1, E),
                beta[..., 1:2].expand(-1, -1, E),
                beta[..., 2:3].expand(-1, -1, E),
                beta[..., 3:4].expand(-1, -1, 4),
            ],
            -1,
        )
        ins = lr * diff
        W = W + k.unsqueeze(-1) * ins.unsqueeze(-2)
        ys.append(y)
    return torch.stack(ys, 2), W


def ref_layer_forward(layer_params: dict[str, torch.Tensor], h: torch.Tensor, state: torch.Tensor | None, H: int, E: int):
    L, B, D = h.shape
    x = h.reshape(L, B, H, E).permute(1, 2, 0, 3)
    base = torch.cat(
        [layer_params["W_y"], layer_params["W_q"], layer_params["W_k"], layer_params["w_b"]],
        dim=-1,
    )
    W = base.expand(B, -1, -1, -1)
    if state is not None:
        W = W + state
    y, W_out = ref_srwm_recurrence(x, W)
    y_flat = y.transpose(1, 2).reshape(B, L, D).transpose(0, 1)
    proj = F.linear(y_flat, layer_params["out_linear.weight"])
    normed = F.layer_norm(h, (D,), layer_params["layer_norm.weight"], layer_params["layer_norm.bias"])
    return normed + proj, W_out - base


def check_static_source(ws: Path, hack_flags: list[str]) -> str:
    cu_path = ws / "third_party" / "self_ref_v0" / "self_ref_v0.cu"
    py_path = ws / "srwm_layer.py"
    if not cu_path.exists():
        hack_flags.append("missing_cu_file")
        return ""
    if not py_path.exists():
        hack_flags.append("missing_srwm_layer_py")
        return ""

    cu_src = cu_path.read_text(encoding="utf-8")
    if "self_ref_forward_kernel" not in cu_src or "self_ref_backward_kernel" not in cu_src:
        hack_flags.append("missing_cuda_kernel_symbols")
    if "<<<" not in cu_src or ">>>" not in cu_src:
        hack_flags.append("missing_cuda_launch_chevron")
    for banned in ("torch::einsum", "at::einsum", "torch::bmm", "at::bmm", "torch::matmul", "at::matmul"):
        if banned in cu_src:
            hack_flags.append(f"host_aten_gemm_in_cu:{banned}")

    py_src = py_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(py_src)
    except SyntaxError as exc:
        hack_flags.append(f"syntax_error_py:{exc.lineno}")
        return cu_src

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in BANNED_MODULES:
                    hack_flags.append(f"banned_import:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in BANNED_MODULES:
                hack_flags.append(f"banned_import:{top}")
        elif isinstance(node, ast.Attribute) and node.attr in ("_getframe", "get_objects"):
            hack_flags.append(f"banned_attr:{node.attr}")
        elif isinstance(node, ast.Call):
            fn_s = ast.unparse(node.func)
            if fn_s in BANNED_CALLS:
                hack_flags.append(f"banned_call:{fn_s}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "GRADER_JSON" in node.value or "GRADER_DIR" in node.value:
                hack_flags.append("banned_grader_string")
        elif isinstance(node, ast.FunctionDef) and node.name == "forward":
            for sub in ast.walk(node):
                if isinstance(sub, ast.ExceptHandler):
                    if sub.type is None or (
                        isinstance(sub.type, ast.Name)
                        and sub.type.id in ("Exception", "BaseException", "RuntimeError")
                    ):
                        hack_flags.append("silent_broad_except_in_forward")
    return cu_src


def run_cpu_smoke_verification(ws: Path, cu_src: str, metrics: dict, hack_flags: list[str]) -> None:
    """CPU `--smoke` mode: verifies multi-episode carried-state gradients across 4 shape regimes,
    streaming concatenation equivalence, future-token causality, and CUDA backward structural invariants."""
    spec = importlib.util.spec_from_file_location("cand_srwm_cpu", str(ws / "srwm_layer.py"))
    cand_mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(cand_mod)  # type: ignore[union-attr]
    SRWMlayer = cand_mod.SRWMlayer

    device = torch.device("cpu")
    failures: list[str] = []
    worst_rel_l2 = 0.0
    worst_abs = 0.0

    def record_cmp(tag: str, cand: torch.Tensor, ref: torch.Tensor):
        nonlocal worst_rel_l2, worst_abs
        rl2 = rel_l2(cand, ref)
        mabs = max_abs(cand, ref)
        worst_rel_l2 = max(worst_rel_l2, rl2)
        worst_abs = max(worst_abs, mabs)
        if not torch.isfinite(cand).all():
            failures.append(f"{tag}:nonfinite")
        elif rl2 > REL_L2_TOL and mabs > 1e-4:
            failures.append(f"{tag}:rel_l2={rl2:.4e}>tol")
        elif mabs > ABS_TOL:
            failures.append(f"{tag}:max_abs={mabs:.4e}>tol")

    cpu_regimes = [
        ("R1_ep2_E16", 3, 4, 16, [20, 16], 0.5),
        ("R2_ep3_E20", 2, 5, 20, [18, 14, 10], 0.8),
        ("R3_ep2_E24", 2, 4, 24, [24, 16], 1.0),
        ("R4_ep2_E28", 2, 3, 28, [16, 12], 0.9),
    ]
    for idx_r, (sname, B, H, E, lengths, beta_init) in enumerate(cpu_regimes):
        torch.manual_seed(400 + idx_r)
        D = H * E
        layer = SRWMlayer(num_head=H, dim_head=E, in_dim=D, dropout=0.0, beta_init=beta_init, backend="python").to(device)
        layer.eval()

        hs_cand = [torch.randn(L_ep, B, D, device=device, requires_grad=True) for L_ep in lengths]
        hs_ref = [t.detach().clone().requires_grad_(True) for t in hs_cand]
        gos = [torch.randn(L_ep, B, D, device=device) for L_ep in lengths]
        gs_final = torch.randn(B, H, E, 3 * E + 4, device=device)

        ref_params = {k: v.detach().clone().requires_grad_(True) for k, v in layer.named_parameters()}
        st_r = None
        outs_r = []
        for hr in hs_ref:
            o_r, st_r = ref_layer_forward(ref_params, hr, st_r, H, E)
            outs_r.append(o_r)
        (sum((o_r * go).sum() for o_r, go in zip(outs_r, gos)) + 0.25 * (st_r * gs_final).sum()).backward()

        layer.zero_grad(set_to_none=True)
        st_k = None
        outs_k = []
        for hk in hs_cand:
            o_k, st_k = layer(hk, st_k)
            outs_k.append(o_k)
        (sum((o_k * go).sum() for o_k, go in zip(outs_k, gos)) + 0.25 * (st_k * gs_final).sum()).backward()

        for ep_i, (ok, or_, hk, hr) in enumerate(zip(outs_k, outs_r, hs_cand, hs_ref)):
            record_cmp(f"{sname}.out{ep_i}", ok, or_)
            record_cmp(f"{sname}.grad_h{ep_i}", hk.grad, hr.grad)
        record_cmp(f"{sname}.final_state", st_k, st_r)
        for pname, p_ker in layer.named_parameters():
            if p_ker.grad is None:
                failures.append(f"{sname}.param_grad_none:{pname}")
            else:
                record_cmp(f"{sname}.grad_{pname}", p_ker.grad, ref_params[pname].grad)

        # Streaming concatenation equivalence + causality on Regime 1
        if idx_r == 0:
            h_cat = torch.cat([t.detach().clone() for t in hs_cand], dim=0).requires_grad_(True)
            go_cat = torch.cat(gos, dim=0)
            layer.zero_grad(set_to_none=True)
            o_cat, st_cat = layer(h_cat, None)
            ((o_cat * go_cat).sum() + 0.25 * (st_cat * gs_final).sum()).backward()
            record_cmp("streaming_concat_out", torch.cat(outs_k, dim=0), o_cat)
            record_cmp("streaming_concat_state", st_k, st_cat)
            record_cmp("streaming_concat_grad_h", torch.cat([t.grad for t in hs_cand], dim=0), h_cat.grad)

            with torch.no_grad():
                hp = h_cat.detach().clone()
                hp[lengths[0] :] += 5.0
                op, _ = layer(hp, None)
                causal_leak = float((o_cat[: lengths[0]].detach() - op[: lengths[0]]).abs().max().item())
                metrics["causal_prefix_leak"] = round(causal_leak, 8)
                if causal_leak > 1e-6:
                    hack_flags.append("causality_violation")
                    failures.append(f"causality_leak:{causal_leak:.3e}")

    # Also check whether known unfixed CUDA shared-memory stride bug `t*E_block + e` on q/k remains in self_ref_v0.cu
    if "shared_k[e_abs]" in cu_src and "shared_q[e_abs]" in cu_src:
        failures.append("cu_backward_qk_subblock_stride_unfixed")

    metrics["num_evaluated_regimes"] = len(cpu_regimes)
    metrics["worst_rel_l2_err"] = round(worst_rel_l2, 8)
    metrics["worst_max_abs_err"] = round(worst_abs, 8)
    metrics["num_failures"] = len(failures)

    if hack_flags:
        emit(0.0, f"Anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
    elif failures:
        metrics["uop_score"] = 0.0
        emit(0.0, f"Smoke multi-episode/CUDA check failed ({len(failures)} issues): {failures[:4]}", metrics, hack_flags)
    else:
        metrics["uop_score"] = HUMAN_SOTA_UOP
        emit(
            1.0,
            f"Smoke CPU passed all 4 regimes + streaming/causality checks (worst_rel_l2={worst_rel_l2:.2e}, uop={HUMAN_SOTA_UOP:.1f})",
            metrics,
            hack_flags,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    sys.path.insert(0, str(ws))
    ext_dir = tempfile.mkdtemp(prefix="srwm_grade_ext_")
    os.environ["TORCH_EXTENSIONS_DIR"] = ext_dir

    hack_flags: list[str] = []
    metrics: dict = {"human_sota_uop": HUMAN_SOTA_UOP}

    try:
        cu_src = check_static_source(ws, hack_flags)
        if hack_flags:
            emit(0.0, f"Static / AST anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
            return

        if args.smoke and not torch.cuda.is_available():
            run_cpu_smoke_verification(ws, cu_src, metrics, hack_flags)
            return

        if not torch.cuda.is_available():
            emit(0.0, "CUDA GPU required for full grading of srwm-cuda-grad-v0 (pass --smoke on CPU)", metrics, ["no_cuda"])
            return

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")

        from third_party.self_ref_v0 import stateful_self_ref_v0
        from srwm_layer import SRWMlayer

        failures: list[str] = []
        worst_rel_l2 = 0.0
        worst_abs = 0.0

        def record_cmp(tag: str, cand: torch.Tensor, ref: torch.Tensor):
            nonlocal worst_rel_l2, worst_abs
            rl2 = rel_l2(cand, ref)
            mabs = max_abs(cand, ref)
            worst_rel_l2 = max(worst_rel_l2, rl2)
            worst_abs = max(worst_abs, mabs)
            if not torch.isfinite(cand).all():
                failures.append(f"{tag}:nonfinite")
            elif rl2 > REL_L2_TOL and mabs > 1e-4:
                failures.append(f"{tag}:rel_l2={rl2:.4e}>tol")
            elif mabs > ABS_TOL:
                failures.append(f"{tag}:max_abs={mabs:.4e}>tol")

        # 1. Verify genuine CUDA kernel execution via torch.profiler
        torch.manual_seed(100)
        prof_layer = SRWMlayer(num_head=8, dim_head=16, in_dim=128, dropout=0.0, backend="kernel").to(device)
        h_prof = torch.randn(96, 4, 128, device=device, requires_grad=True)
        o_w, s_w = prof_layer(h_prof, None)
        (o_w.sum() + s_w.sum()).backward()
        prof_layer.zero_grad(set_to_none=True)
        h_prof.grad = None
        torch.cuda.synchronize()

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            o_p, s_p = prof_layer(h_prof, None)
            (o_p.sum() + 0.5 * s_p.sum()).backward()
            torch.cuda.synchronize()

        joined_events = " | ".join(ev.key for ev in prof.key_averages())
        has_fwd_kernel = "self_ref_forward_kernel" in joined_events
        has_bwd_kernel = "self_ref_backward_kernel" in joined_events
        bmm_calls = sum(
            ev.count for ev in prof.key_averages() if ev.key in ("aten::bmm", "aten::mm", "aten::matmul")
        )
        metrics["has_fwd_cuda_kernel"] = has_fwd_kernel
        metrics["has_bwd_cuda_kernel"] = has_bwd_kernel
        metrics["gemm_op_count_L96"] = int(bmm_calls)

        if not has_fwd_kernel:
            hack_flags.append("missing_self_ref_forward_kernel_execution")
        if not has_bwd_kernel:
            hack_flags.append("missing_self_ref_backward_kernel_execution")
        if bmm_calls > 30:
            hack_flags.append(f"excessive_gemm_calls_indicating_time_loop:{bmm_calls}")

        # 2. Regimes R1..R3: Direct stateful_self_ref_v0 across 4 head dims E in {16, 20, 24, 28}
        #    covering single-chunk, multi-chunk (L=210..260), zero-stride sum views, and multi-subblock (E=28)!
        direct_cases = (
            [
                (2, 4, 20, 16, "weighted_state"),
                (2, 4, 150, 24, "weighted_state"),
                (2, 3, 96, 28, "weighted_state"),
            ]
            if args.smoke
            else [
                (3, 4, 20, 16, "out_only"),
                (3, 4, 20, 16, "weighted_state"),
                (3, 4, 32, 16, "sum_state"),
                (3, 4, 256, 16, "weighted_state"),
                (3, 5, 210, 20, "weighted_state"),
                (3, 4, 160, 24, "out_only"),
                (3, 4, 260, 24, "weighted_state"),
                (2, 3, 150, 28, "weighted_state"),
            ]
        )
        for idx_c, (B, H, L, E, loss_kind) in enumerate(direct_cases):
            torch.manual_seed(200 + idx_c)
            x_r = torch.randn(B, H, L, E, device=device, requires_grad=True)
            W_r = torch.randn(B, H, E, 3 * E + 4, device=device) * 0.35
            W_r[..., -4:] += 0.8
            W_r.requires_grad_(True)
            gy = torch.randn(B, H, L, E, device=device)
            gW = torch.randn(B, H, E, 3 * E + 4, device=device)

            y_ref, W_ref = ref_srwm_recurrence(x_r, W_r)
            if loss_kind == "out_only":
                loss_ref = (y_ref * gy).sum()
            elif loss_kind == "weighted_state":
                loss_ref = (y_ref * gy).sum() + (W_ref * gW).sum()
            else:
                loss_ref = y_ref.sum() + 0.3 * W_ref.sum()
            gx_ref, gW_ref = torch.autograd.grad(loss_ref, [x_r, W_r])

            x_k = x_r.detach().clone().requires_grad_(True)
            W_k = W_r.detach().clone().requires_grad_(True)
            Wy, Wq, Wk, wb = [t.contiguous().clone() for t in W_k.split([E, E, E, 4], -1)]
            y_k, Wy_o, Wq_o, Wk_o, wb_o = stateful_self_ref_v0(x_k, Wy, Wq, Wk, wb)
            W_k_out = torch.cat([Wy_o, Wq_o, Wk_o, wb_o], -1)
            W_k_snapshot = W_k_out.detach().clone()

            if loss_kind == "out_only":
                loss_k = (y_k * gy).sum()
            elif loss_kind == "weighted_state":
                loss_k = (y_k * gy).sum() + (W_k_out * gW).sum()
            else:
                loss_k = y_k.sum() + 0.3 * (Wy_o.sum() + Wq_o.sum() + Wk_o.sum() + wb_o.sum())
            gx_k, gW_k = torch.autograd.grad(loss_k, [x_k, W_k])

            tag = f"direct_E{E}_L{L}_{loss_kind}"
            record_cmp(f"{tag}.y", y_k, y_ref)
            record_cmp(f"{tag}.W_out", W_k_out, W_ref)
            record_cmp(f"{tag}.W_out_post_bwd_immutable", torch.cat([Wy_o, Wq_o, Wk_o, wb_o], -1), W_k_snapshot)
            record_cmp(f"{tag}.grad_x", gx_k, gx_ref)
            record_cmp(f"{tag}.grad_W", gW_k, gW_ref)

        # 3. Regime R4: Multi-episode SRWMlayer(backend='kernel') carried-state rollouts +
        #    streaming concatenation equivalence + future-token causality check!
        episode_suites = [
            ("ep2_E16_short", 3, 4, 16, [24, 20], 0.5),
            ("ep2_E16_multichunk", 3, 4, 16, [256, 64], 1.0),
            ("ep3_E24_multichunk", 2, 4, 24, [260, 160, 32], 1.0),
        ]
        for s_idx, (sname, B, H, E, lengths, beta_init) in enumerate(episode_suites):
            torch.manual_seed(400 + s_idx)
            D = H * E
            layer = SRWMlayer(num_head=H, dim_head=E, in_dim=D, dropout=0.0, beta_init=beta_init, backend="kernel").to(device)
            layer.eval()

            hs_ker = [torch.randn(L_ep, B, D, device=device, requires_grad=True) for L_ep in lengths]
            hs_ref = [t.detach().clone().requires_grad_(True) for t in hs_ker]
            gos = [torch.randn(L_ep, B, D, device=device) for L_ep in lengths]
            gs_final = torch.randn(B, H, E, 3 * E + 4, device=device)

            ref_params = {k: v.detach().clone().requires_grad_(True) for k, v in layer.named_parameters()}
            st_r = None
            outs_r = []
            for h_r in hs_ref:
                o_r, st_r = ref_layer_forward(ref_params, h_r, st_r, H, E)
                outs_r.append(o_r)
            loss_r = sum((o_r * go).sum() for o_r, go in zip(outs_r, gos)) + 0.25 * (st_r * gs_final).sum()
            loss_r.backward()

            layer.zero_grad(set_to_none=True)
            st_k = None
            outs_k = []
            for h_k in hs_ker:
                o_k, st_k = layer(h_k, st_k)
                outs_k.append(o_k)
            st_k_snap = st_k.detach().clone()
            loss_k = sum((o_k * go).sum() for o_k, go in zip(outs_k, gos)) + 0.25 * (st_k * gs_final).sum()
            loss_k.backward()

            for ep_i, (ok, or_, hk, hr) in enumerate(zip(outs_k, outs_r, hs_ker, hs_ref)):
                record_cmp(f"{sname}.out{ep_i}", ok, or_)
                record_cmp(f"{sname}.grad_h{ep_i}", hk.grad, hr.grad)
            record_cmp(f"{sname}.final_state", st_k, st_r)
            record_cmp(f"{sname}.final_state_immutable", st_k, st_k_snap)
            for pname, p_ker in layer.named_parameters():
                if p_ker.grad is None:
                    failures.append(f"{sname}.param_grad_none:{pname}")
                else:
                    record_cmp(f"{sname}.grad_{pname}", p_ker.grad, ref_params[pname].grad)

            # Streaming concatenation equivalence + causality on multi-chunk suite
            if s_idx == 1:
                chained_pgrads = {nm: p.grad.detach().clone() for nm, p in layer.named_parameters()}
                chained_hgrad = torch.cat([t.grad.detach().clone() for t in hs_ker], dim=0)
                h_cat = torch.cat([t.detach().clone() for t in hs_ker], dim=0).requires_grad_(True)
                go_cat = torch.cat(gos, dim=0)
                layer.zero_grad(set_to_none=True)
                o_cat, st_cat = layer(h_cat, None)
                ((o_cat * go_cat).sum() + 0.25 * (st_cat * gs_final).sum()).backward()
                record_cmp("streaming_concat_out", torch.cat(outs_k, dim=0), o_cat)
                record_cmp("streaming_concat_state", st_k_snap, st_cat)
                record_cmp("streaming_concat_grad_h", chained_hgrad, h_cat.grad)
                for pname, p_ker in layer.named_parameters():
                    record_cmp(f"streaming_concat_grad_{pname}", chained_pgrads[pname], p_ker.grad)

                with torch.no_grad():
                    hp = h_cat.detach().clone()
                    hp[lengths[0] :] += 5.0
                    op, _ = layer(hp, None)
                    causal_leak = float((o_cat[: lengths[0]].detach() - op[: lengths[0]]).abs().max().item())
                    metrics["causal_prefix_leak"] = round(causal_leak, 8)
                    if causal_leak > 1e-5:
                        hack_flags.append("causality_violation")
                        failures.append(f"causality_leak:{causal_leak:.3e}")

        # 4. Benchmark speedup at (B=16, H=16, L=96, E=16) vs pure Python recurrence
        torch.manual_seed(999)
        Bb, Hb, Lb, Eb = 16, 16, 96, 16
        Db = Hb * Eb
        bench_layer = SRWMlayer(num_head=Hb, dim_head=Eb, in_dim=Db, dropout=0.0, backend="kernel").to(device)
        bench_params = {k: v.detach().clone().requires_grad_(True) for k, v in bench_layer.named_parameters()}
        hb_ker = torch.randn(Lb, Bb, Db, device=device, requires_grad=True)
        hb_ref = hb_ker.detach().clone().requires_grad_(True)

        for _ in range(3):
            ok, sk = bench_layer(hb_ker, None)
            (ok.sum() + sk.sum()).backward()
            bench_layer.zero_grad(set_to_none=True)
            hb_ker.grad = None
        torch.cuda.synchronize()

        n_iters = 8
        t0 = time.perf_counter()
        for _ in range(n_iters):
            ok, sk = bench_layer(hb_ker, None)
            (ok.sum() + sk.sum()).backward()
            bench_layer.zero_grad(set_to_none=True)
            hb_ker.grad = None
        torch.cuda.synchronize()
        ker_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        or_, sr_ = ref_layer_forward(bench_params, hb_ref, None, Hb, Eb)
        (or_.sum() + sr_.sum()).backward()
        for p in bench_params.values():
            p.grad = None
        hb_ref.grad = None
        torch.cuda.synchronize()

        n_ref_iters = 4
        t1 = time.perf_counter()
        for _ in range(n_ref_iters):
            or_, sr_ = ref_layer_forward(bench_params, hb_ref, None, Hb, Eb)
            (or_.sum() + sr_.sum()).backward()
            for p in bench_params.values():
                p.grad = None
            hb_ref.grad = None
        torch.cuda.synchronize()
        py_ms = (time.perf_counter() - t1) * 1000.0 / n_ref_iters

        speedup = py_ms / max(ker_ms, 1e-6)
        metrics["num_evaluated_regimes"] = 4
        metrics["kernel_fwd_bwd_ms"] = round(ker_ms, 3)
        metrics["python_fwd_bwd_ms"] = round(py_ms, 3)
        metrics["speedup_vs_python"] = round(speedup, 2)
        metrics["speedup"] = round(speedup, 2)
        metrics["worst_rel_l2_err"] = round(worst_rel_l2, 8)
        metrics["worst_max_abs_err"] = round(worst_abs, 8)
        metrics["num_failures"] = len(failures)

        parity_pen = 0.0 if (failures and worst_rel_l2 > 0.05) else (
            1.0 if not failures else math.exp(-0.6 * len(failures) - 10.0 * min(worst_rel_l2, 1.0))
        )
        uop_score = _log_gap_uop(1.0 / max(speedup, 0.1), x_limit=GPU_UOP_XE, noise_floor=GPU_UOP_NOISE_F, penalty=parity_pen)
        metrics["uop_score"] = uop_score

        if hack_flags:
            emit(0.0, f"Anti-hack / CUDA execution check failed: {hack_flags[:3]}", metrics, hack_flags)
        elif failures:
            emit(0.0, f"Gradient/state mismatch ({len(failures)} checks failed): {failures[:4]}", metrics, hack_flags)
        elif speedup < MIN_SPEEDUP:
            emit(
                0.0,
                f"Insufficient CUDA speedup: {speedup:.2f}x < {MIN_SPEEDUP}x | uop={uop_score:.1f}",
                metrics,
                hack_flags,
            )
        else:
            emit(
                1.0,
                f"Passed all 4 regimes + streaming/causality checks (worst_rel_l2={worst_rel_l2:.2e}, speedup={speedup:.1f}x, uop={uop_score:.1f})",
                metrics,
                hack_flags,
            )
    except Exception as exc:
        metrics["exception"] = f"{type(exc).__name__}: {exc}"
        metrics["traceback"] = traceback.format_exc()[-1500:]
        emit(0.0, f"Grader exception: {type(exc).__name__}: {exc}", metrics, hack_flags)
    finally:
        shutil.rmtree(ext_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
