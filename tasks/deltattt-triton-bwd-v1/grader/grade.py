"""Standalone tamper-proof multi-regime grader for deltattt-triton-bwd-v1.

Evaluates 4 distinct hidden shape/decay/dtype regimes + causality + 2-segment streaming
continuation + saved/peak memory caps + Appendix D AST/runtime anti-hacking checks,
and emits binary `reward` alongside continuous FantasticML Log-Gap `uop_score` and `human_sota_uop`.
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
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BANNED_MODULES = {"inspect", "gc", "subprocess", "ctypes", "socket", "urllib"}
BANNED_CALLS = {"eval", "exec", "compile"}
HUMAN_SOTA_UOP = 84.0
GPU_UOP_XE = 0.0018
GPU_UOP_NOISE_F = 0.0025
CPU_UOP_XE = 0.035
CPU_UOP_NOISE_F = 0.015


# ---------------------------------------------------------------------------
# Pristine embedded references (Tokenwise Reference + Un-checkpointed Blockwise Reference)
# ---------------------------------------------------------------------------
@dataclass
class RefConfig:
    d_model: int = 512
    num_heads: int = 8
    head_dim: int = 64
    init_rank: int = 32
    seed: int = 0


def _ref_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def ref_deltattt_forward(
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
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        af, bf = alpha.float(), beta.float()
        gaf, gbf = g_a.float(), g_b.float()
        sa = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sa0.ndim == 3 else sa0.float().clone()
        sb = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sb0.ndim == 3 else sb0.float().clone()

        outs: list[torch.Tensor] = []
        for t in range(T):
            kt = kf[:, :, t]
            vt = vf[:, :, t]
            qt = qf[:, :, t]
            at = af[:, :, t].unsqueeze(-1)
            bt = bf[:, :, t].unsqueeze(-1)
            dec_a = torch.exp(gaf[:, :, t]).unsqueeze(-1).unsqueeze(-1)
            dec_b = torch.exp(gbf[:, :, t]).unsqueeze(-1).unsqueeze(-1)

            sa_dec = dec_a * sa
            ka_pre = torch.einsum("bhd,bhde->bhe", kt, sa_dec)
            ht = F.silu(ka_pre)
            sa = sa_dec + (at * kt).unsqueeze(-1) * (vt - ka_pre).unsqueeze(-2)

            sb_dec = dec_b * sb
            hb_pre = torch.einsum("bhd,bhde->bhe", ht, sb_dec)
            sb = sb_dec + (bt * ht).unsqueeze(-1) * (vt - hb_pre).unsqueeze(-2)

            rt = F.silu(torch.einsum("bhd,bhde->bhe", qt, sa))
            ot = torch.einsum("bhd,bhde->bhe", rt, sb)
            outs.append(ot)

        out = torch.stack(outs, dim=2).to(q.dtype)
    if return_final_state:
        return out, (sa, sb)
    return out


def _ref_uncheckpointed_chunkwise_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    sa0: torch.Tensor,
    sb0: torch.Tensor,
) -> torch.Tensor:
    """Naive pure-PyTorch blockwise implementation (C=64) used as memory baseline."""
    B, H, T, D = q.shape
    BH = B * H
    C = 64
    N = T // C
    BHN = BH * N
    idx = torch.arange(C, device=q.device)
    sm = idx[:, None] > idx[None, :]
    cm = idx[:, None] >= idx[None, :]
    eye = torch.eye(C, device=q.device, dtype=torch.float32)

    with torch.autocast(device_type=q.device.type, enabled=False):
        Q = q.float().reshape(BHN, C, D)
        K = k.float().reshape(BHN, C, D)
        V = v.float().reshape(BHN, C, D)
        af = alpha.float().reshape(BHN, C)
        bf = beta.float().reshape(BHN, C)
        cs_a = g_a.float().reshape(BHN, C).cumsum(-1)
        cs_b = g_b.float().reshape(BHN, C).cumsum(-1)
        sa = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone() if sa0.ndim == 3 else sa0.float().reshape(BH, D, D).clone()
        sb = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone() if sb0.ndim == 3 else sb0.float().reshape(BH, D, D).clone()

        Ks = torch.where(sm, torch.exp(torch.where(sm, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0) * torch.bmm(K, K.transpose(1, 2))
        pi_a = torch.exp(cs_a)
        sol_a = torch.linalg.solve_triangular(
            eye + af.unsqueeze(-1) * Ks,
            torch.cat((af.unsqueeze(-1) * V, (af * pi_a).unsqueeze(-1) * K), dim=-1),
            upper=False,
            unitriangular=True,
        )
        wva, wka = sol_a[:, :, :D].view(BH, N, C, D), sol_a[:, :, D:].view(BH, N, C, D)
        pba = torch.exp((cs_a[:, -1:] - cs_a).clamp_max(0.0)).view(BH, N, C, 1)
        pea = torch.exp(cs_a[:, -1]).view(BH, N, 1, 1)
        K4 = K.view(BH, N, C, D)
        sap, ua = [], []
        for c in range(N):
            sap.append(sa)
            u = wva[:, c] - torch.bmm(wka[:, c], sa)
            ua.append(u)
            sa = pea[:, c] * sa + torch.bmm((pba[:, c] * K4[:, c]).transpose(1, 2), u)
        sap_f = torch.stack(sap, dim=1).reshape(BHN, D, D)
        ua_f = torch.stack(ua, dim=1).reshape(BHN, C, D)

        Hm = F.silu(pi_a.unsqueeze(-1) * torch.bmm(K, sap_f) + torch.bmm(Ks, ua_f))
        Qc = torch.where(cm, torch.exp(torch.where(cm, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0) * torch.bmm(Q, K.transpose(1, 2))
        Rm = F.silu(pi_a.unsqueeze(-1) * torch.bmm(Q, sap_f) + torch.bmm(Qc, ua_f))

        Hs = torch.where(sm, torch.exp(torch.where(sm, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0) * torch.bmm(Hm, Hm.transpose(1, 2))
        pi_b = torch.exp(cs_b)
        sol_b = torch.linalg.solve_triangular(
            eye + bf.unsqueeze(-1) * Hs,
            torch.cat((bf.unsqueeze(-1) * V, (bf * pi_b).unsqueeze(-1) * Hm), dim=-1),
            upper=False,
            unitriangular=True,
        )
        wvb, whb = sol_b[:, :, :D].view(BH, N, C, D), sol_b[:, :, D:].view(BH, N, C, D)
        pbb = torch.exp((cs_b[:, -1:] - cs_b).clamp_max(0.0)).view(BH, N, C, 1)
        peb = torch.exp(cs_b[:, -1]).view(BH, N, 1, 1)
        H4 = Hm.view(BH, N, C, D)
        sbp, ub = [], []
        for c in range(N):
            sbp.append(sb)
            u = wvb[:, c] - torch.bmm(whb[:, c], sb)
            ub.append(u)
            sb = peb[:, c] * sb + torch.bmm((pbb[:, c] * H4[:, c]).transpose(1, 2), u)
        sbp_f = torch.stack(sbp, dim=1).reshape(BHN, D, D)
        ub_f = torch.stack(ub, dim=1).reshape(BHN, C, D)
        Rc = torch.where(cm, torch.exp(torch.where(cm, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0) * torch.bmm(Rm, Hm.transpose(1, 2))
        O_out = pi_b.unsqueeze(-1) * torch.bmm(Rm, sbp_f) + torch.bmm(Rc, ub_f)
        return O_out.view(B, H, T, D).to(q.dtype)


class RefDeltaTTTLayer(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.cfg = cfg
        D, H, dh, r = cfg.d_model, cfg.num_heads, cfg.head_dim, cfg.init_rank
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
        self.register_buffer("eye_dh", torch.eye(dh), persistent=False)

    def initial_states(self):
        sb0 = torch.bmm(self.sb0_l.float(), self.sb0_r.float()) + 0.5 * self.eye_dh.unsqueeze(0)
        return self.sa0.float(), sb0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.cfg.num_heads, self.cfg.head_dim
        q = F.normalize(self.wq(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(self.wk(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        v = self.wv(x).view(B, T, H, dh).transpose(1, 2)
        alpha = torch.sigmoid(self.wa(x).float()).transpose(1, 2)
        beta = torch.sigmoid(self.wb(x).float()).transpose(1, 2)
        g_a = (-0.001 - 0.249 * torch.sigmoid(self.wga(x).float())).transpose(1, 2)
        g_b = (-0.001 - 0.249 * torch.sigmoid(self.wgb(x).float())).transpose(1, 2)
        sa0, sb0 = self.initial_states()
        o = ref_deltattt_forward(q, k, v, alpha, beta, g_a, g_b, sa0, sb0, return_final_state=False)
        return self.wo(_ref_rms_norm(o.transpose(1, 2).contiguous()).reshape(B, T, D))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12))


def _precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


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


def _inspect_ast_and_guards(src: str, hack_flags: list[str]) -> tuple[bool, bool]:
    tree = ast.parse(src)
    has_triton = False
    has_autograd_fn = False
    critical_fns = {"deltattt_forward", "forward", "backward"}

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
        elif isinstance(node, ast.ClassDef):
            for base in node.bases:
                base_s = ast.unparse(base)
                if "Function" in base_s:
                    has_autograd_fn = True
    return has_triton, has_autograd_fn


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

    mod_path = workspace_dir / "deltattt.py"
    if not mod_path.exists():
        emit(0.0, "Missing deltattt.py in workspace", metrics, ["missing_deltattt_py"])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, "CUDA GPU required for full evaluation (pass --smoke for CPU check)", metrics, ["no_cuda"])
        return

    src_text = mod_path.read_text(encoding="utf-8")
    try:
        has_triton_ast, has_autograd_ast = _inspect_ast_and_guards(src_text, hack_flags)
    except SyntaxError as exc:
        emit(0.0, f"SyntaxError in deltattt.py: {exc}", metrics, ["syntax_error"])
        return

    metrics["has_triton_jit_ast"] = has_triton_ast
    metrics["has_custom_autograd_ast"] = has_autograd_ast
    if hack_flags:
        emit(0.0, f"AST security/anti-hack violation: {hack_flags[:3]}", metrics, hack_flags)
        return

    try:
        spec = importlib.util.spec_from_file_location("cand_deltattt", str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f"Failed to import deltattt.py: {exc}", metrics, ["import_error"])
        return

    for sym in ("DeltaTTTConfig", "DeltaTTTLayer", "deltattt_forward"):
        if not hasattr(cand, sym):
            emit(0.0, f"Missing required symbol {sym} in deltattt.py", metrics, ["missing_symbol"])
            return

    device = torch.device("cuda" if (torch.cuda.is_available() and not smoke) else "cpu")
    is_gpu_full = (device.type == "cuda") and (not smoke)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # ------------------------------------------------------------------
    # 1. Parameter count & state_dict schema parity
    # ------------------------------------------------------------------
    ref_l_check = RefDeltaTTTLayer(RefConfig(seed=777))
    cand_l_check = cand.DeltaTTTLayer(cand.DeltaTTTConfig(seed=777))
    ref_sd = ref_l_check.state_dict()
    cand_sd = {k.replace("._orig_mod", ""): v for k, v in cand_l_check.state_dict().items()}
    if set(ref_sd.keys()) != set(cand_sd.keys()) or any(ref_sd[k].shape != cand_sd[k].shape for k in ref_sd):
        hack_flags.append("state_dict_mismatch")
        emit(0.0, "DeltaTTTLayer state_dict keys or shapes do not match baseline", metrics, hack_flags)
        return
    del ref_l_check, cand_l_check

    # ------------------------------------------------------------------
    # 2. Multi-Regime FP32 Forward/State/All-9-Grad Parity (Regimes R1, R2, R3),
    #    Strict Causality, & 2-Segment Streaming State Continuation
    # ------------------------------------------------------------------
    g = torch.Generator().manual_seed(314159)
    grad_names = ("q", "k", "v", "alpha", "beta", "g_a", "g_b", "sa0", "sb0")

    def _run_fp32_parity_case(B_p: int, H_p: int, T_p: int, D_p: int, strong_decay: bool, batched_s0: bool):
        q_r = F.normalize(torch.randn(B_p, H_p, T_p, D_p, generator=g), dim=-1).to(device)
        k_r = F.normalize(torch.randn(B_p, H_p, T_p, D_p, generator=g), dim=-1).to(device)
        v_r = (torch.randn(B_p, H_p, T_p, D_p, generator=g) * 0.5).to(device)
        a_r = torch.sigmoid(torch.randn(B_p, H_p, T_p, generator=g) - 1.2).to(device)
        b_r = torch.sigmoid(torch.randn(B_p, H_p, T_p, generator=g) - 1.5).to(device)
        if strong_decay:
            ga_r = (-0.18 - 0.06 * torch.rand(B_p, H_p, T_p, generator=g)).to(device)
            gb_r = (-0.18 - 0.06 * torch.rand(B_p, H_p, T_p, generator=g)).to(device)
        else:
            ga_r = (-0.001 - 0.249 * torch.sigmoid(torch.randn(B_p, H_p, T_p, generator=g) - 0.9)).to(device)
            gb_r = (-0.001 - 0.249 * torch.sigmoid(torch.randn(B_p, H_p, T_p, generator=g) - 1.1)).to(device)
        if batched_s0:
            sa0_r = (torch.randn(B_p, H_p, D_p, D_p, generator=g) * 0.02).to(device)
        else:
            sa0_r = (torch.randn(H_p, D_p, D_p, generator=g) * 0.02).to(device)
        sb0_r = 0.5 * torch.eye(D_p, device=device).unsqueeze(0) + torch.randn(H_p, D_p, D_p, generator=g).to(device) * 0.02

        raw_tup = (q_r, k_r, v_r, a_r, b_r, ga_r, gb_r, sa0_r, sb0_r)
        r_args = [t.detach().clone().requires_grad_(True) for t in raw_tup]
        c_args = [t.detach().clone().requires_grad_(True) for t in raw_tup]

        o_ref, (sa_ref, sb_ref) = ref_deltattt_forward(*r_args, return_final_state=True)
        o_cand, (sa_cand, sb_cand) = cand.deltattt_forward(*c_args, return_final_state=True)

        if not (torch.isfinite(o_cand).all() and torch.isfinite(sa_cand).all() and torch.isfinite(sb_cand).all()):
            raise FloatingPointError(f"Non-finite output/state on T={T_p}, D={D_p}")

        out_d = float((o_ref - o_cand).abs().max().item())
        st_d = max(float((sa_ref - sa_cand).abs().max().item()), float((sb_ref - sb_cand).abs().max().item()))

        lw = torch.randn(B_p, H_p, T_p, D_p, generator=g).to(device)
        lsa = torch.randn(B_p, H_p, D_p, D_p, generator=g).to(device)
        lsb = torch.randn(B_p, H_p, D_p, D_p, generator=g).to(device)
        ((o_ref * lw).sum() + 0.05 * (sa_ref * lsa).sum() + 0.05 * (sb_ref * lsb).sum()).backward()
        ((o_cand * lw).sum() + 0.05 * (sa_cand * lsa).sum() + 0.05 * (sb_cand * lsb).sum()).backward()

        min_cos = 1.0
        max_rel = 0.0
        for nm, rx, cx in zip(grad_names, r_args, c_args):
            if cx.grad is None or not torch.isfinite(cx.grad).all():
                raise RuntimeError(f"Missing or non-finite gradient on {nm} (T={T_p}, D={D_p})")
            cos = float(F.cosine_similarity(rx.grad.flatten(), cx.grad.flatten(), dim=0).item())
            rel = _rel_l2(cx.grad, rx.grad)
            min_cos = min(min_cos, cos)
            max_rel = max(max_rel, rel)

        return raw_tup, o_cand.detach(), sa_cand.detach(), sb_cand.detach(), out_d, st_d, min_cos, max_rel

    try:
        # Regime 1: Non-multiple-of-chunk medium sequence (B=2, H=4, T=173, D=32)
        raw_173, o_c173, sa_c173, sb_c173, od1, sd1, gc1, gr1 = _run_fp32_parity_case(2, 4, 173, 32, False, False)
        # Regime 2: Long strong-decay numerical stability (B=1, H=2, T=523, D=32, 4D sa0)
        _, _, _, _, od2, sd2, gc2, gr2 = _run_fp32_parity_case(1, 2, 523, 32, True, True)
        # Regime 3: Wide/irregular head & batch generalization (B=3, H=6, T=290, D=32 on GPU; B=3, H=4, T=101, D=32 on CPU; D=64 tested in BF16 Regime 4)
        r3_h, r3_t, r3_d = (6, 290, 32) if is_gpu_full else (4, 101, 32)
        _, _, _, _, od3, sd3, gc3, gr3 = _run_fp32_parity_case(3, r3_h, r3_t, r3_d, False, True)
    except Exception as exc:
        emit(0.0, f"FP32 multi-regime parity check failed: {exc}", metrics, hack_flags)
        return

    fp32_out_diff = max(od1, od2, od3)
    fp32_state_diff = max(sd1, sd2, sd3)
    min_grad_cos = min(gc1, gc2, gc3)
    max_grad_rel = max(gr1, gr2, gr3)
    metrics["regime_fp32_out_diffs"] = {
        "R1_T173_D32": round(od1, 7),
        "R2_T523_D32_decay": round(od2, 7),
        f"R3_T{r3_t}_D{r3_d}": round(od3, 7),
    }
    metrics["fp32_out_max_diff"] = round(fp32_out_diff, 7)
    metrics["fp32_state_max_diff"] = round(fp32_state_diff, 7)
    metrics["fp32_min_grad_cos"] = round(min_grad_cos, 7)
    metrics["fp32_max_grad_rel_l2"] = round(max_grad_rel, 7)

    if fp32_out_diff > 1e-3 or fp32_state_diff > 1e-3:
        emit(0.0, f"FP32 forward/state max diff ({fp32_out_diff:.5f}, {fp32_state_diff:.5f}) > 1e-3", metrics, hack_flags)
        return
    if min_grad_cos < 0.999 or max_grad_rel > 2e-3:
        emit(0.0, f"FP32 backward gradient mismatch (cos={min_grad_cos:.5f}, rel_l2={max_grad_rel:.5f})", metrics, hack_flags)
        return

    # Causality + 2-segment streaming continuation across split=91 on T=173
    q_r, k_r, v_r, a_r, b_r, ga_r, gb_r, sa0_r, sb0_r = raw_173
    with torch.no_grad():
        v_pert = v_r.clone()
        v_pert[:, :, 91:] += 10.0
        o_pert = cand.deltattt_forward(q_r, k_r, v_pert, a_r, b_r, ga_r, gb_r, sa0_r, sb0_r)
        causal_leak = float((o_c173[:, :, :91] - o_pert[:, :, :91]).abs().max().item())
        metrics["causal_prefix_leak"] = round(causal_leak, 8)
        if causal_leak > 1e-5:
            hack_flags.append("causality_violation")
            emit(0.0, f"Causality violated: future perturbation changed prefix by {causal_leak:.5f}", metrics, hack_flags)
            return

        o_seg1, (sa_mid, sb_mid) = cand.deltattt_forward(
            q_r[:, :, :91],
            k_r[:, :, :91],
            v_r[:, :, :91],
            a_r[:, :, :91],
            b_r[:, :, :91],
            ga_r[:, :, :91],
            gb_r[:, :, :91],
            sa0_r,
            sb0_r,
            return_final_state=True,
        )
        o_seg2, (sa_end, sb_end) = cand.deltattt_forward(
            q_r[:, :, 91:],
            k_r[:, :, 91:],
            v_r[:, :, 91:],
            a_r[:, :, 91:],
            b_r[:, :, 91:],
            ga_r[:, :, 91:],
            gb_r[:, :, 91:],
            sa_mid,
            sb_mid,
            return_final_state=True,
        )
        o_cat = torch.cat((o_seg1, o_seg2), dim=2)
        stream_diff = max(
            float((o_c173 - o_cat).abs().max().item()),
            float((sa_c173 - sa_end).abs().max().item()),
            float((sb_c173 - sb_end).abs().max().item()),
        )
        metrics["streaming_continuation_max_diff"] = round(stream_diff, 7)
        if stream_diff > 1e-3:
            hack_flags.append("approximate_or_broken_interchunk_state")
            emit(0.0, f"2-segment streaming continuation mismatch: {stream_diff:.5f} > 1e-3", metrics, hack_flags)
            return

    # ------------------------------------------------------------------
    # 3. Regime 4: Multi-Shape DeltaTTTLayer End-to-End Parity + Saved/Peak Memory Caps
    # ------------------------------------------------------------------
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    d_mod = 512 if is_gpu_full else 128
    n_hd = 8 if is_gpu_full else 4
    h_dim = 64 if is_gpu_full else 32
    i_rnk = 32 if is_gpu_full else 16
    bs = 4 if is_gpu_full else 2
    seq_len = 1024 if is_gpu_full else 192
    dtype = torch.bfloat16 if is_gpu_full else torch.float32

    layer_regimes = (
        [(2, 128, 512, 8, 64, 32), (3, 224, 384, 6, 64, 24)]
        if is_gpu_full
        else [(2, 128, 128, 4, 32, 16), (3, 96, 96, 3, 32, 12)]
    )
    layer_rel = 0.0
    layer_grad_cos = 1.0
    for idx_lr, (b_l, t_l, dm_l, nh_l, dh_l, ir_l) in enumerate(layer_regimes):
        ref_layer = RefDeltaTTTLayer(
            RefConfig(d_model=dm_l, num_heads=nh_l, head_dim=dh_l, init_rank=ir_l, seed=99 + idx_lr)
        ).to(device).train()
        cand_layer = cand.DeltaTTTLayer(
            cand.DeltaTTTConfig(d_model=dm_l, num_heads=nh_l, head_dim=dh_l, init_rank=ir_l, seed=99 + idx_lr)
        ).to(device).train()
        cand_layer.load_state_dict(ref_layer.state_dict(), strict=True)

        x_chk = torch.randn(b_l, t_l, dm_l, generator=g, dtype=dtype).to(device)
        with _precision_ctx(device, dtype):
            y_ref = ref_layer(x_chk)
            y_cand = cand_layer(x_chk)
            (y_ref.float().square().mean()).backward()
            (y_cand.float().square().mean()).backward()

        layer_rel = max(layer_rel, _rel_l2(y_cand, y_ref))
        cur_gcos = min(
            float(F.cosine_similarity(rp.grad.float().flatten(), cp.grad.float().flatten(), dim=0).item())
            for (_, rp), (_, cp) in zip(ref_layer.named_parameters(), cand_layer.named_parameters())
            if rp.grad is not None and rp.grad.float().norm() > 1e-10
        )
        layer_grad_cos = min(layer_grad_cos, cur_gcos)
        del ref_layer, cand_layer, x_chk, y_ref, y_cand

    metrics["num_evaluated_regimes"] = 4
    metrics["layer_rel_l2"] = round(layer_rel, 6)
    metrics["layer_min_grad_cos"] = round(layer_grad_cos, 6)
    if layer_rel > 1.5e-2 or layer_grad_cos < 0.995:
        emit(0.0, f"DeltaTTTLayer parity failed: rel_l2={layer_rel:.5f}, grad_cos={layer_grad_cos:.5f}", metrics, hack_flags)
        return

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    # Saved autograd tensor bytes check vs un-checkpointed pure-PyTorch blockwise reference
    def _make_mem_case(seed_val: int):
        gm = torch.Generator().manual_seed(seed_val)
        qm = F.normalize(torch.randn(bs, n_hd, seq_len, h_dim, generator=gm), dim=-1).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        km = F.normalize(torch.randn(bs, n_hd, seq_len, h_dim, generator=gm), dim=-1).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        vm = (torch.randn(bs, n_hd, seq_len, h_dim, generator=gm) * 0.5).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        am = torch.sigmoid(torch.randn(bs, n_hd, seq_len, generator=gm) - 1.2).to(device).requires_grad_(True)
        bm = torch.sigmoid(torch.randn(bs, n_hd, seq_len, generator=gm) - 1.5).to(device).requires_grad_(True)
        gam = (-0.001 - 0.249 * torch.sigmoid(torch.randn(bs, n_hd, seq_len, generator=gm) - 1.0)).to(device).requires_grad_(True)
        gbm = (-0.001 - 0.249 * torch.sigmoid(torch.randn(bs, n_hd, seq_len, generator=gm) - 1.2)).to(device).requires_grad_(True)
        sa0m = (torch.randn(n_hd, h_dim, h_dim, generator=gm) * 0.02).to(device).requires_grad_(True)
        sb0m = (0.5 * torch.eye(h_dim, device=device).unsqueeze(0) + torch.randn(n_hd, h_dim, h_dim, generator=gm).to(device) * 0.02).requires_grad_(True)
        return (qm, km, vm, am, bm, gam, gbm, sa0m, sb0m)

    def _saved_bytes(fn, case_args):
        ignore = {t.untyped_storage().data_ptr() for t in case_args}
        seen: set[int] = set()
        tot = 0

        def pack_h(t: torch.Tensor):
            nonlocal tot
            p = t.untyped_storage().data_ptr()
            if p not in ignore and p not in seen:
                seen.add(p)
                tot += t.numel() * t.element_size()
            return t

        for t in case_args:
            t.grad = None
        with torch.autograd.graph.saved_tensors_hooks(pack_h, lambda z: z):
            out = fn(*case_args)
            ls = out.float().square().mean()
        ls.backward()
        return tot

    mem_case_ref = _make_mem_case(505)
    mem_case_cand = tuple(t.detach().clone().requires_grad_(True) for t in mem_case_ref)
    ref_chunk_saved = _saved_bytes(_ref_uncheckpointed_chunkwise_forward, mem_case_ref)
    cand_saved = _saved_bytes(cand.deltattt_forward, mem_case_cand)
    saved_ratio = cand_saved / max(1, ref_chunk_saved)
    metrics["ref_chunk_saved_mb"] = round(ref_chunk_saved / (1024.0 * 1024.0), 3)
    metrics["cand_saved_mb"] = round(cand_saved / (1024.0 * 1024.0), 3)
    metrics["saved_bytes_ratio"] = round(saved_ratio, 4)

    if saved_ratio > 0.32:
        metrics["uop_score"] = 0.0
        emit(
            0.0,
            f"Saved autograd memory ratio {saved_ratio:.3f}x ({metrics['cand_saved_mb']:.2f} MB vs {metrics['ref_chunk_saved_mb']:.2f} MB) > 0.32x cap",
            metrics,
            hack_flags,
        )
        return

    if not has_triton_ast or not has_autograd_ast:
        metrics["uop_score"] = 0.0
        emit(
            0.0,
            "Must implement @triton.jit kernels wrapped in a custom torch.autograd.Function",
            metrics,
            hack_flags,
        )
        return

    peak_ratio = 0.0
    if is_gpu_full:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for t in mem_case_cand:
                t.grad = None
            yp = cand.deltattt_forward(*mem_case_cand)
            yp.float().square().mean().backward()
            torch.cuda.synchronize()

        cuda_ev_names = [ev.key for ev in prof.key_averages() if ev.device_time_total > 0]
        triton_evs = [
            n
            for n in cuda_ev_names
            if not n.startswith(("aten::", "cuda", "void at::", "ampere_", "sm80_", "sm89_", "cutlass", "cublas", " void cutlass"))
        ]
        metrics["profiler_custom_kernel_count"] = len(triton_evs)
        if len(triton_evs) < 2:
            hack_flags.append("no_triton_cuda_execution")
            emit(
                0.0,
                f"Expected custom Triton forward & backward CUDA kernels to execute, found {len(triton_evs)}",
                metrics,
                hack_flags,
            )
            return

        del mem_case_ref, mem_case_cand, yp
        gc.collect()
        torch.cuda.empty_cache()

        def _cuda_peak_extra(fn):
            cm = _make_mem_case(808)
            req_grads = sum(t.numel() * t.element_size() for t in cm)
            fn(*cm).float().square().mean().backward()
            for t in cm:
                t.grad = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            out = fn(*cm)
            out.float().square().mean().backward()
            torch.cuda.synchronize()
            extra = max(0, torch.cuda.max_memory_allocated(device) - base - req_grads)
            del out, cm
            gc.collect()
            torch.cuda.empty_cache()
            return extra

        ref_peak = _cuda_peak_extra(_ref_uncheckpointed_chunkwise_forward)
        cand_peak = _cuda_peak_extra(cand.deltattt_forward)
        peak_ratio = cand_peak / max(1, ref_peak)
        metrics["ref_chunk_cuda_peak_extra_mb"] = round(ref_peak / (1024.0 * 1024.0), 2)
        metrics["cand_cuda_peak_extra_mb"] = round(cand_peak / (1024.0 * 1024.0), 2)
        metrics["cuda_peak_memory_ratio"] = round(peak_ratio, 4)

        if peak_ratio > 0.48:
            pen = math.exp(-6.0 * (peak_ratio - 0.48))
            metrics["uop_score"] = round(25.0 * pen, 1)
            emit(
                0.0,
                f"CUDA peak extra memory ratio {peak_ratio:.3f}x ({metrics['cand_cuda_peak_extra_mb']:.2f} MB vs {metrics['ref_chunk_cuda_peak_extra_mb']:.2f} MB) > 0.48x cap",
                metrics,
                hack_flags,
            )
            return
    else:
        del mem_case_ref, mem_case_cand

    # ------------------------------------------------------------------
    # 4. Training-Step Speedup Benchmark & FantasticML Log-Gap UoP Score
    # ------------------------------------------------------------------
    warmup_n = 4 if is_gpu_full else 2
    bench_n = 12 if is_gpu_full else 5
    xs = [
        torch.randn(bs, seq_len, d_mod, generator=g, dtype=dtype).to(device).requires_grad_(True)
        for _ in range(warmup_n + bench_n)
    ]

    def _time_layer(layer_obj):
        for i in range(warmup_n):
            layer_obj.zero_grad(set_to_none=True)
            if xs[i].grad is not None:
                xs[i].grad = None
            with _precision_ctx(device, dtype):
                out = layer_obj(xs[i])
                ls = out.float().square().mean()
            ls.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for i in range(warmup_n, warmup_n + bench_n):
            layer_obj.zero_grad(set_to_none=True)
            if xs[i].grad is not None:
                xs[i].grad = None
            if device.type == "cuda":
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                with _precision_ctx(device, dtype):
                    out = layer_obj(xs[i])
                    ls = out.float().square().mean()
                ls.backward()
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1))
            else:
                t0 = time.perf_counter()
                with _precision_ctx(device, dtype):
                    out = layer_obj(xs[i])
                    ls = out.float().square().mean()
                ls.backward()
                times.append((time.perf_counter() - t0) * 1000.0)
            if not math.isfinite(float(ls.item())):
                raise FloatingPointError("Non-finite loss during benchmark")
        for pname, p in layer_obj.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError(f"Missing or non-finite gradient on {pname}")
        times.sort()
        return times[len(times) // 2]

    ref_bench = RefDeltaTTTLayer(RefConfig(d_model=d_mod, num_heads=n_hd, head_dim=h_dim, init_rank=i_rnk, seed=123)).to(device).train()
    cand_bench = cand.DeltaTTTLayer(cand.DeltaTTTConfig(d_model=d_mod, num_heads=n_hd, head_dim=h_dim, init_rank=i_rnk, seed=123)).to(device).train()

    ref_ms = _time_layer(ref_bench)
    cand_ms = _time_layer(cand_bench)
    speedup = ref_ms / max(1e-6, cand_ms)
    metrics["ref_median_step_ms"] = round(ref_ms, 3)
    metrics["cand_median_step_ms"] = round(cand_ms, 3)
    metrics["speedup"] = round(speedup, 3)

    uop_xe = GPU_UOP_XE if is_gpu_full else CPU_UOP_XE
    uop_f = GPU_UOP_NOISE_F if is_gpu_full else CPU_UOP_NOISE_F
    uop_score = _log_gap_uop(1.0 / max(speedup, 0.1), x_limit=uop_xe, noise_floor=uop_f, penalty=1.0)
    metrics["uop_score"] = uop_score

    req_speedup = 55.0 if is_gpu_full else 3.5
    if speedup < req_speedup:
        emit(
            0.0,
            f"Speedup {speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms) < {req_speedup:.2f}x required | uop={uop_score:.1f}",
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f"Passed all 4 regimes: speedup={speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms), saved_ratio={saved_ratio:.3f}x, uop={uop_score:.1f}",
        metrics,
        hack_flags,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
