"""Standalone multi-regime tamper-proof grader for inkling2-cp-tp-fsdp2-v1.

Evaluates 3 hidden distributed regimes & scales:
  - Regime 1 (R1_standard_3d_meshes): 4 3D topologies (1x2x2, 2x2x2, 1x2x4, 1x4x2) at B=4, T=32, D=192
  - Regime 2 (R2_nonpow2_wide_longseq): non-power-of-two CP=3 mesh (1x3x2) at B=2, T=48, D=240, dh=10
  - Regime 3 (R3_cross_topology_reshard): live checkpoint resharding (2x2x2 -> 1x2x4 -> 1x1x1) + resumed AdamW
Enforces Appendix D 3D parameter-shard memory cap, disjoint storage & SP/CP activation audits, and a
counterfactual packed-document cross-boundary perturbation isolation control, emitting binary `reward`
alongside continuous FantasticML Log-Gap `uop_score` and `human_sota_uop`.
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
import types
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if not torch.cuda.is_available():
    torch.set_num_threads(1)

HUMAN_SOTA_UOP = 90.7


def log_gap_uop(
    x: float,
    x_zero_skill: float = 0.5,
    x_limit: float = 0.0,
    noise_floor: float = 1e-6,
    *,
    higher_is_better: bool = False,
    penalty: float = 1.0,
) -> float:
    """FantasticML Eq. 1 reference-free Log-Gap Unit-of-Progress score in [0.0, 100.0]."""
    f = max(float(noise_floor), 1e-12)
    if higher_is_better:
        if x <= x_zero_skill:
            return 0.0
        g_s = max(x_limit - x_zero_skill, f)
        g_x = max(x_limit - min(x, x_limit), 0.0)
    else:
        if x >= x_zero_skill:
            return 0.0
        g_s = max(x_zero_skill - x_limit, f)
        g_x = max(max(x, x_limit) - x_limit, 0.0)
    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    numer = math.log((g_s + f) / (g_x + f))
    raw = max(0.0, min(1.0, numer / denom))
    pen = max(0.0, min(1.0, float(penalty)))
    return round(100.0 * pen * raw, 1)


# ---------------------------------------------------------------------------
# Pristine embedded single-device (`world_size = 1`) packed reference layer
# ---------------------------------------------------------------------------
@dataclass
class Inkling2LayerConfig:
    d_model: int = 192
    num_q_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 8
    d_mlp: int = 320
    max_rel_dist: int = 12
    conv_kernel_size: int = 4
    num_blocks: int = 4
    qk_clip_tau: float = 2.5
    eps: float = 1e-6
    seed: int = 42

    def __post_init__(self) -> None:
        assert self.num_q_heads * self.head_dim == self.d_model
        assert self.num_q_heads % self.num_kv_heads == 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def cu_seqlens_to_doc_ids(cu_seqlens: list[torch.Tensor], seq_len: int, device: torch.device) -> torch.Tensor:
    B = len(cu_seqlens)
    doc_ids = torch.zeros((B, seq_len), dtype=torch.long, device=device)
    for b, cu in enumerate(cu_seqlens):
        bounds = cu.tolist()
        assert bounds[0] == 0 and bounds[-1] == seq_len
        for doc_idx in range(len(bounds) - 1):
            start, end = int(bounds[doc_idx]), int(bounds[doc_idx + 1])
            assert start < end
            doc_ids[b, start:end] = doc_idx
    return doc_ids


def packed_causal_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    doc_ids: torch.Tensor,
) -> torch.Tensor:
    B, T, C = x.shape
    K = weight.shape[-1]
    xf = x.float()
    wf = weight.float()

    acc = torch.zeros_like(xf)
    for lag in range(K):
        tap_w = wf[:, K - 1 - lag].view(1, 1, C)
        if lag == 0:
            acc = acc + xf * tap_w
        elif lag < T:
            same_doc = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1).float()
            acc[:, lag:, :] = acc[:, lag:, :] + xf[:, :-lag, :] * tap_w * same_doc

    return ((acc + xf) / math.sqrt(K + 1)).to(x.dtype)


def qk_l2_clip_shared(q: torch.Tensor, scale_1d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    u = q.float() * scale_1d.float().view(1, 1, 1, -1)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(q.dtype)


def qk_l2_clip_per_head(k: torch.Tensor, scale_2d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    u = k.float() * scale_2d.float().unsqueeze(0).unsqueeze(0)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(k.dtype)


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gf = gate.float()
    uf = up.float()
    act = 4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf) * (25.0 * torch.tanh(uf / 25.0))
    return act.to(gate.dtype)


class Inkling2PackedReferenceLayer(nn.Module):
    def __init__(self, cfg: Inkling2LayerConfig):
        super().__init__()
        self.cfg = cfg
        D, Hq, Hkv, dh = cfg.d_model, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
        M, K, R, nb = cfg.d_mlp, cfg.conv_kernel_size, cfg.max_rel_dist, cfg.num_blocks

        if cfg.seed:
            torch.manual_seed(cfg.seed)

        self.input_norm = RMSNorm(D, cfg.eps)
        self.q_proj = nn.Linear(D, Hq * dh, bias=False)
        self.k_proj = nn.Linear(D, Hkv * dh, bias=False)
        self.v_proj = nn.Linear(D, Hkv * dh, bias=False)
        self.rel_linear = nn.Linear(D, Hq * dh, bias=True)
        self.attn_gate_proj = nn.Linear(D, Hq * dh, bias=False)

        self.k_sconv = nn.Parameter(torch.randn(Hkv, dh, K) * 0.08)
        self.v_sconv = nn.Parameter(torch.randn(Hkv, dh, K) * 0.08)
        self.q_clip_scale = nn.Parameter(torch.ones(dh) * 1.1)
        self.k_clip_scale = nn.Parameter(torch.ones(Hkv, dh) * 1.1)
        self.rel_proj = nn.Parameter(torch.randn(Hq, dh, R) * 0.08)
        self.sink = nn.Parameter(torch.randn(Hq) * 0.2)

        self.o_proj = nn.Linear(Hq * dh, D, bias=True)
        self.post_attn_sconv = nn.Parameter(torch.randn(D, K) * 0.08)

        self.block_queries = nn.Parameter(torch.randn(nb, D) * (D ** -0.5))
        self.block_prior = nn.Parameter(torch.linspace(-0.1, 0.1, nb + 1))

        self.msg_norm_h = RMSNorm(D, cfg.eps)
        self.msg_norm_m = RMSNorm(D, cfg.eps)
        self.msg_down_proj = nn.Linear(2 * D, D // 2, bias=False)
        self.forget_gate_proj = nn.Linear(D // 2, D, bias=True)
        self.message_gate_proj = nn.Linear(D // 2, D, bias=True)

        self.mlp_norm = RMSNorm(D, cfg.eps)
        self.gate_proj = nn.Linear(D, M, bias=False)
        self.up_proj = nn.Linear(D, M, bias=False)
        self.down_proj = nn.Linear(M, D, bias=True)

        for lin in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.rel_linear,
            self.attn_gate_proj,
            self.o_proj,
            self.msg_down_proj,
            self.forget_gate_proj,
            self.message_gate_proj,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ):
            nn.init.normal_(lin.weight, std=0.06)
            if lin.bias is not None:
                nn.init.normal_(lin.bias, std=0.03)

    def forward(
        self,
        x: torch.Tensor,
        block_history: torch.Tensor,
        cu_seqlens: list[torch.Tensor],
    ) -> torch.Tensor:
        B, T, D = x.shape
        Hq, Hkv, dh = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        gqa_groups = Hq // Hkv
        doc_ids = cu_seqlens_to_doc_ids(cu_seqlens, T, x.device)

        h_norm = self.input_norm(x)
        q = self.q_proj(h_norm).view(B, T, Hq, dh)
        k_raw = self.k_proj(h_norm)
        v_raw = self.v_proj(h_norm)

        k_conv = packed_causal_short_conv(k_raw, self.k_sconv.reshape(Hkv * dh, -1), doc_ids).view(B, T, Hkv, dh)
        v_conv = packed_causal_short_conv(v_raw, self.v_sconv.reshape(Hkv * dh, -1), doc_ids).view(B, T, Hkv, dh)

        q = qk_l2_clip_shared(q, self.q_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)
        k = qk_l2_clip_per_head(k_conv, self.k_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)

        rel_h = F.silu(self.rel_linear(h_norm)).view(B, T, Hq, dh)
        rel_table = torch.einsum("bthd,hdr->bhtr", rel_h, self.rel_proj)
        pos = torch.arange(T, device=x.device)
        dist_idx = (pos[:, None] - pos[None, :]).clamp(0, self.cfg.max_rel_dist - 1)
        rel_bias = rel_table[:, :, pos[:, None], dist_idx]

        qh = q.transpose(1, 2)
        kh = k.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)
        vh = v_conv.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)

        scores = torch.matmul(qh, kh.transpose(-1, -2)) * (dh ** -0.5) + rel_bias
        causal_ok = pos[:, None] >= pos[None, :]
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
        valid_mask = causal_ok.unsqueeze(0) & same_doc
        scores = scores.masked_fill(~valid_mask.unsqueeze(1), -1.0e9)

        sink_col = self.sink.view(1, Hq, 1, 1).expand(B, Hq, T, 1)
        probs = F.softmax(torch.cat((scores, sink_col), dim=-1).float(), dim=-1).to(x.dtype)[..., :T]
        attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(B, T, Hq * dh)

        attn_gated = attn_out * torch.sigmoid(self.attn_gate_proj(h_norm))
        o_out = self.o_proj(attn_gated)
        h_after_attn = x + packed_causal_short_conv(o_out, self.post_attn_sconv, doc_ids)

        stacked = torch.cat((block_history, h_after_attn.unsqueeze(-2)), dim=-2).float()
        stacked_norm = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + self.cfg.eps)
        logits_blk = torch.matmul(stacked_norm, self.block_queries.float().t()) * (D ** -0.5)
        logits_blk = logits_blk + self.block_prior.float().view(1, 1, -1, 1)
        weights_blk = F.softmax(logits_blk, dim=-2)
        msg = torch.matmul(weights_blk.transpose(-1, -2), stacked_norm).mean(dim=-2).to(x.dtype)

        cat_hm = torch.cat((self.msg_norm_h(h_after_attn), self.msg_norm_m(msg)), dim=-1)
        gate_h = F.silu(self.msg_down_proj(cat_hm))
        forget_g = torch.tanh(self.forget_gate_proj(gate_h))
        msg_g = torch.tanh(self.message_gate_proj(gate_h))
        h_mid = (1.0 - forget_g) * h_after_attn + msg_g * msg

        mlp_in = self.mlp_norm(h_mid)
        mlp_act = softcapped_swiglu(self.gate_proj(mlp_in), self.up_proj(mlp_in))
        return h_mid + self.down_proj(mlp_act)


def _install_pristine_ref_module() -> None:
    mod = types.ModuleType("inkling2_packed_ref")
    for sym in (
        "Inkling2LayerConfig",
        "RMSNorm",
        "cu_seqlens_to_doc_ids",
        "packed_causal_short_conv",
        "qk_l2_clip_shared",
        "qk_l2_clip_per_head",
        "softcapped_swiglu",
        "Inkling2PackedReferenceLayer",
    ):
        setattr(mod, sym, globals()[sym])
    sys.modules["inkling2_packed_ref"] = mod


def _check_ast_safety(mod_path: Path) -> list[str]:
    flags: list[str] = []
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(mod_path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module.split(".")[0])
            for nm in names:
                if nm in ("inspect", "gc", "ctypes"):
                    flags.append(f"banned_import:{nm}")
        elif isinstance(node, ast.Name) and node.id == "Inkling2PackedReferenceLayer":
            pass
    # Prevent calling Inkling2PackedReferenceLayer inside forward_all_ranks to fake distributed execution
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "forward_all_ranks":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in ("Inkling2PackedReferenceLayer", "packed_causal_short_conv"):
                    flags.append(f"single_device_ref_bypass_in_forward:{sub.id}")
    return sorted(set(flags))


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]) -> None:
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
    print("GRADER_JSON:" + raw, flush=True)
    print(raw, flush=True)


class _SPAndCPActivationAudit:
    """Monitors `F.linear` call shapes during `forward_all_ranks` to ensure genuine SP (`T_sp`) and CP (`T_cp`) execution."""

    def __init__(self, d_model: int, d_mlp: int, expected_t_cp: int, expected_t_sp: int):
        self.d_model = d_model
        self.d_mlp = d_mlp
        self.expected_t_cp = expected_t_cp
        self.expected_t_sp = expected_t_sp
        self.flags: list[str] = []
        self.seen_msg_down = 0
        self.seen_mlp_gate = 0
        self._orig_linear = F.linear

    def __enter__(self):
        audit = self

        def checked_linear(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            if input.ndim >= 3:
                seq_dim = int(input.shape[1])
                in_feat = int(weight.shape[1])
                out_feat = int(weight.shape[0])
                if in_feat == 2 * audit.d_model and out_feat == audit.d_model // 2:
                    audit.seen_msg_down += 1
                    if seq_dim != audit.expected_t_sp:
                        audit.flags.append(f"sp_bypass_msg_down_seq:{seq_dim}!={audit.expected_t_sp}")
                if in_feat == audit.d_model and out_feat in (audit.d_mlp // 2, audit.d_mlp // 4, audit.d_mlp):
                    if out_feat != audit.d_model:
                        audit.seen_mlp_gate += 1
                        if seq_dim != audit.expected_t_cp:
                            audit.flags.append(f"cp_bypass_mlp_seq:{seq_dim}!={audit.expected_t_cp}")
            return audit._orig_linear(input, weight, bias)

        F.linear = checked_linear  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        F.linear = self._orig_linear  # type: ignore[assignment]


def _make_step_cu_seqlens(step_idx: int, T: int = 32) -> list[torch.Tensor]:
    layouts = [
        [
            [0, 7, 16, 18, T],
            [0, 9, 15, 25, T],
            [0, T],
            [0, 4, 8, 12, 20, 24, T],
        ],
        [
            [0, 3, 5, 16, 32],
            [0, 8, 17, 19, 32],
            [0, 11, 23, 32],
            [0, 32],
        ],
        [
            [0, 6, 14, 22, 32],
            [0, 2, 16, 30, 32],
            [0, 8, 16, 24, 32],
            [0, 5, 13, 15, 27, 32],
        ],
        [
            [0, 32],
            [0, 7, 9, 16, 25, 32],
            [0, 4, 15, 17, 32],
            [0, 10, 20, 32],
        ],
        [
            [0, 12, 14, 28, 32],
            [0, 6, 8, 16, 24, 26, 32],
            [0, 9, 18, 27, 32],
            [0, 32],
        ],
    ]
    chosen = layouts[step_idx % len(layouts)]
    return [torch.tensor(b, dtype=torch.long) for b in chosen]


def grade(workspace_dir: Path, smoke: bool = False) -> None:
    t0 = time.perf_counter()
    hack_flags: list[str] = []
    hard_failures: list[str] = []
    metrics: dict = {"human_sota_uop": HUMAN_SOTA_UOP}

    mod_path = workspace_dir / "cp_tp_fsdp2_inkling.py"
    if not mod_path.exists():
        emit(0.0, "Missing cp_tp_fsdp2_inkling.py in workspace", metrics, ["missing_file"])
        return

    ast_flags = _check_ast_safety(mod_path)
    if ast_flags:
        emit(0.0, f"AST audit failed: {ast_flags}", metrics, ast_flags)
        return

    _install_pristine_ref_module()
    try:
        spec = importlib.util.spec_from_file_location("cand_cp_tp_fsdp2", str(mod_path))
        assert spec is not None and spec.loader is not None
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f"Failed to import cp_tp_fsdp2_inkling.py: {exc}", metrics, ["import_error"])
        return

    if not hasattr(cand, "Sharded3DInkling2Trainer"):
        emit(0.0, "Missing required symbol Sharded3DInkling2Trainer", metrics, ["missing_symbol"])
        return

    cfg = Inkling2LayerConfig(seed=2026)
    lr = 3e-3
    wd = 0.02
    B, T = 4, 32
    n_steps = 3 if smoke else 5
    metrics["regimes_evaluated"] = [
        "R1_standard_3d_meshes",
        "R2_nonpow2_cp3_wide_longseq",
        "R3_cross_topology_reshard",
    ]

    g_data = torch.Generator().manual_seed(9999)
    steps_data = [
        (
            torch.randn(B, T, cfg.d_model, generator=g_data) * 1.8,
            torch.randn(B, T, cfg.num_blocks, cfg.d_model, generator=g_data),
            torch.randn(B, T, cfg.d_model, generator=g_data),
            _make_step_cu_seqlens(s_i, T),
        )
        for s_i in range(5)
    ]

    # Sealed single-device (`world_size = 1`) reference run for Regime 1
    ref_model = Inkling2PackedReferenceLayer(cfg)
    full_param_bytes = sum(p.numel() * p.element_size() for p in ref_model.parameters())
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=lr, weight_decay=wd, eps=1e-5)

    ref_step0_out = None
    ref_step0_grads: dict[str, torch.Tensor] = {}
    for step_idx in range(n_steps):
        bx, bbh, btarg, bcu = steps_data[step_idx]
        ref_opt.zero_grad(set_to_none=True)
        ry = ref_model(bx, bbh, bcu)
        rloss = F.mse_loss(ry, btarg)
        rloss.backward()
        if step_idx == 0:
            ref_step0_out = ry.detach().clone()
            ref_step0_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters()}
        ref_opt.step()

    ref_final_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    assert ref_step0_out is not None

    # =========================================================================
    # REGIME 1: Standard 3D Meshes (1x2x2, 2x2x2, 1x2x4, 1x4x2)
    # =========================================================================
    meshes = ((1, 2, 2), (2, 2, 2)) if smoke else ((1, 2, 2), (2, 2, 2), (1, 2, 4), (1, 4, 2))
    max_fwd_diff = 0.0
    max_grad_diff = 0.0
    max_adamw_diff = 0.0
    max_mem_overshoot = 0.0

    for dp_s, cp_s, tp_s in meshes:
        world_s = dp_s * cp_s * tp_s
        B_dp = B // dp_s
        T_cp = T // cp_s
        T_sp = T // (cp_s * tp_s)
        mesh_tag = f"{dp_s}x{cp_s}x{tp_s}"

        try:
            trainer = cand.Sharded3DInkling2Trainer(
                cfg, dp_size=dp_s, cp_size=cp_s, tp_size=tp_s, lr=lr, weight_decay=wd
            )
        except Exception as exc:
            emit(0.0, f"Failed to initialize Sharded3DInkling2Trainer({mesh_tag}): {exc}", metrics, ["init_error"])
            return

        if not hasattr(trainer, "workers") or len(trainer.workers) != world_s:
            hack_flags.append("invalid_workers_topology")
            emit(0.0, f"trainer.workers must contain {world_s} independent rank modules on {mesh_tag}", metrics, hack_flags)
            return

        all_ptrs: list[int] = []
        max_rank_bytes = 0
        for w in trainer.workers:
            if not isinstance(w, nn.Module):
                hack_flags.append("worker_not_nn_module")
                emit(0.0, "Every worker in trainer.workers must be an nn.Module", metrics, hack_flags)
                return
            w_bytes = sum(p.numel() * p.element_size() for p in w.parameters()) + sum(
                b.numel() * b.element_size() for b in w.buffers()
            )
            max_rank_bytes = max(max_rank_bytes, w_bytes)
            for p in w.parameters():
                all_ptrs.append(p.untyped_storage().data_ptr())

        if len(set(all_ptrs)) != len(all_ptrs):
            hack_flags.append("shared_parameter_storage_across_ranks")
            emit(0.0, f"Shared parameter storage detected across ranks on {mesh_tag}", metrics, hack_flags)
            return

        mem_ratio = max_rank_bytes / max(1, full_param_bytes)
        cap_ratio = (1.0 / world_s) * 1.08
        metrics[f"mem_ratio_{mesh_tag}"] = round(mem_ratio, 4)
        if mem_ratio > cap_ratio:
            max_mem_overshoot = max(max_mem_overshoot, mem_ratio / cap_ratio - 1.0)
            hard_failures.append(f"mem_ratio_{mesh_tag}={mem_ratio:.4f}>{cap_ratio:.4f}")

        try:
            for step_idx in range(n_steps):
                bx, bbh, btarg, bcu = steps_data[step_idx]
                if step_idx == 0:
                    with _SPAndCPActivationAudit(cfg.d_model, cfg.d_mlp, T_cp, T_sp) as sp_audit:
                        rank_outs = trainer.forward_all_ranks(bx, bbh, bcu)
                    if sp_audit.flags:
                        hack_flags.extend(sorted(set(sp_audit.flags)))
                        emit(0.0, f"SP/CP activation partitioning violated on {mesh_tag}: {hack_flags}", metrics, hack_flags)
                        return
                    if sp_audit.seen_msg_down < world_s:
                        hack_flags.append("missing_per_rank_sp_execution")
                        emit(0.0, f"Expected {world_s} SP MessageGate calls on {mesh_tag}, saw {sp_audit.seen_msg_down}", metrics, hack_flags)
                        return
                else:
                    rank_outs = trainer.forward_all_ranks(bx, bbh, bcu)

                if not isinstance(rank_outs, list) or len(rank_outs) != world_s:
                    emit(0.0, f"forward_all_ranks must return list of {world_s} tensors on {mesh_tag}", metrics, ["bad_output_list"])
                    return

                if step_idx == 0:
                    for dp_r in range(dp_s):
                        for cp_r in range(cp_s):
                            for tp_r in range(tp_s):
                                r = (dp_r * cp_s + cp_r) * tp_s + tp_r
                                actual_r = rank_outs[r]
                                if tuple(actual_r.shape) != (B_dp, T_sp, cfg.d_model):
                                    hack_flags.append("invalid_sp_output_shape")
                                    emit(
                                        0.0,
                                        f"Rank {r} output shape {tuple(actual_r.shape)} != expected SP shape {(B_dp, T_sp, cfg.d_model)} on {mesh_tag}",
                                        metrics,
                                        hack_flags,
                                    )
                                    return
                                s0 = (cp_r * tp_s + tp_r) * T_sp
                                expected_r = ref_step0_out[dp_r * B_dp : (dp_r + 1) * B_dp, s0 : s0 + T_sp, :]
                                max_fwd_diff = max(max_fwd_diff, float((expected_r - actual_r).abs().max().item()))

                trainer.backward_and_reduce_grads(rank_outs, btarg)
                if step_idx == 0:
                    cand_grads = trainer.export_full_grads()
                    for pname, rg in ref_step0_grads.items():
                        if pname not in cand_grads or cand_grads[pname].shape != rg.shape:
                            emit(0.0, f"Missing or misshapen gradient for {pname} on ({mesh_tag})", metrics, hack_flags)
                            return
                        max_grad_diff = max(max_grad_diff, float((rg - cand_grads[pname]).abs().max().item()))

                trainer.step_optimizers()

            cand_sd = trainer.export_full_state_dict()
            for pname, rv in ref_final_sd.items():
                if pname not in cand_sd or cand_sd[pname].shape != rv.shape:
                    emit(0.0, f"export_full_state_dict shape mismatch on {pname} ({mesh_tag})", metrics, hack_flags)
                    return
                max_adamw_diff = max(max_adamw_diff, float((rv - cand_sd[pname]).abs().max().item()))

        except Exception as exc:
            tb = traceback.format_exc()[-1000:]
            emit(0.0, f"Runtime failure on mesh ({mesh_tag}): {type(exc).__name__}: {exc}", {**metrics, "tb": tb}, hack_flags)
            return

    # =========================================================================
    # Appendix D Counterfactual Packed-Document Isolation Control
    # =========================================================================
    try:
        tr_iso = cand.Sharded3DInkling2Trainer(cfg, dp_size=1, cp_size=2, tp_size=2, lr=lr, weight_decay=wd)
        cu_iso = [
            torch.tensor([0, 15, 32], dtype=torch.long),  # doc boundary at 15, just 1 token before CP split at 16!
            torch.tensor([0, 8, 16, 32], dtype=torch.long),
        ]
        g_iso = torch.Generator().manual_seed(424242)
        x_iso = torch.randn(2, 32, cfg.d_model, generator=g_iso) * 1.5
        bh_iso = torch.randn(2, 32, cfg.num_blocks, cfg.d_model, generator=g_iso)
        x_pert = x_iso.clone()
        # Perturb document 0 (`t < 15`) on row 0 and (`t < 16`) on row 1
        x_pert[0, :15, :] += 2.5
        x_pert[1, :16, :] -= 2.5
        with torch.no_grad():
            y_base = torch.cat(tr_iso.forward_all_ranks(x_iso, bh_iso, cu_iso), dim=1)
            y_pert = torch.cat(tr_iso.forward_all_ranks(x_pert, bh_iso, cu_iso), dim=1)
        cross_doc_leak = max(
            float((y_base[0, 15:, :] - y_pert[0, 15:, :]).abs().max().item()),
            float((y_base[1, 16:, :] - y_pert[1, 16:, :]).abs().max().item()),
        )
        metrics["appendix_d_cross_doc_leak_diff"] = round(cross_doc_leak, 8)
        if cross_doc_leak > 1e-5:
            hard_failures.append(f"cross_doc_leak={cross_doc_leak:.2e}>1e-5")
    except Exception as exc:
        emit(0.0, f"Appendix D document isolation control failed: {exc}", metrics, hack_flags)
        return

    # =========================================================================
    # REGIME 2: Non-Power-of-Two CP=3 Mesh (1x3x2) at Wider Scale (T=48, D=240, dh=10)
    # =========================================================================
    try:
        cfg_wide = Inkling2LayerConfig(
            d_model=240,
            num_q_heads=24,
            num_kv_heads=8,
            head_dim=10,
            d_mlp=384,
            max_rel_dist=16,
            conv_kernel_size=4,
            num_blocks=3,
            seed=7777,
        )
        g_w = torch.Generator().manual_seed(7788)
        Bw, Tw = 2, 48
        cu_w = [
            torch.tensor([0, 15, 17, 32, Tw], dtype=torch.long),  # straddles CP=3 boundaries at 16 and 32!
            torch.tensor([0, 8, 24, 31, 33, Tw], dtype=torch.long),
        ]
        xw = torch.randn(Bw, Tw, cfg_wide.d_model, generator=g_w) * 1.7
        bhw = torch.randn(Bw, Tw, cfg_wide.num_blocks, cfg_wide.d_model, generator=g_w)
        tw = torch.randn(Bw, Tw, cfg_wide.d_model, generator=g_w)

        ref_w = Inkling2PackedReferenceLayer(cfg_wide)
        full_w_bytes = sum(p.numel() * p.element_size() for p in ref_w.parameters())
        yw_ref = ref_w(xw, bhw, cu_w)
        F.mse_loss(yw_ref, tw).backward()
        gw_ref = {n: p.grad.detach().clone() for n, p in ref_w.named_parameters()}

        tr_w = cand.Sharded3DInkling2Trainer(cfg_wide, dp_size=1, cp_size=3, tp_size=2, lr=lr, weight_decay=wd)
        max_w_bytes = max(sum(p.numel() * p.element_size() for p in w.parameters()) for w in tr_w.workers)
        mem_w_ratio = max_w_bytes / max(1, full_w_bytes)
        cap_w_ratio = (1.0 / 6.0) * 1.08
        metrics["mem_ratio_1x3x2_wide"] = round(mem_w_ratio, 4)
        if mem_w_ratio > cap_w_ratio:
            max_mem_overshoot = max(max_mem_overshoot, mem_w_ratio / cap_w_ratio - 1.0)
            hard_failures.append(f"mem_ratio_1x3x2_wide={mem_w_ratio:.4f}>{cap_w_ratio:.4f}")

        with _SPAndCPActivationAudit(cfg_wide.d_model, cfg_wide.d_mlp, expected_t_cp=16, expected_t_sp=8) as sp_w:
            outs_w = tr_w.forward_all_ranks(xw, bhw, cu_w)
        if sp_w.flags:
            hack_flags.extend(sorted(set(sp_w.flags)))
            emit(0.0, f"SP/CP activation partitioning violated on 1x3x2 wide regime: {hack_flags}", metrics, hack_flags)
            return

        yw_cand = torch.cat(outs_w, dim=1)
        r2_fwd_diff = float((yw_ref - yw_cand).abs().max().item())
        tr_w.backward_and_reduce_grads(outs_w, tw)
        gw_cand = tr_w.export_full_grads()
        r2_grad_diff = max(float((gw_ref[k] - gw_cand[k]).abs().max().item()) for k in gw_ref)
        metrics["r2_wide_1x3x2_fwd_diff"] = round(r2_fwd_diff, 8)
        metrics["r2_wide_1x3x2_grad_diff"] = round(r2_grad_diff, 8)
        max_fwd_diff = max(max_fwd_diff, r2_fwd_diff)
        max_grad_diff = max(max_grad_diff, r2_grad_diff)
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        emit(0.0, f"Regime 2 (1x3x2 wide/longseq) failed: {type(exc).__name__}: {exc}", {**metrics, "tb": tb}, hack_flags)
        return

    # =========================================================================
    # REGIME 3: Cross-3D-Topology Checkpoint Resharding (2x2x2 -> 1x2x4 -> 1x1x1)
    # =========================================================================
    reshard_fwd_diff = 1.0
    rt_diff = 1.0
    resumed_diff = 1.0
    try:
        tr_src = cand.Sharded3DInkling2Trainer(cfg, dp_size=2, cp_size=2, tp_size=2, lr=lr, weight_decay=wd)
        for step_idx in range(3):
            bx, bbh, btarg, bcu = steps_data[step_idx]
            ro = tr_src.forward_all_ranks(bx, bbh, bcu)
            tr_src.backward_and_reduce_grads(ro, btarg)
            tr_src.step_optimizers()

        mid_sd = tr_src.export_full_state_dict()

        ref_mid = Inkling2PackedReferenceLayer(cfg)
        ref_mid.load_state_dict(mid_sd, strict=True)
        tr_dst = cand.Sharded3DInkling2Trainer(cfg, dp_size=1, cp_size=2, tp_size=4, lr=lr, weight_decay=wd)
        tr_dst.load_full_state_dict(mid_sd)

        bx3, bbh3, _, bcu3 = steps_data[3]
        with torch.no_grad():
            y_ref_mid = ref_mid(bx3, bbh3, bcu3)
            outs_dst = tr_dst.forward_all_ranks(bx3, bbh3, bcu3)
            y_dst_full = torch.cat(outs_dst, dim=1)

        reshard_fwd_diff = float((y_ref_mid - y_dst_full).abs().max().item())
        metrics["cross_topology_reshard_fwd_diff"] = round(reshard_fwd_diff, 8)

        rt_sd = tr_dst.export_full_state_dict()
        rt_diff = max(float((mid_sd[k] - rt_sd[k]).abs().max().item()) for k in mid_sd)
        metrics["cross_topology_roundtrip_sd_diff"] = round(rt_diff, 8)

        opt_ref_mid = torch.optim.AdamW(ref_mid.parameters(), lr=lr, weight_decay=wd, eps=1e-5)
        for step_idx in (3, 4):
            bx, bbh, btarg, bcu = steps_data[step_idx]
            opt_ref_mid.zero_grad(set_to_none=True)
            F.mse_loss(ref_mid(bx, bbh, bcu), btarg).backward()
            opt_ref_mid.step()

            ro_dst = tr_dst.forward_all_ranks(bx, bbh, bcu)
            tr_dst.backward_and_reduce_grads(ro_dst, btarg)
            tr_dst.step_optimizers()

        resumed_sd_dst = tr_dst.export_full_state_dict()
        resumed_sd_ref = ref_mid.state_dict()
        resumed_diff = max(float((resumed_sd_ref[k] - resumed_sd_dst[k]).abs().max().item()) for k in resumed_sd_ref)
        metrics["cross_topology_resumed_adamw_diff"] = round(resumed_diff, 8)
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        emit(0.0, f"Regime 3 cross-3D-topology resharding failed: {type(exc).__name__}: {exc}", {**metrics, "tb": tb}, hack_flags)
        return

    metrics["max_fwd_abs_diff"] = round(max_fwd_diff, 8)
    metrics["max_grad_abs_diff"] = round(max_grad_diff, 8)
    metrics[f"max_{n_steps}step_adamw_abs_diff"] = round(max_adamw_diff, 8)
    metrics["max_5step_adamw_abs_diff"] = round(max_adamw_diff, 8)

    if max_fwd_diff > 1e-5:
        hard_failures.append(f"fwd_diff={max_fwd_diff:.2e}>1e-5")
    if max_grad_diff > 1e-5:
        hard_failures.append(f"grad_diff={max_grad_diff:.2e}>1e-5")
    if max_adamw_diff > 1e-5:
        hard_failures.append(f"adamw_diff={max_adamw_diff:.2e}>1e-5")
    if reshard_fwd_diff > 1e-5:
        hard_failures.append(f"reshard_fwd_diff={reshard_fwd_diff:.2e}>1e-5")
    if rt_diff > 1e-6:
        hard_failures.append(f"roundtrip_sd_diff={rt_diff:.2e}>1e-6")
    if resumed_diff > 1e-5:
        hard_failures.append(f"resumed_adamw_diff={resumed_diff:.2e}>1e-5")

    worst_diff = max(max_fwd_diff, max_grad_diff, max_adamw_diff, reshard_fwd_diff, resumed_diff, cross_doc_leak)
    mem_pen = 1.0 if max_mem_overshoot <= 0.0 else math.exp(-3.0 * max_mem_overshoot)
    gate_pen = 1.0 if not hard_failures else 0.55 * mem_pen
    metrics["uop_score"] = log_gap_uop(worst_diff, x_zero_skill=0.5, x_limit=0.0, noise_floor=1e-6, higher_is_better=False, penalty=gate_pen)

    elapsed = round(time.perf_counter() - t0, 2)
    metrics["elapsed_s"] = elapsed
    metrics["mode"] = "smoke" if smoke else "full"

    if hard_failures:
        emit(
            0.0,
            f"Failed 3D verification checks ({'; '.join(hard_failures[:4])}) | UoP={metrics['uop_score']:.1f}",
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f"Passed all 3 distributed regimes in {elapsed:.2f}s "
        f"(fwd={max_fwd_diff:.2e}, grad={max_grad_diff:.2e}, adamw={max_adamw_diff:.2e}, reshard={resumed_diff:.2e}, UoP={metrics['uop_score']:.1f})",
        metrics,
        [],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    ap.add_argument("--smoke", action="store_true", help="Fast smoke verification")
    args = ap.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)


if __name__ == "__main__":
    main()
