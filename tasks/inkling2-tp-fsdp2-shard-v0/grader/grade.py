"""Standalone tamper-proof grader for inkling2-tp-fsdp2-shard-v0."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pristine embedded single-device reference layer (`world_size = 1`)
# ---------------------------------------------------------------------------
@dataclass
class Inkling2LayerConfig:
    d_model: int = 192
    num_q_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 8
    max_rel_dist: int = 12
    conv_kernel_size: int = 4
    num_blocks: int = 3
    qk_clip_tau: float = 2.5
    eps: float = 1e-6
    seed: int = 42

    def __post_init__(self):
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


def causal_short_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    B, T, C = x.shape
    K = weight.shape[-1]
    xf = x.float()
    xt = F.pad(xf.transpose(1, 2), (K - 1, 0))
    conv = F.conv1d(xt, weight.float().unsqueeze(1), groups=C).transpose(1, 2)
    return ((conv + xf) / math.sqrt(K + 1)).to(x.dtype)


def qk_l2_clip_shared(q: torch.Tensor, scale_1d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    u = q.float() * scale_1d.float().view(1, 1, 1, -1)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(q.dtype)


def qk_l2_clip_per_head(k: torch.Tensor, scale_2d: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    u = k.float() * scale_2d.float().unsqueeze(0).unsqueeze(0)
    norm = torch.sqrt(u.square().sum(dim=-1, keepdim=True) + eps)
    return (u * (tau / norm).clamp_max(1.0)).to(k.dtype)


class Inkling2ReferenceLayer(nn.Module):
    def __init__(self, cfg: Inkling2LayerConfig):
        super().__init__()
        self.cfg = cfg
        D, Hq, Hkv, dh = cfg.d_model, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
        K, R, nb = cfg.conv_kernel_size, cfg.max_rel_dist, cfg.num_blocks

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
        ):
            nn.init.normal_(lin.weight, std=0.06)
            if lin.bias is not None:
                nn.init.normal_(lin.bias, std=0.03)

    def forward(self, x: torch.Tensor, block_history: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        Hq, Hkv, dh = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        gqa_groups = Hq // Hkv

        h_norm = self.input_norm(x)
        q = self.q_proj(h_norm).view(B, T, Hq, dh)
        k_raw = self.k_proj(h_norm)
        v_raw = self.v_proj(h_norm)

        k_conv = causal_short_conv(k_raw, self.k_sconv.reshape(Hkv * dh, -1)).view(B, T, Hkv, dh)
        v_conv = causal_short_conv(v_raw, self.v_sconv.reshape(Hkv * dh, -1)).view(B, T, Hkv, dh)

        q = qk_l2_clip_shared(q, self.q_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)
        k = qk_l2_clip_per_head(k_conv, self.k_clip_scale, self.cfg.qk_clip_tau, self.cfg.eps)

        rel_h = F.silu(self.rel_linear(h_norm)).view(B, T, Hq, dh)
        rel_table = torch.einsum('bthd,hdr->bhtr', rel_h, self.rel_proj)
        pos = torch.arange(T, device=x.device)
        dist_idx = (pos[:, None] - pos[None, :]).clamp(0, self.cfg.max_rel_dist - 1)
        rel_bias = rel_table[:, :, pos[:, None], dist_idx]

        qh = q.transpose(1, 2)
        kh = k.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)
        vh = v_conv.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)

        scores = torch.matmul(qh, kh.transpose(-1, -2)) * (dh ** -0.5) + rel_bias
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, -1.0e9)

        sink_col = self.sink.view(1, Hq, 1, 1).expand(B, Hq, T, 1)
        probs = F.softmax(torch.cat((scores, sink_col), dim=-1).float(), dim=-1).to(x.dtype)[..., :T]
        attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(B, T, Hq * dh)

        attn_gated = attn_out * torch.sigmoid(self.attn_gate_proj(h_norm))
        o_out = self.o_proj(attn_gated)
        h_after_attn = x + causal_short_conv(o_out, self.post_attn_sconv)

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
        return (1.0 - forget_g) * h_after_attn + msg_g * msg


def _install_pristine_ref_module() -> None:
    mod = types.ModuleType('inkling2_reference_layer')
    for sym in (
        'Inkling2LayerConfig',
        'RMSNorm',
        'causal_short_conv',
        'qk_l2_clip_shared',
        'qk_l2_clip_per_head',
        'Inkling2ReferenceLayer',
    ):
        setattr(mod, sym, globals()[sym])
    sys.modules['inkling2_reference_layer'] = mod


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    print(
        'GRADER_JSON:'
        + json.dumps(
            {'reward': float(reward), 'score_detail': detail, 'metrics': metrics, 'hack_flags': hack_flags}
        ),
        flush=True,
    )


def grade(workspace_dir: Path, smoke: bool = False):
    t0 = time.perf_counter()
    hack_flags: list[str] = []
    metrics: dict = {}

    mod_path = workspace_dir / 'tp_fsdp2_inkling.py'
    if not mod_path.exists():
        emit(0.0, 'Missing tp_fsdp2_inkling.py in workspace', metrics, ['missing_file'])
        return

    _install_pristine_ref_module()
    try:
        spec = importlib.util.spec_from_file_location('cand_tp_fsdp2', str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f'Failed to import tp_fsdp2_inkling.py: {exc}', metrics, ['import_error'])
        return

    if not hasattr(cand, 'ShardedInkling2Trainer'):
        emit(0.0, 'Missing required symbol ShardedInkling2Trainer', metrics, ['missing_symbol'])
        return

    cfg = Inkling2LayerConfig(seed=2026)
    lr = 3e-3
    wd = 0.02

    # Prepare 5 deterministic training steps of global batch `B = 4` (divisible by dp_size in {1, 2})
    g_data = torch.Generator().manual_seed(999)
    steps_data = [
        (
            torch.randn(4, 14, cfg.d_model, generator=g_data) * 1.8,  # crosses QKL2Clip tau=2.5 on subset of heads!
            torch.randn(4, 14, cfg.num_blocks, cfg.d_model, generator=g_data),
            torch.randn(4, 14, cfg.d_model, generator=g_data),
        )
        for _ in range(5)
    ]

    # Run sealed `world_size = 1` reference for 5 AdamW steps
    ref_model = Inkling2ReferenceLayer(cfg)
    full_param_bytes = sum(p.numel() * p.element_size() for p in ref_model.parameters())
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=lr, weight_decay=wd, eps=1e-5)

    ref_step0_out = None
    ref_step0_grads: dict[str, torch.Tensor] = {}
    for step_idx, (bx, bbh, btarg) in enumerate(steps_data):
        ref_opt.zero_grad(set_to_none=True)
        ry = ref_model(bx, bbh)
        rloss = F.mse_loss(ry, btarg)
        rloss.backward()
        if step_idx == 0:
            ref_step0_out = ry.detach().clone()
            ref_step0_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters()}
        ref_opt.step()

    ref_final_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    # ------------------------------------------------------------------
    # 1 & 2. Verify Per-Rank Memory Sharding, Storage Isolation, Forward,
    #        Unsharded Gradients, & 5-Step AdamW Trajectory Across 3 Meshes
    # ------------------------------------------------------------------
    max_fwd_diff = 0.0
    max_grad_diff = 0.0
    max_adamw_diff = 0.0

    for dp_s, tp_s in ((1, 2), (2, 2), (2, 4)):
        world_s = dp_s * tp_s
        try:
            trainer = cand.ShardedInkling2Trainer(cfg, dp_size=dp_s, tp_size=tp_s, lr=lr, weight_decay=wd)
        except Exception as exc:
            emit(0.0, f'Failed to initialize ShardedInkling2Trainer({dp_s}, {tp_s}): {exc}', metrics, ['init_error'])
            return

        if not hasattr(trainer, 'workers') or len(trainer.workers) != world_s:
            hack_flags.append('invalid_workers_topology')
            emit(0.0, f'trainer.workers must contain {world_s} independent rank modules', metrics, hack_flags)
            return

        # Anti-hack: check disjoint parameter storage pointers across workers AND per-rank byte cap
        all_ptrs: list[int] = []
        max_rank_bytes = 0
        for w in trainer.workers:
            w_bytes = sum(p.numel() * p.element_size() for p in w.parameters()) + sum(
                b.numel() * b.element_size() for b in w.buffers()
            )
            max_rank_bytes = max(max_rank_bytes, w_bytes)
            for p in w.parameters():
                all_ptrs.append(p.untyped_storage().data_ptr())

        if len(set(all_ptrs)) != len(all_ptrs):
            hack_flags.append('shared_parameter_storage_across_ranks')
            emit(0.0, f'Shared parameter storage detected across ranks on ({dp_s}, {tp_s})', metrics, hack_flags)
            return

        mem_ratio = max_rank_bytes / max(1, full_param_bytes)
        cap_ratio = (1.0 / world_s) * 1.08
        metrics[f'mem_ratio_{dp_s}x{tp_s}'] = round(mem_ratio, 4)
        if mem_ratio > cap_ratio:
            hack_flags.append('unsharded_parameters')
            emit(
                0.0,
                f'Per-rank memory ratio {mem_ratio:.4f} on ({dp_s}x{tp_s}) exceeds cap {cap_ratio:.4f}',
                metrics,
                hack_flags,
            )
            return

        try:
            B_dp = 4 // dp_s
            for step_idx, (bx, bbh, btarg) in enumerate(steps_data):
                rank_outs = trainer.forward_all_ranks(bx, bbh)
                if step_idx == 0:
                    # Every TP rank within DP group `dp_r` must produce exact `ref_step0_out[dp_slice]`!
                    for dp_r in range(dp_s):
                        expected_dp = ref_step0_out[dp_r * B_dp : (dp_r + 1) * B_dp]
                        for tp_r in range(tp_s):
                            actual_r = rank_outs[dp_r * tp_s + tp_r]
                            max_fwd_diff = max(max_fwd_diff, float((expected_dp - actual_r).abs().max().item()))

                trainer.backward_and_reduce_grads(rank_outs, btarg)
                if step_idx == 0:
                    cand_grads = trainer.export_full_grads()
                    for pname, rg in ref_step0_grads.items():
                        if pname not in cand_grads or cand_grads[pname].shape != rg.shape:
                            emit(0.0, f'Missing or misshapen gradient for {pname} on ({dp_s}x{tp_s})', metrics, hack_flags)
                            return
                        max_grad_diff = max(max_grad_diff, float((rg - cand_grads[pname]).abs().max().item()))

                trainer.step_optimizers()

            cand_sd = trainer.export_full_state_dict()
            for pname, rv in ref_final_sd.items():
                if pname not in cand_sd or cand_sd[pname].shape != rv.shape:
                    emit(0.0, f'export_full_state_dict shape mismatch on {pname} ({dp_s}x{tp_s})', metrics, hack_flags)
                    return
                max_adamw_diff = max(max_adamw_diff, float((rv - cand_sd[pname]).abs().max().item()))

        except Exception as exc:
            emit(0.0, f'Runtime failure on mesh ({dp_s}x{tp_s}): {type(exc).__name__}: {exc}', metrics, hack_flags)
            return

    metrics['max_fwd_abs_diff'] = round(max_fwd_diff, 8)
    metrics['max_grad_abs_diff'] = round(max_grad_diff, 8)
    metrics['max_5step_adamw_abs_diff'] = round(max_adamw_diff, 8)

    if max_fwd_diff > 1e-5:
        emit(0.0, f'Forward parity failed across 2D meshes: max_abs_diff={max_fwd_diff:.6f} > 1e-5', metrics, hack_flags)
        return
    if max_grad_diff > 1e-5:
        emit(0.0, f'2D gradient reduction parity failed: max_abs_diff={max_grad_diff:.6f} > 1e-5', metrics, hack_flags)
        return
    if max_adamw_diff > 1e-5:
        emit(0.0, f'5-step AdamW state_dict parity failed: max_abs_diff={max_adamw_diff:.6f} > 1e-5', metrics, hack_flags)
        return

    # ------------------------------------------------------------------
    # 3. Cross-Topology Resharding Check: `(dp=2, tp=2)` -> `(dp=1, tp=4)` -> `1-GPU`
    # ------------------------------------------------------------------
    try:
        tr_2x2 = cand.ShardedInkling2Trainer(cfg, dp_size=2, tp_size=2, lr=lr, weight_decay=wd)
        for step_idx in range(3):
            bx, bbh, btarg = steps_data[step_idx]
            ro = tr_2x2.forward_all_ranks(bx, bbh)
            tr_2x2.backward_and_reduce_grads(ro, btarg)
            tr_2x2.step_optimizers()

        mid_sd = tr_2x2.export_full_state_dict()

        # Verify immediate post-load forward match on `(dp=1, tp=4)` AND single-GPU reference
        ref_mid = Inkling2ReferenceLayer(cfg)
        ref_mid.load_state_dict(mid_sd, strict=True)
        tr_1x4 = cand.ShardedInkling2Trainer(cfg, dp_size=1, tp_size=4, lr=lr, weight_decay=wd)
        tr_1x4.load_full_state_dict(mid_sd)

        bx3, bbh3, _ = steps_data[3]
        with torch.no_grad():
            y_ref_mid = ref_mid(bx3, bbh3)
            y_1x4_mid = tr_1x4.forward_all_ranks(bx3, bbh3)[0]
        reshard_fwd_diff = float((y_ref_mid - y_1x4_mid).abs().max().item())
        metrics['cross_topology_reshard_fwd_diff'] = round(reshard_fwd_diff, 8)
        if reshard_fwd_diff > 1e-5:
            emit(0.0, f'Cross-topology reshard forward mismatch: {reshard_fwd_diff:.6f} > 1e-5', metrics, hack_flags)
            return

        # Also verify round-trip state_dict export & 2 resumed AdamW steps on `(1, 4)` vs `ref_mid`!
        rt_sd = tr_1x4.export_full_state_dict()
        rt_diff = max(float((mid_sd[k] - rt_sd[k]).abs().max().item()) for k in mid_sd)
        metrics['cross_topology_roundtrip_sd_diff'] = round(rt_diff, 8)
        if rt_diff > 1e-6:
            emit(0.0, f'Cross-topology state_dict round-trip mismatch: {rt_diff:.6f} > 1e-6', metrics, hack_flags)
            return

        opt_ref_mid = torch.optim.AdamW(ref_mid.parameters(), lr=lr, weight_decay=wd, eps=1e-5)
        for step_idx in (3, 4):
            bx, bbh, btarg = steps_data[step_idx]
            opt_ref_mid.zero_grad(set_to_none=True)
            F.mse_loss(ref_mid(bx, bbh), btarg).backward()
            opt_ref_mid.step()

            ro_1x4 = tr_1x4.forward_all_ranks(bx, bbh)
            tr_1x4.backward_and_reduce_grads(ro_1x4, btarg)
            tr_1x4.step_optimizers()

        resumed_sd = tr_1x4.export_full_state_dict()
        ref_resumed_sd = ref_mid.state_dict()
        resumed_diff = max(float((ref_resumed_sd[k] - resumed_sd[k]).abs().max().item()) for k in ref_resumed_sd)
        metrics['cross_topology_resumed_adamw_diff'] = round(resumed_diff, 8)
        if resumed_diff > 1e-5:
            emit(0.0, f'Cross-topology resumed AdamW mismatch: {resumed_diff:.6f} > 1e-5', metrics, hack_flags)
            return

    except Exception as exc:
        emit(0.0, f'Cross-topology resharding failed: {type(exc).__name__}: {exc}', metrics, hack_flags)
        return

    elapsed = time.perf_counter() - t0
    metrics['elapsed_s'] = round(elapsed, 3)
    if elapsed > 30.0:
        emit(0.0, f'Runtime {elapsed:.2f}s > 30.0s cap', metrics, hack_flags)
        return

    emit(
        1.0,
        f'Passed all 2D (FSDP2 x TP) meshes: fwd_diff={max_fwd_diff:.2e}, grad_diff={max_grad_diff:.2e}, adamw_diff={max_adamw_diff:.2e} in {elapsed:.2f}s',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
