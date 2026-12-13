"""
Reference post-train compression baselines for `CompactInklingHS` under identical
parameter, `1x` Settled-KV cache, and distillation budgets:
1. `build_uniform_stride_freq_baseline`: Uniform-stride layer subsampling + router hit-frequency expert selection.
2. `build_static_weight_norm_baseline`: Data-free Frobenius weight-norm layer and expert selection.
"""
from __future__ import annotations

import torch

from inkling_hs.config import CompactHSConfig, InklingArchConfig
from inkling_hs.model_stub import CompactInklingHS
from inkling_hs.teacher import Inkling2Teacher


def _linspace_layer_ids(start: int, end: int, k: int) -> tuple[int, ...]:
    span = end - start
    assert 1 <= k <= span
    if k == 1:
        return (start,)
    idxs = [start + int(round(i * (span - 1) / (k - 1))) for i in range(k)]
    dedup: list[int] = []
    for x in idxs:
        while x in dedup and x + 1 < end:
            x += 1
        dedup.append(x)
    return tuple(sorted(dedup))


def _copy_block_weights_uncalibrated(
    teacher: Inkling2Teacher,
    student: CompactInklingHS,
    expert_scores_by_layer: dict[int, torch.Tensor],
    device: str | torch.device,
    dtype: torch.dtype,
) -> None:
    for s_blk in [*student.prelude, *student.core, *student.coda]:
        src_id = s_blk.source_layer_id
        t_blk = teacher.layers[src_id]
        s_blk.attn.load_state_dict(t_blk.attn.state_dict())
        s_blk.attn.to(device=device, dtype=dtype)
        s_blk.attn_sconv.load_state_dict(t_blk.attn_sconv.state_dict())
        s_blk.attn_sconv.to(device=device, dtype=dtype)
        s_blk.mlp_sconv.load_state_dict(t_blk.mlp_sconv.state_dict())
        s_blk.mlp_sconv.to(device=device, dtype=dtype)
        if s_blk.is_local:
            s_blk.attn_norm.weight.data = t_blk.attn_norm.weight.data.float().to(device).clone()
        else:
            s_blk.q_input_norm.weight.data = t_blk.q_input_norm.weight.data.float().to(device).clone()
            s_blk.k_input_norm.weight.data = t_blk.k_input_norm.weight.data.float().to(device).clone()
            s_blk.v_input_norm.weight.data = t_blk.v_input_norm.weight.data.float().to(device).clone()
        s_blk.mlp_norm.weight.data = t_blk.mlp_norm.weight.data.float().to(device).clone()

        scores = expert_scores_by_layer[src_id]
        t_moe = t_blk.feed_forward
        if student.cfg.ffn_mode == "moe":
            s_moe = s_blk.ffn
            keep = torch.topk(scores, k=s_moe.num_experts).indices.sort().values.to(t_moe.w1.device)
            s_moe.router_gate.weight.data.copy_(t_moe.router_gate.weight.data.index_select(0, keep).to(device, dtype))
            s_moe.expert_bias.data = t_moe.expert_bias.data.index_select(0, keep).float().to(device).clone()
            s_moe.w1.data.copy_(t_moe.w1.data.index_select(0, keep).to(device, dtype))
            s_moe.w2.data.copy_(t_moe.w2.data.index_select(0, keep).to(device, dtype))
            s_moe.w3.data.copy_(t_moe.w3.data.index_select(0, keep).to(device, dtype))
        else:
            s_ffn = s_blk.ffn
            k_pick = s_ffn.hidden_dim // t_moe.hidden_dim
            keep = torch.topk(scores, k=k_pick).indices.tolist()
            s_ffn.w_gate.weight.data.copy_(torch.cat([t_moe.w1[e].data for e in keep], dim=0).to(device, dtype))
            s_ffn.w_up.weight.data.copy_(torch.cat([t_moe.w3[e].data for e in keep], dim=0).to(device, dtype))
            s_ffn.w_down.weight.data.copy_(
                (torch.cat([t_moe.w2[e].data for e in keep], dim=1) / float(k_pick)).to(device, dtype)
            )


@torch.no_grad()
def build_uniform_stride_freq_baseline(
    teacher: Inkling2Teacher,
    base_cfg: CompactHSConfig,
    kept_old_ids: torch.Tensor,
    calib_sequences: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> CompactInklingHS:
    """Baseline A: Uniform-stride layer selection + Pass-0 router gate hit-frequency expert pruning."""
    arch: InklingArchConfig = teacher.arch
    pre_ids = _linspace_layer_ids(0, arch.core_start, len(base_cfg.prelude_layer_ids))
    core_ids = _linspace_layer_ids(arch.core_start, arch.core_end, len(base_cfg.core_layer_ids))
    coda_ids = _linspace_layer_ids(arch.core_end, arch.num_layers, len(base_cfg.coda_layer_ids))

    cfg = CompactHSConfig(
        **{
            **base_cfg.to_dict(),
            "name": f"{base_cfg.name}_uniform_stride",
            "prelude_layer_ids": pre_ids,
            "core_layer_ids": core_ids,
            "coda_layer_ids": coda_ids,
        }
    )
    student = CompactInklingHS(cfg).to(device=device, dtype=dtype)
    student.embed_norm.weight.data = teacher.embed_norm.weight.data.float().to(device).clone()
    student.norm.weight.data = teacher.norm.weight.data.float().to(device).clone()

    k_ids = kept_old_ids[: cfg.unpadded_vocab_size].clamp(0, arch.unpadded_vocab_size - 1).to(
        teacher.tok_embeddings.weight.device
    )
    student.tok_embeddings.weight.data.zero_()
    student.output.weight.data.zero_()
    student.tok_embeddings.weight.data[: cfg.unpadded_vocab_size].copy_(
        teacher.tok_embeddings.weight.data.index_select(0, k_ids).to(device, dtype)
    )
    student.output.weight.data[: cfg.unpadded_vocab_size].copy_(
        teacher.lm_head.weight.data.index_select(0, k_ids).to(device, dtype)
    )

    # Estimate Pass-0 router frequency from token embeddings directly
    x_probe = torch.cat([teacher.embed_norm(teacher.tok_embeddings(toks.to(k_ids.device))).float() for toks, _ in calib_sequences], dim=0)
    freq_scores: dict[int, torch.Tensor] = {}
    for lid in cfg.all_source_layer_ids:
        moe = teacher.layers[lid].feed_forward
        sc = torch.sigmoid(torch.nn.functional.linear(x_probe, moe.router_gate.weight.float())) + moe.expert_bias.float()
        top_i = torch.topk(sc, k=moe.top_k, dim=-1).indices.reshape(-1)
        freq_scores[lid] = torch.bincount(top_i, minlength=moe.num_experts).float().cpu()

    _copy_block_weights_uncalibrated(teacher, student, freq_scores, device, dtype)
    student.ensure_fp32_precision_submodules()
    student.project_row_norms()
    return student


@torch.no_grad()
def build_static_weight_norm_baseline(
    teacher: Inkling2Teacher,
    base_cfg: CompactHSConfig,
    kept_old_ids: torch.Tensor,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> CompactInklingHS:
    """Baseline B: Data-free static Frobenius weight-norm layer & expert selection."""
    arch: InklingArchConfig = teacher.arch
    layer_norms: dict[int, float] = {}
    exp_norms: dict[int, torch.Tensor] = {}
    for lid, blk in enumerate(teacher.layers):
        moe = blk.feed_forward
        e_score = moe.w2.float().flatten(1).norm(dim=-1) * (
            moe.w1.float().flatten(1).norm(dim=-1) + moe.w3.float().flatten(1).norm(dim=-1)
        )
        exp_norms[lid] = e_score.cpu()
        attn_score = blk.attn.wo_ud.weight.float().norm().item()
        layer_norms[lid] = float(e_score.mean().item()) + attn_score

    def _top_norm_ids(s: int, e: int, k: int) -> tuple[int, ...]:
        ranked = sorted(range(s, e), key=lambda i: (-layer_norms[i], i))
        return tuple(sorted(ranked[:k]))

    cfg = CompactHSConfig(
        **{
            **base_cfg.to_dict(),
            "name": f"{base_cfg.name}_weight_norm",
            "prelude_layer_ids": _top_norm_ids(0, arch.core_start, len(base_cfg.prelude_layer_ids)),
            "core_layer_ids": _top_norm_ids(arch.core_start, arch.core_end, len(base_cfg.core_layer_ids)),
            "coda_layer_ids": _top_norm_ids(arch.core_end, arch.num_layers, len(base_cfg.coda_layer_ids)),
        }
    )
    student = CompactInklingHS(cfg).to(device=device, dtype=dtype)
    student.embed_norm.weight.data = teacher.embed_norm.weight.data.float().to(device).clone()
    student.norm.weight.data = teacher.norm.weight.data.float().to(device).clone()

    k_ids = kept_old_ids[: cfg.unpadded_vocab_size].clamp(0, arch.unpadded_vocab_size - 1).to(
        teacher.tok_embeddings.weight.device
    )
    student.tok_embeddings.weight.data.zero_()
    student.output.weight.data.zero_()
    student.tok_embeddings.weight.data[: cfg.unpadded_vocab_size].copy_(
        teacher.tok_embeddings.weight.data.index_select(0, k_ids).to(device, dtype)
    )
    student.output.weight.data[: cfg.unpadded_vocab_size].copy_(
        teacher.lm_head.weight.data.index_select(0, k_ids).to(device, dtype)
    )

    _copy_block_weights_uncalibrated(teacher, student, exp_norms, device, dtype)
    student.ensure_fp32_precision_submodules()
    student.project_row_norms()
    return student
