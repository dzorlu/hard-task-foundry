from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from inkling_hs.config import CompactHSConfig, InklingArchConfig

_RMS_EPS = 1e-6

# Pretrained hypersphere row-norm projection regex (excludes HC4Mixer and BottleneckedGatedDelta)
_ROW_NORM_PARAM = re.compile(
    r"(?:^tok_embeddings\.weight|^output\.weight"
    r"|\.attn\.(?:wq_du|wk_dv|wv_dv|wr_du|gate_attn|attn_sink_proj|wo_ud)\.weight"
    r"|\.ffn\.(?:router_gate\.weight|w1|w2|w3|w_gate\.weight|w_up\.weight|w_down\.weight))$"
)


def unit_rms_norm(x: torch.Tensor, eps: float = _RMS_EPS) -> torch.Tensor:
    """Parameter-free RMS normalization returning same dtype as input (fp32 internal)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class InklingRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = _RMS_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = x.dtype if out_dtype is None else out_dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()
        return normed.to(target_dtype)


class Fp32OutLinear(nn.Linear):
    """Linear layer executing GEMM in input dtype (on CUDA) and returning fp32."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if x_2d.is_cuda and x_2d.dtype in (torch.bfloat16, torch.float16):
            out = F.linear(x_2d, self.weight.to(x_2d.dtype)).float()
        else:
            out = F.linear(x_2d.float(), self.weight.float())
        return out.view(*orig_shape[:-1], self.out_features)


class QKL2Clip(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, threshold: float, learnable_scale: bool):
        super().__init__()
        self.threshold = threshold
        if learnable_scale:
            self.scale = nn.Parameter(torch.ones(num_heads, head_dim, dtype=torch.float32))
        else:
            self.register_parameter("scale", None)

    def forward(self, x_thd: torch.Tensor, output_scale_t: torch.Tensor | None = None) -> torch.Tensor:
        val = x_thd.float()
        if self.scale is not None:
            val = val * self.scale.float()
        norm = torch.linalg.vector_norm(val, dim=-1, keepdim=True)
        out = (val * (self.threshold / (norm + _RMS_EPS)).clamp(max=1.0)).to(x_thd.dtype)
        if output_scale_t is not None:
            out = (out.float() * output_scale_t.view(-1, 1, 1)).to(x_thd.dtype)
        return out


class RelLogitsProj(nn.Module):
    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.proj = nn.Parameter(torch.zeros(d_rel, rel_extent))

    def forward(self, r_thr: torch.Tensor) -> torch.Tensor:
        return torch.einsum("thd,de->the", r_thr.float(), self.proj.float()).to(r_thr.dtype)


class SoftcappedSwiGLU(nn.Module):
    def __init__(self, gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.gate_cap = gate_cap
        self.up_cap = up_cap

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gf, uf = gate.float(), up.float()
        cg = self.gate_cap * torch.tanh(gf / self.gate_cap) if self.gate_cap > 0 else gf
        cu = self.up_cap * torch.tanh(uf / self.up_cap) if self.up_cap > 0 else uf
        return (cg * torch.sigmoid(gf) * cu).to(gate.dtype)


class ShortConv(nn.Module):
    """4-tap causal depthwise conv with residual tap, supporting 1x Settled-SConv cache & replay."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 4,
        dynamic: bool = False,
        n_heads: int = 1,
        dynamic_input_dim: int = 0,
    ):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dynamic = dynamic
        self.n_heads = n_heads
        if dynamic:
            self.static_w = nn.Parameter(torch.zeros(kernel_size, channels))
            self.weight_proj = nn.Parameter(torch.zeros(n_heads * kernel_size, dynamic_input_dim))
            self.scale = (2 * kernel_size + 1) ** -0.5
        else:
            self.weight = nn.Parameter(torch.zeros(channels, 1, kernel_size))
            self.scale = (kernel_size + 1) ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        dynamic_input: torch.Tensor | None = None,
        *,
        prev_lags: torch.Tensor | None = None,
        settled_source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_f = x.float()
        src_f = x_f if settled_source is None else settled_source.float()
        width = self.kernel_size

        if self.dynamic:
            assert dynamic_input is not None
            dyn = F.linear(dynamic_input.float(), self.weight_proj.float())
            dyn = dyn.view(x.shape[0], self.n_heads, width)
            static = self.static_w.float()
            head_dim = x.shape[-1] // self.n_heads
        else:
            static = self.weight.squeeze(1).float()

        t_len = x_f.shape[0]
        hist = width - 1
        is_batched_1tok = prev_lags is not None and prev_lags.ndim == 3
        if prev_lags is not None and not is_batched_1tok:
            full_src = torch.cat([prev_lags.float(), src_f], dim=0)
        else:
            full_src = None

        acc = x_f
        for lag in range(width):
            if lag == 0:
                shifted = x_f
            elif is_batched_1tok:
                assert prev_lags is not None
                shifted = prev_lags[:, hist - lag, :].float()
            else:
                if full_src is not None:
                    shifted = full_src[hist - lag : hist - lag + t_len]
                elif t_len > lag:
                    shifted = F.pad(src_f[:-lag], (0, 0, lag, 0))
                else:
                    shifted = torch.zeros_like(src_f)

            # Zero out lags that cross a document boundary (positions < lag crossed pos == 0)
            shifted = shifted * (positions >= lag).unsqueeze(-1)
            if self.dynamic:
                kernel = static[lag] + dyn[:, :, lag].repeat_interleave(head_dim, dim=-1)
            else:
                kernel = static[:, width - 1 - lag]
            acc = acc + shifted * kernel
        return (acc * self.scale).to(x.dtype)

    @staticmethod
    def update_lags(prev_lags: torch.Tensor | None, x_settled: torch.Tensor, kernel_size: int = 4) -> torch.Tensor:
        hist = kernel_size - 1
        if prev_lags is None:
            buf = torch.zeros(hist, x_settled.shape[-1], dtype=x_settled.dtype, device=x_settled.device)
        else:
            buf = prev_lags
        joined = torch.cat([buf, x_settled], dim=0)
        return joined[-hist:].contiguous()


@dataclass
class PackedDocs:
    """Tracks document IDs and continuous intra-document positions for packed or cached sequences."""

    positions: torch.Tensor
    doc_ids: torch.Tensor
    log_scaling_tau: torch.Tensor
    kv_positions: torch.Tensor
    kv_doc_ids: torch.Tensor

    @classmethod
    def build(
        cls,
        positions: torch.Tensor,
        *,
        n_floor: int = 8192,
        alpha: float = 0.1,
        doc_ids: torch.Tensor | None = None,
        prefix_positions: torch.Tensor | None = None,
        prefix_doc_ids: torch.Tensor | None = None,
    ) -> "PackedDocs":
        if doc_ids is None:
            if prefix_doc_ids is not None and prefix_doc_ids.numel() > 0:
                last_doc = int(prefix_doc_ids[-1].item())
                starts = (positions == 0).int()
                doc_ids = last_doc + torch.cumsum(starts, dim=0)
            else:
                doc_ids = torch.cumsum((positions == 0).int(), dim=0) - 1
        tau = 1.0 + alpha * torch.log(torch.clamp((positions + 1).float() / n_floor, min=1.0))

        if prefix_positions is not None and prefix_positions.numel() > 0:
            assert prefix_doc_ids is not None
            kv_pos = torch.cat([prefix_positions, positions], dim=0)
            kv_doc = torch.cat([prefix_doc_ids, doc_ids], dim=0)
        else:
            kv_pos = positions
            kv_doc = doc_ids

        return cls(
            positions=positions,
            doc_ids=doc_ids,
            log_scaling_tau=tau,
            kv_positions=kv_pos,
            kv_doc_ids=kv_doc,
        )


def eager_relative_attention(
    q_thd: torch.Tensor,
    k_tkd: torch.Tensor,
    v_tkd: torch.Tensor,
    rel_the: torch.Tensor,
    docs: PackedDocs,
    *,
    window: int | None,
    scale: float,
    strictly_past_only: bool = False,
    q_tile_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact memory-bounded GQA relative attention returning `(out fp32 [T_q, H, D], lse fp32 [T_q, H])`."""
    tq, n_heads, head_dim = q_thd.shape
    tk, n_kv_heads, _ = k_tkd.shape
    gqa_rep = n_heads // n_kv_heads
    extent = rel_the.shape[-1]

    k_perm = k_tkd.float().permute(1, 2, 0).contiguous()  # [H_kv, D, T_kv]
    v_perm = v_tkd.float().permute(1, 0, 2).contiguous()  # [H_kv, T_kv, D]

    kv_pos_row = docs.kv_positions.unsqueeze(0)
    kv_doc_row = docs.kv_doc_ids.unsqueeze(0)

    step = q_tile_size if (tq * tk > 262_144 and tq > q_tile_size) else max(1, tq)
    out_chunks: list[torch.Tensor] = []
    lse_chunks: list[torch.Tensor] = []

    for qs in range(0, tq, step):
        qe = min(qs + step, tq)
        m = qe - qs

        q_sub = q_thd[qs:qe].float().view(m, n_kv_heads, gqa_rep, head_dim)
        q_grp = q_sub.permute(1, 2, 0, 3).reshape(n_kv_heads, gqa_rep * m, head_dim)
        scores = torch.bmm(q_grp, k_perm).view(n_heads, m, tk) * scale

        q_pos = docs.positions[qs:qe].unsqueeze(1)
        distance = q_pos - kv_pos_row
        same_doc = docs.doc_ids[qs:qe].unsqueeze(1) == kv_doc_row
        valid = (same_doc & (distance > 0)) if strictly_past_only else (same_doc & (distance >= 0))
        if window is not None:
            valid = valid & (distance <= window)

        clamped_dist = distance.clamp(0, extent - 1)
        rel_sub = rel_the[qs:qe].float().permute(1, 0, 2)
        bias = torch.gather(rel_sub, dim=-1, index=clamped_dist.unsqueeze(0).expand(n_heads, -1, -1))
        in_rel = (distance >= 0) & (distance < extent)
        scores = torch.where(in_rel.unsqueeze(0), scores + bias, scores)

        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
        probs = torch.where(valid.unsqueeze(0), torch.exp(scores - safe_lse.unsqueeze(-1)), torch.zeros_like(scores))

        p_grp = probs.view(n_kv_heads, gqa_rep * m, tk)
        o_grp = torch.bmm(p_grp, v_perm).view(n_kv_heads, gqa_rep, m, head_dim)
        out_sub = o_grp.permute(2, 0, 1, 3).reshape(m, n_heads, head_dim)
        out_chunks.append(out_sub)
        lse_chunks.append(lse.permute(1, 0))

    return torch.cat(out_chunks, dim=0).contiguous(), torch.cat(lse_chunks, dim=0).contiguous()


def settled_kv_online_lse_attention(
    q_thd: torch.Tensor,
    k_live_tkd: torch.Tensor,
    v_live_tkd: torch.Tensor,
    k_settled_tkd: torch.Tensor,
    v_settled_tkd: torch.Tensor,
    rel_the: torch.Tensor,
    docs: PackedDocs,
    *,
    window: int | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Parallel training counterpart of 1x Settled-KV autoregressive decoding."""
    n_heads = q_thd.shape[1]
    n_kv_heads = k_live_tkd.shape[1]
    gqa_rep = n_heads // n_kv_heads

    out_past, lse_past = eager_relative_attention(
        q_thd, k_settled_tkd, v_settled_tkd, rel_the, docs,
        window=window, scale=scale, strictly_past_only=True,
    )
    k_self = k_live_tkd.repeat_interleave(gqa_rep, dim=1).float() if gqa_rep > 1 else k_live_tkd.float()
    v_self = v_live_tkd.repeat_interleave(gqa_rep, dim=1).float() if gqa_rep > 1 else v_live_tkd.float()
    score_self = (q_thd.float() * k_self).sum(dim=-1) * scale + rel_the[:, :, 0].float()

    lse_total = torch.logaddexp(lse_past, score_self)
    w_past = torch.where(torch.isfinite(lse_past), torch.exp(lse_past - lse_total), torch.zeros_like(lse_total))
    w_self = torch.exp(score_self - lse_total)
    out_total = w_past.unsqueeze(-1) * out_past + w_self.unsqueeze(-1) * v_self
    return out_total, lse_total


@dataclass
class LayerInferenceCache:
    """Holds 1x Settled-KV + 1x Settled-SConv state for one physical layer."""

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    doc_ids: torch.Tensor | None = None
    k_sconv_lags: torch.Tensor | None = None
    v_sconv_lags: torch.Tensor | None = None
    attn_sconv_lags: torch.Tensor | None = None
    mlp_sconv_lags: torch.Tensor | None = None

    def commit(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_new: torch.Tensor,
        doc_new: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        attn_raw: torch.Tensor,
        mlp_raw: torch.Tensor,
        max_kv_keep: int | None = None,
    ) -> None:
        self.k = k_new if self.k is None else torch.cat([self.k, k_new], dim=0)
        self.v = v_new if self.v is None else torch.cat([self.v, v_new], dim=0)
        self.positions = pos_new if self.positions is None else torch.cat([self.positions, pos_new], dim=0)
        self.doc_ids = doc_new if self.doc_ids is None else torch.cat([self.doc_ids, doc_new], dim=0)
        if max_kv_keep is not None and self.k.shape[0] > max_kv_keep:
            self.k = self.k[-max_kv_keep:].contiguous()
            self.v = self.v[-max_kv_keep:].contiguous()
            self.positions = self.positions[-max_kv_keep:].contiguous()
            self.doc_ids = self.doc_ids[-max_kv_keep:].contiguous()
        self.k_sconv_lags = ShortConv.update_lags(self.k_sconv_lags, k_raw)
        self.v_sconv_lags = ShortConv.update_lags(self.v_sconv_lags, v_raw)
        self.attn_sconv_lags = ShortConv.update_lags(self.attn_sconv_lags, attn_raw)
        self.mlp_sconv_lags = ShortConv.update_lags(self.mlp_sconv_lags, mlp_raw)


class InklingAttention(nn.Module):
    """Exact Inkling-2-Mini attention supporting standard parallel, Settled-KV replay, and cached decode."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        d_rel: int,
        rel_extent: int,
        is_local: bool,
        sliding_window: int,
        qk_clip: float,
        rel_clip: float,
        sconv_kernel_size: int = 4,
        v_norm_eps: float = _RMS_EPS,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.d_rel = d_rel
        self.is_local = is_local
        self.sliding_window = sliding_window
        self.window = sliding_window - 1 if is_local else None
        self.v_norm_eps = v_norm_eps

        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        self.wq_du = nn.Linear(dim, q_dim, bias=False)
        self.wk_dv = nn.Linear(dim, kv_dim, bias=False)
        self.wv_dv = nn.Linear(dim, kv_dim, bias=False)
        self.wr_du = nn.Linear(dim, n_heads * d_rel, bias=False)
        self.gate_attn = nn.Linear(dim, q_dim, bias=False)
        self.attn_sink_proj = nn.Linear(dim, n_heads, bias=False)
        self.wo_ud = nn.Linear(q_dim, dim, bias=False)

        self.k_sconv = ShortConv(
            kv_dim, sconv_kernel_size, dynamic=not is_local, n_heads=n_kv_heads, dynamic_input_dim=dim
        )
        self.v_sconv = ShortConv(
            kv_dim, sconv_kernel_size, dynamic=not is_local, n_heads=n_kv_heads, dynamic_input_dim=dim
        )
        self.q_l2_clip = QKL2Clip(n_heads, head_dim, qk_clip, learnable_scale=True)
        self.k_l2_clip = QKL2Clip(n_kv_heads, head_dim, qk_clip, learnable_scale=False)
        self.rel_l2_clip = QKL2Clip(n_heads, d_rel, rel_clip, learnable_scale=True)
        self.rel_logits_proj = RelLogitsProj(d_rel, sliding_window if is_local else rel_extent)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        docs: PackedDocs,
        *,
        cache: LayerInferenceCache | None = None,
        settled_replay: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        t = q_in.shape[0]
        q = self.wq_du(q_in)
        k_raw = self.wk_dv(k_in)
        v_raw = self.wv_dv(v_in)
        r = self.wr_du(q_in)
        gate = self.gate_attn(q_in)
        sinks = self.attn_sink_proj(q_in)

        dyn_k, dyn_v = (None, None) if self.is_local else (k_in, v_in)
        k_lags = None if cache is None else cache.k_sconv_lags
        v_lags = None if cache is None else cache.v_sconv_lags
        k_set_src = None if settled_replay is None else settled_replay["k_raw"]
        v_set_src = None if settled_replay is None else settled_replay["v_raw"]

        k = self.k_sconv(k_raw, docs.positions, dyn_k, prev_lags=k_lags, settled_source=k_set_src)
        v = self.v_sconv(v_raw, docs.positions, dyn_v, prev_lags=v_lags, settled_source=v_set_src)

        tau = None if self.is_local else docs.log_scaling_tau
        q = self.q_l2_clip(q.view(t, self.n_heads, self.head_dim), tau)
        k = self.k_l2_clip(k.view(t, self.n_kv_heads, self.head_dim))
        v = v.view(t, self.n_kv_heads, self.head_dim)
        vf = v.float()
        v = (vf * torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + self.v_norm_eps)).to(v.dtype)

        r = self.rel_l2_clip(r.view(t, self.n_heads, self.d_rel), tau)
        rel = self.rel_logits_proj(r)
        scale = self.head_dim ** -0.5

        if settled_replay is not None:
            out, lse = settled_kv_online_lse_attention(
                q, k, v, settled_replay["k"], settled_replay["v"], rel, docs, window=self.window, scale=scale
            )
        elif cache is not None and cache.k is not None:
            k_full = torch.cat([cache.k, k], dim=0)
            v_full = torch.cat([cache.v, v], dim=0)
            out, lse = eager_relative_attention(q, k_full, v_full, rel, docs, window=self.window, scale=scale)
        else:
            out, lse = eager_relative_attention(q, k, v, rel, docs, window=self.window, scale=scale)

        sink_scale = torch.sigmoid(lse.float() - sinks.float())
        out = out * torch.sigmoid(gate.float()).view_as(out) * sink_scale.unsqueeze(-1)
        proj_out = self.wo_ud(out.reshape(t, -1).to(q_in.dtype))
        state = {"k": k, "v": v, "k_raw": k_raw, "v_raw": v_raw}
        return proj_out, state


class CompactMoEFFN(nn.Module):
    """
    Sigmoid top-k routed SoftcappedSwiGLU MoE using TorchTitan / `miles` split expert parameters:
    - `w1`: [E, hidden_dim, dim] (gate projection)
    - `w2`: [E, dim, hidden_dim] (down projection)
    - `w3`: [E, hidden_dim, dim] (up projection)
    - `route_scale_buf`: persistent fp32 scalar buffer (when `persist_route_scale=True`)
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int,
        top_k: int,
        route_scale: float = 8.0,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        persist_route_scale: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self._route_scale_float = float(route_scale)
        if persist_route_scale:
            self.register_buffer(
                "route_scale_buf",
                torch.tensor(float(route_scale), dtype=torch.float32),
                persistent=True,
            )
        else:
            self.route_scale_buf = None
        self.act = SoftcappedSwiGLU(gate_cap=gate_cap, up_cap=up_cap)

        self.router_gate = nn.Linear(dim, num_experts, bias=False)
        self.expert_bias = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32))
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))
        self.w2 = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
        self.w3 = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))
        self.reset_parameters()

    @property
    def route_scale(self) -> float:
        if self.route_scale_buf is not None and not self.route_scale_buf.is_meta:
            return float(self.route_scale_buf.item())
        return self._route_scale_float

    @property
    def current_route_scale(self) -> float:
        return self.route_scale

    def set_route_scale(self, value: float) -> None:
        self._route_scale_float = float(value)
        if self.route_scale_buf is not None and not self.route_scale_buf.is_meta:
            self.route_scale_buf.fill_(float(value))

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.router_gate.weight, std=0.02)
        nn.init.zeros_(self.expert_bias)
        nn.init.trunc_normal_(self.w1, std=0.02)
        nn.init.trunc_normal_(self.w2, std=0.02)
        nn.init.trunc_normal_(self.w3, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.sigmoid(F.linear(x.float(), self.router_gate.weight.float()))
        sel_scores = scores + self.expert_bias.float()
        top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices
        raw_top = scores.gather(-1, top_idx)
        scale_t = self.route_scale_buf.float() if self.route_scale_buf is not None else self._route_scale_float
        weights = scale_t * (raw_top / (raw_top.sum(dim=-1, keepdim=True) + 1e-9))

        out = torch.zeros_like(x, dtype=torch.float32)
        xf = x.float()
        for e in range(self.num_experts):
            hit = top_idx == e
            if not hit.any():
                continue
            tok_idx, slot_idx = hit.nonzero(as_tuple=True)
            xe = xf.index_select(0, tok_idx)
            gate = F.linear(xe, self.w1[e].float())
            up = F.linear(xe, self.w3[e].float())
            h = self.act(gate, up)
            ye = F.linear(h, self.w2[e].float())
            we = weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, ye * we)
        return out.to(x.dtype)


class ConsolidatedDenseFFN(nn.Module):
    """Kim et al. diversity-consolidated dense SoftcappedSwiGLU FFN."""

    def __init__(self, dim: int, hidden_dim: int, gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.act = SoftcappedSwiGLU(gate_cap=gate_cap, up_cap=up_cap)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.w_gate(x), self.w_up(x))
        return self.w_down(h)


class HC4Mixer(nn.Module):
    """Unconstrained 4-lane Hyper-Connection mixer (fp32 precision)."""

    def __init__(self, dim: int, n_lanes: int = 4, n_reads: int = 1):
        super().__init__()
        assert n_lanes == 4, "HC4 asymmetric anchor+carry+scratch layout expects n_lanes == 4"
        self.dim = dim
        self.n_lanes = n_lanes
        self.n_reads = n_reads

        a_init = torch.tensor([[0.5, 0.5, 0.02, -0.02]], dtype=torch.float32).repeat(n_reads, 1)
        self.a_base = nn.Parameter(a_init)
        self.s_a = nn.Parameter(torch.zeros(n_reads, n_lanes, dtype=torch.float32))
        self.W_a = nn.Parameter(torch.empty(n_reads, n_lanes, dim, dtype=torch.float32))

        self.M_base = nn.Parameter(torch.eye(n_lanes, dtype=torch.float32))
        self.s_m = nn.Parameter(torch.zeros(n_lanes, n_lanes, dtype=torch.float32))
        self.W_m = nn.Parameter(torch.empty(n_lanes, dim, dtype=torch.float32))

        self.b_base = nn.Parameter(torch.tensor([0.0, 0.35, 0.04, -0.04], dtype=torch.float32))
        self.s_b = nn.Parameter(torch.zeros(n_lanes, dtype=torch.float32))
        self.W_b = nn.Parameter(torch.empty(n_lanes, dim, dtype=torch.float32))
        self.reset_dynamic_weights()

    def reset_dynamic_weights(self) -> None:
        nn.init.normal_(self.W_a, std=0.02 / math.sqrt(self.dim))
        nn.init.normal_(self.W_m, std=0.02 / math.sqrt(self.dim))
        nn.init.normal_(self.W_b, std=0.02 / math.sqrt(self.dim))

    def read(self, H: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        Hn = unit_rms_norm(H.float())
        dot_a = torch.einsum("tnd,rnd->trn", Hn, self.W_a.float())
        a = self.a_base.float().unsqueeze(0) + (0.01 + self.s_a.float().unsqueeze(0)) * torch.tanh(dot_a)
        mixed = torch.einsum("trn,tnd->trd", a, Hn)
        xs = [unit_rms_norm(mixed[:, r, :]).to(H.dtype) for r in range(self.n_reads)]
        return xs, Hn

    def write(self, H: torch.Tensor, Hn: torch.Tensor, x_ctx: torch.Tensor, u_out: torch.Tensor) -> torch.Tensor:
        xn = unit_rms_norm(x_ctx.float())
        un = u_out.float()
        Hf = H.float()

        m_dyn = torch.tanh(torch.einsum("tnd,md->tnm", Hn, self.W_m.float()))
        M = self.M_base.float().unsqueeze(0) + (0.01 + self.s_m.float().unsqueeze(0)) * m_dyn

        b_dyn = torch.tanh(F.linear(xn, self.W_b.float()))
        b = self.b_base.float().unsqueeze(0) + (0.01 + self.s_b.float().unsqueeze(0)) * b_dyn

        H_next = torch.einsum("tij,tjd->tid", M, Hf) + b.unsqueeze(-1) * un.unsqueeze(1)
        return unit_rms_norm(H_next).to(H.dtype)


class BottleneckedGatedDelta(nn.Module):
    """Query-decoupled fp32 Gated-Delta cell operating on per-token [T, delta_rows, delta_dim] loop memory."""

    def __init__(self, dim: int, delta_rows: int = 8, delta_dim: int = 32):
        super().__init__()
        self.dim = dim
        self.delta_rows = delta_rows
        self.delta_dim = delta_dim

        self.w_down = nn.Linear(dim, delta_dim, bias=False)
        self.w_up = nn.Linear(delta_dim, dim, bias=False)
        self.w_k = nn.Linear(dim, delta_rows, bias=False)
        self.w_q = nn.Linear(dim, delta_rows, bias=False)
        self.w_alpha = nn.Linear(dim, delta_rows, bias=True)
        self.w_beta = nn.Linear(dim, 1, bias=True)
        self.w_g = nn.Linear(dim, 1, bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.w_down.weight, gain=1.0)
        nn.init.orthogonal_(self.w_up.weight, gain=0.1)
        nn.init.normal_(self.w_k.weight, std=0.02 / math.sqrt(self.dim))
        nn.init.normal_(self.w_q.weight, std=0.02 / math.sqrt(self.dim))
        nn.init.zeros_(self.w_alpha.weight)
        nn.init.constant_(self.w_alpha.bias, 1.5)
        nn.init.zeros_(self.w_beta.weight)
        nn.init.constant_(self.w_beta.bias, -0.5)
        nn.init.zeros_(self.w_g.weight)
        nn.init.constant_(self.w_g.bias, 0.05)

    def forward(
        self,
        v_out: torch.Tensor,
        q_ctx: torch.Tensor,
        S_fp32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vn = unit_rms_norm(v_out.float())
        qn = unit_rms_norm(q_ctx.float())

        v_small = F.linear(v_out.float(), self.w_down.weight.float())
        k = F.normalize(F.linear(vn, self.w_k.weight.float()), p=2, dim=-1)
        q = F.normalize(F.linear(qn, self.w_q.weight.float()), p=2, dim=-1)

        alpha = torch.sigmoid(F.linear(vn, self.w_alpha.weight.float(), self.w_alpha.bias.float()))
        beta = torch.sigmoid(F.linear(vn, self.w_beta.weight.float(), self.w_beta.bias.float()))

        S_dec = alpha.unsqueeze(-1) * S_fp32
        pred = torch.einsum("tr,trd->td", k, S_dec)
        err = v_small - pred
        S_new = S_dec + (beta * k).unsqueeze(-1) * err.unsqueeze(1)

        mem_small = torch.einsum("tr,trd->td", q, S_new)
        mem_full = F.linear(mem_small, self.w_up.weight.float())
        g = torch.tanh(F.linear(qn, self.w_g.weight.float(), self.w_g.bias.float()))
        u_out = (v_out.float() + g * mem_full).to(v_out.dtype)
        return u_out, S_new


def token_delta_s(
    S_attn_now: torch.Tensor,
    S_mlp_now: torch.Tensor,
    S_attn_prev: torch.Tensor,
    S_mlp_prev: torch.Tensor,
) -> torch.Tensor:
    da_num = (S_attn_now - S_attn_prev).flatten(1).norm(dim=-1)
    da_den = S_attn_now.flatten(1).norm(dim=-1).clamp_min(1e-6)
    dm_num = (S_mlp_now - S_mlp_prev).flatten(1).norm(dim=-1)
    dm_den = S_mlp_now.flatten(1).norm(dim=-1).clamp_min(1e-6)
    return 0.5 * (da_num / da_den + dm_num / dm_den)


class CompactHSBlock(nn.Module):
    """Surgical Compact Inkling-HS block combining 4-lane HC4Mixer and optional fp32 Gated-Delta memory."""

    def __init__(self, cfg: CompactHSConfig, source_layer_id: int, *, has_delta: bool):
        super().__init__()
        self.source_layer_id = source_layer_id
        self.is_local = cfg.is_local_source(source_layer_id)
        self.has_delta = has_delta

        self.hc_attn = HC4Mixer(cfg.dim, n_lanes=cfg.n_lanes, n_reads=1 if self.is_local else 3)
        self.hc_mlp = HC4Mixer(cfg.dim, n_lanes=cfg.n_lanes, n_reads=1)

        self.attn = InklingAttention(
            dim=cfg.dim,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            d_rel=cfg.d_rel,
            rel_extent=cfg.rel_extent,
            is_local=self.is_local,
            sliding_window=cfg.sliding_window,
            qk_clip=cfg.qk_clip,
            rel_clip=cfg.rel_clip,
            sconv_kernel_size=cfg.sconv_kernel_size,
        )
        if self.is_local:
            self.attn_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
        else:
            self.q_input_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
            self.k_input_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
            self.v_input_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)

        self.mlp_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
        if cfg.ffn_mode == "moe":
            self.ffn: nn.Module = CompactMoEFFN(
                dim=cfg.dim,
                hidden_dim=cfg.moe_hidden_dim,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                route_scale=cfg.route_scale,
                gate_cap=cfg.gate_cap,
                up_cap=cfg.up_cap,
                persist_route_scale=True,
            )
        elif cfg.ffn_mode == "dense":
            self.ffn = ConsolidatedDenseFFN(
                dim=cfg.dim,
                hidden_dim=cfg.dense_concat_k * cfg.moe_hidden_dim,
                gate_cap=cfg.gate_cap,
                up_cap=cfg.up_cap,
            )
        else:
            raise ValueError(f"Unsupported ffn_mode: {cfg.ffn_mode}")

        self.attn_sconv = ShortConv(cfg.dim, cfg.sconv_kernel_size)
        self.mlp_sconv = ShortConv(cfg.dim, cfg.sconv_kernel_size)

        if has_delta:
            self.delta_attn: BottleneckedGatedDelta | None = BottleneckedGatedDelta(
                cfg.dim, cfg.delta_rows, cfg.delta_dim
            )
            self.delta_mlp: BottleneckedGatedDelta | None = BottleneckedGatedDelta(
                cfg.dim, cfg.delta_rows, cfg.delta_dim
            )
        else:
            self.delta_attn = None
            self.delta_mlp = None

    def forward(
        self,
        H: torch.Tensor,
        docs: PackedDocs,
        S_attn: torch.Tensor | None = None,
        S_mlp: torch.Tensor | None = None,
        *,
        cache: LayerInferenceCache | None = None,
        settled_replay: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
        attn_reads, Hn_a = self.hc_attn.read(H)
        if self.is_local:
            x_q_ctx = attn_reads[0]
            q_in = k_in = v_in = self.attn_norm(x_q_ctx, out_dtype=H.dtype)
        else:
            x_q_ctx = attn_reads[0]
            q_in = self.q_input_norm(attn_reads[0], out_dtype=H.dtype)
            k_in = self.k_input_norm(attn_reads[1], out_dtype=H.dtype)
            v_in = self.v_input_norm(attn_reads[2], out_dtype=H.dtype)

        attn_raw, attn_state = self.attn(
            q_in, k_in, v_in, docs, cache=cache, settled_replay=settled_replay
        )
        attn_lags = None if cache is None else cache.attn_sconv_lags
        attn_set_src = None if settled_replay is None else settled_replay["attn_raw"]
        v_attn = self.attn_sconv(
            attn_raw, docs.positions, prev_lags=attn_lags, settled_source=attn_set_src
        )

        if self.has_delta and S_attn is not None and self.delta_attn is not None:
            u_attn, S_attn = self.delta_attn(v_attn, x_q_ctx, S_attn)
        else:
            u_attn = v_attn
        H = self.hc_attn.write(H, Hn_a, x_q_ctx, u_attn)

        mlp_reads, Hn_m = self.hc_mlp.read(H)
        x_m_ctx = mlp_reads[0]
        mlp_raw = self.ffn(self.mlp_norm(x_m_ctx, out_dtype=H.dtype))
        mlp_lags = None if cache is None else cache.mlp_sconv_lags
        mlp_set_src = None if settled_replay is None else settled_replay["mlp_raw"]
        v_mlp = self.mlp_sconv(
            mlp_raw, docs.positions, prev_lags=mlp_lags, settled_source=mlp_set_src
        )

        if self.has_delta and S_mlp is not None and self.delta_mlp is not None:
            u_mlp, S_mlp = self.delta_mlp(v_mlp, x_m_ctx, S_mlp)
        else:
            u_mlp = v_mlp
        H = self.hc_mlp.write(H, Hn_m, x_m_ctx, u_mlp)

        step_state = {
            **attn_state,
            "attn_raw": attn_raw,
            "mlp_raw": mlp_raw,
        }
        return H, S_attn, S_mlp, step_state


class CompactInklingHS(nn.Module):
    """
    Surgically compressed looped student language model (TorchTitan / `miles` layout):
    - `tok_embeddings`: [cfg.vocab_size, cfg.dim] (rows >= cfg.unpadded_vocab_size zeroed)
    - `prelude` -> elastic looped `core` (4-lane H + dual fp32 Gated-Delta S) -> `coda`
    - `output` (aliased as `.lm_head`): [cfg.vocab_size, cfg.dim] (rows >= cfg.unpadded_vocab_size zeroed)
    """

    def __init__(self, cfg: CompactHSConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)

        self.prelude = nn.ModuleList(
            [CompactHSBlock(cfg, lid, has_delta=False) for lid in cfg.prelude_layer_ids]
        )
        self.core = nn.ModuleList(
            [CompactHSBlock(cfg, lid, has_delta=True) for lid in cfg.core_layer_ids]
        )
        self.coda = nn.ModuleList(
            [CompactHSBlock(cfg, lid, has_delta=False) for lid in cfg.coda_layer_ids]
        )

        self.coda_read_weights = nn.Parameter(torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float32))
        self.norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
        self.output = Fp32OutLinear(cfg.dim, cfg.vocab_size)

        with torch.no_grad():
            if cfg.unpadded_vocab_size < cfg.vocab_size:
                self.tok_embeddings.weight.data[cfg.unpadded_vocab_size :].zero_()
                self.output.weight.data[cfg.unpadded_vocab_size :].zero_()

        self.pass_checkpointing: bool = False
        self._skip_lm_head: bool = False
        self.default_settled_replay_in_forward: bool = False
        self._row_norm_targets: dict[str, torch.Tensor] = {}

    @property
    def lm_head(self) -> Fp32OutLinear:
        return self.output

    def ensure_fp32_precision_submodules(self) -> "CompactInklingHS":
        """Ensures RMSNorms, QK-L2 clip scales, router biases/scales, HC4 mixers, and GatedDelta cells remain fp32."""
        self.embed_norm.weight.data = self.embed_norm.weight.data.float()
        self.norm.weight.data = self.norm.weight.data.float()
        self.coda_read_weights.data = self.coda_read_weights.data.float()
        for blk in [*self.prelude, *self.core, *self.coda]:
            blk.hc_attn.float()
            blk.hc_mlp.float()
            if blk.delta_attn is not None:
                blk.delta_attn.float()
            if blk.delta_mlp is not None:
                blk.delta_mlp.float()
            if blk.is_local:
                blk.attn_norm.weight.data = blk.attn_norm.weight.data.float()
            else:
                blk.q_input_norm.weight.data = blk.q_input_norm.weight.data.float()
                blk.k_input_norm.weight.data = blk.k_input_norm.weight.data.float()
                blk.v_input_norm.weight.data = blk.v_input_norm.weight.data.float()
            blk.mlp_norm.weight.data = blk.mlp_norm.weight.data.float()
            if blk.attn.q_l2_clip.scale is not None:
                blk.attn.q_l2_clip.scale.data = blk.attn.q_l2_clip.scale.data.float()
            if blk.attn.rel_l2_clip.scale is not None:
                blk.attn.rel_l2_clip.scale.data = blk.attn.rel_l2_clip.scale.data.float()
            if isinstance(blk.ffn, CompactMoEFFN):
                blk.ffn.expert_bias.data = blk.ffn.expert_bias.data.float()
                if blk.ffn.route_scale_buf is not None:
                    blk.ffn.route_scale_buf = blk.ffn.route_scale_buf.float()
        return self

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        doc_ids: torch.Tensor | None = None,
        num_passes: int | None = None,
        use_settled_replay: bool | None = None,
    ) -> torch.Tensor:
        if positions is None:
            positions = torch.arange(tokens.shape[0], dtype=torch.long, device=tokens.device)
        assert tokens.ndim == 1 and positions.ndim == 1, "CompactInklingHS operates on 1D packed sequences"
        rep = self.default_settled_replay_in_forward if use_settled_replay is None else use_settled_replay
        stages = self.forward_stages(
            tokens, positions, num_passes=num_passes, doc_ids=doc_ids, use_settled_replay=rep
        )
        if self._skip_lm_head:
            return stages["final_hidden"]
        return self.compute_logits(stages["final_hidden"])

    def init_highway_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        x0 = self.embed_norm(self.tok_embeddings(tokens))
        z = torch.zeros_like(x0)
        return torch.stack([x0, x0, z, z], dim=1)

    def readout_hidden(self, H: torch.Tensor) -> torch.Tensor:
        Hn = unit_rms_norm(H.float())
        mixed = torch.einsum("n,tnd->td", self.coda_read_weights.float(), Hn)
        return self.norm(mixed, out_dtype=H.dtype)

    def _run_block_maybe_ckpt(
        self,
        block: CompactHSBlock,
        H: torch.Tensor,
        docs: PackedDocs,
        S_attn: torch.Tensor | None = None,
        S_mlp: torch.Tensor | None = None,
        settled_rep: dict[str, torch.Tensor] | None = None,
        use_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if not use_ckpt:
            H_out, Sa_out, Sm_out, _ = block(H, docs, S_attn, S_mlp, settled_replay=settled_rep)
            return H_out, Sa_out, Sm_out

        if S_attn is not None and S_mlp is not None:
            def _fn_core(h_in: torch.Tensor, sa_in: torch.Tensor, sm_in: torch.Tensor):
                ho, sao, smo, _ = block(h_in, docs, sa_in, sm_in, settled_replay=settled_rep)
                return ho, sao, smo

            return checkpoint(_fn_core, H, S_attn, S_mlp, use_reentrant=False)

        def _fn_outer(h_in: torch.Tensor):
            ho, _, _, _ = block(h_in, docs, settled_replay=settled_rep)
            return ho

        H_out = checkpoint(_fn_outer, H, use_reentrant=False)
        return H_out, None, None

    def _run_one_core_pass(
        self,
        H: torch.Tensor,
        H_anchor: torch.Tensor,
        S_attn: torch.Tensor,
        S_mlp: torch.Tensor,
        docs: PackedDocs,
        pass_idx: int,
        settled_core_replays: list[dict[str, torch.Tensor]] | None = None,
        use_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pass_idx > 0:
            H = torch.cat([H_anchor.unsqueeze(1), H[:, 1:, :]], dim=1)
        for i, block in enumerate(self.core):
            rep = None if settled_core_replays is None else settled_core_replays[i]
            H, S_attn_o, S_mlp_o = self._run_block_maybe_ckpt(
                block, H, docs, S_attn, S_mlp, settled_rep=rep, use_ckpt=use_ckpt
            )
            assert S_attn_o is not None and S_mlp_o is not None
            S_attn, S_mlp = S_attn_o, S_mlp_o
        return H, S_attn, S_mlp

    def forward_stages(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        num_passes: int | None = None,
        *,
        doc_ids: torch.Tensor | None = None,
        use_settled_replay: bool = False,
    ) -> dict[str, torch.Tensor]:
        assert tokens.ndim == 1 and positions.ndim == 1
        passes = self.cfg.default_passes if num_passes is None else num_passes
        docs = PackedDocs.build(
            positions,
            n_floor=self.cfg.log_scaling_n_floor,
            alpha=self.cfg.log_scaling_alpha,
            doc_ids=doc_ids,
        )

        settled_prelude: list[dict[str, torch.Tensor]] | None = None
        settled_core: list[dict[str, torch.Tensor]] | None = None
        settled_coda: list[dict[str, torch.Tensor]] | None = None
        if use_settled_replay:
            settled_prelude, settled_core, settled_coda = self._collect_detached_settled_states(
                tokens, docs, passes
            )

        use_ckpt = self.pass_checkpointing and torch.is_grad_enabled()
        H = self.init_highway_from_tokens(tokens)
        for i, block in enumerate(self.prelude):
            rep = None if settled_prelude is None else settled_prelude[i]
            H, _, _ = self._run_block_maybe_ckpt(block, H, docs, settled_rep=rep, use_ckpt=use_ckpt)

        H_anchor = H[:, 0, :].clone()
        prelude_unit = unit_rms_norm(H_anchor.float())

        t_len = H.shape[0]
        S_attn = torch.zeros(t_len, self.cfg.delta_rows, self.cfg.delta_dim, dtype=torch.float32, device=H.device)
        S_mlp = torch.zeros_like(S_attn)
        delta_s_last = torch.zeros(t_len, dtype=torch.float32, device=H.device)

        for p_idx in range(passes):
            Sa_prev = S_attn if p_idx >= 1 else None
            Sm_prev = S_mlp if p_idx >= 1 else None
            H, S_attn, S_mlp = self._run_one_core_pass(
                H, H_anchor, S_attn, S_mlp, docs, p_idx, settled_core, use_ckpt=use_ckpt
            )
            if p_idx >= 1 and Sa_prev is not None and Sm_prev is not None:
                delta_s_last = token_delta_s(S_attn.detach(), S_mlp.detach(), Sa_prev.detach(), Sm_prev.detach())

        if len(self.coda) > 0:
            core_reads, _ = self.coda[0].hc_attn.read(H)
            core_unit = unit_rms_norm(core_reads[0].float())
        else:
            core_unit = unit_rms_norm(torch.einsum("n,tnd->td", self.coda_read_weights.float(), unit_rms_norm(H.float())))

        for i, block in enumerate(self.coda):
            rep = None if settled_coda is None else settled_coda[i]
            H, _, _ = self._run_block_maybe_ckpt(block, H, docs, settled_rep=rep, use_ckpt=use_ckpt)

        final_hidden = self.readout_hidden(H)
        return {
            "prelude_unit": prelude_unit,
            "core_unit": core_unit,
            "final_hidden": final_hidden,
            "delta_s_last": delta_s_last,
        }

    @torch.no_grad()
    def _collect_detached_settled_states(
        self,
        tokens: torch.Tensor,
        docs: PackedDocs,
        passes: int,
    ) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
        H = self.init_highway_from_tokens(tokens)
        pre_states: list[dict[str, torch.Tensor]] = []
        for block in self.prelude:
            H, _, _, st = block(H, docs)
            pre_states.append({k: v.detach() for k, v in st.items()})

        H_anchor = H[:, 0, :].clone()
        t_len = H.shape[0]
        Sa = torch.zeros(t_len, self.cfg.delta_rows, self.cfg.delta_dim, dtype=torch.float32, device=H.device)
        Sm = torch.zeros_like(Sa)
        core_states: list[dict[str, torch.Tensor]] = [{} for _ in self.core]

        for p_idx in range(passes):
            if p_idx > 0:
                H = torch.cat([H_anchor.unsqueeze(1), H[:, 1:, :]], dim=1)
            for i, block in enumerate(self.core):
                H, Sa, Sm, st = block(H, docs, Sa, Sm)
                if p_idx == passes - 1:
                    core_states[i] = {k: v.detach() for k, v in st.items()}

        coda_states: list[dict[str, torch.Tensor]] = []
        for block in self.coda:
            H, _, _, st = block(H, docs)
            coda_states.append({k: v.detach() for k, v in st.items()})
        return pre_states, core_states, coda_states

    def compute_logits(self, final_hidden: torch.Tensor, *, mask_padded: bool = True) -> torch.Tensor:
        logits = self.output(final_hidden)
        cap = self.cfg.final_logit_softcapping
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        if mask_padded and self.cfg.unpadded_vocab_size < self.cfg.vocab_size:
            logits = logits.clone()
            logits[..., self.cfg.unpadded_vocab_size :] = float("-inf")
        return logits

    def make_inference_caches(self) -> dict[str, list[LayerInferenceCache]]:
        return {
            "prelude": [LayerInferenceCache() for _ in self.prelude],
            "core": [LayerInferenceCache() for _ in self.core],
            "coda": [LayerInferenceCache() for _ in self.coda],
        }

    @torch.no_grad()
    def project_row_norms(self) -> None:
        """
        Enforces Inkling-2-Mini's pretrained hypersphere row-norm invariant on attention, embedding,
        unembedding, and MoE/Dense FFN weights while leaving HC4Mixer (H) and GatedDelta (S) free.
        First call snapshots target row norms; subsequent calls rescale rows back to target norms.
        """
        for name, param in self.named_parameters():
            if not param.requires_grad or not _ROW_NORM_PARAM.search(name):
                continue
            norms = param.float().norm(dim=-1, keepdim=True)
            if name not in self._row_norm_targets:
                self._row_norm_targets[name] = norms
                continue
            target = self._row_norm_targets[name].to(norms.device)
            param.mul_((target / norms.clamp(min=1e-12)).to(param.dtype))


class SimpleBPETokenizer:
    """
    Pure-Python exact canonical Hugging Face `tokenizer.json` BPE merge-replay engine.
    Executes greedy special-token splitting followed by exact rank-ordered BPE pair merges.
    """

    def __init__(self, tok_json: dict):
        self.raw = tok_json
        model = tok_json["model"]
        self.vocab: dict[str, int] = dict(model["vocab"])
        self.id_to_token: dict[int, str] = {int(v): k for k, v in self.vocab.items()}

        self.merges: list[tuple[str, str]] = []
        for m in model.get("merges", []):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.merges.append((a, b))
        self.merge_ranks: dict[tuple[str, str], int] = {pair: idx for idx, pair in enumerate(self.merges)}

        self.special_tokens: dict[str, int] = {}
        for at in tok_json.get("added_tokens", []):
            content = str(at["content"])
            tid = int(at["id"])
            self.special_tokens[content] = tid
            self.id_to_token[tid] = content
        self._sorted_specials = sorted(self.special_tokens.keys(), key=len, reverse=True)

    @classmethod
    def from_dir(cls, tokenizer_dir: str | Path) -> "SimpleBPETokenizer":
        p = Path(tokenizer_dir) / "tokenizer.json"
        return cls(json.loads(p.read_text()))

    def _bpe_word(self, word: str) -> list[int]:
        if not word:
            return []
        symbols: list[str] = []
        for ch in word:
            if ch in self.vocab:
                symbols.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    hex_tok = f"<0x{b:02X}>"
                    if hex_tok not in self.vocab:
                        raise KeyError(f"Missing byte fallback token {hex_tok} in vocabulary")
                    symbols.append(hex_tok)

        while len(symbols) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = self.merge_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            ab = a + b
            merged_syms: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    merged_syms.append(ab)
                    i += 2
                else:
                    merged_syms.append(symbols[i])
                    i += 1
            symbols = merged_syms

        out_ids: list[int] = []
        for sym in symbols:
            if sym not in self.vocab:
                raise KeyError(f"Merged symbol {sym!r} missing from model.vocab")
            out_ids.append(self.vocab[sym])
        return out_ids

    def _pretokenize_chunk(self, text: str) -> list[str]:
        if not text:
            return []
        words: list[str] = []
        cur = ""
        for ch in text:
            if ch == " ":
                if cur:
                    words.append(cur)
                cur = "Ġ"
            elif ch == "\n":
                if cur:
                    words.append(cur)
                words.append("Ċ")
                cur = ""
            else:
                cur += ch
        if cur:
            words.append(cur)
        return words

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched_spec = None
            matched_idx = n
            for sp in self._sorted_specials:
                idx = text.find(sp, pos)
                if idx != -1 and (idx < matched_idx or (idx == matched_idx and len(sp) > len(matched_spec or ""))):
                    matched_idx = idx
                    matched_spec = sp
            if matched_spec is None:
                for w in self._pretokenize_chunk(text[pos:]):
                    ids.extend(self._bpe_word(w))
                break
            if matched_idx > pos:
                for w in self._pretokenize_chunk(text[pos:matched_idx]):
                    ids.extend(self._bpe_word(w))
            ids.append(self.special_tokens[matched_spec])
            pos = matched_idx + len(matched_spec)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        pieces = [self.id_to_token[int(tid)] for tid in token_ids]
        raw = "".join(pieces)
        return raw.replace("Ġ", " ").replace("Ċ", "\n")


def create_synthetic_bpe_fixture(
    out_dir: str | Path,
    *,
    num_merges: int = 920,
    seed: int = 202612,
) -> dict:
    """
    Generates a hierarchical BPE `tokenizer.json` + `tokenizer_config.json` + corpus token frequency
    distribution where deep compound tokens have high frequency while many intermediate merge nodes
    have zero standalone corpus count (matching real tokenized code/math corpora).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device="cpu").manual_seed(seed)

    base_chars = [
        "Ġ", "Ċ",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "l",
        "m", "n", "o", "p", "r", "s", "t", "u", "v", "x",
        "0", "1", "2", "3", "_", "=", "(", ")", "+", "-",
    ]
    vocab: dict[str, int] = {}
    for ch in base_chars:
        vocab[ch] = len(vocab)

    # Include byte fallback tokens <0x00>..<0x1F> so base single-byte tokens exist
    for b in range(16):
        vocab[f"<0x{b:02X}>"] = len(vocab)

    pool: list[str] = [ch for ch in base_chars if ch != "Ċ"]
    depths: dict[str, int] = {tok: 0 for tok in vocab}
    merges: list[str] = []

    attempts = 0
    while len(merges) < num_merges and attempts < num_merges * 30:
        attempts += 1
        i1 = int(torch.randint(0, len(pool), (1,), generator=g).item())
        i2 = int(torch.randint(0, len(pool), (1,), generator=g).item())
        a, b = pool[i1], pool[i2]
        if "Ġ" in b:
            continue
        ab = a + b
        if ab in vocab or len(ab) > 14:
            continue
        vocab[ab] = len(vocab)
        depths[ab] = max(depths.get(a, 0), depths.get(b, 0)) + 1
        merges.append(f"{a} {b}")
        pool.append(ab)

    special_list = [
        "<|bos|>",
        "<|eos|>",
        "<|message_user|>",
        "<|message_assistant|>",
        "<|thought|>",
        "<|tool_call|>",
        "<|tool_output|>",
        "<|end_message|>",
    ]
    added_tokens = []
    added_decoder = {}
    base_next = len(vocab)
    for offset, sp in enumerate(special_list):
        sid = base_next + offset
        vocab[sp] = sid
        added_tokens.append({"id": sid, "content": sp, "special": True})
        added_decoder[str(sid)] = {"content": sp, "special": True}

    unpadded_full = len(vocab)
    padded_full = ((unpadded_full + 63) // 64) * 64

    tok_json = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": added_tokens,
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False))
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": added_decoder, "model_max_length": 65536}, indent=2)
    )
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps({"bos_token": "<|bos|>", "eos_token": "<|eos|>"}, indent=2)
    )

    # Corpus token counts: select ~110 deep tokens (depth >= 2) with heavy Zipfian counts, while leaving
    # many depth-1 intermediate merge nodes at count == 0 (since they always merged into deeper words!).
    counts = torch.zeros(padded_full, dtype=torch.float32)
    deep_cands = [
        (tok, idx) for tok, idx in vocab.items()
        if depths.get(tok, 0) >= 2 and idx < base_next
    ]
    perm = torch.randperm(len(deep_cands), generator=g).tolist()
    chosen_words: list[str] = []
    for rank, p_i in enumerate(perm[:125]):
        tok, idx = deep_cands[p_i]
        counts[idx] = float(5000.0 / (rank + 1.5))
        if rank < 64:
            chosen_words.append(tok)

    # Give modest counts to a subset of shallow tokens as distractors
    shallow_cands = [
        (tok, idx) for tok, idx in vocab.items()
        if depths.get(tok, 0) == 1 and idx < base_next
    ]
    s_perm = torch.randperm(len(shallow_cands), generator=g).tolist()
    for rank, p_i in enumerate(s_perm[:90]):
        _, idx = shallow_cands[p_i]
        # Half get moderate distractor counts, half remain 0!
        if rank % 2 == 0:
            counts[idx] = float(180.0 / (rank + 3.0))

    # Build held-out multi-turn text snippets from high-frequency words + special tokens
    eval_texts: list[str] = []
    for i in range(16):
        w_slice = [chosen_words[(5 * i + k) % len(chosen_words)].replace("Ġ", " ") for k in range(6)]
        body = "".join(w_slice).strip()
        txt = f"<|message_user|>{body}<|end_message|><|message_assistant|><|thought|>{body}<|end_message|>"
        eval_texts.append(txt)

    return {
        "unpadded_vocab_size": unpadded_full,
        "padded_vocab_size": padded_full,
        "token_counts": counts,
        "eval_texts": eval_texts,
        "chosen_words": chosen_words,
    }
