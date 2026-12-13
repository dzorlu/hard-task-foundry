from __future__ import annotations

from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F

_RMS_EPS = 1e-6


def unit_rms_norm(x: torch.Tensor, eps: float = _RMS_EPS) -> torch.Tensor:
    """Parameter-free per-token RMS normalization along dim=-1 (fp32 internal)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class InklingRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = _RMS_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = x.dtype if out_dtype is None else out_dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps)
        return y.to(target_dtype)


class Fp32OutLinear(nn.Linear):
    """Linear layer executing GEMM in input dtype on CUDA half-precision and returning fp32."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if x_2d.is_cuda and x_2d.dtype in (torch.bfloat16, torch.float16):
            out = F.linear(x_2d, self.weight.to(x_2d.dtype)).float()
        else:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                out = F.linear(x_2d.float(), self.weight.float())
        return out.view(*orig_shape[:-1], self.out_features)


class QKL2Clip(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, threshold: float, learnable_scale: bool):
        super().__init__()
        self.threshold = threshold
        if learnable_scale:
            self.scale = nn.Parameter(torch.ones(num_heads, head_dim))
        else:
            self.register_parameter("scale", None)

    def forward(self, x_thd: torch.Tensor, output_scale_t: torch.Tensor | None = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_thd.device.type, enabled=False):
            val = x_thd.float()
            if self.scale is not None:
                val = val * self.scale.float()
            norm = torch.linalg.vector_norm(val, dim=-1, keepdim=True)
            out = val * (self.threshold / (norm + _RMS_EPS)).clamp(max=1.0)
            if output_scale_t is not None:
                out = out * output_scale_t.float().view(-1, 1, 1)
        return out.to(x_thd.dtype)


class RelLogitsProj(nn.Module):
    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.proj = nn.Parameter(torch.zeros(d_rel, rel_extent))

    def forward(self, r_thr: torch.Tensor) -> torch.Tensor:
        return torch.einsum("thd,de->the", r_thr, self.proj.to(r_thr.dtype))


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
    """4-tap causal depthwise conv with residual tap and document-boundary masking."""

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
            dyn = F.linear(dynamic_input.to(x.dtype), self.weight_proj.to(x.dtype)).float()
            dyn = dyn.view(x.shape[0], self.n_heads, width)
            static = self.static_w.float()
            head_dim = x.shape[-1] // self.n_heads
        else:
            static = self.weight.squeeze(1).to(x.dtype).float()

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

            shifted = shifted * (positions >= lag).unsqueeze(-1)
            if self.dynamic:
                kernel = static[lag] + dyn[:, :, lag].repeat_interleave(head_dim, dim=-1)
            else:
                kernel = static[:, width - 1 - lag]
            acc = acc + shifted * kernel
        return (acc * self.scale).to(x.dtype)

    @staticmethod
    def update_lags(prev_lags: torch.Tensor | None, x_new: torch.Tensor, kernel_size: int = 4) -> torch.Tensor:
        hist = kernel_size - 1
        if prev_lags is None:
            buf = torch.zeros(hist, x_new.shape[-1], dtype=x_new.dtype, device=x_new.device)
        else:
            buf = prev_lags
        joined = torch.cat([buf, x_new], dim=0)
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
                starts = (positions == 0).long()
                doc_ids = last_doc + torch.cumsum(starts, dim=0)
            else:
                doc_ids = torch.cumsum((positions == 0).long(), dim=0) - 1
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
    q_tile_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact GQA relative attention returning `(out fp32 [T_q, H, D], natural-log lse [T_q, H])`."""
    tq, n_heads, head_dim = q_thd.shape
    tk, n_kv_heads, _ = k_tkd.shape
    gqa_rep = n_heads // n_kv_heads
    extent = rel_the.shape[-1]

    use_bf16_gemm = q_thd.is_cuda and q_thd.dtype == torch.bfloat16
    mm_dtype = torch.bfloat16 if use_bf16_gemm else torch.float32
    k_perm = k_tkd.to(mm_dtype).permute(1, 2, 0).contiguous()
    v_perm = v_tkd.to(mm_dtype).permute(1, 0, 2).contiguous()

    kv_pos_row = docs.kv_positions.unsqueeze(0)
    kv_doc_row = docs.kv_doc_ids.unsqueeze(0)

    step = q_tile_size if (tq * tk > 262_144 and tq > q_tile_size) else max(1, tq)
    out_chunks: list[torch.Tensor] = []
    lse_chunks: list[torch.Tensor] = []

    with torch.amp.autocast(device_type=q_thd.device.type, enabled=False):
        for qs in range(0, tq, step):
            qe = min(qs + step, tq)
            m = qe - qs

            q_sub = q_thd[qs:qe].to(mm_dtype).view(m, n_kv_heads, gqa_rep, head_dim)
            q_grp = q_sub.permute(1, 2, 0, 3).reshape(n_kv_heads, gqa_rep * m, head_dim)
            scores = torch.bmm(q_grp, k_perm).float().view(n_heads, m, tk) * scale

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

            p_grp = probs.to(mm_dtype).view(n_kv_heads, gqa_rep * m, tk)
            o_grp = torch.bmm(p_grp, v_perm).float().view(n_kv_heads, gqa_rep, m, head_dim)
            out_sub = o_grp.permute(2, 0, 1, 3).reshape(m, n_heads, head_dim)
            out_chunks.append(out_sub)
            lse_chunks.append(lse.permute(1, 0))

    return torch.cat(out_chunks, dim=0).contiguous(), torch.cat(lse_chunks, dim=0).contiguous()


@dataclass
class LayerInferenceCache:
    """
    Starter multi-turn cache supporting two competing reference baselines:
    - `naive_per_pass` (also the starter fallback for `settled_1x`): stores full per-pass KV & ShortConv
      history across all tokens without window eviction (`O(P * T)` memory).
    - `static_pass0_yoco`: stores a single static Pass-0 KV & ShortConv slot across tokens (`O(T)` memory).
    """

    policy: str = "settled_1x"
    _k_buf: torch.Tensor | None = None
    _v_buf: torch.Tensor | None = None
    _pos_buf: torch.Tensor | None = None
    _doc_buf: torch.Tensor | None = None

    k_sconv_lags: torch.Tensor | None = None
    v_sconv_lags: torch.Tensor | None = None
    attn_sconv_lags: torch.Tensor | None = None
    mlp_sconv_lags: torch.Tensor | None = None

    per_pass_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    per_pass_lags: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)

    @property
    def k(self) -> torch.Tensor | None:
        return self._k_buf

    @property
    def v(self) -> torch.Tensor | None:
        return self._v_buf

    @property
    def positions(self) -> torch.Tensor | None:
        return self._pos_buf

    @property
    def doc_ids(self) -> torch.Tensor | None:
        return self._doc_buf

    @property
    def uses_per_pass_storage(self) -> bool:
        return self.policy in ("naive_per_pass", "settled_1x")

    def get_kv_for_pass(self, pass_idx: int = 0) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.uses_per_pass_storage:
            if pass_idx in self.per_pass_kv:
                return self.per_pass_kv[pass_idx]
            if self.per_pass_kv:
                return self.per_pass_kv[max(self.per_pass_kv.keys())]
            return None, None
        return self.k, self.v

    def get_lags_for_pass(self, name: str, pass_idx: int = 0) -> torch.Tensor | None:
        if self.uses_per_pass_storage:
            if pass_idx in self.per_pass_lags and name in self.per_pass_lags[pass_idx]:
                return self.per_pass_lags[pass_idx][name]
            if self.per_pass_lags:
                return self.per_pass_lags[max(self.per_pass_lags.keys())].get(name)
            return None
        return getattr(self, f"{name}_sconv_lags")

    def commit_naive_pass(
        self,
        pass_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_new: torch.Tensor,
        doc_new: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        attn_raw: torch.Tensor,
        mlp_raw: torch.Tensor,
    ) -> None:
        if pass_idx == 0:
            prev_len = 0 if self._pos_buf is None else int(self._pos_buf.shape[0])
            self._pos_buf = pos_new if self._pos_buf is None else torch.cat([self._pos_buf, pos_new], dim=0)
            self._doc_buf = doc_new if self._doc_buf is None else torch.cat([self._doc_buf, doc_new], dim=0)
        else:
            prev_len = int(self._pos_buf.shape[0]) - int(pos_new.shape[0]) if self._pos_buf is not None else 0

        if pass_idx in self.per_pass_kv:
            kp, vp = self.per_pass_kv[pass_idx]
            self.per_pass_kv[pass_idx] = (torch.cat([kp, k_new], dim=0), torch.cat([vp, v_new], dim=0))
        elif prev_len > 0 and self.per_pass_kv:
            # Back-fill prefix tokens from the deepest previously settled pass when a later turn unrolls deeper
            fb_p = max(p for p, (kp, _) in self.per_pass_kv.items() if kp.shape[0] >= prev_len)
            kp_fb, vp_fb = self.per_pass_kv[fb_p]
            self.per_pass_kv[pass_idx] = (
                torch.cat([kp_fb[:prev_len], k_new], dim=0),
                torch.cat([vp_fb[:prev_len], v_new], dim=0),
            )
            self.per_pass_lags[pass_idx] = {k: v.clone() for k, v in self.per_pass_lags[fb_p].items()}
        else:
            self.per_pass_kv[pass_idx] = (k_new.clone(), v_new.clone())
        prev = self.per_pass_lags.get(pass_idx, {})
        self.per_pass_lags[pass_idx] = {
            "k": ShortConv.update_lags(prev.get("k"), k_raw),
            "v": ShortConv.update_lags(prev.get("v"), v_raw),
            "attn": ShortConv.update_lags(prev.get("attn"), attn_raw),
            "mlp": ShortConv.update_lags(prev.get("mlp"), mlp_raw),
        }

    def commit_static_pass0(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_new: torch.Tensor,
        doc_new: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        attn_raw: torch.Tensor,
        mlp_raw: torch.Tensor,
    ) -> None:
        self._k_buf = k_new if self._k_buf is None else torch.cat([self._k_buf, k_new], dim=0)
        self._v_buf = v_new if self._v_buf is None else torch.cat([self._v_buf, v_new], dim=0)
        self._pos_buf = pos_new if self._pos_buf is None else torch.cat([self._pos_buf, pos_new], dim=0)
        self._doc_buf = doc_new if self._doc_buf is None else torch.cat([self._doc_buf, doc_new], dim=0)
        self.k_sconv_lags = ShortConv.update_lags(self.k_sconv_lags, k_raw)
        self.v_sconv_lags = ShortConv.update_lags(self.v_sconv_lags, v_raw)
        self.attn_sconv_lags = ShortConv.update_lags(self.attn_sconv_lags, attn_raw)
        self.mlp_sconv_lags = ShortConv.update_lags(self.mlp_sconv_lags, mlp_raw)


class InklingAttention(nn.Module):
    """Inkling-2-Mini GQA relative attention."""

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
        pass_idx: int = 0,
        frozen_kv: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        t = q_in.shape[0]
        q = self.wq_du(q_in)
        r = self.wr_du(q_in)
        gate = self.gate_attn(q_in)
        sinks = self.attn_sink_proj(q_in)

        tau = None if self.is_local else docs.log_scaling_tau
        q = self.q_l2_clip(q.view(t, self.n_heads, self.head_dim), tau)
        r = self.rel_l2_clip(r.view(t, self.n_heads, self.d_rel), tau)
        rel = self.rel_logits_proj(r)
        scale = self.head_dim ** -0.5

        if frozen_kv is not None:
            k = frozen_kv["k"]
            v = frozen_kv["v"]
            k_raw = frozen_kv["k_raw"]
            v_raw = frozen_kv["v_raw"]
        else:
            k_raw = self.wk_dv(k_in)
            v_raw = self.wv_dv(v_in)
            dyn_k, dyn_v = (None, None) if self.is_local else (k_in, v_in)
            k_lags = None if cache is None else cache.get_lags_for_pass("k", pass_idx)
            v_lags = None if cache is None else cache.get_lags_for_pass("v", pass_idx)

            k = self.k_sconv(k_raw, docs.positions, dyn_k, prev_lags=k_lags)
            v = self.v_sconv(v_raw, docs.positions, dyn_v, prev_lags=v_lags)
            k = self.k_l2_clip(k.view(t, self.n_kv_heads, self.head_dim))
            v = v.view(t, self.n_kv_heads, self.head_dim)
            with torch.amp.autocast(device_type=v.device.type, enabled=False):
                v = F.rms_norm(v.float(), (self.head_dim,), eps=self.v_norm_eps).to(q_in.dtype)

        if cache is not None:
            k_pref, v_pref = cache.get_kv_for_pass(pass_idx)
            if k_pref is not None and v_pref is not None:
                k_full = torch.cat([k_pref, k], dim=0)
                v_full = torch.cat([v_pref, v], dim=0)
            else:
                k_full, v_full = k, v
            out, lse = eager_relative_attention(q, k_full, v_full, rel, docs, window=self.window, scale=scale)
        else:
            out, lse = eager_relative_attention(q, k, v, rel, docs, window=self.window, scale=scale)

        sink_scale = torch.sigmoid(lse.float() - sinks.float())
        out = out * torch.sigmoid(gate.float()).view_as(out) * sink_scale.unsqueeze(-1)
        proj_out = self.wo_ud(out.reshape(t, -1).to(q_in.dtype))
        state = {"k": k, "v": v, "k_raw": k_raw, "v_raw": v_raw}
        return proj_out, state


class CompactMoEFFN(nn.Module):
    """Sigmoid top-k routed SoftcappedSwiGLU MoE."""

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
        self.w13 = nn.Parameter(torch.empty(num_experts, 2, hidden_dim, dim))
        self.w2 = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
        self.reset_parameters()

    @property
    def route_scale(self) -> float:
        if self.route_scale_buf is not None and not self.route_scale_buf.is_meta:
            return float(self.route_scale_buf.item())
        return self._route_scale_float

    def set_route_scale(self, value: float) -> None:
        self._route_scale_float = float(value)
        if self.route_scale_buf is not None and not self.route_scale_buf.is_meta:
            self.route_scale_buf.fill_(float(value))

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.router_gate.weight, std=0.02)
        nn.init.zeros_(self.expert_bias)
        nn.init.trunc_normal_(self.w13, std=0.02)
        nn.init.trunc_normal_(self.w2, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scores = torch.sigmoid(F.linear(x.float(), self.router_gate.weight.float()))
            sel_scores = scores + self.expert_bias.float()
            top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices
            raw_top = scores.gather(-1, top_idx)
            weights = self.route_scale * (raw_top / (raw_top.sum(dim=-1, keepdim=True) + 1e-9))

        w13_bf = self.w13.to(x.dtype)
        w2_bf = self.w2.to(x.dtype)
        out = torch.zeros_like(x, dtype=torch.float32)

        for e in range(self.num_experts):
            hit = top_idx == e
            if not hit.any():
                continue
            tok_idx, slot_idx = hit.nonzero(as_tuple=True)
            xe = x.index_select(0, tok_idx)
            w_ge = w13_bf[e].reshape(2 * self.hidden_dim, self.dim)
            gu = F.linear(xe, w_ge).view(-1, 2, self.hidden_dim)
            h = self.act(gu[:, 0], gu[:, 1])
            ye = F.linear(h, w2_bf[e]).float()
            we = weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, ye * we)

        return out.to(x.dtype)


class ConsolidatedDenseFFN(nn.Module):
    """Consolidated dense SoftcappedSwiGLU FFN."""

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
