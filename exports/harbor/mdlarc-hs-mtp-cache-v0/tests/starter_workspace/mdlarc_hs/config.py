"""Read-only configuration, ARC grid serialization, 3D RoPE, and pair-group split attention."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 14
START_TOKEN_ID = 10
NEXT_LINE_TOKEN_ID = 11
IO_SEPARATOR_TOKEN_ID = 12
END_PAIR_TOKEN_ID = 13
IGNORE_INDEX = -100


def rms_norm_no_weight(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Precision-safe parameter-free RMS normalization along the last dimension."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        in_dtype = hidden_states.dtype
        xf = hidden_states.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(in_dtype)


@dataclass
class LoopedMTPConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 512
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 256
    n_layers: int = 4
    dropout: float = 0.0
    attention_dropout: float = 0.0
    n_predict: int = 4
    mtp_weight: float = 0.3
    loop_iterations: int = 3
    loop_start_layer: Optional[int] = 1
    loop_end_layer: Optional[int] = 3
    loop_input_injection: bool = True
    loop_hs: bool = True
    loop_exit_weight: float = 0.0
    rope_spatial_base: float = 1000.0
    attention_pattern: str = "pair_group"
    split_target_demo_attention: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 14:
            raise ValueError("vocab_size must be >= 14.")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be positive and divisible by n_heads.")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for 3D RoPE.")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1.")
        if isinstance(self.n_predict, bool) or not isinstance(self.n_predict, int) or self.n_predict < 1:
            raise ValueError("n_predict must be an integer >= 1.")
        if isinstance(self.loop_iterations, bool) or not isinstance(self.loop_iterations, int) or self.loop_iterations < 1:
            raise ValueError("loop_iterations must be an integer >= 1.")
        if not isinstance(self.loop_hs, bool) or not isinstance(self.loop_input_injection, bool):
            raise ValueError("loop_hs and loop_input_injection must be booleans.")
        if self.attention_pattern not in ("dense", "pair_group"):
            raise ValueError("attention_pattern must be 'dense' or 'pair_group'.")
        if self.split_target_demo_attention and self.attention_pattern != "pair_group":
            raise ValueError("split_target_demo_attention requires attention_pattern='pair_group'.")
        if not math.isfinite(self.mtp_weight) or self.mtp_weight < 0.0:
            raise ValueError("mtp_weight must be finite and >= 0.")
        if not math.isfinite(self.loop_exit_weight) or self.loop_exit_weight < 0.0:
            raise ValueError("loop_exit_weight must be finite and >= 0.")
        if not math.isfinite(self.rope_spatial_base) or self.rope_spatial_base <= 1.0:
            raise ValueError("rope_spatial_base must be finite and > 1.")
        if self.loop_iterations == 1:
            if self.loop_hs:
                raise ValueError("loop_iterations must exceed 1 when loop_hs=True.")
            if self.loop_exit_weight > 0.0:
                raise ValueError("loop_iterations must exceed 1 when loop_exit_weight > 0.")
        else:
            if self.loop_start_layer is None or self.loop_end_layer is None:
                raise ValueError("Looping requires explicit loop_start_layer and loop_end_layer.")
            if self.loop_start_layer < 0 or self.loop_start_layer >= self.loop_end_layer or self.loop_end_layer > self.n_layers:
                raise ValueError("loop_start_layer and loop_end_layer must select a valid span within n_layers.")


class RotaryEmbedding3D(nn.Module):
    """3D axial RoPE splitting head_dim across (x, y, z/role) coordinates."""

    def __init__(self, head_dim: int, *, spatial_base: float = 1000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for 3D RoPE.")
        self.head_dim = head_dim
        self.spatial_base = float(spatial_base)

        n_pairs = head_dim // 2
        px = n_pairs // 3
        py = n_pairs // 3
        pz = n_pairs - px - py
        self.d_x = px * 2
        self.d_y = py * 2
        self.d_z = pz * 2

        self.max_x = 32
        self.max_y = 32
        self.max_z = 16

        self._register_cache("x", self.d_x, self.max_x)
        self._register_cache("y", self.d_y, self.max_y)
        self._register_cache("z", self.d_z, self.max_z)

    def _build_inv_freq(self, dim: int, base: float) -> torch.Tensor:
        if dim <= 0:
            return torch.empty(0)
        return 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))

    def _register_cache(self, name: str, dim: int, max_pos: int) -> None:
        if dim <= 0:
            self.register_buffer(f"cos_{name}_cache", torch.empty(0), persistent=False)
            self.register_buffer(f"sin_{name}_cache", torch.empty(0), persistent=False)
            return
        base = self.spatial_base if name in ("x", "y") else 1000.0
        inv_freq = self._build_inv_freq(dim, base)
        pos = torch.arange(max_pos).float()
        angles = pos.unsqueeze(-1) * inv_freq
        cos = torch.cos(angles).repeat_interleave(2, dim=-1)
        sin = torch.sin(angles).repeat_interleave(2, dim=-1)
        self.register_buffer(f"cos_{name}_cache", cos, persistent=False)
        self.register_buffer(f"sin_{name}_cache", sin, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def tables(self, pos_xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_x = pos_xyz[..., 0].long().clamp(0, self.max_x - 1)
        pos_y = pos_xyz[..., 1].long().clamp(0, self.max_y - 1)
        pos_z = pos_xyz[..., 2].long().clamp(0, self.max_z - 1)
        parts_cos: List[torch.Tensor] = []
        parts_sin: List[torch.Tensor] = []
        if self.d_x > 0:
            parts_cos.append(self.cos_x_cache[pos_x])
            parts_sin.append(self.sin_x_cache[pos_x])
        if self.d_y > 0:
            parts_cos.append(self.cos_y_cache[pos_y])
            parts_sin.append(self.sin_y_cache[pos_y])
        if self.d_z > 0:
            parts_cos.append(self.cos_z_cache[pos_z])
            parts_sin.append(self.sin_z_cache[pos_z])
        return torch.cat(parts_cos, dim=-1), torch.cat(parts_sin, dim=-1)

    def apply_rotary(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_xyz: Optional[torch.Tensor] = None,
        tables: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if tables is None:
            if pos_xyz is None:
                raise ValueError("apply_rotary requires pos_xyz or precomputed tables.")
            cos, sin = self.tables(pos_xyz)
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        else:
            cos, sin = tables
        return (q * cos) + (self._rotate_half(q) * sin), (k * cos) + (self._rotate_half(k) * sin)


def role_positions(positions: torch.Tensor, target_input_z: torch.Tensor) -> torch.Tensor:
    """Map raw grid z-counters to fixed roles: 0 (<start>), 1/2 (demo in/out), 3/4 (target in/out)."""
    z = positions[..., 2]
    roles = (z - 1).remainder(2) + 1
    roles = torch.where(z >= target_input_z, roles + 2, roles)
    roles = torch.where(z > 0, roles, 0)
    return torch.cat((positions[..., :2], roles.unsqueeze(-1)), dim=-1)


def build_demo_mask(
    positions_3d: torch.Tensor,
    attention_mask: torch.Tensor,
    target_z: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Identify valid demonstration-pair key positions (excluding <start> z==0 and target pair)."""
    z = positions_3d[..., 2]
    if target_z is None:
        target_z = z[:, -1:]
    return attention_mask & (z > 0) & (z < target_z)


def cache_query_positions(
    cache_position: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> torch.Tensor:
    """Normalize cache_position ([1], [S], or [B, S]) to explicit [B, S] slot indices."""
    if cache_position.dim() == 2:
        if cache_position.shape != (batch_size, seq_len):
            raise ValueError("2D cache_position must match [batch, seq_len].")
        return cache_position.long()
    if cache_position.dim() != 1 or cache_position.numel() not in (1, seq_len):
        raise ValueError("cache_position must have shape [1], [seq_len], or [batch, seq_len].")
    pos = cache_position.long()
    if pos.numel() == 1 and seq_len > 1:
        pos = pos + torch.arange(seq_len, device=pos.device, dtype=torch.long)
    return pos.view(1, -1).expand(batch_size, -1)


def padded_prefix_structure(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prefix_lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    positions = torch.arange(input_ids.size(1), device=input_ids.device)
    prefix = attention_mask & (positions[None, :] < prefix_lengths[:, None])
    ends = (input_ids == END_PAIR_TOKEN_ID) & prefix
    pair_ids = ends.long().cumsum(-1) - ends.long()
    target_pair = pair_ids.gather(1, (prefix_lengths.long() - 1).clamp(min=0)[:, None])
    hub = prefix & ((pair_ids == target_pair) | (input_ids == START_TOKEN_ID))
    return pair_ids, hub


def build_prefix_lm_sdpa_mask(
    attention_mask: torch.Tensor,
    prefix_lengths: torch.Tensor,
    dtype: torch.dtype,
    input_ids: Optional[torch.Tensor] = None,
    *,
    attention_pattern: str = "pair_group",
) -> torch.Tensor:
    batch_size, seq_len = attention_mask.shape
    device = attention_mask.device
    prefix_lengths = prefix_lengths.to(device=device).clamp(min=1, max=seq_len)

    q_pos = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_pos = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    pref_lim = prefix_lengths.view(batch_size, 1, 1)

    prefix_queries = q_pos < pref_lim
    invalid = torch.where(prefix_queries, k_pos >= pref_lim, k_pos > q_pos)
    if attention_pattern == "pair_group":
        if input_ids is None:
            raise ValueError("pair_group attention requires input_ids.")
        pair_ids, hub = padded_prefix_structure(input_ids, attention_mask, prefix_lengths)
        same_pair = pair_ids[:, :, None] == pair_ids[:, None, :]
        prefix_allowed = hub[:, :, None] | hub[:, None, :] | same_pair
        invalid = invalid | (prefix_queries & ~prefix_allowed)

    invalid = invalid | (~attention_mask[:, None, :])
    bias = torch.zeros((batch_size, 1, seq_len, seq_len), device=device, dtype=dtype)
    return bias.masked_fill(invalid.unsqueeze(1), float("-inf"))


def _cu(lengths: torch.Tensor) -> torch.Tensor:
    return torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).to(torch.int32)


def _ragged(q_idx: torch.Tensor, k_idx: torch.Tensor, q_lengths: torch.Tensor, k_lengths: torch.Tensor, causal: bool = False) -> Dict[str, object]:
    return {"q": q_idx, "k": k_idx, "cq": _cu(q_lengths), "ck": _cu(k_lengths), "causal": causal}


def packed_prefix_layout(
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    prefix_lengths: torch.Tensor,
) -> Dict[str, object]:
    device = input_ids.device
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    prefix_lengths = prefix_lengths.long()
    seq_ids = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths)
    offsets = torch.repeat_interleave(cu_seqlens[:-1].long(), lengths)
    positions = torch.arange(input_ids.numel(), device=device) - offsets
    prefix = positions < prefix_lengths[seq_ids]
    ends = (input_ids == END_PAIR_TOKEN_ID) & prefix
    pair_ids = (ends.long() + (positions == 0).long()).cumsum(0) - ends.long()
    target_ids = pair_ids[cu_seqlens[:-1].long() + prefix_lengths - 1]
    hub = prefix & ((pair_ids == target_ids[seq_ids]) | (input_ids == START_TOKEN_ID))
    demos = prefix & ~hub
    demo_indices = demos.nonzero().flatten()
    hub_indices = hub.nonzero().flatten()
    prefix_indices = prefix.nonzero().flatten()
    hub_lengths = torch.zeros_like(lengths).scatter_add_(0, seq_ids, hub.long())
    hub_cu = _cu(hub_lengths)

    _, demo_lengths = torch.unique_consecutive(pair_ids[demo_indices], return_counts=True)
    demo_cu = _cu(demo_lengths)
    if demo_lengths.numel() > 0:
        demo_sequences = seq_ids[demo_indices[demo_cu[:-1].long()]]
        kv_lengths = demo_lengths + hub_lengths[demo_sequences]
        kv_cu = _cu(kv_lengths)
        kv_groups = torch.repeat_interleave(torch.arange(demo_lengths.numel(), device=device), kv_lengths)
        kv_positions = torch.arange(kv_groups.numel(), device=device) - kv_cu[:-1].long()[kv_groups]
        local_lengths = demo_lengths[kv_groups]
        own = demo_indices[demo_cu[:-1].long()[kv_groups] + torch.minimum(kv_positions, local_lengths - 1)]
        shared = hub_indices[hub_cu[:-1].long()[demo_sequences[kv_groups]] + (kv_positions - local_lengths).clamp(min=0)]
        demo_keys = torch.where(kv_positions < local_lengths, own, shared)
    else:
        kv_lengths = lengths.new_empty(0)
        demo_keys = demo_indices

    query_lengths = torch.cat((demo_lengths, hub_lengths))
    key_lengths = torch.cat((kv_lengths, prefix_lengths))
    return {
        "prefix_token_indices": torch.cat((demo_indices, hub_indices)),
        "prefix_cu_seqlens": _cu(query_lengths),
        "prefix_kv_indices": torch.cat((demo_keys, prefix_indices)),
        "prefix_kv_cu_seqlens": _cu(key_lengths),
        "demo_group_count": int(demo_lengths.numel()),
    }


def build_packed_split_layout(
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    prefix_lengths: torch.Tensor,
    *,
    attention_pattern: str = "pair_group",
    split_target_demo: bool = True,
) -> Dict[str, object]:
    device = input_ids.device
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    prefix_lengths = torch.minimum(prefix_lengths.to(device=device, dtype=torch.long).clamp(min=1), lengths)
    output_lengths = lengths - prefix_lengths
    rows = torch.repeat_interleave(torch.arange(len(lengths), device=device), lengths)
    positions = torch.arange(input_ids.numel(), device=device) - cu_seqlens[:-1].long()[rows]
    prefix = positions < prefix_lengths[rows]
    outputs = ~prefix

    if attention_pattern == "dense" or not split_target_demo:
        if attention_pattern == "dense":
            p_idx = prefix.nonzero().flatten()
            pref_part = _ragged(p_idx, p_idx, prefix_lengths, prefix_lengths, causal=False)
        else:
            orig = packed_prefix_layout(input_ids, cu_seqlens, prefix_lengths)
            pref_part = {
                "q": orig["prefix_token_indices"],
                "k": orig["prefix_kv_indices"],
                "cq": orig["prefix_cu_seqlens"],
                "ck": orig["prefix_kv_cu_seqlens"],
                "causal": False,
            }
        layout: Dict[str, object] = {"mode": "unsplit", "prefix": pref_part}
        active_out = output_lengths > 0
        if bool(active_out.any()):
            layout["output"] = _ragged(
                outputs.nonzero().flatten(),
                (active_out[rows]).nonzero().flatten(),
                output_lengths[active_out],
                lengths[active_out],
                causal=True,
            )
        return layout

    ends = (input_ids == END_PAIR_TOKEN_ID) & prefix
    pair_ids = (ends.long() + (positions == 0).long()).cumsum(0) - ends.long()
    target_ids = pair_ids[cu_seqlens[:-1].long() + prefix_lengths - 1]
    hub = prefix & ((pair_ids == target_ids[rows]) | (input_ids == START_TOKEN_ID))
    demos = prefix & ~hub
    local = ~demos
    hub_lengths = torch.zeros_like(lengths).scatter_add_(0, rows, hub.long())
    demo_lengths = prefix_lengths - hub_lengths
    local_lengths = lengths - demo_lengths

    result: Dict[str, object] = {
        "mode": "split",
        "hub": _ragged(hub.nonzero().flatten(), hub.nonzero().flatten(), hub_lengths, hub_lengths, causal=False),
    }
    orig = packed_prefix_layout(input_ids, cu_seqlens, prefix_lengths)
    group_count = orig["demo_group_count"]
    if group_count > 0:
        cq = orig["prefix_cu_seqlens"][: group_count + 1]
        ck = orig["prefix_kv_cu_seqlens"][: group_count + 1]
        result["spokes"] = {
            "q": orig["prefix_token_indices"][: int(cq[-1].item())],
            "k": orig["prefix_kv_indices"][: int(ck[-1].item())],
            "cq": cq,
            "ck": ck,
            "causal": False,
        }
    active_output = output_lengths > 0
    if bool(active_output.any()):
        result["output"] = _ragged(
            outputs.nonzero().flatten(),
            (local & active_output[rows]).nonzero().flatten(),
            output_lengths[active_output],
            local_lengths[active_output],
            causal=True,
        )
    active_demo = demo_lengths > 0
    if bool(active_demo.any()):
        result["cross"] = _ragged(
            (local & active_demo[rows]).nonzero().flatten(),
            demos.nonzero().flatten(),
            local_lengths[active_demo],
            demo_lengths[active_demo],
            causal=False,
        )
    return result


def _varlen_sdpa(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    *,
    causal: bool,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    if queries.size(0) == 0:
        return torch.empty_like(queries)
    outs: List[torch.Tensor] = []
    cq_list = cu_q.tolist()
    ck_list = cu_k.tolist()
    for g in range(len(cq_list) - 1):
        qs, qe = cq_list[g], cq_list[g + 1]
        ks, ke = ck_list[g], ck_list[g + 1]
        if qe == qs:
            continue
        qg = queries[qs:qe].transpose(0, 1).unsqueeze(0)
        kg = keys[ks:ke].transpose(0, 1).unsqueeze(0)
        vg = values[ks:ke].transpose(0, 1).unsqueeze(0)
        mask = None
        if causal:
            lq, lk = qe - qs, ke - ks
            q_positions = torch.arange(lq, device=queries.device) + (lk - lq)
            mask = torch.arange(lk, device=queries.device)[None, :] <= q_positions[:, None]
        og = F.scaled_dot_product_attention(qg, kg, vg, attn_mask=mask, dropout_p=dropout_p)
        outs.append(og.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0) if outs else torch.empty_like(queries)


def padded_split_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    original_bias: torch.Tensor,
    roles: torch.Tensor,
    gate_logits: torch.Tensor,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    demo_keys = (roles == 1) | (roles == 2)
    target_queries = ~demo_keys
    local_bias = original_bias.masked_fill(demo_keys[:, None, None, :], float("-inf"))
    demo_bias = original_bias.masked_fill(~demo_keys[:, None, None, :], float("-inf"))

    has_demo = torch.isfinite(demo_bias).any(dim=-1, keepdim=True)
    first_slot = torch.zeros_like(demo_bias, dtype=torch.bool)
    first_slot[..., 0] = True
    safe_demo_bias = torch.where(has_demo, demo_bias, demo_bias.masked_fill(first_slot, 0.0))

    has_orig = torch.isfinite(original_bias).any(dim=-1, keepdim=True)
    safe_orig_bias = torch.where(has_orig, original_bias, original_bias.masked_fill(first_slot, 0.0))
    has_local = torch.isfinite(local_bias).any(dim=-1, keepdim=True)
    safe_local_bias = torch.where(has_local, local_bias, local_bias.masked_fill(first_slot, 0.0))

    original = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_orig_bias, dropout_p=dropout_p)
    local = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_local_bias, dropout_p=dropout_p)
    demo = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_demo_bias, dropout_p=dropout_p)

    gate = gate_logits.sigmoid().to(q.dtype).transpose(1, 2).unsqueeze(-1)
    combined = torch.where(has_demo, (1.0 - gate) * local + gate * demo, local)
    return torch.where(target_queries[:, None, :, None], combined, original)


def packed_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: Dict[str, object],
    gate_logits: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    out = torch.zeros_like(q)
    if layout["mode"] == "unsplit":
        for name in ("prefix", "output"):
            if name in layout:
                part = layout[name]
                part_out = _varlen_sdpa(
                    q.index_select(0, part["q"]),
                    k.index_select(0, part["k"]),
                    v.index_select(0, part["k"]),
                    part["cq"],
                    part["ck"],
                    causal=bool(part["causal"]),
                    dropout_p=dropout_p,
                )
                out = out.index_copy(0, part["q"], part_out)
        return out

    for name in ("spokes", "hub", "output"):
        if name in layout:
            part = layout[name]
            part_out = _varlen_sdpa(
                q.index_select(0, part["q"]),
                k.index_select(0, part["k"]),
                v.index_select(0, part["k"]),
                part["cq"],
                part["ck"],
                causal=bool(part["causal"]),
                dropout_p=dropout_p,
            )
            out = out.index_copy(0, part["q"], part_out)

    if "cross" in layout:
        if gate_logits is None:
            raise ValueError("split packed_varlen_attention requires gate_logits.")
        part = layout["cross"]
        cross_out = _varlen_sdpa(
            q.index_select(0, part["q"]),
            k.index_select(0, part["k"]),
            v.index_select(0, part["k"]),
            part["cq"],
            part["ck"],
            causal=False,
            dropout_p=dropout_p,
        )
        gate = gate_logits.index_select(0, part["q"]).sigmoid().to(q.dtype).unsqueeze(-1)
        local_rows = out.index_select(0, part["q"])
        out = out.index_copy(0, part["q"], (1.0 - gate) * local_rows + gate * cross_out)
    return out


def cached_split_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_keys: torch.Tensor,
    demo_keys: torch.Tensor,
    query_positions: Optional[torch.Tensor],
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    key_len = k.size(2)
    allowed = valid_keys[:, None, None, :key_len]
    if query_positions is not None:
        slots = torch.arange(key_len, device=q.device)[None, None, None, :]
        allowed = allowed & (slots <= query_positions[:, None, :, None])

    demo_mask = demo_keys[:, None, None, :key_len]
    local_allowed = allowed & (~demo_mask)
    demo_allowed = allowed & demo_mask

    first_slot = torch.zeros((1, 1, 1, key_len), device=q.device, dtype=torch.bool)
    first_slot[..., 0] = True
    has_local = local_allowed.any(dim=-1, keepdim=True)
    has_demo = demo_allowed.any(dim=-1, keepdim=True)

    safe_local = torch.where(has_local, local_allowed, first_slot.expand_as(local_allowed))
    safe_demo = torch.where(has_demo, demo_allowed, first_slot.expand_as(demo_allowed))

    local = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_local)
    demo = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_demo)
    gate = gate_logits.sigmoid().to(q.dtype).transpose(1, 2).unsqueeze(-1)
    return torch.where(has_demo, (1.0 - gate) * local + gate * demo, local)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: LoopedMTPConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout_p = float(config.attention_dropout)
        self.attention_pattern = config.attention_pattern
        self.split_target_demo_attention = config.split_target_demo_attention

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.target_demo_gate: Optional[nn.Linear] = None
        self.rope = RotaryEmbedding3D(self.head_dim, spatial_base=config.rope_spatial_base)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        pos_xyz: Optional[torch.Tensor] = None,
        sdpa_mask: Optional[torch.Tensor] = None,
        packed_layout: Optional[Dict[str, object]] = None,
        rope_tables: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        drop = self.dropout_p if self.training else 0.0
        if hidden_states.dim() == 2:
            if packed_layout is None:
                raise ValueError("packed_layout is required for 1D packed varlen attention.")
            total_tokens, dim = hidden_states.shape
            qkv = self.qkv_proj(hidden_states).view(total_tokens, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(1)
            qkv_dtype = q.dtype
            if pos_xyz is not None or rope_tables is not None:
                if rope_tables is None:
                    rope_tables = self.rope.tables(pos_xyz)
                cos, sin = rope_tables
                qf, kf = self.rope.apply_rotary(q.float(), k.float(), tables=(cos.unsqueeze(1), sin.unsqueeze(1)))
                q, k = qf.to(qkv_dtype), kf.to(qkv_dtype)
            gate_logits = (
                self.target_demo_gate(hidden_states)
                if (self.split_target_demo_attention and self.target_demo_gate is not None)
                else None
            )
            attn_out = packed_varlen_attention(q, k, v, packed_layout, gate_logits=gate_logits, dropout_p=drop)
            return self.out_proj(attn_out.contiguous().view(total_tokens, dim))

        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must have rank 2 or 3.")
        B, S, D = hidden_states.shape
        qkv = self.qkv_proj(hidden_states).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        qkv_dtype = q.dtype
        if pos_xyz is not None:
            qf, kf = self.rope.apply_rotary(q.float(), k.float(), pos_xyz)
            q, k = qf.to(qkv_dtype), kf.to(qkv_dtype)

        if self.split_target_demo_attention and self.target_demo_gate is not None:
            if sdpa_mask is None or pos_xyz is None:
                raise ValueError("split_target_demo_attention requires sdpa_mask and pos_xyz.")
            attn_out = padded_split_attention(
                q, k, v, sdpa_mask, pos_xyz[..., 2], self.target_demo_gate(hidden_states), dropout_p=drop
            )
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=drop)
        return self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, S, D))

    def forward_with_cache(
        self,
        hidden_states: torch.Tensor,
        *,
        pos_xyz: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cache_position: Optional[torch.Tensor] = None,
        sdpa_mask: Optional[torch.Tensor] = None,
        demo_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, S, D = hidden_states.shape
        qkv = self.qkv_proj(hidden_states).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        qkv_dtype = q.dtype
        if pos_xyz is not None:
            qf, kf = self.rope.apply_rotary(q.float(), k.float(), pos_xyz)
            q, k = qf.to(qkv_dtype), kf.to(qkv_dtype)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            if cache_position is None:
                raise ValueError("cache_position is required when decoding with past_key_value.")
            positions = cache_query_positions(cache_position, B, S)
            if cache_position.dim() == 2:
                rows = torch.arange(B, device=k.device)[:, None, None]
                heads = torch.arange(self.n_heads, device=k.device)[None, :, None]
                slots = positions[:, None, :]
                past_k.index_put_((rows, heads, slots), k)
                past_v.index_put_((rows, heads, slots), v)
            else:
                past_k.index_copy_(2, positions[0], k)
                past_v.index_copy_(2, positions[0], v)

            query_positions = positions if (S > 1 or cache_position.dim() == 2) else None
            if self.split_target_demo_attention and self.target_demo_gate is not None:
                if attention_mask is None or demo_attention_mask is None:
                    raise ValueError("Split cached decoding requires attention_mask and demo_attention_mask.")
                attn_out = cached_split_attention(
                    q,
                    past_k,
                    past_v,
                    attention_mask,
                    demo_attention_mask,
                    query_positions,
                    self.target_demo_gate(hidden_states),
                )
            else:
                key_len = past_k.size(2)
                if query_positions is not None:
                    allowed = torch.arange(key_len, device=q.device)[None, None, :] <= query_positions[:, :, None]
                    if attention_mask is not None:
                        allowed = allowed & attention_mask[:, None, :key_len]
                elif attention_mask is not None:
                    allowed = attention_mask[:, None, :key_len].expand(B, S, key_len)
                else:
                    allowed = torch.ones((B, S, key_len), device=q.device, dtype=torch.bool)
                first_slot = torch.zeros_like(allowed)
                first_slot[..., 0] = True
                safe_allowed = torch.where(allowed.any(dim=-1, keepdim=True), allowed, first_slot)
                attn_out = F.scaled_dot_product_attention(q, past_k, past_v, attn_mask=safe_allowed.unsqueeze(1))
            return self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, S, D)), None

        if self.split_target_demo_attention and self.target_demo_gate is not None:
            if sdpa_mask is None:
                raise ValueError("Prompt prefill with split_target_demo_attention requires sdpa_mask.")
            attn_out = padded_split_attention(
                q, k, v, sdpa_mask, pos_xyz[..., 2], self.target_demo_gate(hidden_states), dropout_p=0.0
            )
        else:
            attn_bias = sdpa_mask
            if attn_bias is None and attention_mask is not None:
                key_invalid = ~attention_mask[:, None, None, : k.size(2)]
                first_slot = torch.zeros_like(key_invalid)
                first_slot[..., 0] = True
                key_invalid = torch.where(key_invalid.all(dim=-1, keepdim=True), ~first_slot, key_invalid)
                attn_bias = torch.zeros((B, 1, S, k.size(2)), device=q.device, dtype=q.dtype).masked_fill(
                    key_invalid, float("-inf")
                )
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        return self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, S, D)), (k, v)


def grid_to_tokens(grid: Iterable[Iterable[int]], final_token: int = NEXT_LINE_TOKEN_ID) -> List[int]:
    tokens: List[int] = []
    for row in grid:
        for val in row:
            iv = int(val)
            if iv < 0 or iv > 9:
                raise ValueError(f"ARC grid colors must be in [0, 9], got {iv}.")
            tokens.append(iv)
        tokens.append(NEXT_LINE_TOKEN_ID)
    if not tokens:
        raise ValueError("ARC grid must contain at least one row.")
    tokens[-1] = int(final_token)
    return tokens


def encode_pair(pair: Dict[str, object]) -> Tuple[torch.Tensor, int]:
    tokens = [START_TOKEN_ID]
    tokens.extend(grid_to_tokens(pair["input"], IO_SEPARATOR_TOKEN_ID))
    sep_index = len(tokens) - 1
    if pair.get("output") is not None:
        tokens.extend(grid_to_tokens(pair["output"], END_PAIR_TOKEN_ID))
    return torch.tensor(tokens, dtype=torch.long), sep_index


def encode_context(
    demonstrations: Sequence[Dict[str, object]],
    target: Dict[str, object],
) -> Tuple[torch.Tensor, int]:
    tokens = [START_TOKEN_ID]
    target_sep = -1
    for idx, pair in enumerate([*demonstrations, target]):
        if idx < len(demonstrations) and pair.get("output") is None:
            raise ValueError("Demonstration pairs must include outputs.")
        tokens.extend(grid_to_tokens(pair["input"], IO_SEPARATOR_TOKEN_ID))
        if idx == len(demonstrations):
            target_sep = len(tokens) - 1
        if pair.get("output") is not None:
            tokens.extend(grid_to_tokens(pair["output"], END_PAIR_TOKEN_ID))
    return torch.tensor(tokens, dtype=torch.long), target_sep


def compute_positions_3d(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if input_ids.dim() != 2:
        raise ValueError("compute_positions_3d expects input_ids with shape [batch, seq_len].")
    B, S = input_ids.shape
    ids_list = input_ids.detach().cpu().tolist()
    mask_list = (
        [[True] * S for _ in range(B)]
        if attention_mask is None
        else attention_mask.detach().cpu().bool().tolist()
    )
    out = torch.zeros((B, S, 3), dtype=torch.int32)
    out_acc = out.numpy()
    for b in range(B):
        x, y, z = 0, 0, 1
        row_ids = ids_list[b]
        row_mask = mask_list[b]
        for t in range(S):
            if not row_mask[t]:
                continue
            val = row_ids[t]
            if val == START_TOKEN_ID:
                out_acc[b, t, 0] = 0
                out_acc[b, t, 1] = 0
                out_acc[b, t, 2] = 0
                x, y, z = 0, 0, 1
                continue
            px = 0 if x < 0 else (30 if x > 30 else x)
            py = 0 if y < 0 else (29 if y > 29 else y)
            out_acc[b, t, 0] = px
            out_acc[b, t, 1] = py
            out_acc[b, t, 2] = z
            if val == IO_SEPARATOR_TOKEN_ID or val == END_PAIR_TOKEN_ID:
                x, y = 0, 0
                z += 1
            elif val == NEXT_LINE_TOKEN_ID:
                x = 0
                y += 1
            else:
                x += 1
    return out.to(device=input_ids.device)


def left_pad_sequences(
    sequences: Sequence[Sequence[int]],
    pad_token_id: int = END_PAIR_TOKEN_ID,
    device: Optional[torch.device] = None,
    padded_length: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("Expected at least one prompt sequence.")
    device = torch.device("cpu") if device is None else device
    batch_size = len(sequences)
    longest = max(len(seq) for seq in sequences)
    max_len = longest if padded_length is None else int(padded_length)
    if max_len < longest:
        raise ValueError(f"padded_length={max_len} < longest sequence ({longest}).")
    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    for idx, seq in enumerate(sequences):
        slen = len(seq)
        start = max_len - slen
        input_ids[idx, start:] = torch.as_tensor(seq, dtype=torch.long, device=device)
        attention_mask[idx, start:] = True
    return input_ids, attention_mask


def grid_update(state: torch.Tensor, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    x, y, z = state.unbind(-1)
    pos_x = torch.clamp(x, min=0, max=30)
    pos_y = torch.clamp(y, min=0, max=29)
    pos_z = z

    is_start = token_ids == START_TOKEN_ID
    is_sep = token_ids == IO_SEPARATOR_TOKEN_ID
    is_end = token_ids == END_PAIR_TOKEN_ID
    is_nl = token_ids == NEXT_LINE_TOKEN_ID

    zeros = torch.zeros_like(x)
    pos_z = torch.where(is_start, zeros, pos_z)

    next_x = torch.where(is_nl, zeros, x + 1)
    next_y = torch.where(is_nl, y + 1, y)
    next_z = z
    is_boundary = is_sep | is_end
    next_x = torch.where(is_boundary | is_start, zeros, next_x)
    next_y = torch.where(is_boundary | is_start, zeros, next_y)
    next_z = torch.where(is_boundary, z + 1, next_z)
    next_z = torch.where(is_start, torch.ones_like(next_z), next_z)
    return (
        torch.stack([next_x, next_y, next_z], dim=-1).to(torch.int32),
        torch.stack([pos_x, pos_y, pos_z], dim=-1).to(torch.int32),
    )


def speculative_grid_positions(state: torch.Tensor, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    states = [state.to(torch.int32)]
    positions = []
    cur = state.to(torch.int32)
    for idx in range(tokens.size(1)):
        cur, pos = grid_update(cur, tokens[:, idx])
        states.append(cur)
        positions.append(pos)
    return torch.stack(states, dim=1), torch.stack(positions, dim=1)


def derive_initial_state_from_prompt(
    input_ids: torch.Tensor,
    positions_3d: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    last_tokens = input_ids[:, -1]
    last_pos = positions_3d[:, -1].to(torch.int32)
    next_state, _ = grid_update(last_pos, last_tokens)
    finished = last_tokens == END_PAIR_TOKEN_ID
    return next_state, finished


def collate_episodes(
    episodes: Sequence[Tuple[torch.Tensor, int]],
    *,
    packed: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    device = torch.device("cpu") if device is None else device
    lengths = [int(toks.numel()) for toks, _ in episodes]
    max_len = max(lengths)
    padded_ids = torch.full((len(episodes), max_len), END_PAIR_TOKEN_ID, dtype=torch.long, device=device)
    mask = torch.zeros((len(episodes), max_len), dtype=torch.bool, device=device)
    for row, (toks, _) in enumerate(episodes):
        padded_ids[row, : len(toks)] = toks.to(device=device, dtype=torch.long)
        mask[row, : len(toks)] = True
    pos_3d = compute_positions_3d(padded_ids, mask)
    sep_indices = torch.tensor([sep for _, sep in episodes], dtype=torch.int32, device=device)
    if not packed:
        return {
            "input_ids": padded_ids,
            "attention_mask": mask,
            "positions_3d": pos_3d,
            "sep_indices": sep_indices,
        }
    cu = [0]
    for ln in lengths:
        cu.append(cu[-1] + ln)
    return {
        "input_ids": padded_ids[mask],
        "positions_3d": pos_3d[mask],
        "sep_indices": sep_indices,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
        "max_seqlen": max_len,
    }
