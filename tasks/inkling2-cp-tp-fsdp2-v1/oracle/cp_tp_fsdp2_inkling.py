"""Exact 3D (FSDP2 x CP x TP) + Sequence-Parallel + Packed cu_seqlens Inkling-2 trainer."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling2_packed_ref import (
    Inkling2LayerConfig,
    Inkling2PackedReferenceLayer,
    cu_seqlens_to_doc_ids,
    softcapped_swiglu,
)


def _flat_shard(tensor: torch.Tensor, rank: int, group_size: int) -> torch.Tensor:
    flat = tensor.detach().reshape(-1)
    chunk = (flat.numel() + group_size - 1) // group_size
    padded = F.pad(flat, (0, chunk * group_size - flat.numel()))
    return padded[rank * chunk : (rank + 1) * chunk].clone()


class _AllGatherSeqAcrossGroup(torch.autograd.Function):
    """Forward All-Gather along sequence (`dim=1`); backward Reduce-Scatter (SUM) along `dim=1`."""

    @staticmethod
    def forward(ctx, *chunks: torch.Tensor):
        full = torch.cat(chunks, dim=1)
        return tuple(full.clone() for _ in chunks)

    @staticmethod
    def backward(ctx, *grads: torch.Tensor):
        total_grad = torch.stack(grads, dim=0).sum(dim=0)
        return tuple(s.contiguous() for s in total_grad.chunk(len(grads), dim=1))


class _ReduceScatterSeqAcrossGroup(torch.autograd.Function):
    """Forward Reduce-Scatter (SUM) along sequence (`dim=1`); backward All-Gather along `dim=1`."""

    @staticmethod
    def forward(ctx, *partials: torch.Tensor):
        total = torch.stack(partials, dim=0).sum(dim=0)
        return tuple(s.contiguous() for s in total.chunk(len(partials), dim=1))

    @staticmethod
    def backward(ctx, *grad_slices: torch.Tensor):
        full_grad = torch.cat(grad_slices, dim=1)
        return tuple(full_grad.clone() for _ in grad_slices)


class _LeftHaloExchange(torch.autograd.Function):
    """Differentiable P2P left-boundary halo exchange of `halo_len` tokens across an ordered sequence group."""

    @staticmethod
    def forward(ctx, halo_len: int, *chunks: torch.Tensor):
        ctx.halo_len = int(halo_len)
        B, _, C = chunks[0].shape
        zero_pad = chunks[0].new_zeros((B, halo_len, C))
        out = []
        for idx, ch in enumerate(chunks):
            left = zero_pad if idx == 0 else chunks[idx - 1][:, -halo_len:, :]
            out.append(torch.cat((left, ch), dim=1))
        return tuple(out)

    @staticmethod
    def backward(ctx, *grad_exts: torch.Tensor):
        h = ctx.halo_len
        n = len(grad_exts)
        d_chunks = [ge[:, h:, :].clone() for ge in grad_exts]
        for idx in range(n - 1):
            d_chunks[idx][:, -h:, :] = d_chunks[idx][:, -h:, :] + grad_exts[idx + 1][:, :h, :]
        return (None, *d_chunks)


def _distributed_packed_short_conv(
    chunks: list[torch.Tensor],
    weights_per_rank: list[torch.Tensor],
    doc_ids_dp: torch.Tensor,
    kernel_size: int,
) -> list[torch.Tensor]:
    """Run causal depthwise `ShortConv` across sequence-partitioned `chunks` with `cu_seqlens` boundary masking."""
    halo_len = kernel_size - 1
    B_dp, L, _ = chunks[0].shape
    assert L >= halo_len, f"Local chunk length {L} must be >= halo_len {halo_len}"

    ext_chunks = _LeftHaloExchange.apply(halo_len, *chunks)
    neg_pad = torch.full((B_dp, halo_len), -1, dtype=doc_ids_dp.dtype, device=doc_ids_dp.device)
    padded_docs = torch.cat((neg_pad, doc_ids_dp), dim=1)

    outputs: list[torch.Tensor] = []
    scale = 1.0 / math.sqrt(kernel_size + 1)
    for idx, (ch, ext, w) in enumerate(zip(chunks, ext_chunks, weights_per_rank)):
        # `ext` covers padded_docs slice `[idx * L : idx * L + halo_len + L]`
        ext_docs = padded_docs[:, idx * L : idx * L + halo_len + L]
        cur_docs = ext_docs[:, halo_len : halo_len + L]
        ef = ext.float()
        wf = w.float()
        C = ch.shape[-1]

        acc = torch.zeros((B_dp, L, C), dtype=torch.float32, device=ch.device)
        for lag in range(kernel_size):
            tap_w = wf[:, kernel_size - 1 - lag].view(1, 1, C)
            src_slice = ef[:, halo_len - lag : halo_len + L - lag, :]
            if lag == 0:
                acc = acc + src_slice * tap_w
            else:
                src_docs = ext_docs[:, halo_len - lag : halo_len + L - lag]
                same_doc = (cur_docs == src_docs).unsqueeze(-1).float()
                acc = acc + src_slice * tap_w * same_doc

        outputs.append(((acc + ch.float()) * scale).to(ch.dtype))
    return outputs


class Rank3DShardWorker(nn.Module):
    """Owns ONLY `(dp_rank, cp_rank, tp_rank)`'s local 3D FSDP2+CP+TP parameter shards."""

    def __init__(
        self,
        full_sd: dict[str, torch.Tensor],
        cfg: Inkling2LayerConfig,
        dp_rank: int,
        cp_rank: int,
        tp_rank: int,
        dp_size: int,
        cp_size: int,
        tp_size: int,
    ):
        super().__init__()
        self.cfg = cfg
        self.dp_rank = dp_rank
        self.cp_rank = cp_rank
        self.tp_rank = tp_rank
        self.dp_size = dp_size
        self.cp_size = cp_size
        self.tp_size = tp_size
        self.dp_cp_rank = dp_rank * cp_size + cp_rank
        self.dp_cp_size = dp_size * cp_size
        self.world_rank = self.dp_cp_rank * tp_size + tp_rank
        self.world_size = self.dp_cp_size * tp_size
        self.shards = nn.ParameterDict()
        self.meta: dict[str, tuple[str, tuple[int, ...], int]] = {}
        self._init_from_state_dict(full_sd)

    def _safe_key(self, name: str) -> str:
        return name.replace(".", "__")

    def _init_from_state_dict(self, full_sd: dict[str, torch.Tensor]) -> None:
        Hq = self.cfg.num_q_heads
        Hkv = self.cfg.num_kv_heads
        dh = self.cfg.head_dim
        M = self.cfg.d_mlp

        q_h_per_tp = Hq // self.tp_size
        kv_h_per_tp = Hkv // self.tp_size
        q_per_tp = q_h_per_tp * dh
        kv_per_tp = kv_h_per_tp * dh
        mlp_per_tp = M // self.tp_size

        colwise_q = {"q_proj.weight", "rel_linear.weight", "rel_linear.bias", "attn_gate_proj.weight"}
        colwise_kv = {"k_proj.weight", "v_proj.weight"}
        colwise_mlp = {"gate_proj.weight", "up_proj.weight"}

        for name, full_t in full_sd.items():
            if name in colwise_q:
                tp_slice = full_t[self.tp_rank * q_per_tp : (self.tp_rank + 1) * q_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_cp_rank, self.dp_cp_size)
                self.meta[name] = ("tp_col0", tuple(tp_slice.shape), tp_slice.numel())
            elif name in colwise_kv:
                tp_slice = full_t[self.tp_rank * kv_per_tp : (self.tp_rank + 1) * kv_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_cp_rank, self.dp_cp_size)
                self.meta[name] = ("tp_col0", tuple(tp_slice.shape), tp_slice.numel())
            elif name in colwise_mlp:
                tp_slice = full_t[self.tp_rank * mlp_per_tp : (self.tp_rank + 1) * mlp_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_cp_rank, self.dp_cp_size)
                self.meta[name] = ("tp_col0", tuple(tp_slice.shape), tp_slice.numel())
            elif name == "o_proj.weight":
                tp_slice = full_t[:, self.tp_rank * q_per_tp : (self.tp_rank + 1) * q_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_cp_rank, self.dp_cp_size)
                self.meta[name] = ("tp_row1", tuple(tp_slice.shape), tp_slice.numel())
            elif name == "down_proj.weight":
                tp_slice = full_t[:, self.tp_rank * mlp_per_tp : (self.tp_rank + 1) * mlp_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_cp_rank, self.dp_cp_size)
                self.meta[name] = ("tp_row1", tuple(tp_slice.shape), tp_slice.numel())
            elif name in ("k_sconv", "v_sconv", "k_clip_scale"):
                tp_slice = full_t[self.tp_rank * kv_h_per_tp : (self.tp_rank + 1) * kv_h_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_cp_rank, self.dp_cp_size)
                self.meta[name] = ("tp_col0", tuple(tp_slice.shape), tp_slice.numel())
            elif name in ("rel_proj", "sink"):
                tp_slice = full_t[self.tp_rank * q_h_per_tp : (self.tp_rank + 1) * q_h_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_cp_rank, self.dp_cp_size)
                self.meta[name] = ("tp_col0", tuple(tp_slice.shape), tp_slice.numel())
            else:
                shard = _flat_shard(full_t, self.world_rank, self.world_size)
                self.meta[name] = ("world_sharded", tuple(full_t.shape), full_t.numel())

            self.shards[self._safe_key(name)] = nn.Parameter(shard)


class Sharded3DInkling2Trainer:
    """3D `(dp_size x cp_size x tp_size)` FSDP2 + CP + Sequence-Parallel TP trainer for Inkling-2."""

    def __init__(
        self,
        cfg: Inkling2LayerConfig,
        dp_size: int,
        cp_size: int,
        tp_size: int,
        lr: float = 3e-3,
        weight_decay: float = 0.02,
    ):
        assert cfg.num_q_heads % tp_size == 0 and cfg.num_kv_heads % tp_size == 0
        assert cfg.d_mlp % tp_size == 0
        self.cfg = cfg
        self.dp_size = dp_size
        self.cp_size = cp_size
        self.tp_size = tp_size
        self.dp_cp_size = dp_size * cp_size
        self.world_size = dp_size * cp_size * tp_size

        ref = Inkling2PackedReferenceLayer(cfg)
        init_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
        del ref

        workers = []
        for dp_r in range(dp_size):
            for cp_r in range(cp_size):
                for tp_r in range(tp_size):
                    workers.append(Rank3DShardWorker(init_sd, cfg, dp_r, cp_r, tp_r, dp_size, cp_size, tp_size))
        self.workers = nn.ModuleList(workers)
        self.optimizers = [
            torch.optim.AdamW(w.parameters(), lr=lr, weight_decay=weight_decay, eps=1e-5) for w in self.workers
        ]

    def _world_rank(self, dp_r: int, cp_r: int, tp_r: int) -> int:
        return (dp_r * self.cp_size + cp_r) * self.tp_size + tp_r

    def _unshard_param(self, name: str, dp_r: int, cp_r: int, tp_r: int) -> torch.Tensor:
        w = self.workers[self._world_rank(dp_r, cp_r, tp_r)]
        key = w._safe_key(name)
        mode, shape, valid_numel = w.meta[name]
        if mode == "world_sharded":
            parts = [self.workers[r].shards[key].data for r in range(self.world_size)]
            return torch.cat(parts, dim=0)[:valid_numel].view(shape)
        parts = [
            self.workers[self._world_rank(dr, cr, tp_r)].shards[key].data
            for dr in range(self.dp_size)
            for cr in range(self.cp_size)
        ]
        return torch.cat(parts, dim=0)[:valid_numel].view(shape)

    @staticmethod
    def _sp_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)

    def forward_all_ranks(
        self,
        global_x: torch.Tensor,
        global_block_history: torch.Tensor,
        cu_seqlens: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        B, T, D = global_x.shape
        assert B % self.dp_size == 0, f"B={B} must be divisible by dp_size={self.dp_size}"
        assert T % (self.cp_size * self.tp_size) == 0, f"T={T} must be divisible by cp*tp={self.cp_size * self.tp_size}"

        B_dp = B // self.dp_size
        T_cp = T // self.cp_size
        T_sp = T // (self.cp_size * self.tp_size)
        K = self.cfg.conv_kernel_size
        assert T_sp >= K - 1, f"T_sp={T_sp} must be >= conv_kernel_size - 1 = {K - 1}"

        Hq_loc = self.cfg.num_q_heads // self.tp_size
        Hkv_loc = self.cfg.num_kv_heads // self.tp_size
        dh = self.cfg.head_dim
        gqa_groups = Hq_loc // Hkv_loc
        doc_ids_all = cu_seqlens_to_doc_ids(cu_seqlens, T, global_x.device)

        self._live_unsharded: dict[tuple[str, int, int, int], torch.Tensor] = {}

        def get_p(name: str, dp_r: int, cp_r: int, tp_r: int) -> torch.Tensor:
            val = self._unshard_param(name, dp_r, cp_r, tp_r).detach().clone().requires_grad_(True)
            self._live_unsharded[(name, dp_r, cp_r, tp_r)] = val
            return val

        rank_outputs: list[torch.Tensor] = [None] * self.world_size  # type: ignore[list-item]
        pos_all = torch.arange(T, device=global_x.device)

        for dp_r in range(self.dp_size):
            x_dp = global_x[dp_r * B_dp : (dp_r + 1) * B_dp]
            bh_dp = global_block_history[dp_r * B_dp : (dp_r + 1) * B_dp]
            docs_dp = doc_ids_all[dp_r * B_dp : (dp_r + 1) * B_dp]

            # 1. SP Input Slice `[B_dp, T_sp, D]` + SP `input_norm` + All-Gather across TP -> `[B_dp, T_cp, D]`
            x_sp: dict[tuple[int, int], torch.Tensor] = {}
            bh_sp: dict[tuple[int, int], torch.Tensor] = {}
            h_norm_cp: dict[tuple[int, int], torch.Tensor] = {}

            for cp_r in range(self.cp_size):
                hn_sp_list: list[torch.Tensor] = []
                for tp_r in range(self.tp_size):
                    s0 = (cp_r * self.tp_size + tp_r) * T_sp
                    s1 = s0 + T_sp
                    xr = x_dp[:, s0:s1, :].detach().clone().requires_grad_(global_x.requires_grad)
                    bhr = bh_dp[:, s0:s1, :, :].detach().clone()
                    x_sp[(cp_r, tp_r)] = xr
                    bh_sp[(cp_r, tp_r)] = bhr
                    hn_sp_list.append(self._sp_rms_norm(xr, get_p("input_norm.weight", dp_r, cp_r, tp_r), self.cfg.eps))

                hn_cp_tuple = _AllGatherSeqAcrossGroup.apply(*hn_sp_list)
                for tp_r in range(self.tp_size):
                    h_norm_cp[(cp_r, tp_r)] = hn_cp_tuple[tp_r]

            # 2. Q / K / V projections on `[B_dp, T_cp, D]` + Cross-CP `cu_seqlens`-masked `k_sconv` & `v_sconv`
            q_cp: dict[tuple[int, int], torch.Tensor] = {}
            k_raw_by_tp: dict[int, list[torch.Tensor]] = {tp_r: [] for tp_r in range(self.tp_size)}
            v_raw_by_tp: dict[int, list[torch.Tensor]] = {tp_r: [] for tp_r in range(self.tp_size)}
            k_w_by_tp: dict[int, list[torch.Tensor]] = {tp_r: [] for tp_r in range(self.tp_size)}
            v_w_by_tp: dict[int, list[torch.Tensor]] = {tp_r: [] for tp_r in range(self.tp_size)}

            for cp_r in range(self.cp_size):
                for tp_r in range(self.tp_size):
                    hn = h_norm_cp[(cp_r, tp_r)]
                    q_cp[(cp_r, tp_r)] = F.linear(hn, get_p("q_proj.weight", dp_r, cp_r, tp_r)).view(B_dp, T_cp, Hq_loc, dh)
                    k_raw_by_tp[tp_r].append(F.linear(hn, get_p("k_proj.weight", dp_r, cp_r, tp_r)))
                    v_raw_by_tp[tp_r].append(F.linear(hn, get_p("v_proj.weight", dp_r, cp_r, tp_r)))
                    k_w_by_tp[tp_r].append(get_p("k_sconv", dp_r, cp_r, tp_r).reshape(Hkv_loc * dh, K))
                    v_w_by_tp[tp_r].append(get_p("v_sconv", dp_r, cp_r, tp_r).reshape(Hkv_loc * dh, K))

            k_clipped_cp: dict[tuple[int, int], torch.Tensor] = {}
            v_conv_cp: dict[tuple[int, int], torch.Tensor] = {}

            for tp_r in range(self.tp_size):
                k_conv_list = _distributed_packed_short_conv(k_raw_by_tp[tp_r], k_w_by_tp[tp_r], docs_dp, K)
                v_conv_list = _distributed_packed_short_conv(v_raw_by_tp[tp_r], v_w_by_tp[tp_r], docs_dp, K)
                for cp_r in range(self.cp_size):
                    kc = k_conv_list[cp_r].view(B_dp, T_cp, Hkv_loc, dh)
                    vc = v_conv_list[cp_r].view(B_dp, T_cp, Hkv_loc, dh)
                    u_k = kc.float() * get_p("k_clip_scale", dp_r, cp_r, tp_r).float().unsqueeze(0).unsqueeze(0)
                    kn = torch.sqrt(u_k.square().sum(dim=-1, keepdim=True) + self.cfg.eps)
                    k_clipped_cp[(cp_r, tp_r)] = (u_k * (self.cfg.qk_clip_tau / kn).clamp_max(1.0)).to(global_x.dtype)
                    v_conv_cp[(cp_r, tp_r)] = vc

            # 3. All-Gather KV across CP (`[B_dp, T_cp, Hkv_loc, dh] -> [B_dp, T, Hkv_loc, dh]`)
            k_full_for_rank: dict[tuple[int, int], torch.Tensor] = {}
            v_full_for_rank: dict[tuple[int, int], torch.Tensor] = {}
            for tp_r in range(self.tp_size):
                kg = _AllGatherSeqAcrossGroup.apply(*(k_clipped_cp[(cp_r, tp_r)] for cp_r in range(self.cp_size)))
                vg = _AllGatherSeqAcrossGroup.apply(*(v_conv_cp[(cp_r, tp_r)] for cp_r in range(self.tp_size if False else self.cp_size)))
                for cp_r in range(self.cp_size):
                    k_full_for_rank[(cp_r, tp_r)] = kg[cp_r]
                    v_full_for_rank[(cp_r, tp_r)] = vg[cp_r]

            # 4. Packed Causal + Same-Document GQA with RelativePositionBias & Sink, then Reduce-Scatter `o_proj` to SP!
            o_sp_ordered: list[torch.Tensor] = []
            post_conv_weights_ordered: list[torch.Tensor] = []

            for cp_r in range(self.cp_size):
                pos_q = pos_all[cp_r * T_cp : (cp_r + 1) * T_cp]
                dist_idx = (pos_q[:, None] - pos_all[None, :]).clamp(0, self.cfg.max_rel_dist - 1)
                causal_ok = pos_q[:, None] >= pos_all[None, :]
                docs_q = docs_dp[:, cp_r * T_cp : (cp_r + 1) * T_cp]
                valid_mask = causal_ok.unsqueeze(0) & (docs_q[:, :, None] == docs_dp[:, None, :])

                o_partials_tp: list[torch.Tensor] = []
                for tp_r in range(self.tp_size):
                    hn = h_norm_cp[(cp_r, tp_r)]
                    q = q_cp[(cp_r, tp_r)]
                    u_q = q.float() * get_p("q_clip_scale", dp_r, cp_r, tp_r).float().view(1, 1, 1, dh)
                    qn = torch.sqrt(u_q.square().sum(dim=-1, keepdim=True) + self.cfg.eps)
                    q_c = (u_q * (self.cfg.qk_clip_tau / qn).clamp_max(1.0)).to(global_x.dtype)

                    rel_h = F.silu(
                        F.linear(hn, get_p("rel_linear.weight", dp_r, cp_r, tp_r), get_p("rel_linear.bias", dp_r, cp_r, tp_r))
                    ).view(B_dp, T_cp, Hq_loc, dh)
                    rel_table = torch.einsum("bthd,hdr->bhtr", rel_h, get_p("rel_proj", dp_r, cp_r, tp_r))
                    t_local_idx = torch.arange(T_cp, device=global_x.device)[:, None]
                    rel_bias = rel_table[:, :, t_local_idx, dist_idx]

                    qh = q_c.transpose(1, 2)
                    kh = k_full_for_rank[(cp_r, tp_r)].transpose(1, 2).repeat_interleave(gqa_groups, dim=1)
                    vh = v_full_for_rank[(cp_r, tp_r)].transpose(1, 2).repeat_interleave(gqa_groups, dim=1)

                    scores = torch.matmul(qh, kh.transpose(-1, -2)) * (dh ** -0.5) + rel_bias
                    scores = scores.masked_fill(~valid_mask.unsqueeze(1), -1.0e9)

                    sink_col = get_p("sink", dp_r, cp_r, tp_r).view(1, Hq_loc, 1, 1).expand(B_dp, Hq_loc, T_cp, 1)
                    probs = F.softmax(torch.cat((scores, sink_col), dim=-1).float(), dim=-1).to(global_x.dtype)[..., :T]
                    attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(B_dp, T_cp, Hq_loc * dh)

                    attn_gated = attn_out * torch.sigmoid(F.linear(hn, get_p("attn_gate_proj.weight", dp_r, cp_r, tp_r)))
                    o_partials_tp.append(F.linear(attn_gated, get_p("o_proj.weight", dp_r, cp_r, tp_r), None))

                o_rs_tp = _ReduceScatterSeqAcrossGroup.apply(*o_partials_tp)
                for tp_r in range(self.tp_size):
                    o_sp = o_rs_tp[tp_r] + get_p("o_proj.bias", dp_r, cp_r, tp_r).to(global_x.dtype)
                    o_sp_ordered.append(o_sp)
                    post_conv_weights_ordered.append(get_p("post_attn_sconv", dp_r, cp_r, tp_r))

            # 5. `post_attn_sconv` across the full `CP x SP` sequence ring (`cp_size * tp_size` chunks of length `T_sp`)
            post_conv_sp_ordered = _distributed_packed_short_conv(o_sp_ordered, post_conv_weights_ordered, docs_dp, K)

            # 6. SP-local `BlockAttentionResidual` + `MessageGate` + `mlp_norm`, then TP `SoftcappedSwiGLU` MLP -> SP!
            h_mid_sp: dict[tuple[int, int], torch.Tensor] = {}
            mlp_in_cp: dict[tuple[int, int], torch.Tensor] = {}

            for cp_r in range(self.cp_size):
                mlp_sp_list: list[torch.Tensor] = []
                for tp_r in range(self.tp_size):
                    seq_idx = cp_r * self.tp_size + tp_r
                    xr = x_sp[(cp_r, tp_r)]
                    bhr = bh_sp[(cp_r, tp_r)]
                    h_after = xr + post_conv_sp_ordered[seq_idx]

                    stacked = torch.cat((bhr, h_after.unsqueeze(-2)), dim=-2).float()
                    stacked_norm = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + self.cfg.eps)
                    logits_blk = torch.matmul(stacked_norm, get_p("block_queries", dp_r, cp_r, tp_r).float().t()) * (D ** -0.5)
                    logits_blk = logits_blk + get_p("block_prior", dp_r, cp_r, tp_r).float().view(1, 1, -1, 1)
                    weights_blk = F.softmax(logits_blk, dim=-2)
                    msg = torch.matmul(weights_blk.transpose(-1, -2), stacked_norm).mean(dim=-2).to(xr.dtype)

                    nh = self._sp_rms_norm(h_after, get_p("msg_norm_h.weight", dp_r, cp_r, tp_r), self.cfg.eps)
                    nm = self._sp_rms_norm(msg, get_p("msg_norm_m.weight", dp_r, cp_r, tp_r), self.cfg.eps)
                    gate_h = F.silu(F.linear(torch.cat((nh, nm), dim=-1), get_p("msg_down_proj.weight", dp_r, cp_r, tp_r)))
                    fg = torch.tanh(
                        F.linear(gate_h, get_p("forget_gate_proj.weight", dp_r, cp_r, tp_r), get_p("forget_gate_proj.bias", dp_r, cp_r, tp_r))
                    )
                    mg = torch.tanh(
                        F.linear(gate_h, get_p("message_gate_proj.weight", dp_r, cp_r, tp_r), get_p("message_gate_proj.bias", dp_r, cp_r, tp_r))
                    )
                    hm = (1.0 - fg) * h_after + mg * msg
                    h_mid_sp[(cp_r, tp_r)] = hm
                    mlp_sp_list.append(self._sp_rms_norm(hm, get_p("mlp_norm.weight", dp_r, cp_r, tp_r), self.cfg.eps))

                mlp_cp_tuple = _AllGatherSeqAcrossGroup.apply(*mlp_sp_list)
                for tp_r in range(self.tp_size):
                    mlp_in_cp[(cp_r, tp_r)] = mlp_cp_tuple[tp_r]

            for cp_r in range(self.cp_size):
                down_partials_tp: list[torch.Tensor] = []
                for tp_r in range(self.tp_size):
                    mi = mlp_in_cp[(cp_r, tp_r)]
                    g_out = F.linear(mi, get_p("gate_proj.weight", dp_r, cp_r, tp_r))
                    u_out = F.linear(mi, get_p("up_proj.weight", dp_r, cp_r, tp_r))
                    act = softcapped_swiglu(g_out, u_out)
                    down_partials_tp.append(F.linear(act, get_p("down_proj.weight", dp_r, cp_r, tp_r), None))

                down_rs_tp = _ReduceScatterSeqAcrossGroup.apply(*down_partials_tp)
                for tp_r in range(self.tp_size):
                    mlp_out_sp = down_rs_tp[tp_r] + get_p("down_proj.bias", dp_r, cp_r, tp_r).to(global_x.dtype)
                    rank_outputs[self._world_rank(dp_r, cp_r, tp_r)] = h_mid_sp[(cp_r, tp_r)] + mlp_out_sp

        return rank_outputs

    def backward_and_reduce_grads(
        self,
        rank_outputs: list[torch.Tensor],
        global_target: torch.Tensor,
    ) -> float:
        """Compute per-rank SP-slice MSE loss, backprop, and 3D reduce-scatter onto local FSDP2 shards."""
        B, T, _ = global_target.shape
        B_dp = B // self.dp_size
        T_sp = T // (self.cp_size * self.tp_size)

        for w in self.workers:
            w.zero_grad(set_to_none=True)

        per_rank_losses: list[torch.Tensor] = []
        for dp_r in range(self.dp_size):
            for cp_r in range(self.cp_size):
                for tp_r in range(self.tp_size):
                    s0 = (cp_r * self.tp_size + tp_r) * T_sp
                    s1 = s0 + T_sp
                    targ_sp = global_target[dp_r * B_dp : (dp_r + 1) * B_dp, s0:s1, :]
                    y_r = rank_outputs[self._world_rank(dp_r, cp_r, tp_r)]
                    per_rank_losses.append(F.mse_loss(y_r, targ_sp))

        # Because the `world_size` SP outputs partition `[B, T, D]` into `world_size` equal disjoint blocks,
        # `mean_loss == F.mse_loss(y_full, global_target)`! Backpropagating `sum` gives each rank unit seed `1.0`,
        # scaling every parameter's summed gradient across its disjoint data/sequence/head domain by `world_size`.
        torch.stack(per_rank_losses).sum().backward()
        mean_loss = float(torch.stack(per_rank_losses).mean().item())

        w0 = self.workers[0]
        divisor = float(self.world_size)

        for name, (mode, _, _) in w0.meta.items():
            key = w0._safe_key(name)
            if mode == "world_sharded":
                full_grad = (
                    torch.stack(
                        [
                            self._live_unsharded[(name, w.dp_rank, w.cp_rank, w.tp_rank)].grad.reshape(-1)
                            for w in self.workers
                        ],
                        dim=0,
                    ).sum(dim=0)
                    / divisor
                )
                chunk = w0.shards[key].numel()
                padded = F.pad(full_grad, (0, chunk * self.world_size - full_grad.numel()))
                for r in range(self.world_size):
                    self.workers[r].shards[key].grad = padded[r * chunk : (r + 1) * chunk].clone()
            else:
                for tp_r in range(self.tp_size):
                    tp_grad = (
                        torch.stack(
                            [
                                self._live_unsharded[(name, dr, cr, tp_r)].grad.reshape(-1)
                                for dr in range(self.dp_size)
                                for cr in range(self.cp_size)
                            ],
                            dim=0,
                        ).sum(dim=0)
                        / divisor
                    )
                    chunk = self.workers[self._world_rank(0, 0, tp_r)].shards[key].numel()
                    padded = F.pad(tp_grad, (0, chunk * self.dp_cp_size - tp_grad.numel()))
                    for dr in range(self.dp_size):
                        for cr in range(self.cp_size):
                            idx = dr * self.cp_size + cr
                            self.workers[self._world_rank(dr, cr, tp_r)].shards[key].grad = padded[
                                idx * chunk : (idx + 1) * chunk
                            ].clone()

        self._live_unsharded.clear()
        return mean_loss

    def step_optimizers(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def export_full_grads(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        w0 = self.workers[0]
        for name, (mode, shape, valid_numel) in w0.meta.items():
            key = w0._safe_key(name)
            if mode == "world_sharded":
                parts = [self.workers[r].shards[key].grad for r in range(self.world_size)]
                out[name] = torch.cat(parts, dim=0)[:valid_numel].view(shape).clone()
            else:
                tp_slices = []
                for tp_r in range(self.tp_size):
                    parts = [
                        self.workers[self._world_rank(dr, cr, tp_r)].shards[key].grad
                        for dr in range(self.dp_size)
                        for cr in range(self.cp_size)
                    ]
                    tp_slices.append(torch.cat(parts, dim=0)[:valid_numel].view(shape))
                cat_dim = 1 if mode == "tp_row1" else 0
                out[name] = torch.cat(tp_slices, dim=cat_dim).clone()
        return out

    @torch.no_grad()
    def export_full_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        w0 = self.workers[0]
        for name, (mode, shape, valid_numel) in w0.meta.items():
            key = w0._safe_key(name)
            if mode == "world_sharded":
                parts = [self.workers[r].shards[key].data for r in range(self.world_size)]
                out[name] = torch.cat(parts, dim=0)[:valid_numel].view(shape).clone()
            else:
                tp_slices = [self._unshard_param(name, 0, 0, tp_r) for tp_r in range(self.tp_size)]
                cat_dim = 1 if mode == "tp_row1" else 0
                out[name] = torch.cat(tp_slices, dim=cat_dim).clone()
        return out

    @torch.no_grad()
    def load_full_state_dict(self, full_sd: dict[str, torch.Tensor]) -> None:
        for w in self.workers:
            fresh = Rank3DShardWorker(
                full_sd, self.cfg, w.dp_rank, w.cp_rank, w.tp_rank, self.dp_size, self.cp_size, self.tp_size
            )
            for k, p in w.shards.items():
                p.data.copy_(fresh.shards[k].data)
