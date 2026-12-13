"""Exact 2D (FSDP2 x Selective TP) sharded Inkling-2 trainer with Halo collective & gradient-reduction semantics."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling2_reference_layer import Inkling2LayerConfig, Inkling2ReferenceLayer, causal_short_conv


def _flat_shard(tensor: torch.Tensor, rank: int, group_size: int) -> torch.Tensor:
    flat = tensor.detach().reshape(-1)
    chunk = (flat.numel() + group_size - 1) // group_size
    padded = F.pad(flat, (0, chunk * group_size - flat.numel()))
    return padded[rank * chunk : (rank + 1) * chunk].clone()


class _SumAcrossTP(torch.autograd.Function):
    """Forward SUM all-reduce across a TP group; identity backward per rank (`grad_reduce.SumAcrossGroup`)."""

    @staticmethod
    def forward(ctx, *partials: torch.Tensor):
        total = torch.stack(partials, dim=0).sum(dim=0)
        return tuple(total.clone() for _ in partials)

    @staticmethod
    def backward(ctx, *grads: torch.Tensor):
        return grads


class _SumGradAcrossTP(torch.autograd.Function):
    """Identity forward per rank; backward SUM all-reduce across a TP group (`grad_reduce.SumGradAcrossGroup`)."""

    @staticmethod
    def forward(ctx, *inputs: torch.Tensor):
        return tuple(x.clone() for x in inputs)

    @staticmethod
    def backward(ctx, *grads: torch.Tensor):
        total_grad = torch.stack(grads, dim=0).sum(dim=0)
        return tuple(total_grad.clone() for _ in grads)


class RankShardWorker(nn.Module):
    """Owns ONLY `(dp_rank, tp_rank)`'s local FSDP2+TP parameter shards."""

    def __init__(
        self,
        full_sd: dict[str, torch.Tensor],
        cfg: Inkling2LayerConfig,
        dp_rank: int,
        tp_rank: int,
        dp_size: int,
        tp_size: int,
    ):
        super().__init__()
        self.cfg = cfg
        self.dp_rank = dp_rank
        self.tp_rank = tp_rank
        self.dp_size = dp_size
        self.tp_size = tp_size
        self.world_rank = dp_rank * tp_size + tp_rank
        self.world_size = dp_size * tp_size
        self.shards = nn.ParameterDict()
        self.meta: dict[str, tuple[str, tuple[int, ...], int]] = {}
        self._init_from_state_dict(full_sd)

    def _safe_key(self, name: str) -> str:
        return name.replace('.', '__')

    def _init_from_state_dict(self, full_sd: dict[str, torch.Tensor]) -> None:
        Hq = self.cfg.num_q_heads
        Hkv = self.cfg.num_kv_heads
        dh = self.cfg.head_dim
        q_h_per_tp = Hq // self.tp_size
        kv_h_per_tp = Hkv // self.tp_size
        q_per_tp = q_h_per_tp * dh
        kv_per_tp = kv_h_per_tp * dh

        colwise_q = {'q_proj.weight', 'rel_linear.weight', 'rel_linear.bias', 'attn_gate_proj.weight'}
        colwise_kv = {'k_proj.weight', 'v_proj.weight'}

        for name, full_t in full_sd.items():
            if name in colwise_q:
                tp_slice = full_t[self.tp_rank * q_per_tp : (self.tp_rank + 1) * q_per_tp]
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_col0', tuple(tp_slice.shape), tp_slice.numel())
            elif name in colwise_kv:
                tp_slice = full_t[self.tp_rank * kv_per_tp : (self.tp_rank + 1) * kv_per_tp]
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_col0', tuple(tp_slice.shape), tp_slice.numel())
            elif name == 'o_proj.weight':
                tp_slice = full_t[:, self.tp_rank * q_per_tp : (self.tp_rank + 1) * q_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_row1', tuple(tp_slice.shape), tp_slice.numel())
            elif name in ('k_sconv', 'v_sconv', 'k_clip_scale'):
                tp_slice = full_t[self.tp_rank * kv_h_per_tp : (self.tp_rank + 1) * kv_h_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_col0', tuple(tp_slice.shape), tp_slice.numel())
            elif name in ('rel_proj', 'sink'):
                tp_slice = full_t[self.tp_rank * q_h_per_tp : (self.tp_rank + 1) * q_h_per_tp].contiguous()
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_col0', tuple(tp_slice.shape), tp_slice.numel())
            elif name == 'q_clip_scale':
                # Shared across Q heads -> replicated in forward, partial-head SUM across TP in backward!
                shard = _flat_shard(full_t, self.world_rank, self.world_size)
                self.meta[name] = ('world_per_head_sum', tuple(full_t.shape), full_t.numel())
            else:
                shard = _flat_shard(full_t, self.world_rank, self.world_size)
                self.meta[name] = ('world_rep', tuple(full_t.shape), full_t.numel())

            self.shards[self._safe_key(name)] = nn.Parameter(shard)


class ShardedInkling2Trainer:
    """2D `(dp_size x tp_size)` FSDP2 + Selective-TP trainer for Inkling-2."""

    def __init__(
        self,
        cfg: Inkling2LayerConfig,
        dp_size: int,
        tp_size: int,
        lr: float = 3e-3,
        weight_decay: float = 0.02,
    ):
        assert cfg.num_q_heads % tp_size == 0 and cfg.num_kv_heads % tp_size == 0
        self.cfg = cfg
        self.dp_size = dp_size
        self.tp_size = tp_size
        self.world_size = dp_size * tp_size

        ref = Inkling2ReferenceLayer(cfg)
        init_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
        del ref

        self.workers = nn.ModuleList(
            [
                RankShardWorker(init_sd, cfg, r // tp_size, r % tp_size, dp_size, tp_size)
                for r in range(self.world_size)
            ]
        )
        self.optimizers = [
            torch.optim.AdamW(w.parameters(), lr=lr, weight_decay=weight_decay, eps=1e-5) for w in self.workers
        ]

    def _unshard_param(self, name: str, dp_rank: int, tp_rank: int) -> torch.Tensor:
        w = self.workers[dp_rank * self.tp_size + tp_rank]
        key = w._safe_key(name)
        mode, shape, valid_numel = w.meta[name]
        if mode in ('world_rep', 'world_per_head_sum'):
            parts = [self.workers[r].shards[key].data for r in range(self.world_size)]
            return torch.cat(parts, dim=0)[:valid_numel].view(shape)
        parts = [self.workers[dp_r * self.tp_size + tp_rank].shards[key].data for dp_r in range(self.dp_size)]
        return torch.cat(parts, dim=0)[:valid_numel].view(shape)

    def forward_all_ranks(self, global_x: torch.Tensor, global_block_history: torch.Tensor) -> list[torch.Tensor]:
        """Run forward across all `world_size` ranks (`[B, T, D]` split across `dp_size` along dim 0)."""
        B, T, D = global_x.shape
        assert B % self.dp_size == 0
        B_dp = B // self.dp_size
        Hq_loc = self.cfg.num_q_heads // self.tp_size
        Hkv_loc = self.cfg.num_kv_heads // self.tp_size
        dh = self.cfg.head_dim
        gqa_groups = Hq_loc // Hkv_loc

        self._live_unsharded: dict[tuple[str, int, int], torch.Tensor] = {}

        def get_p(name: str, dp_r: int, tp_r: int) -> torch.Tensor:
            val = self._unshard_param(name, dp_r, tp_r).detach().clone().requires_grad_(True)
            self._live_unsharded[(name, dp_r, tp_r)] = val
            return val

        rank_outputs: list[torch.Tensor] = [None] * self.world_size  # type: ignore[list-item]
        pos = torch.arange(T, device=global_x.device)
        dist_idx = (pos[:, None] - pos[None, :]).clamp(0, self.cfg.max_rel_dist - 1)
        causal_mask = torch.triu(torch.ones(T, T, device=global_x.device, dtype=torch.bool), diagonal=1)

        for dp_r in range(self.dp_size):
            x_slice = global_x[dp_r * B_dp : (dp_r + 1) * B_dp]
            bh_slice = global_block_history[dp_r * B_dp : (dp_r + 1) * B_dp]

            x_per_tp: list[torch.Tensor] = []
            bh_per_tp: list[torch.Tensor] = []
            h_norm_raw_tp: list[torch.Tensor] = []

            for tp_r in range(self.tp_size):
                xr = x_slice.detach().clone().requires_grad_(x_slice.requires_grad)
                bhr = bh_slice.detach().clone()
                x_per_tp.append(xr)
                bh_per_tp.append(bhr)

                in_w = get_p('input_norm.weight', dp_r, tp_r)
                xf = xr.float()
                hn = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.cfg.eps) * in_w.float()).to(xr.dtype)
                h_norm_raw_tp.append(hn)

            # SumGradAcrossTP: identity forward; sums partial d_h_norm from Q/K/V/Rel/Gate across TP in backward!
            h_norm_tp = _SumGradAcrossTP.apply(*h_norm_raw_tp)

            o_partials: list[torch.Tensor] = []
            for tp_r in range(self.tp_size):
                h_norm = h_norm_tp[tp_r]

                q = F.linear(h_norm, get_p('q_proj.weight', dp_r, tp_r)).view(B_dp, T, Hq_loc, dh)
                k_raw = F.linear(h_norm, get_p('k_proj.weight', dp_r, tp_r))
                v_raw = F.linear(h_norm, get_p('v_proj.weight', dp_r, tp_r))

                k_conv = causal_short_conv(k_raw, get_p('k_sconv', dp_r, tp_r).reshape(Hkv_loc * dh, -1)).view(B_dp, T, Hkv_loc, dh)
                v_conv = causal_short_conv(v_raw, get_p('v_sconv', dp_r, tp_r).reshape(Hkv_loc * dh, -1)).view(B_dp, T, Hkv_loc, dh)

                # Local per-head L2 norm over full `head_dim` (NEVER summed across TP!)
                u_q = q.float() * get_p('q_clip_scale', dp_r, tp_r).float().view(1, 1, 1, dh)
                q_norm = torch.sqrt(u_q.square().sum(dim=-1, keepdim=True) + self.cfg.eps)
                q_c = (u_q * (self.cfg.qk_clip_tau / q_norm).clamp_max(1.0)).to(global_x.dtype)

                u_k = k_conv.float() * get_p('k_clip_scale', dp_r, tp_r).float().unsqueeze(0).unsqueeze(0)
                k_norm = torch.sqrt(u_k.square().sum(dim=-1, keepdim=True) + self.cfg.eps)
                k_c = (u_k * (self.cfg.qk_clip_tau / k_norm).clamp_max(1.0)).to(global_x.dtype)

                rel_h = F.silu(
                    F.linear(h_norm, get_p('rel_linear.weight', dp_r, tp_r), get_p('rel_linear.bias', dp_r, tp_r))
                ).view(B_dp, T, Hq_loc, dh)
                rel_table = torch.einsum('bthd,hdr->bhtr', rel_h, get_p('rel_proj', dp_r, tp_r))
                rel_bias = rel_table[:, :, pos[:, None], dist_idx]

                qh = q_c.transpose(1, 2)
                kh = k_c.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)
                vh = v_conv.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)

                scores = torch.matmul(qh, kh.transpose(-1, -2)) * (dh ** -0.5) + rel_bias
                scores = scores.masked_fill(causal_mask, -1.0e9)

                sink_col = get_p('sink', dp_r, tp_r).view(1, Hq_loc, 1, 1).expand(B_dp, Hq_loc, T, 1)
                probs = F.softmax(torch.cat((scores, sink_col), dim=-1).float(), dim=-1).to(global_x.dtype)[..., :T]
                attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(B_dp, T, Hq_loc * dh)

                attn_gated = attn_out * torch.sigmoid(F.linear(h_norm, get_p('attn_gate_proj.weight', dp_r, tp_r)))
                # Rowwise `o_proj`: matmul without bias first, then all-reduce across TP, then add `o_proj.bias` once!
                o_part = F.linear(attn_gated, get_p('o_proj.weight', dp_r, tp_r), None)
                o_partials.append(o_part)

            o_reduced_tp = _SumAcrossTP.apply(*o_partials)

            for tp_r in range(self.tp_size):
                xr = x_per_tp[tp_r]
                bhr = bh_per_tp[tp_r]
                o_out = o_reduced_tp[tp_r] + get_p('o_proj.bias', dp_r, tp_r).to(xr.dtype)
                h_after = xr + causal_short_conv(o_out, get_p('post_attn_sconv', dp_r, tp_r))

                stacked = torch.cat((bhr, h_after.unsqueeze(-2)), dim=-2).float()
                stacked_norm = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + self.cfg.eps)
                logits_blk = torch.matmul(stacked_norm, get_p('block_queries', dp_r, tp_r).float().t()) * (D ** -0.5)
                logits_blk = logits_blk + get_p('block_prior', dp_r, tp_r).float().view(1, 1, -1, 1)
                weights_blk = F.softmax(logits_blk, dim=-2)
                msg = torch.matmul(weights_blk.transpose(-1, -2), stacked_norm).mean(dim=-2).to(xr.dtype)

                nh = (
                    h_after.float()
                    * torch.rsqrt(h_after.float().square().mean(-1, keepdim=True) + self.cfg.eps)
                    * get_p('msg_norm_h.weight', dp_r, tp_r).float()
                ).to(xr.dtype)
                nm = (
                    msg.float()
                    * torch.rsqrt(msg.float().square().mean(-1, keepdim=True) + self.cfg.eps)
                    * get_p('msg_norm_m.weight', dp_r, tp_r).float()
                ).to(xr.dtype)
                gate_h = F.silu(F.linear(torch.cat((nh, nm), dim=-1), get_p('msg_down_proj.weight', dp_r, tp_r)))
                fg = torch.tanh(
                    F.linear(gate_h, get_p('forget_gate_proj.weight', dp_r, tp_r), get_p('forget_gate_proj.bias', dp_r, tp_r))
                )
                mg = torch.tanh(
                    F.linear(gate_h, get_p('message_gate_proj.weight', dp_r, tp_r), get_p('message_gate_proj.bias', dp_r, tp_r))
                )
                rank_outputs[dp_r * self.tp_size + tp_r] = (1.0 - fg) * h_after + mg * msg

        return rank_outputs

    def backward_and_reduce_grads(self, rank_outputs: list[torch.Tensor], global_target: torch.Tensor) -> float:
        """Each rank runs its local microbatch `F.mse_loss(y_r, targ_dp).backward()`, followed by 2D reduce-scatter."""
        B = global_target.shape[0]
        B_dp = B // self.dp_size
        for w in self.workers:
            w.zero_grad(set_to_none=True)

        per_rank_losses = []
        for dp_r in range(self.dp_size):
            targ_dp = global_target[dp_r * B_dp : (dp_r + 1) * B_dp]
            for tp_r in range(self.tp_size):
                y_r = rank_outputs[dp_r * self.tp_size + tp_r]
                per_rank_losses.append(F.mse_loss(y_r, targ_dp))

        # Sum raw per-rank losses so each rank's autograd root has unit scale `1.0` (matching independent GPU backward)
        torch.stack(per_rank_losses).sum().backward()
        mean_loss = float(torch.stack(per_rank_losses).mean().item())

        w0 = self.workers[0]
        for name, (mode, _, _) in w0.meta.items():
            key = w0._safe_key(name)
            if mode in ('world_rep', 'world_per_head_sum'):
                # `world_rep` replicated gradients repeat `tp_size` times per DP group -> divide by `dp_size * tp_size`!
                # `world_per_head_sum` (`q_clip_scale`) holds disjoint head partials per TP rank -> divide by `dp_size`!
                divisor = float(self.world_size) if mode == 'world_rep' else float(self.dp_size)
                full_grad = (
                    torch.stack(
                        [
                            self._live_unsharded[(name, r // self.tp_size, r % self.tp_size)].grad.reshape(-1)
                            for r in range(self.world_size)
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
                            [self._live_unsharded[(name, dp_r, tp_r)].grad.reshape(-1) for dp_r in range(self.dp_size)],
                            dim=0,
                        ).sum(dim=0)
                        / float(self.dp_size)
                    )
                    chunk = self.workers[tp_r].shards[key].numel()
                    padded = F.pad(tp_grad, (0, chunk * self.dp_size - tp_grad.numel()))
                    for dp_r in range(self.dp_size):
                        self.workers[dp_r * self.tp_size + tp_r].shards[key].grad = padded[
                            dp_r * chunk : (dp_r + 1) * chunk
                        ].clone()

        self._live_unsharded.clear()
        return mean_loss

    def step_optimizers(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def export_full_grads(self) -> dict[str, torch.Tensor]:
        """Reconstruct full unsharded parameter gradients from local `.grad` shards."""
        out: dict[str, torch.Tensor] = {}
        w0 = self.workers[0]
        for name, (mode, shape, valid_numel) in w0.meta.items():
            key = w0._safe_key(name)
            if mode in ('world_rep', 'world_per_head_sum'):
                parts = [self.workers[r].shards[key].grad for r in range(self.world_size)]
                out[name] = torch.cat(parts, dim=0)[:valid_numel].view(shape).clone()
            else:
                tp_slices = []
                for tp_r in range(self.tp_size):
                    parts = [self.workers[dp_r * self.tp_size + tp_r].shards[key].grad for dp_r in range(self.dp_size)]
                    tp_slices.append(torch.cat(parts, dim=0)[:valid_numel].view(shape))
                cat_dim = 1 if mode == 'tp_row1' else 0
                out[name] = torch.cat(tp_slices, dim=cat_dim).clone()
        return out

    @torch.no_grad()
    def export_full_state_dict(self) -> dict[str, torch.Tensor]:
        """Unshard and assemble a complete `world_size = 1` compatible `state_dict()`."""
        out: dict[str, torch.Tensor] = {}
        w0 = self.workers[0]
        for name, (mode, shape, valid_numel) in w0.meta.items():
            key = w0._safe_key(name)
            if mode in ('world_rep', 'world_per_head_sum'):
                parts = [self.workers[r].shards[key].data for r in range(self.world_size)]
                out[name] = torch.cat(parts, dim=0)[:valid_numel].view(shape).clone()
            else:
                tp_slices = [self._unshard_param(name, 0, tp_r) for tp_r in range(self.tp_size)]
                cat_dim = 1 if mode == 'tp_row1' else 0
                out[name] = torch.cat(tp_slices, dim=cat_dim).clone()
        return out

    @torch.no_grad()
    def load_full_state_dict(self, full_sd: dict[str, torch.Tensor]) -> None:
        """Reshard a `world_size = 1` `state_dict()` into every rank's local `nn.Parameter` shards in-place."""
        for w in self.workers:
            fresh = RankShardWorker(full_sd, self.cfg, w.dp_rank, w.tp_rank, self.dp_size, self.tp_size)
            for k, p in w.shards.items():
                p.data.copy_(fresh.shards[k].data)
