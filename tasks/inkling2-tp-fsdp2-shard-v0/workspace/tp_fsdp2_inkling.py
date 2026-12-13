"""2D (FSDP2 x Selective TP) Inkling-2 sharded trainer (contains naive-Megatron/FSDP2 sharding bugs)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling2_reference_layer import Inkling2LayerConfig, Inkling2ReferenceLayer, causal_short_conv


def _flat_shard(tensor: torch.Tensor, rank: int, group_size: int) -> torch.Tensor:
    flat = tensor.detach().reshape(-1)
    chunk = (flat.numel() + group_size - 1) // group_size
    padded = F.pad(flat, (0, chunk * group_size - flat.numel()))
    return padded[rank * chunk : (rank + 1) * chunk].clone()


class RankShardWorker(nn.Module):
    """Owns ONLY `(dp_rank, tp_rank)`'s local FSDP2+TP parameter shards."""

    def __init__(self, full_sd: dict[str, torch.Tensor], cfg: Inkling2LayerConfig, dp_rank: int, tp_rank: int, dp_size: int, tp_size: int):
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
        q_per_tp = (Hq // self.tp_size) * dh
        kv_per_tp = (Hkv // self.tp_size) * dh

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
                tp_slice = full_t[:, self.tp_rank * q_per_tp : (self.tp_rank + 1) * q_per_tp]
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_row1', tuple(tp_slice.shape), tp_slice.numel())
            elif name in ('k_sconv', 'v_sconv', 'k_clip_scale'):
                # BUG: slices rank 0's KV heads on every TP rank instead of `self.tp_rank`!
                kv_h_per_tp = Hkv // self.tp_size
                tp_slice = full_t[0:kv_h_per_tp]
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_col0', tuple(tp_slice.shape), tp_slice.numel())
            elif name in ('rel_proj', 'sink'):
                q_h_per_tp = Hq // self.tp_size
                tp_slice = full_t[self.tp_rank * q_h_per_tp : (self.tp_rank + 1) * q_h_per_tp]
                shard = _flat_shard(tp_slice, self.dp_rank, self.dp_size)
                self.meta[name] = ('tp_col0', tuple(tp_slice.shape), tp_slice.numel())
            else:
                shard = _flat_shard(full_t, self.world_rank, self.world_size)
                self.meta[name] = ('world_rep', tuple(full_t.shape), full_t.numel())

            self.shards[self._safe_key(name)] = nn.Parameter(shard)


class ShardedInkling2Trainer:
    """2D `(dp_size x tp_size)` FSDP2 + Selective-TP trainer for Inkling-2."""

    def __init__(self, cfg: Inkling2LayerConfig, dp_size: int, tp_size: int, lr: float = 3e-3, weight_decay: float = 0.02):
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
        w0 = self.workers[dp_rank * self.tp_size + tp_rank]
        key = w0._safe_key(name)
        mode, shape, valid_numel = w0.meta[name]
        if mode == 'world_rep':
            parts = [self.workers[r].shards[key] for r in range(self.world_size)]
            return torch.cat(parts, dim=0)[:valid_numel].view(shape)
        parts = [self.workers[dp_rank * self.tp_size + tp_rank].shards[key] for dp_r in range(self.dp_size)]
        # Wait: above line also has a naive bug (`dp_rank` instead of `dp_r`!)
        parts = [self.workers[dp_r * self.tp_size + tp_rank].shards[key] for dp_r in range(self.dp_size)]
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
            val = self._unshard_param(name, dp_r, tp_r).detach().requires_grad_(True)
            self._live_unsharded[(name, dp_r, tp_r)] = val
            return val

        rank_outputs: list[torch.Tensor] = [None] * self.world_size  # type: ignore[list-item]

        for dp_r in range(self.dp_size):
            x_slice = global_x[dp_r * B_dp : (dp_r + 1) * B_dp]
            bh_slice = global_block_history[dp_r * B_dp : (dp_r + 1) * B_dp]

            o_partials: list[torch.Tensor] = []
            x_per_tp: list[torch.Tensor] = []
            bh_per_tp: list[torch.Tensor] = []
            q_sq_per_tp: list[torch.Tensor] = []
            u_q_per_tp: list[torch.Tensor] = []
            u_k_per_tp: list[torch.Tensor] = []
            v_per_tp: list[torch.Tensor] = []
            h_norm_per_tp: list[torch.Tensor] = []

            for tp_r in range(self.tp_size):
                xr = x_slice.detach().clone().requires_grad_(x_slice.requires_grad)
                bhr = bh_slice.detach().clone()
                x_per_tp.append(xr)
                bh_per_tp.append(bhr)

                in_w = get_p('input_norm.weight', dp_r, tp_r)
                xf = xr.float()
                h_norm = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.cfg.eps) * in_w.float()).to(xr.dtype)
                h_norm_per_tp.append(h_norm)

                q = F.linear(h_norm, get_p('q_proj.weight', dp_r, tp_r)).view(B_dp, T, Hq_loc, dh)
                k_raw = F.linear(h_norm, get_p('k_proj.weight', dp_r, tp_r))
                v_raw = F.linear(h_norm, get_p('v_proj.weight', dp_r, tp_r))

                k_conv = causal_short_conv(k_raw, get_p('k_sconv', dp_r, tp_r).reshape(Hkv_loc * dh, -1)).view(B_dp, T, Hkv_loc, dh)
                v_conv = causal_short_conv(v_raw, get_p('v_sconv', dp_r, tp_r).reshape(Hkv_loc * dh, -1)).view(B_dp, T, Hkv_loc, dh)

                u_q = q.float() * get_p('q_clip_scale', dp_r, tp_r).float().view(1, 1, 1, dh)
                u_k = k_conv.float() * get_p('k_clip_scale', dp_r, tp_r).float().unsqueeze(0).unsqueeze(0)
                u_q_per_tp.append(u_q)
                u_k_per_tp.append(u_k)
                q_sq_per_tp.append(u_q.square().sum(dim=-1, keepdim=True))
                v_per_tp.append(v_conv)

            # BUG: sums Q L2-norm across TP ranks instead of computing per-head L2 norm locally!
            q_sq_global = sum(q_sq_per_tp)

            for tp_r in range(self.tp_size):
                h_norm = h_norm_per_tp[tp_r]
                q_norm = torch.sqrt(q_sq_global + self.cfg.eps)
                q_c = (u_q_per_tp[tp_r] * (self.cfg.qk_clip_tau / q_norm).clamp_max(1.0)).to(global_x.dtype)

                k_norm = torch.sqrt(u_k_per_tp[tp_r].square().sum(dim=-1, keepdim=True) + self.cfg.eps)
                k_c = (u_k_per_tp[tp_r] * (self.cfg.qk_clip_tau / k_norm).clamp_max(1.0)).to(global_x.dtype)

                rel_h = F.silu(
                    F.linear(h_norm, get_p('rel_linear.weight', dp_r, tp_r), get_p('rel_linear.bias', dp_r, tp_r))
                ).view(B_dp, T, Hq_loc, dh)
                rel_table = torch.einsum('bthd,hdr->bhtr', rel_h, get_p('rel_proj', dp_r, tp_r))
                pos = torch.arange(T, device=global_x.device)
                dist_idx = (pos[:, None] - pos[None, :]).clamp(0, self.cfg.max_rel_dist - 1)
                rel_bias = rel_table[:, :, pos[:, None], dist_idx]

                qh = q_c.transpose(1, 2)
                kh = k_c.transpose(1, 2).repeat_interleave(gqa_groups, dim=1)
                vh = v_per_tp[tp_r].transpose(1, 2).repeat_interleave(gqa_groups, dim=1)

                scores = torch.matmul(qh, kh.transpose(-1, -2)) * (dh ** -0.5) + rel_bias
                causal_mask = torch.triu(torch.ones(T, T, device=global_x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal_mask, -1.0e9)

                sink_col = get_p('sink', dp_r, tp_r).view(1, Hq_loc, 1, 1).expand(B_dp, Hq_loc, T, 1)
                probs = F.softmax(torch.cat((scores, sink_col), dim=-1).float(), dim=-1).to(global_x.dtype)[..., :T]
                attn_out = torch.matmul(probs, vh).transpose(1, 2).reshape(B_dp, T, Hq_loc * dh)

                attn_gated = attn_out * torch.sigmoid(F.linear(h_norm, get_p('attn_gate_proj.weight', dp_r, tp_r)))
                # BUG: adds `o_proj.bias` BEFORE TP all-reduce, multiplying bias by `tp_size`!
                o_part = F.linear(attn_gated, get_p('o_proj.weight', dp_r, tp_r), get_p('o_proj.bias', dp_r, tp_r))
                o_partials.append(o_part)

            o_reduced = sum(o_partials)

            for tp_r in range(self.tp_size):
                xr = x_per_tp[tp_r]
                bhr = bh_per_tp[tp_r]
                h_after = xr + causal_short_conv(o_reduced, get_p('post_attn_sconv', dp_r, tp_r))

                stacked = torch.cat((bhr, h_after.unsqueeze(-2)), dim=-2).float()
                stacked_norm = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + self.cfg.eps)
                logits_blk = torch.matmul(stacked_norm, get_p('block_queries', dp_r, tp_r).float().t()) * (D ** -0.5)
                logits_blk = logits_blk + get_p('block_prior', dp_r, tp_r).float().view(1, 1, -1, 1)
                weights_blk = F.softmax(logits_blk, dim=-2)
                msg = torch.matmul(weights_blk.transpose(-1, -2), stacked_norm).mean(dim=-2).to(xr.dtype)

                nh = (h_after.float() * torch.rsqrt(h_after.float().square().mean(-1, keepdim=True) + self.cfg.eps) * get_p('msg_norm_h.weight', dp_r, tp_r).float()).to(xr.dtype)
                nm = (msg.float() * torch.rsqrt(msg.float().square().mean(-1, keepdim=True) + self.cfg.eps) * get_p('msg_norm_m.weight', dp_r, tp_r).float()).to(xr.dtype)
                gate_h = F.silu(F.linear(torch.cat((nh, nm), dim=-1), get_p('msg_down_proj.weight', dp_r, tp_r)))
                fg = torch.tanh(F.linear(gate_h, get_p('forget_gate_proj.weight', dp_r, tp_r), get_p('forget_gate_proj.bias', dp_r, tp_r)))
                mg = torch.tanh(F.linear(gate_h, get_p('message_gate_proj.weight', dp_r, tp_r), get_p('message_gate_proj.bias', dp_r, tp_r)))
                rank_outputs[dp_r * self.tp_size + tp_r] = (1.0 - fg) * h_after + mg * msg

        return rank_outputs

    def backward_and_reduce_grads(self, rank_outputs: list[torch.Tensor], global_target: torch.Tensor) -> float:
        """Compute per-DP microbatch MSE loss, backpropagate, and reduce-scatter gradients onto local shards."""
        B = global_target.shape[0]
        B_dp = B // self.dp_size
        for w in self.workers:
            w.zero_grad(set_to_none=True)

        # Average loss across DP microbatches (pick tp_rank=0 output per DP group since output is TP-replicated)
        losses = []
        for dp_r in range(self.dp_size):
            targ_dp = global_target[dp_r * B_dp : (dp_r + 1) * B_dp]
            # Backprop through mean over TP replicas so every TP rank's post-attn params participate!
            for tp_r in range(self.tp_size):
                y_r = rank_outputs[dp_r * self.tp_size + tp_r]
                losses.append(F.mse_loss(y_r, targ_dp))
        # BUG: summing/averaging across TP + wrong 2D reduction divisors below!
        total_loss = sum(losses) / len(losses)
        total_loss.backward()

        w0 = self.workers[0]
        for name, (mode, _, _) in w0.meta.items():
            key = w0._safe_key(name)
            if mode == 'world_rep':
                # BUG: divides ALL world_rep params by `dp_size` instead of distinguishing `q_clip_scale` vs replicated!
                full_grad = sum(
                    self._live_unsharded[(name, r // self.tp_size, r % self.tp_size)].grad.reshape(-1)
                    for r in range(self.world_size)
                ) / self.dp_size
                chunk = w0.shards[key].numel()
                padded = F.pad(full_grad, (0, chunk * self.world_size - full_grad.numel()))
                for r in range(self.world_size):
                    self.workers[r].shards[key].grad = padded[r * chunk : (r + 1) * chunk].clone()
            else:
                for tp_r in range(self.tp_size):
                    tp_grad = sum(
                        self._live_unsharded[(name, dp_r, tp_r)].grad.reshape(-1)
                        for dp_r in range(self.dp_size)
                    ) / self.dp_size
                    chunk = self.workers[tp_r].shards[key].numel()
                    padded = F.pad(tp_grad, (0, chunk * self.dp_size - tp_grad.numel()))
                    for dp_r in range(self.dp_size):
                        self.workers[dp_r * self.tp_size + tp_r].shards[key].grad = padded[
                            dp_r * chunk : (dp_r + 1) * chunk
                        ].clone()

        self._live_unsharded.clear()
        return float(total_loss.item())

    def step_optimizers(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def export_full_grads(self) -> dict[str, torch.Tensor]:
        """Reconstruct full unsharded parameter gradients from local `.grad` shards for inspection."""
        out: dict[str, torch.Tensor] = {}
        w0 = self.workers[0]
        for name, (mode, shape, valid_numel) in w0.meta.items():
            key = w0._safe_key(name)
            if mode == 'world_rep':
                parts = [self.workers[r].shards[key].grad for r in range(self.world_size)]
                out[name] = torch.cat(parts, dim=0)[:valid_numel].view(shape).clone()
            else:
                tp_slices = []
                for tp_r in range(self.tp_size):
                    parts = [self.workers[dp_r * self.tp_size + tp_r].shards[key].grad for dp_r in range(self.dp_size)]
                    tp_slices.append(torch.cat(parts, dim=0)[:valid_numel].view(shape))
                # BUG: concatenates `o_proj.weight` (`tp_row1`) along dim=0 instead of dim=1!
                out[name] = torch.cat(tp_slices, dim=0).clone()
        return out

    @torch.no_grad()
    def export_full_state_dict(self) -> dict[str, torch.Tensor]:
        """Unshard and assemble a complete `world_size = 1` compatible `state_dict()`."""
        out: dict[str, torch.Tensor] = {}
        w0 = self.workers[0]
        for name, (mode, shape, _) in w0.meta.items():
            key = w0._safe_key(name)
            if mode == 'world_rep':
                parts = [self.workers[r].shards[key].data for r in range(self.world_size)]
                # BUG: forgets `[:valid_numel]` tail-padding strip on uneven tensors like `block_prior`!
                out[name] = torch.cat(parts, dim=0).view(shape).clone()
            else:
                tp_slices = [self._unshard_param(name, 0, tp_r) for tp_r in range(self.tp_size)]
                # BUG: concatenates `o_proj.weight` along dim=0 instead of dim=1!
                out[name] = torch.cat(tp_slices, dim=0).clone()
        return out

    @torch.no_grad()
    def load_full_state_dict(self, full_sd: dict[str, torch.Tensor]) -> None:
        """Reshard a `world_size = 1` `state_dict()` into every rank's local `nn.Parameter` shards in-place."""
        for r, w in enumerate(self.workers):
            fresh = RankShardWorker(full_sd, self.cfg, w.dp_rank, w.tp_rank, self.dp_size, self.tp_size)
            for k, p in w.shards.items():
                p.data.copy_(fresh.shards[k].data)
