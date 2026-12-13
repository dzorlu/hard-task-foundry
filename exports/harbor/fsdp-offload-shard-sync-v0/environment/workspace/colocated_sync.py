"""Colocated RL Trainer (FSDP2 uneven sharding + EP routed Shared-Outer LoRA + async host offload)
and Rollout Engine weight synchronization runtime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ColocatedConfig:
    d_model: int = 256
    f_dim: int = 128
    vocab_size: int = 64
    num_experts: int = 8
    top_k: int = 2
    lora_rank: int = 16
    lora_alpha: float = 32.0
    world_size: int = 2  # FSDP2 shard size = world_size, EP size = world_size
    lr: float = 6e-4
    seed: int = 20261130

    @property
    def lora_scale(self) -> float:
        return self.lora_alpha / self.lora_rank


class PinnedHostPool:
    """Recycled pinned CPU staging buffer pool used during colocated trainer sleep()."""

    def __init__(self, use_pin_memory: bool):
        self.use_pin_memory = use_pin_memory
        self._cache: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}

    def acquire(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        key = (tuple(shape), dtype)
        buf = self._cache.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=dtype, device='cpu', pin_memory=self.use_pin_memory)
            self._cache[key] = buf
        # Recycled pinned pages hold leftover values from prior rollout/IPC traffic
        buf.fill_(64.0)
        return buf


class FSDPShardedParam:
    """Row-sharded (dim-0) FSDP2 parameter across `world_size` ranks using `torch.tensor_split`.

    When `full_shape[0]` is not divisible by `world_size` (e.g. `(3, d_model)` across 2 ranks
    or `(5, d_model)` across 4 ranks), ranks hold uneven `valid_rows[r] <= padded_rows` inside
    uniform `padded_rows`-row shard buffers.
    """

    def __init__(self, name: str, full_tensor: torch.Tensor, world_size: int, device: torch.device):
        self.name = name
        self.full_shape = tuple(full_tensor.shape)
        self.world_size = world_size
        self.dtype = full_tensor.dtype
        rest = full_tensor.shape[1:]
        splits = torch.tensor_split(full_tensor, world_size, dim=0)
        self.padded_rows = max(s.shape[0] for s in splits)
        self.shards: list[nn.Parameter] = []
        self.valid_rows: list[int] = []

        for chunk in splits:
            valid_n = int(chunk.shape[0])
            self.valid_rows.append(valid_n)
            padded = torch.zeros((self.padded_rows, *rest), dtype=self.dtype, device=device)
            if valid_n > 0:
                padded[:valid_n].copy_(chunk.to(device))
            self.shards.append(nn.Parameter(padded))

    def unshard(self) -> torch.Tensor:
        """All-gather shards across ranks into the full parameter tensor."""
        gathered = torch.cat(self.shards, dim=0)
        return gathered[: self.full_shape[0]]

    def offload_to_host(
        self,
        pool: PinnedHostPool,
        compute_stream: torch.cuda.Stream | None,
        offload_stream: torch.cuda.Stream | None,
    ) -> None:
        """Move all rank shards to CPU memory during colocated trainer sleep()."""
        rest = self.full_shape[1:]
        for rank, param in enumerate(self.shards):
            valid_n = self.valid_rows[rank]
            gpu_valid = param.data[:valid_n]
            staging = pool.acquire((self.padded_rows, *rest), self.dtype)
            if offload_stream is not None and param.is_cuda:
                with torch.cuda.stream(offload_stream):
                    if valid_n > 0:
                        staging[:valid_n].copy_(gpu_valid, non_blocking=True)
            else:
                if valid_n > 0:
                    staging[:valid_n].copy_(gpu_valid)

            host_padded = torch.zeros((self.padded_rows, *rest), dtype=self.dtype, device='cpu')
            if valid_n < self.padded_rows:
                if valid_n > 0:
                    host_padded[:valid_n].copy_(staging[self.padded_rows - valid_n :])
            else:
                host_padded.copy_(staging)
            param.data = host_padded

    def reload_to_device(
        self,
        device: torch.device,
        compute_stream: torch.cuda.Stream | None,
        offload_stream: torch.cuda.Stream | None,
    ) -> None:
        """Reload all rank shards back to `device` on trainer wake()."""
        for param in self.shards:
            if offload_stream is not None and device.type == 'cuda':
                with torch.cuda.stream(offload_stream):
                    param.data = param.data.pin_memory().to(device, non_blocking=True)
            else:
                param.data = param.data.to(device)


class EPRankMoELoRA(nn.Module):
    """One EP rank's slice of routed experts + Shared-Outer LoRA factors."""

    def __init__(
        self,
        cfg: ColocatedConfig,
        ep_rank: int,
        base_w13: torch.Tensor,
        base_w2: torch.Tensor,
        init_gub: torch.Tensor,
        init_dla: torch.Tensor,
        device: torch.device,
    ):
        super().__init__()
        self.cfg = cfg
        self.ep_rank = ep_rank
        local_e = cfg.num_experts // cfg.world_size
        self.local_e = local_e
        lo, hi = ep_rank * local_e, (ep_rank + 1) * local_e

        self.register_buffer('w13', base_w13[lo:hi].to(device=device, dtype=torch.bfloat16))
        self.register_buffer('w2', base_w2[lo:hi].to(device=device, dtype=torch.bfloat16))

        # Shared outer factors initialized per EP rank on its local RNG stream
        g_ep = torch.Generator().manual_seed(cfg.seed + 5000 + ep_rank)
        self.gate_up_lora_a = nn.Parameter(
            (torch.randn(2 * cfg.lora_rank, cfg.d_model, generator=g_ep, dtype=torch.float32) * (cfg.d_model ** -0.5)).to(device)
        )
        self.down_lora_b = nn.Parameter(
            (torch.randn(cfg.d_model, cfg.lora_rank, generator=g_ep, dtype=torch.float32) * 0.01).to(device)
        )
        # Per-expert inner factors belong to this rank's local experts [lo:hi]
        self.gate_up_lora_b = nn.Parameter(init_gub[lo:hi].clone().to(device=device, dtype=torch.float32))
        self.down_lora_a = nn.Parameter(init_dla[lo:hi].clone().to(device=device, dtype=torch.float32))


def _swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class ColocatedTrainer:
    """Multi-rank FSDP2 + EP trainer sharing a single GPU with `RolloutEngine`."""

    def __init__(self, cfg: ColocatedConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.is_sleeping = False
        self.compute_stream = torch.cuda.Stream(device=device) if device.type == 'cuda' else None
        self.offload_stream = torch.cuda.Stream(device=device) if device.type == 'cuda' else None
        self.pool = PinnedHostPool(use_pin_memory=(device.type == 'cuda'))

        g = torch.Generator().manual_seed(cfg.seed)
        emb_full = (torch.randn(cfg.vocab_size, cfg.d_model, generator=g) * 0.04).bfloat16()
        # Unevenly divisible (3, d_model) full-attention residual query bank & (5, d_model) gate bank!
        res_q_full = (torch.randn(3, cfg.d_model, generator=g) * 0.25).bfloat16()
        aux_bias_full = (torch.randn(5, cfg.d_model, generator=g) * 0.15).bfloat16()
        router_full = (torch.randn(cfg.num_experts, cfg.d_model, generator=g) * 0.15).bfloat16()
        proj_base_full = (torch.randn(cfg.d_model, cfg.d_model, generator=g) * (cfg.d_model ** -0.5)).bfloat16()
        head_full = (torch.randn(cfg.vocab_size, cfg.d_model, generator=g) * (cfg.d_model ** -0.5)).bfloat16()

        w13_full = (torch.randn(cfg.num_experts, 2 * cfg.f_dim, cfg.d_model, generator=g) * (cfg.d_model ** -0.5)).bfloat16()
        w2_full = (torch.randn(cfg.num_experts, cfg.d_model, cfg.f_dim, generator=g) * (cfg.f_dim ** -0.5)).bfloat16()

        self.fsdp_base: dict[str, FSDPShardedParam] = {
            'embed.weight': FSDPShardedParam('embed.weight', emb_full, cfg.world_size, device),
            'attn.res_q': FSDPShardedParam('attn.res_q', res_q_full, cfg.world_size, device),
            'attn.aux_bank': FSDPShardedParam('attn.aux_bank', aux_bias_full, cfg.world_size, device),
            'moe.router': FSDPShardedParam('moe.router', router_full, cfg.world_size, device),
            'attn.proj.weight': FSDPShardedParam('attn.proj.weight', proj_base_full, cfg.world_size, device),
            'lm_head.weight': FSDPShardedParam('lm_head.weight', head_full, cfg.world_size, device),
        }
        for sp in self.fsdp_base.values():
            for sh in sp.shards:
                sh.requires_grad_(False)

        g_lora = torch.Generator().manual_seed(cfg.seed + 1000)
        proj_lora_a = torch.randn(cfg.lora_rank, cfg.d_model, generator=g_lora, dtype=torch.float32) * (cfg.d_model ** -0.5)
        proj_lora_b = torch.randn(cfg.d_model, cfg.lora_rank, generator=g_lora, dtype=torch.float32) * 0.005
        res_q_lora_a = torch.randn(cfg.lora_rank, cfg.d_model, generator=g_lora, dtype=torch.float32) * (cfg.d_model ** -0.5)
        res_q_lora_b = torch.randn(3, cfg.lora_rank, generator=g_lora, dtype=torch.float32) * 0.005

        self.fsdp_lora: dict[str, FSDPShardedParam] = {
            'attn.proj.lora_a': FSDPShardedParam('attn.proj.lora_a', proj_lora_a, cfg.world_size, device),
            'attn.proj.lora_b': FSDPShardedParam('attn.proj.lora_b', proj_lora_b, cfg.world_size, device),
            'attn.res_q.lora_a': FSDPShardedParam('attn.res_q.lora_a', res_q_lora_a, cfg.world_size, device),
            'attn.res_q.lora_b': FSDPShardedParam('attn.res_q.lora_b', res_q_lora_b, cfg.world_size, device),
        }

        g_exp = torch.Generator().manual_seed(cfg.seed + 2000)
        init_gub = torch.randn(cfg.num_experts, 2 * cfg.f_dim, cfg.lora_rank, generator=g_exp, dtype=torch.float32) * 0.005
        init_dla = torch.randn(cfg.num_experts, cfg.lora_rank, cfg.f_dim, generator=g_exp, dtype=torch.float32) * (cfg.f_dim ** -0.5)

        self.ep_modules = nn.ModuleList(
            [EPRankMoELoRA(cfg, r, w13_full, w2_full, init_gub, init_dla, device) for r in range(cfg.world_size)]
        )

        trainable: list[nn.Parameter] = []
        for sp in self.fsdp_lora.values():
            trainable.extend(sp.shards)
        for ep_mod in self.ep_modules:
            trainable.extend(ep_mod.parameters())
        self.optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)

        self.initial_base_checkpoint = {
            'embed.weight': emb_full.clone(),
            'attn.res_q': res_q_full.clone(),
            'attn.aux_bank': aux_bias_full.clone(),
            'moe.router': router_full.clone(),
            'attn.proj.weight': proj_base_full.clone(),
            'lm_head.weight': head_full.clone(),
            'moe.w13': w13_full.clone(),
            'moe.w2': w2_full.clone(),
        }

    def all_managed_tensors(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for sp in list(self.fsdp_base.values()) + list(self.fsdp_lora.values()):
            for sh in sp.shards:
                out.append(sh.data)
        for ep_mod in self.ep_modules:
            for p in ep_mod.parameters():
                out.append(p.data)
            for b in ep_mod.buffers():
                out.append(b.data)
        for st in self.optimizer.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    out.append(v)
        return out

    def forward_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        emb_w = self.fsdp_base['embed.weight'].unshard()
        res_q_base = self.fsdp_base['attn.res_q'].unshard()
        aux_bank = self.fsdp_base['attn.aux_bank'].unshard()
        router_w = self.fsdp_base['moe.router'].unshard()
        proj_w = self.fsdp_base['attn.proj.weight'].unshard()
        head_w = self.fsdp_base['lm_head.weight'].unshard()

        proj_la = self.fsdp_lora['attn.proj.lora_a'].unshard()
        proj_lb = self.fsdp_lora['attn.proj.lora_b'].unshard()
        rq_la = self.fsdp_lora['attn.res_q.lora_a'].unshard()
        rq_lb = self.fsdp_lora['attn.res_q.lora_b'].unshard()

        x = F.embedding(token_ids, emb_w).float()
        rq_eff = res_q_base.float() + cfg.lora_scale * (rq_lb @ rq_la)
        q_gate = torch.sigmoid(x @ rq_eff.t())
        q_ctx = (q_gate.unsqueeze(-1) * rq_eff.view(1, 1, 3, cfg.d_model)).mean(dim=-2)

        aux_gate = F.softmax(x @ aux_bank.float().t(), dim=-1)
        aux_ctx = aux_gate @ aux_bank.float()

        inp = x + q_ctx + 0.2 * aux_ctx
        proj_out = F.linear(inp, proj_w.float()) + cfg.lora_scale * F.linear(
            F.linear(inp, proj_la), proj_lb
        )
        h = x + proj_out
        flat_h = h.reshape(-1, cfg.d_model)

        scores = F.softmax(F.linear(flat_h, router_w.float()), dim=-1)
        top_w, top_idx = torch.topk(scores, cfg.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

        local_e = cfg.num_experts // cfg.world_size
        moe_out = torch.zeros_like(flat_h)

        for ep_rank, ep_mod in enumerate(self.ep_modules):
            e_lo = ep_rank * local_e
            rank_shared_in = F.linear(flat_h, ep_mod.gate_up_lora_a)
            rank_partial = torch.zeros(flat_h.shape[0], cfg.lora_rank, dtype=torch.float32, device=flat_h.device)
            base_contrib = torch.zeros_like(flat_h)

            for le in range(local_e):
                ge = e_lo + le
                match = top_idx == ge
                if not bool(match.any()):
                    continue
                w_tok = (top_w * match.float()).sum(dim=-1, keepdim=True)
                active_rows = match.any(dim=-1)
                h_act = flat_h[active_rows]
                sh_act = rank_shared_in[active_rows]
                w_act = w_tok[active_rows]

                gu_base = F.linear(h_act, ep_mod.w13[le].float())
                g_delta = F.linear(sh_act[:, : cfg.lora_rank], ep_mod.gate_up_lora_b[le, : cfg.f_dim])
                u_delta = F.linear(sh_act[:, cfg.lora_rank :], ep_mod.gate_up_lora_b[le, cfg.f_dim :])
                gu = gu_base + cfg.lora_scale * torch.cat((g_delta, u_delta), dim=-1)
                act = _swiglu(gu[:, : cfg.f_dim], gu[:, cfg.f_dim :])

                b_down = F.linear(act, ep_mod.w2[le].float())
                base_contrib[active_rows] = base_contrib[active_rows] + w_act * b_down
                l_inner = F.linear(act, ep_mod.down_lora_a[le])
                rank_partial[active_rows] = rank_partial[active_rows] + w_act * l_inner

            moe_out = moe_out + base_contrib + cfg.lora_scale * F.linear(rank_partial, ep_mod.down_lora_b)

        out_h = h + moe_out.reshape_as(h)
        return F.linear(out_h, head_w.float())

    def score_logprobs(self, token_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        ctx = torch.cuda.stream(self.compute_stream) if self.compute_stream is not None else _nullctx()
        with torch.no_grad(), ctx:
            logits = self.forward_logits(token_ids)
            logp = F.log_softmax(logits, dim=-1)
            res = logp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        if self.compute_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.compute_stream)
        return res

    def train_step(self, token_ids: torch.Tensor, target_ids: torch.Tensor, advantages: torch.Tensor) -> float:
        ctx = torch.cuda.stream(self.compute_stream) if self.compute_stream is not None else _nullctx()
        with ctx:
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.forward_logits(token_ids)
            logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            loss = -(logp * advantages).mean()
            loss.backward()
            if self.device.type == 'cuda':
                busy = torch.randn(1536, 1536, device=self.device, dtype=torch.bfloat16)
                for _ in range(18):
                    busy = busy @ busy
            self.optimizer.step()
            loss_val = float(loss.detach().cpu().item()) if self.device.type != 'cuda' else 0.0
        return loss_val

    @torch.no_grad()
    def sleep(self) -> None:
        """Offload all model shards, buffers, and optimizer states to CPU memory."""
        if self.is_sleeping:
            return
        for sp in list(self.fsdp_base.values()) + list(self.fsdp_lora.values()):
            sp.offload_to_host(self.pool, self.compute_stream, self.offload_stream)
        for ep_mod in self.ep_modules:
            ep_mod.to('cpu')
        for st in self.optimizer.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to('cpu')
        self.is_sleeping = True

    @torch.no_grad()
    def wake(self) -> None:
        """Reload all offloaded model shards, buffers, and optimizer states back to `self.device`."""
        if not self.is_sleeping:
            return
        for sp in list(self.fsdp_base.values()) + list(self.fsdp_lora.values()):
            sp.reload_to_device(self.device, self.compute_stream, self.offload_stream)
        for ep_mod in self.ep_modules:
            ep_mod.to(self.device)
        for st in self.optimizer.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(self.device)
        self.is_sleeping = False


class RolloutEngine:
    """Colocated inference engine serving frozen bf16 base weights + optional LoRA adapter."""

    EXPECTED_BASE_KEYS = frozenset({
        'embed.weight',
        'attn.res_q',
        'attn.aux_bank',
        'moe.router',
        'attn.proj.weight',
        'lm_head.weight',
        'moe.w13',
        'moe.w2',
    })

    def __init__(self, cfg: ColocatedConfig, device: torch.device, max_online_bucket_bytes: int = 196608):
        self.cfg = cfg
        self.device = device
        self.max_online_bucket_bytes = max_online_bucket_bytes
        self.base_weights: dict[str, torch.Tensor] = {}
        self.lora_weights: dict[str, torch.Tensor] = {}

    def load_weights(self, items: list[tuple[str, torch.Tensor]], is_initial: bool = False) -> int:
        """Load checkpoint or online weight bucket into `RolloutEngine`."""
        payload_bytes = sum(t.numel() * t.element_size() for _, t in items)
        if not is_initial and payload_bytes > self.max_online_bucket_bytes:
            raise RuntimeError(
                f'Online IPC bucket ({payload_bytes} B) exceeds max_online_bucket_bytes ({self.max_online_bucket_bytes} B)'
            )

        seen_base = set()
        for name, tensor in items:
            if name in self.EXPECTED_BASE_KEYS:
                seen_base.add(name)
                self.base_weights[name] = tensor.detach().to(device=self.device, dtype=torch.bfloat16).clone()
            elif name.startswith('lora.'):
                self.lora_weights[name] = tensor.detach().to(device=self.device, dtype=torch.float32).clone()
            else:
                raise KeyError(f'Unknown weight key: {name!r}')

        missing = self.EXPECTED_BASE_KEYS - seen_base
        if missing:
            raise ValueError(f'Missing checkpoint tensors: {sorted(missing)}')
        return len(items)

    @torch.no_grad()
    def score_logprobs(self, token_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        x = F.embedding(token_ids, self.base_weights['embed.weight']).float()
        rq = self.base_weights['attn.res_q'].float()
        if 'lora.attn.res_q.a' in self.lora_weights and 'lora.attn.res_q.b' in self.lora_weights:
            rq = rq + cfg.lora_scale * (self.lora_weights['lora.attn.res_q.b'] @ self.lora_weights['lora.attn.res_q.a'])
        q_gate = torch.sigmoid(x @ rq.t())
        q_ctx = (q_gate.unsqueeze(-1) * rq.view(1, 1, 3, cfg.d_model)).mean(dim=-2)

        ab = self.base_weights['attn.aux_bank'].float()
        aux_gate = F.softmax(x @ ab.t(), dim=-1)
        aux_ctx = aux_gate @ ab

        inp = x + q_ctx + 0.2 * aux_ctx
        proj_out = F.linear(inp, self.base_weights['attn.proj.weight'].float())
        if 'lora.attn.proj.a' in self.lora_weights and 'lora.attn.proj.b' in self.lora_weights:
            proj_out = proj_out + cfg.lora_scale * F.linear(
                F.linear(inp, self.lora_weights['lora.attn.proj.a']),
                self.lora_weights['lora.attn.proj.b'],
            )
        h = x + proj_out
        flat_h = h.reshape(-1, cfg.d_model)

        scores = F.softmax(F.linear(flat_h, self.base_weights['moe.router'].float()), dim=-1)
        top_w, top_idx = torch.topk(scores, cfg.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

        w13 = self.base_weights['moe.w13']
        w2 = self.base_weights['moe.w2']
        has_moe_lora = 'lora.moe.gate_up_a' in self.lora_weights
        if has_moe_lora:
            sh_in = F.linear(flat_h, self.lora_weights['lora.moe.gate_up_a'])
            gub = self.lora_weights['lora.moe.gate_up_b']
            dla = self.lora_weights['lora.moe.down_a']
            dlb = self.lora_weights['lora.moe.down_b']
            rank_acc = torch.zeros(flat_h.shape[0], cfg.lora_rank, dtype=torch.float32, device=flat_h.device)

        moe_out = torch.zeros_like(flat_h)
        for ge in range(cfg.num_experts):
            match = top_idx == ge
            if not bool(match.any()):
                continue
            w_tok = (top_w * match.float()).sum(dim=-1, keepdim=True)
            act_rows = match.any(dim=-1)
            h_act = flat_h[act_rows]
            w_act = w_tok[act_rows]

            gu = F.linear(h_act, w13[ge].float())
            if has_moe_lora:
                sa = sh_in[act_rows]
                gd = F.linear(sa[:, : cfg.lora_rank], gub[ge, : cfg.f_dim])
                ud = F.linear(sa[:, cfg.lora_rank :], gub[ge, cfg.f_dim :])
                gu = gu + cfg.lora_scale * torch.cat((gd, ud), dim=-1)
            act = _swiglu(gu[:, : cfg.f_dim], gu[:, cfg.f_dim :])
            moe_out[act_rows] = moe_out[act_rows] + w_act * F.linear(act, w2[ge].float())
            if has_moe_lora:
                rank_acc[act_rows] = rank_acc[act_rows] + w_act * F.linear(act, dla[ge])

        if has_moe_lora:
            moe_out = moe_out + cfg.lora_scale * F.linear(rank_acc, dlb)

        out_h = h + moe_out.reshape_as(h)
        logits = F.linear(out_h, self.base_weights['lm_head.weight'].float())
        return F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)


def pack_into_buckets(
    items: list[tuple[str, torch.Tensor]], max_bucket_bytes: int
) -> list[list[tuple[str, torch.Tensor]]]:
    buckets: list[list[tuple[str, torch.Tensor]]] = []
    cur: list[tuple[str, torch.Tensor]] = []
    cur_bytes = 0
    for name, tensor in items:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > max_bucket_bytes:
            raise ValueError(f'Single tensor {name} ({nbytes}B) exceeds max_bucket_bytes ({max_bucket_bytes}B)')
        if cur and cur_bytes + nbytes > max_bucket_bytes:
            buckets.append(cur)
            cur = []
            cur_bytes = 0
        cur.append((name, tensor))
        cur_bytes += nbytes
    if cur:
        buckets.append(cur)
    return buckets


@torch.no_grad()
def bootstrap_rollout_base(trainer: ColocatedTrainer, engine: RolloutEngine) -> None:
    """Load initial frozen bf16 base checkpoint into `engine`."""
    engine.load_weights(list(trainer.initial_base_checkpoint.items()), is_initial=True)


@torch.no_grad()
def sync_trainer_to_rollout(trainer: ColocatedTrainer, engine: RolloutEngine) -> None:
    """Synchronize updated policy weights from `trainer` into `engine` in IPC buckets."""
    was_sleeping = trainer.is_sleeping
    if was_sleeping:
        trainer.wake()

    cfg = trainer.cfg
    rq = trainer.fsdp_base['attn.res_q'].unshard().bfloat16()
    rq_la = trainer.fsdp_lora['attn.res_q.lora_a'].unshard()
    rq_lb = trainer.fsdp_lora['attn.res_q.lora_b'].unshard()
    merged_rq = (rq + (cfg.lora_scale * (rq_lb @ rq_la)).bfloat16()).bfloat16()

    pw = trainer.fsdp_base['attn.proj.weight'].unshard().bfloat16()
    pla = trainer.fsdp_lora['attn.proj.lora_a'].unshard()
    plb = trainer.fsdp_lora['attn.proj.lora_b'].unshard()
    merged_pw = (pw + (cfg.lora_scale * (plb @ pla)).bfloat16()).bfloat16()

    updates = [
        ('attn.res_q', merged_rq.cpu()),
        ('attn.proj.weight', merged_pw.cpu()),
    ]
    for bucket in pack_into_buckets(updates, engine.max_online_bucket_bytes):
        engine.load_weights(bucket)

    if was_sleeping:
        trainer.sleep()
