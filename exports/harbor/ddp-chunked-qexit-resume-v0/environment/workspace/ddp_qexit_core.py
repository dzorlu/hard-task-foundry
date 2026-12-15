"""Read-only core library for `ddp-chunked-qexit-resume-v0`.

Defines `LoopedMoEQExitModel` (1+2+1 looped aux-loss-free MoE transformer with an
adaptive Q-Exit head), synthetic easy/hard multi-hop datasets, skewed DDP batch
generators, and the single-rank global-batch reference trainer.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_STATES = 8
NUM_HOPS_MAX = 7
NUM_SHIFT_GROUPS = 4
SHIFT_BY_GROUP = (1, 2, 3, 5)  # coprime-ish shifts mod 8


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 32
    d_model: int = 48
    n_heads: int = 4
    d_ff: int = 64
    num_experts: int = 8
    top_k: int = 2
    num_core_layers: int = 2
    seq_len: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SimpleSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(out)


class ExpertFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=True)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.relu(self.w1(x)))


class AuxLossFreeMoE(nn.Module):
    """Top-k MoE layer with DeepSeek-V3 / Inkling aux-loss-free `expert_bias`."""

    def __init__(self, d_model: int, d_ff: int, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(num_experts)])
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("last_expert_counts", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        logits = self.router(flat)
        biased = logits + self.expert_bias.to(dtype=logits.dtype)
        _, top_idx = torch.topk(biased, k=self.top_k, dim=-1)
        top_logits = torch.gather(logits, dim=-1, index=top_idx)
        weights = F.softmax(top_logits, dim=-1)

        out = torch.zeros_like(flat)
        counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)

        for exp_id in range(self.num_experts):
            mask = top_idx == exp_id
            if not mask.any():
                continue
            tok_idx, k_pos = torch.nonzero(mask, as_tuple=True)
            counts[exp_id] = float(tok_idx.numel())
            exp_out = self.experts[exp_id](flat[tok_idx])
            w = weights[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, exp_out * w)

        with torch.no_grad():
            self.last_expert_counts.copy_(counts)

        return out.view(orig_shape)

    @torch.no_grad()
    def apply_expert_bias_update(self, global_counts: torch.Tensor, bias_lr: float) -> None:
        """Aux-loss-free load-balancing update from synchronized global expert counts."""
        counts = global_counts.to(device=self.expert_bias.device, dtype=self.expert_bias.dtype)
        mean_load = counts.mean()
        delta = torch.sign(mean_load - counts)
        self.expert_bias.add_(bias_lr * delta)


class PreludeBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.attn = SimpleSelfAttention(d_model, n_heads)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pool sequence embeddings cleanly into every position (dominated by attention + projection)
        return self.proj(self.attn(x))


class LoopedMoECoreLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = SimpleSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.moe = AuxLossFreeMoE(d_model, d_ff, num_experts=num_experts, top_k=top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.moe(self.norm2(x))
        return x


class LoopedMoEQExitModel(nn.Module):
    """Compact 1+2+1 looped MoE model with aux-loss-free routing and adaptive Q-Exit head."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, c.seq_len, c.d_model))
        self.prelude = PreludeBlock(c.d_model, c.n_heads)
        self.core = nn.ModuleList(
            [
                LoopedMoECoreLayer(c.d_model, c.n_heads, c.d_ff, c.num_experts, top_k=c.top_k)
                for _ in range(c.num_core_layers)
            ]
        )
        self.final_norm = RMSNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.exit_head = nn.Linear(c.d_model, 1, bias=True)

    def forward_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        return self.prelude(x) + self.pos_embed[:, : input_ids.shape[1], :]

    def run_one_pass(self, h: torch.Tensor, x_prelude: torch.Tensor, pass_idx: int) -> torch.Tensor:
        del x_prelude, pass_idx
        for layer in self.core:
            h = layer(h)
        return h

    def readout_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(h))

    def exit_probability(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.exit_head(h[:, -1, :]).squeeze(-1))

    def forward_logits(self, input_ids: torch.Tensor, num_passes: int = 4) -> torch.Tensor:
        x_pre = self.forward_prelude(input_ids)
        h = x_pre
        for p in range(num_passes):
            h = self.run_one_pass(h, x_pre, p)
        return self.readout_logits(h)

    def moe_layers(self) -> list[AuxLossFreeMoE]:
        return [layer.moe for layer in self.core]


@torch.no_grad()
def _init_constructive_qexit_model(
    model: LoopedMoEQExitModel,
    *,
    gauge: torch.Tensor | None = None,
) -> LoopedMoEQExitModel:
    """Initializes a LoopedMoEQExitModel that genuinely solves multi-hop cyclic shifts via looping.

    Subspace layout in canonical basis (d_model=48):
      - dims 0..7   : one-hot current state s in {0..7}
      - dims 8..15  : one-hot remaining hop counter c in {0..7}
      - dims 16..19 : one-hot shift group g in {0..3}
      - dims 20..47 : zero / auxiliary

    Because state, counter, and group are each 1-hot on valid tokens, the sum of
    squares is always 3.0 -> RMS = sqrt(3 / 48) = 0.25 -> RMSNorm(h) = 4.0 * h!
    Applying an optional orthogonal gauge Q conjugates all internal weights seamlessly.
    """
    c = model.config
    d = c.d_model
    assert d == 48 and c.num_experts == 8 and c.top_k == 2 and c.num_core_layers == 2

    # Zero all parameters and buffers first
    for p in model.parameters():
        p.zero_()
    for b in model.buffers():
        b.zero_()
    for layer in model.core:
        layer.norm1.weight.fill_(1.0)
        layer.norm2.weight.fill_(1.0)
    model.final_norm.weight.fill_(1.0)

    # Embeddings:
    #   tokens 0..7   -> state one-hot in dims 0..7
    #   tokens 8..15  -> hop counter one-hot in dims 8..15 (hop_count = tok - 8)
    #   tokens 16..19 -> shift group one-hot in dims 16..19 (group = tok - 16)
    #   tokens 20..31 -> zero padding / filler
    for s in range(NUM_STATES):
        model.embed.weight[s, s] = 1.0
    for h_idx in range(NUM_HOPS_MAX + 1):
        model.embed.weight[8 + h_idx, 8 + h_idx] = 1.0
    for g in range(NUM_SHIFT_GROUPS):
        model.embed.weight[16 + g, 16 + g] = 1.0

    # Prelude: uniform attention averages over seq_len tokens -> multiply by seq_len in proj
    # With q_proj=0, k_proj=0 -> attention probs are uniform 1/seq_len.
    # v_proj = I, o_proj = I, proj = seq_len * I -> every position gets exact sum of embeddings!
    model.prelude.attn.v_proj.weight.copy_(torch.eye(d))
    model.prelude.attn.o_proj.weight.copy_(torch.eye(d))
    model.prelude.proj.weight.copy_(torch.eye(d) * float(c.seq_len))

    # Core layer 0: MoE performs one hop of cyclic shift + counter decrement.
    # Input to MoE is norm2(x) = 4.0 * x (since RMS = sqrt(3/48) = 0.25).
    # Router routes shift group g in {0..3} to top-2 experts {2*g, 2*g+1} with equal weight 0.5 each!
    moe0 = model.core[0].moe
    for g in range(NUM_SHIFT_GROUPS):
        moe0.router.weight[2 * g, 16 + g] = 4.0
        moe0.router.weight[2 * g + 1, 16 + g] = 4.0

    # Each expert in pair (2*g, 2*g+1) implements the exact same transition (weighted 0.5 + 0.5 = 1.0):
    #   1) If counter[0] == 0 (i.e. remaining_hops > 0):
    #        state[s] -> state[(s + shift_g) % 8]
    #      In normalized input y = 4*x:
    #        y[s] is 4.0 iff state==s else 0.0
    #        y[8] is 4.0 iff counter==0 else 0.0
    #      Hidden unit s (0..7): ReLU(0.25 * y[s] - 0.25 * y[8]) = 1.0 iff (state==s and counter>0) else 0.0!
    #      w2 writes: -e_s + e_{(s + shift_g) % 8}
    #   2) Counter decrement for k in 1..7:
    #      Hidden unit 8 + k: ReLU(0.25 * y[8 + k]) = 1.0 iff counter==k else 0.0!
    #      w2 writes: -e_{8+k} + e_{8+k-1}
    for g in range(NUM_SHIFT_GROUPS):
        shift = SHIFT_BY_GROUP[g]
        for exp_id in (2 * g, 2 * g + 1):
            exp = moe0.experts[exp_id]
            for s in range(NUM_STATES):
                exp.w1.weight[s, s] = 0.25
                exp.w1.weight[s, 8] = -0.25
                exp.w2.weight[s, s] = -1.0
                exp.w2.weight[(s + shift) % NUM_STATES, s] = 1.0
            for k in range(1, NUM_HOPS_MAX + 1):
                u = 8 + k
                exp.w1.weight[u, 8 + k] = 0.25
                exp.w2.weight[8 + k, u] = -1.0
                exp.w2.weight[8 + k - 1, u] = 1.0

    # Core layer 1: active MoE routing (same group routing) with zero net residual delta so
    # both core layers participate in routing / expert_bias / gradients without distorting state.
    moe1 = model.core[1].moe
    for g in range(NUM_SHIFT_GROUPS):
        moe1.router.weight[2 * g, 16 + g] = 4.0
        moe1.router.weight[2 * g + 1, 16 + g] = 4.0

    # LM head reads state dims 0..7 from final_norm(h) = 4.0 * h -> logit +8.0 on true state
    for s in range(NUM_STATES):
        model.lm_head.weight[s, s] = 2.0

    # Exit head reads counter[0] (dim 8) from raw h (where counter[0] is 1.0 when done, 0.0 otherwise):
    #   done     -> +8.0 * 1.0 - 4.0 = +4.0 -> sigmoid(+4.0) = 0.9820
    #   not done -> +8.0 * 0.0 - 4.0 = -4.0 -> sigmoid(-4.0) = 0.0180
    model.exit_head.weight[0, 8] = 8.0
    model.exit_head.bias[0] = -4.0

    if gauge is not None:
        _apply_orthogonal_gauge(model, gauge)

    return model


@torch.no_grad()
def _apply_orthogonal_gauge(model: LoopedMoEQExitModel, q: torch.Tensor) -> None:
    """Conjugates all hidden representations by orthogonal matrix Q (Q^T Q = I).

    Because RMSNorm is orthogonal-invariant when weight == 1, replacing h -> Q h
    preserves logits and exit probabilities identically while hiding the canonical basis.
    """
    q = q.to(dtype=torch.float32)
    qt = q.t()

    model.embed.weight.copy_(model.embed.weight @ qt)
    model.pos_embed.copy_(model.pos_embed @ qt)
    model.prelude.attn.q_proj.weight.copy_(q @ model.prelude.attn.q_proj.weight @ qt)
    model.prelude.attn.k_proj.weight.copy_(q @ model.prelude.attn.k_proj.weight @ qt)
    model.prelude.attn.v_proj.weight.copy_(q @ model.prelude.attn.v_proj.weight @ qt)
    model.prelude.attn.o_proj.weight.copy_(q @ model.prelude.attn.o_proj.weight @ qt)
    model.prelude.proj.weight.copy_(q @ model.prelude.proj.weight @ qt)

    for layer in model.core:
        layer.attn.q_proj.weight.copy_(q @ layer.attn.q_proj.weight @ qt)
        layer.attn.k_proj.weight.copy_(q @ layer.attn.k_proj.weight @ qt)
        layer.attn.v_proj.weight.copy_(q @ layer.attn.v_proj.weight @ qt)
        layer.attn.o_proj.weight.copy_(q @ layer.attn.o_proj.weight @ qt)
        layer.moe.router.weight.copy_(layer.moe.router.weight @ qt)
        for exp in layer.moe.experts:
            exp.w1.weight.copy_(exp.w1.weight @ qt)
            exp.w2.weight.copy_(q @ exp.w2.weight)

    model.lm_head.weight.copy_(model.lm_head.weight @ qt)
    model.exit_head.weight.copy_(model.exit_head.weight @ qt)


def sample_orthogonal_gauge(d_model: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn(d_model, d_model, generator=gen)
    q, r = torch.linalg.qr(mat)
    diag = torch.sign(torch.diag(r))
    diag[diag == 0] = 1.0
    return q * diag.unsqueeze(0)


def build_qexit_eval_model(
    *,
    seed: int = 17,
    device: torch.device | str = "cpu",
    use_gauge: bool = True,
) -> LoopedMoEQExitModel:
    """Builds a calibrated LoopedMoEQExitModel for chunked Q-Exit evaluation."""
    cfg = ModelConfig()
    model = LoopedMoEQExitModel(cfg)
    gauge = sample_orthogonal_gauge(cfg.d_model, seed=seed + 9001) if use_gauge else None
    _init_constructive_qexit_model(model, gauge=gauge)
    return model.to(device).eval()


def build_trainable_moe_model(
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> LoopedMoEQExitModel:
    """Builds a trainable LoopedMoEQExitModel with clean group-aligned routing for DDP/resume tests."""
    gen = torch.Generator().manual_seed(seed)
    cfg = ModelConfig()
    model = LoopedMoEQExitModel(cfg)
    _init_constructive_qexit_model(model, gauge=None)

    # Add controlled small perturbations so training produces rich non-zero gradients
    # across prelude, core attention, routed MoE experts, and lm_head while keeping
    # shift-group routing cleanly separable across expert pairs {2g, 2g+1}.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "router" in name or "norm" in name or "exit_head" in name:
                continue
            noise = torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.08
            p.add_(noise)

    return model.to(device)


def generate_mixed_dataset(
    n_examples: int,
    *,
    easy_frac: float = 0.65,
    easy_hops: tuple[int, ...] = (1, 2),
    hard_hops: tuple[int, ...] = (5, 6),
    seed: int = 101,
    scramble_labels: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generates mixed easy/hard multi-hop prompts: returns (input_ids, targets, hop_counts)."""
    gen = torch.Generator().manual_seed(seed)
    seq_len = ModelConfig().seq_len
    input_ids = torch.full((n_examples, seq_len), 20, dtype=torch.long)
    targets = torch.zeros(n_examples, dtype=torch.long)
    hop_counts = torch.zeros(n_examples, dtype=torch.long)

    n_easy = int(round(n_examples * easy_frac))
    is_easy = torch.zeros(n_examples, dtype=torch.bool)
    is_easy[:n_easy] = True
    perm = torch.randperm(n_examples, generator=gen)
    is_easy = is_easy[perm]

    states = torch.randint(0, NUM_STATES, (n_examples,), generator=gen)
    groups = torch.randint(0, NUM_SHIFT_GROUPS, (n_examples,), generator=gen)
    fillers = torch.randint(20, 32, (n_examples, seq_len - 3), generator=gen)

    for i in range(n_examples):
        if bool(is_easy[i].item()):
            idx = int(torch.randint(0, len(easy_hops), (1,), generator=gen).item())
            hops = int(easy_hops[idx])
        else:
            idx = int(torch.randint(0, len(hard_hops), (1,), generator=gen).item())
            hops = int(hard_hops[idx])
        s0 = int(states[i].item())
        g = int(groups[i].item())
        shift = SHIFT_BY_GROUP[g]
        input_ids[i, 0] = s0
        input_ids[i, 1] = 8 + hops
        input_ids[i, 2] = 16 + g
        input_ids[i, 3:] = fillers[i]
        hop_counts[i] = hops
        targets[i] = (s0 + hops * shift) % NUM_STATES

    if scramble_labels:
        targets = torch.randint(0, NUM_STATES, (n_examples,), generator=gen)

    return input_ids, targets, hop_counts


def generate_skewed_ddp_batches(
    num_steps: int,
    *,
    global_bsz: int = 16,
    world_size: int = 2,
    seed: int = 202,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generates skewed DDP batches where each rank receives disjoint expert shift groups.

    This guarantees that on every step some experts have `p.grad is None` on each rank
    and local expert token counts differ dramatically across ranks.
    """
    assert global_bsz % world_size == 0
    per_rank = global_bsz // world_size
    gen = torch.Generator().manual_seed(seed)
    seq_len = ModelConfig().seq_len
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []

    for step in range(num_steps):
        ids = torch.full((global_bsz, seq_len), 20, dtype=torch.long)
        tgts = torch.zeros(global_bsz, dtype=torch.long)
        for r in range(world_size):
            # Assign disjoint shift groups per rank (rotated by step for non-trivial bias drift)
            if world_size == 2:
                rank_groups = [(0 + step) % 4, (1 + step) % 4] if r == 0 else [(2 + step) % 4, (3 + step) % 4]
            else:
                rank_groups = [(r + step) % NUM_SHIFT_GROUPS]
            for j in range(per_rank):
                row = r * per_rank + j
                s0 = int(torch.randint(0, NUM_STATES, (1,), generator=gen).item())
                hops = int(torch.randint(1, 4, (1,), generator=gen).item())
                g = rank_groups[j % len(rank_groups)]
                ids[row, 0] = s0
                ids[row, 1] = 8 + hops
                ids[row, 2] = 16 + g
                ids[row, 3:] = torch.randint(20, 32, (seq_len - 3,), generator=gen)
                tgts[row] = (s0 + hops * SHIFT_BY_GROUP[g]) % NUM_STATES
        batches.append((ids, tgts))

    return batches


def run_single_rank_reference(
    base_model: LoopedMoEQExitModel,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    bias_lr: float = 0.05,
    num_passes: int = 2,
) -> dict[str, Any]:
    """Exact single-device global-batch reference trajectory for DDP parity checks."""
    device = next(base_model.parameters()).device
    model = copy.deepcopy(base_model).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []

    for ids, tgts in batches:
        ids = ids.to(device)
        tgts = tgts.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model.forward_logits(ids, num_passes=num_passes)[:, -1, :]
        loss = F.cross_entropy(logits, tgts)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for moe in model.moe_layers():
                moe.apply_expert_bias_update(moe.last_expert_counts.clone(), bias_lr=bias_lr)
        losses.append(float(loss.item()))

    return {
        "model": model,
        "optimizer": opt,
        "losses": losses,
        "step": len(batches),
    }
