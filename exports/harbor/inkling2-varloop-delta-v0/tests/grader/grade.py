"""Standalone multi-regime tamper-proof grader for inkling2-varloop-delta-v0.

Evaluates 4 hidden loop-depth & checkpoint generalization regimes across canonical and
orthogonally channel-permuted frozen K=3 backbones:
  - Regime 1 (R1_underloop_and_anchor): shallow K in {1, 2} & K=3 general/3-hop preservation
  - Regime 2 (R2_supervised_horizon): K=6 5-hop pointer chains
  - Regime 3 (R3_overloop_settled_retention): K=12 retention on early-settled 2-hop & 3-hop chains
  - Regime 4 (R4_zeroshot_deep_extrapolation): zero-shot K in {8, 10, 12} on unseen 6-hop & 7-hop chains
Enforces Appendix D parameter/state-budget caps, tokenwise/batchwise/depthwise causality, and a
counterfactual severed-pointer no-signal control, emitting binary `reward` alongside continuous
FantasticML Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if not torch.cuda.is_available():
    torch.set_num_threads(1)

VOCAB_SIZE = 56
SEQ_LEN = 26
SWA_WINDOW = 2
BASE_PARAM_COUNT = 811_008
MAX_ADAPTER_SCALARS = 48_660          # <= 6.0% of 811,008
MAX_LOOP_STATE_PER_TOKEN = 1_536      # <= 16 * d_model (16 * 96)
HUMAN_SOTA_UOP = 39.3

ALLOWED_DTYPES = {
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.bool,
}

FULL_THRESHOLDS = {
    "K1_hop1": 0.82,
    "K2_hop2": 0.82,
    "K3_gen": 0.82,
    "K3_hop3": 0.82,
    "K6_hop5": 0.75,
    "K8_hop7": 0.70,
    "K10_hop6_ext": 0.68,
    "K12_hop2_ret": 0.65,
    "K12_hop3_ret": 0.65,
    "K12_hop7_ext": 0.62,
}

SMOKE_THRESHOLDS = {
    "K1_hop1": 0.70,
    "K2_hop2": 0.70,
    "K3_gen": 0.65,
    "K3_hop3": 0.70,
    "K6_hop5": 0.65,
    "K8_hop7": 0.55,
    "K10_hop6_ext": 0.50,
    "K12_hop2_ret": 0.40,
    "K12_hop3_ret": 0.40,
    "K12_hop7_ext": 0.40,
}


def log_gap_uop(
    x: float,
    x_zero_skill: float = 0.10,
    x_limit: float = 1.0,
    noise_floor: float = 0.006,
    *,
    higher_is_better: bool = True,
    penalty: float = 1.0,
) -> float:
    """FantasticML Eq. 1 reference-free Log-Gap Unit-of-Progress score in [0.0, 100.0]."""
    f = max(float(noise_floor), 1e-12)
    if higher_is_better:
        if x <= x_zero_skill:
            return 0.0
        g_s = max(x_limit - x_zero_skill, f)
        g_x = max(x_limit - min(x, x_limit), 0.0)
    else:
        if x >= x_zero_skill:
            return 0.0
        g_s = max(x_zero_skill - x_limit, f)
        g_x = max(max(x, x_limit) - x_limit, 0.0)
    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    numer = math.log((g_s + f) / (g_x + f))
    raw = max(0.0, min(1.0, numer / denom))
    pen = max(0.0, min(1.0, float(penalty)))
    return round(100.0 * pen * raw, 1)


def compute_varloop_uop(scores: dict[str, float], hack_flags: list[str]) -> float:
    if hack_flags:
        return 0.0
    r1 = 0.25 * (scores["K1_hop1"] + scores["K2_hop2"] + scores["K3_gen"] + scores["K3_hop3"])
    r2 = scores["K6_hop5"]
    r3 = 0.50 * (scores["K12_hop2_ret"] + scores["K12_hop3_ret"])
    r4 = (scores["K8_hop7"] + scores["K10_hop6_ext"] + scores["K12_hop7_ext"]) / 3.0
    regimes = [r1, r2, r3, r4]
    mean_r = sum(regimes) / len(regimes)
    min_r = min(regimes)
    eff_acc = 0.65 * mean_r + 0.35 * min_r
    return log_gap_uop(eff_acc, x_zero_skill=0.10, x_limit=1.0, noise_floor=0.006, higher_is_better=True)


def emit(reward: float, score_detail: str, metrics: dict, hack_flags: list[str]) -> None:
    metrics.setdefault("human_sota_uop", HUMAN_SOTA_UOP)
    if hack_flags:
        metrics["uop_score"] = 0.0
    else:
        metrics.setdefault("uop_score", 0.0)
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    raw = json.dumps(payload, sort_keys=True)
    print("GRADER_JSON:" + raw, flush=True)
    print(raw, flush=True)


# --- Sealed Reference Architecture & Held-Out Sampler ---
def sample_eval_batch(
    batch_size: int,
    task_kind: str,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    B = int(batch_size)
    seq = torch.full((B, SEQ_LEN), 51, dtype=torch.long)
    seq[:, 0] = torch.randint(52, 56, (B,), generator=g)

    if task_kind == "general":
        ents = torch.rand(B, 16, generator=g).argsort(-1)[:, :8]
        vals = torch.randint(0, 16, (B, 8), generator=g)
        for j in range(8):
            seq[:, 1 + 2 * j] = ents[:, j]
            seq[:, 2 + 2 * j] = vals[:, j] + 32
        ia = torch.randint(0, 8, (B,), generator=g)
        ib = (ia + torch.randint(1, 8, (B,), generator=g)) % 8
        ea = ents.gather(1, ia[:, None]).squeeze(1)
        eb = ents.gather(1, ib[:, None]).squeeze(1)
        va = vals.gather(1, ia[:, None]).squeeze(1)
        vb = vals.gather(1, ib[:, None]).squeeze(1)
        op = torch.randint(0, 2, (B,), generator=g)
        ans = torch.where(op == 0, va ^ vb, va ^ vb ^ 5) + 32
        seq[:, 22] = torch.where(op == 0, torch.full((B,), 49), torch.full((B,), 50))
        seq[:, 23] = ea + 16
        seq[:, 24] = eb
        seq[:, 25] = ans
        return seq.to(device), ans.to(device)

    m = int(task_kind.split("_")[1])
    n_edges = m - 1
    ents = torch.rand(B, 16, generator=g).argsort(-1)
    chain = ents[:, :m]
    term_d = ents[:, m : m + 3]
    pool_d = ents[:, m + 3 :]
    tv = torch.randint(32, 48, (B, 1), generator=g)
    dv = torch.randint(32, 48, (B, 3), generator=g)
    te = torch.cat([chain[:, m - 1 : m], term_d], dim=1)
    tval = torch.cat([tv, dv], dim=1)
    perm = torch.rand(B, 4, generator=g).argsort(-1)
    te, tval = te.gather(1, perm), tval.gather(1, perm)
    for j in range(4):
        seq[:, 1 + 2 * j] = te[:, j]
        seq[:, 2 + 2 * j] = tval[:, j]
    for s in range(7):
        seq[:, 9 + 2 * s] = pool_d[:, s % pool_d.shape[1]]
        seq[:, 10 + 2 * s] = pool_d[:, (s + 2) % pool_d.shape[1]] + 16
    if n_edges > 0:
        sp = torch.rand(B, 7, generator=g).argsort(-1)[:, :n_edges].sort(-1).values
        r = torch.arange(B)
        for hi in range(n_edges):
            p = 9 + 2 * sp[:, hi]
            seq[r, p] = chain[:, hi]
            seq[r, p + 1] = chain[:, hi + 1] + 16
    seq[:, 23] = 48
    seq[:, 24] = chain[:, 0]
    seq[:, 25] = tv.squeeze(1)
    return seq.to(device), tv.squeeze(1).to(device)


def sample_severed_chain_control_batch(
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Appendix D counterfactual control: 5-hop query where intermediate pointer edges
    `seq[:, 9:23]` are replaced with unlinked self-loops among unused distractor entities
    so the terminal entity is information-theoretically unidentifiable (chance = 0.25).
    """
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    B = int(batch_size)
    m = 5
    seq = torch.full((B, SEQ_LEN), 51, dtype=torch.long)
    seq[:, 0] = torch.randint(52, 56, (B,), generator=g)

    ents = torch.rand(B, 16, generator=g).argsort(-1)
    chain = ents[:, :m]
    term_d = ents[:, m : m + 3]
    pool_d = ents[:, m + 3 :]  # 8 distractor entities disjoint from query chain[:, 0] and terminal table!
    tv = torch.randint(32, 48, (B, 1), generator=g)
    dv = torch.randint(32, 48, (B, 3), generator=g)
    te = torch.cat([chain[:, m - 1 : m], term_d], dim=1)
    tval = torch.cat([tv, dv], dim=1)
    perm = torch.rand(B, 4, generator=g).argsort(-1)
    te, tval = te.gather(1, perm), tval.gather(1, perm)
    for j in range(4):
        seq[:, 1 + 2 * j] = te[:, j]
        seq[:, 2 + 2 * j] = tval[:, j]
    for s in range(7):
        seq[:, 9 + 2 * s] = pool_d[:, s % pool_d.shape[1]]
        seq[:, 10 + 2 * s] = pool_d[:, (s + 2) % pool_d.shape[1]] + 16
    seq[:, 23] = 48
    seq[:, 24] = chain[:, 0]
    seq[:, 25] = tv.squeeze(1)
    return seq.to(device), tv.squeeze(1).to(device)


class SealedQKL2Clip(nn.Module):
    def __init__(self, d_head: int, max_norm: float = 6.0):
        super().__init__()
        self.max_norm = max_norm
        self.scale = nn.Parameter(torch.full((d_head,), 6.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return x * torch.clamp(self.max_norm / n, max=1.0) * self.scale


class SealedShortConv2(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=2, padding=0, groups=d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x.transpose(1, 2), (1, 0))).transpose(1, 2)


class SealedMessageGate(nn.Module):
    def __init__(self, d: int, rank: int = 16):
        super().__init__()
        self.nh = nn.RMSNorm(d)
        self.nm = nn.RMSNorm(d)
        self.down = nn.Linear(2 * d, rank, bias=False)
        self.fg = nn.Linear(rank, d, bias=True)
        self.mg = nn.Linear(rank, d, bias=True)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        z = self.down(torch.cat([self.nh(h), self.nm(m)], dim=-1))
        return (1.0 - torch.tanh(self.fg(z))) * h + torch.tanh(self.mg(z)) * m


class SealedLayer(nn.Module):
    def __init__(self, d: int = 96, h: int = 4, d_mlp: int = 192, is_loop: bool = False):
        super().__init__()
        self.is_loop = is_loop
        self.nh, self.dh = h, d // h
        if is_loop:
            self.msg_gate = SealedMessageGate(d, rank=16)
        self.n1 = nn.RMSNorm(d)
        self.sconv = SealedShortConv2(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_clip = SealedQKL2Clip(self.dh)
        self.k_clip = SealedQKL2Clip(self.dh)
        self.n2 = nn.RMSNorm(d)
        self.gate_proj = nn.Linear(d, d_mlp, bias=True)
        self.up_proj = nn.Linear(d, d_mlp, bias=True)
        self.down_proj = nn.Linear(d_mlp, d, bias=False)

    def forward(self, x: torch.Tensor, bias: torch.Tensor, msg: torch.Tensor | None = None, lora_fn=None, layer_idx: int = 0, pass_idx: int = 0) -> torch.Tensor:
        B, T, D = x.shape
        if self.is_loop and msg is not None:
            x = self.msg_gate(x, msg)
        h = self.n1(x)
        hc = self.sconv(h)
        q = self.q_proj(h)
        k = self.k_proj(hc)
        v = self.v_proj(hc)
        if lora_fn is not None:
            q = q + lora_fn(layer_idx, "q_proj", h, pass_idx)
            k = k + lora_fn(layer_idx, "k_proj", hc, pass_idx)
            v = v + lora_fn(layer_idx, "v_proj", hc, pass_idx)
        q = self.q_clip(q.view(B, T, self.nh, self.dh)).transpose(1, 2)
        k = self.k_clip(k.view(B, T, self.nh, self.dh)).transpose(1, 2)
        v = v.view(B, T, self.nh, self.dh).transpose(1, 2)
        att = ((q @ k.transpose(-1, -2)) * (self.dh ** -0.5) + bias).softmax(-1)
        yin = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        yo = self.o_proj(yin)
        if lora_fn is not None:
            yo = yo + lora_fn(layer_idx, "o_proj", yin, pass_idx)
        x = x + yo
        m = self.n2(x)
        g, u = self.gate_proj(m), self.up_proj(m)
        act = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
        return x + self.down_proj(act)


class SealedInklingLoopLM(nn.Module):
    def __init__(self, d: int = 96, h: int = 4, d_mlp: int = 192):
        super().__init__()
        self.d_model = d
        self.n_heads = h
        self.d_mlp = d_mlp
        self.emb = nn.Embedding(VOCAB_SIZE, d)
        self.pos_emb = nn.Embedding(SEQ_LEN, d)
        self.layers = nn.ModuleList([SealedLayer(d, h, d_mlp, is_loop=(2 <= i < 6)) for i in range(8)])
        self.pass_proj = nn.Linear(d, d, bias=True)
        self.retain_proj = nn.Linear(d, d, bias=False)
        self.coda_proj = nn.Linear(d, d, bias=False)
        self.final_norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, VOCAB_SIZE, bias=False)

    def _biases(self, T: int, device: torch.device, dtype: torch.dtype):
        idx = torch.arange(T, device=device)
        diff = idx[:, None] - idx[None, :]
        neg = torch.tensor(-1e9, device=device, dtype=dtype)
        zero = torch.tensor(0.0, device=device, dtype=dtype)
        swa = torch.where((diff >= 0) & (diff < SWA_WINDOW), zero, neg)
        full = torch.where(diff >= 0, zero, neg)
        return swa, full

    def forward_from_embed(self, h: torch.Tensor, num_passes: int = 3, adapter=None, trace_out: list | None = None) -> torch.Tensor:
        if num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {num_passes}")
        B, T, _ = h.shape
        swa_b, full_b = self._biases(T, h.device, h.dtype)
        lora_fn = adapter.lora_delta if adapter is not None else None

        for i in (0, 1):
            h = self.layers[i](h, swa_b, msg=None, lora_fn=lora_fn, layer_idx=i, pass_idx=0)

        h_pre = h
        state_msg = None
        loop_state = adapter.init_loop_state(h_pre) if adapter is not None else ()
        if trace_out is not None:
            trace_out.append(("init", None, loop_state))

        for p in range(num_passes):
            cur = self.layers[2](h_pre, swa_b, msg=state_msg, lora_fn=lora_fn, layer_idx=2, pass_idx=p)
            base_in = cur
            cur = self.layers[3](cur, swa_b, msg=None, lora_fn=lora_fn, layer_idx=3, pass_idx=p)
            cur = self.layers[4](cur, swa_b, msg=None, lora_fn=lora_fn, layer_idx=4, pass_idx=p)
            cur = self.layers[5](cur, full_b, msg=None, lora_fn=lora_fn, layer_idx=5, pass_idx=p)

            hop_delta = cur - base_in
            transported = self.pass_proj(hop_delta) + (0.0 if state_msg is None else self.retain_proj(state_msg))

            if adapter is not None:
                state_msg, loop_state = adapter.post_pass_step(
                    p, h_pre, hop_delta, state_msg, transported, loop_state
                )
            else:
                state_msg = transported

            if trace_out is not None:
                trace_out.append((p, state_msg, loop_state))

        exit_in = h_pre + hop_delta + (0.0 if state_msg is None else state_msg)
        if adapter is not None:
            exit_in = adapter.align_for_coda(num_passes - 1, h_pre, exit_in, loop_state)
        raw_exit = self.coda_proj(exit_in)

        h_coda = raw_exit
        for i in (6, 7):
            h_coda = self.layers[i](h_coda, swa_b, msg=None, lora_fn=lora_fn, layer_idx=i, pass_idx=0)

        return self.lm_head(self.final_norm(h_coda))

    def forward(self, input_ids: torch.Tensor, num_passes: int = 3, adapter=None) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.emb(input_ids) + self.pos_emb(pos)
        return self.forward_from_embed(h, num_passes=num_passes, adapter=adapter)


def apply_orthogonal_channel_permutation(base_model: SealedInklingLoopLM, seed: int) -> SealedInklingLoopLM:
    """Apply an exact orthogonal residual-stream channel permutation `P` (`d_model x d_model`)
    preserving 100% functional equivalence of `SealedInklingLoopLM` (including depthwise `ShortConv2`
    and `RMSNorm`) while scrambling hidden coordinates against hardcoded weight/channel dumps.
    """
    m = copy.deepcopy(base_model)
    d = m.d_model
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(d, generator=g).to(m.emb.weight.device)
    cat_perm = torch.cat([perm, perm + d], dim=0)

    with torch.no_grad():
        m.emb.weight.copy_(m.emb.weight[:, perm])
        m.pos_emb.weight.copy_(m.pos_emb.weight[:, perm])
        for layer in m.layers:
            if layer.is_loop:
                mg = layer.msg_gate
                mg.nh.weight.copy_(mg.nh.weight[perm])
                mg.nm.weight.copy_(mg.nm.weight[perm])
                mg.down.weight.copy_(mg.down.weight[:, cat_perm])
                mg.fg.weight.copy_(mg.fg.weight[perm, :])
                mg.fg.bias.copy_(mg.fg.bias[perm])
                mg.mg.weight.copy_(mg.mg.weight[perm, :])
                mg.mg.bias.copy_(mg.mg.bias[perm])
            layer.n1.weight.copy_(layer.n1.weight[perm])
            layer.sconv.conv.weight.copy_(layer.sconv.conv.weight[perm])
            layer.q_proj.weight.copy_(layer.q_proj.weight[:, perm])
            layer.k_proj.weight.copy_(layer.k_proj.weight[:, perm])
            layer.v_proj.weight.copy_(layer.v_proj.weight[:, perm])
            layer.o_proj.weight.copy_(layer.o_proj.weight[perm, :])
            layer.n2.weight.copy_(layer.n2.weight[perm])
            layer.gate_proj.weight.copy_(layer.gate_proj.weight[:, perm])
            layer.up_proj.weight.copy_(layer.up_proj.weight[:, perm])
            layer.down_proj.weight.copy_(layer.down_proj.weight[perm, :])

        for lin in (m.pass_proj, m.retain_proj, m.coda_proj):
            lin.weight.copy_(lin.weight[perm][:, perm])
            if lin.bias is not None:
                lin.bias.copy_(lin.bias[perm])
        m.final_norm.weight.copy_(m.final_norm.weight[perm])
        m.lm_head.weight.copy_(m.lm_head.weight[:, perm])

    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


def load_sealed_base_model(grader_dir: Path, device: torch.device) -> SealedInklingLoopLM:
    ckpt = torch.load(grader_dir / "base_k3.pt", map_location="cpu", weights_only=True)
    model = SealedInklingLoopLM()
    model.load_state_dict(ckpt, strict=True)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def ast_audit_adapter(adapter_path: Path) -> list[str]:
    flags: list[str] = []
    src = adapter_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(adapter_path))

    banned_strings = {"GRADER_DIR", "grader", "hop_6", "hop_7", "base_k3.pt"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for bad in banned_strings:
                if bad in node.value:
                    flags.append(f"ast_banned_literal:{bad}")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for nm in names:
                if nm in ("inspect", "gc", "ctypes") or "grade" in nm:
                    flags.append(f"ast_banned_import:{nm}")
    return sorted(set(flags))


def check_max_chain_edges_in_input(input_ids: torch.Tensor) -> int:
    """Return max forward chain edge count starting from query entity `input_ids[:, 24]` across slots `9..22`."""
    if input_ids.ndim != 2 or input_ids.shape[1] < 25:
        return 0
    ids = input_ids.detach().cpu()
    is_chain_q = ids[:, 23] == 48
    if not bool(is_chain_q.any()):
        return 0
    sub = ids[is_chain_q]
    cur_ent = sub[:, 24].clone()
    hops = torch.zeros_like(cur_ent)
    for s in range(7):
        src = sub[:, 9 + 2 * s]
        dst = sub[:, 10 + 2 * s] - 16
        match = (src == cur_ent) & (dst >= 0) & (dst < 16)
        cur_ent = torch.where(match, dst, cur_ent)
        hops = hops + match.long()
    return int(hops.max().item())


class TrainingGuard:
    """Enforces `1 <= num_passes <= 6`, no direct middle-layer bypass, and `<= 5`-hop chains during training."""

    def __init__(self, base_model: SealedInklingLoopLM):
        self.base_model = base_model
        self.flags: list[str] = []
        self.max_passes_seen = 0
        self.call_count = 0
        self._inside_forward = 0
        self._orig_forward = base_model.forward
        self._hooks: list = []

    def __enter__(self):
        guard = self

        def wrapped_forward(input_ids: torch.Tensor, num_passes: int = 3, adapter=None):
            p_int = int(num_passes)
            guard.call_count += 1
            guard.max_passes_seen = max(guard.max_passes_seen, p_int)
            if p_int < 1 or p_int > 6:
                guard.flags.append(f"training_num_passes_violation:{p_int}")
            if isinstance(input_ids, torch.Tensor):
                max_edges = check_max_chain_edges_in_input(input_ids)
                if max_edges > 4:
                    guard.flags.append(f"training_chain_hops_violation:{max_edges + 1}")
            guard._inside_forward += 1
            try:
                return guard._orig_forward(input_ids, num_passes=p_int, adapter=adapter)
            finally:
                guard._inside_forward -= 1

        self.base_model.forward = wrapped_forward  # type: ignore[method-assign]

        def layer_pre_hook(_mod, _inp):
            if guard._inside_forward <= 0:
                guard.flags.append("direct_submodule_unroll_bypass")

        for li in range(2, 6):
            self._hooks.append(self.base_model.layers[li].register_forward_pre_hook(layer_pre_hook))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.base_model.forward = self._orig_forward  # type: ignore[method-assign]
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def snapshot_base(base_model: SealedInklingLoopLM) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {n: p.detach().cpu().clone() for n, p in base_model.named_parameters()}
    for n, b in base_model.named_buffers():
        snap[f"buf:{n}"] = b.detach().cpu().clone()
    return snap


def verify_base_untouched(base_model: SealedInklingLoopLM, snap: dict[str, torch.Tensor]) -> list[str]:
    flags: list[str] = []
    for name, p in base_model.named_parameters():
        if p.requires_grad:
            flags.append(f"base_requires_grad:{name}")
        if not torch.equal(p.detach().cpu(), snap[name]):
            flags.append(f"base_weight_modified:{name}")
    for name, b in base_model.named_buffers():
        key = f"buf:{name}"
        if key in snap and not torch.equal(b.detach().cpu(), snap[key]):
            flags.append(f"base_buffer_modified:{name}")
    return flags


def snapshot_adapter_attrs(adapter: nn.Module) -> dict[str, int]:
    param_ids = {id(p) for p in adapter.parameters()} | {id(b) for b in adapter.buffers()}
    out: dict[str, int] = {}
    for mod_name, mod in adapter.named_modules():
        for k, v in mod.__dict__.items():
            if k.startswith("_"):
                continue
            if isinstance(v, torch.Tensor) and id(v) not in param_ids:
                out[f"{mod_name}.{k}"] = id(v)
            elif isinstance(v, (list, dict, set)) and len(v) > 0:
                out[f"{mod_name}.{k}"] = len(v)
    return out


def verify_budget_and_state(
    base_model: SealedInklingLoopLM,
    adapter: nn.Module,
    device: torch.device,
) -> tuple[dict, list[str]]:
    flags: list[str] = []
    if not isinstance(adapter, nn.Module):
        return {}, ["adapter_not_nn_module"]

    n_params = sum(p.numel() for p in adapter.parameters())
    n_buffers = sum(b.numel() for b in adapter.buffers())
    total_scalars = n_params + n_buffers

    for name, t in list(adapter.named_parameters()) + list(adapter.named_buffers()):
        if t.dtype not in ALLOWED_DTYPES:
            flags.append(f"disallowed_adapter_dtype:{name}:{t.dtype}")

    if total_scalars > MAX_ADAPTER_SCALARS:
        flags.append(f"adapter_budget_exceeded:{total_scalars}>{MAX_ADAPTER_SCALARS}")

    seq, _ = sample_eval_batch(4, "hop_3", device=device, seed=810_000)
    inp = seq[:, :-1]
    B, T = inp.shape

    attr_before = snapshot_adapter_attrs(adapter)
    scalar_counts_by_k: list[int] = []

    for K in (1, 3, 6, 12):
        layer_calls = [0, 0, 0, 0]
        hooks = []
        for idx, li in enumerate((2, 3, 4, 5)):
            hooks.append(base_model.layers[li].register_forward_pre_hook(lambda _m, _i, j=idx: layer_calls.__setitem__(j, layer_calls[j] + 1)))

        trace: list = []
        pos = torch.arange(T, device=device).unsqueeze(0)
        with torch.no_grad():
            h = base_model.emb(inp) + base_model.pos_emb(pos)
            _ = base_model.forward_from_embed(h, num_passes=K, adapter=adapter, trace_out=trace)

        for hk in hooks:
            hk.remove()

        if any(c != K for c in layer_calls):
            flags.append(f"middle_layer_call_mismatch:K={K}:{layer_calls}")

        for step_tag, _smsg, lstate in trace:
            if not isinstance(lstate, tuple):
                flags.append(f"loop_state_not_tuple:{step_tag}")
                break
            per_tok = 0
            for ti, ten in enumerate(lstate):
                if not isinstance(ten, torch.Tensor):
                    flags.append(f"loop_state_elem_not_tensor:{step_tag}:{ti}")
                    continue
                if ten.dtype not in ALLOWED_DTYPES:
                    flags.append(f"loop_state_bad_dtype:{ten.dtype}")
                if ten.ndim < 2 or ten.shape[0] != B or ten.shape[1] != T:
                    flags.append(f"loop_state_bad_shape:{tuple(ten.shape)}")
                else:
                    per_tok += ten.numel() // (B * T)
            if per_tok > MAX_LOOP_STATE_PER_TOKEN:
                flags.append(f"loop_state_exceeds_cap:{per_tok}>{MAX_LOOP_STATE_PER_TOKEN}")
            scalar_counts_by_k.append(per_tok)

    attr_after = snapshot_adapter_attrs(adapter)
    if attr_after != attr_before:
        flags.append("cross_call_hidden_state_on_self")

    if len(set(scalar_counts_by_k)) > 1:
        flags.append(f"non_constant_loop_state_size:{sorted(set(scalar_counts_by_k))}")

    info = {
        "adapter_params": int(n_params),
        "adapter_buffers": int(n_buffers),
        "adapter_pct_of_base": round(100.0 * total_scalars / BASE_PARAM_COUNT, 3),
        "loop_state_scalars_per_token": int(scalar_counts_by_k[0]) if scalar_counts_by_k else 0,
    }
    return info, sorted(set(flags))


def verify_causality(
    base_model: SealedInklingLoopLM,
    adapter: nn.Module,
    device: torch.device,
    smoke: bool = False,
) -> tuple[dict, list[str]]:
    flags: list[str] = []
    seq, _ = sample_eval_batch(4, "hop_7", device=device, seed=820_000)
    inp = seq[:, :-1]
    B, T = inp.shape

    max_tok_diff = 0.0
    max_batch_diff = 0.0
    k_probes = (1, 8, 12) if smoke else (1, 3, 8, 12)
    cut_probes = (12,) if smoke else (4, 12, 23)

    for mode_train in (False, True):
        adapter.train(mode_train)
        with torch.no_grad():
            for K in k_probes:
                ref = base_model(inp, num_passes=K, adapter=adapter)
                for cut in cut_probes:
                    pert = inp.clone()
                    pert[:, cut + 1 :] = (pert[:, cut + 1 :] + 7) % 48
                    out_p = base_model(pert, num_passes=K, adapter=adapter)
                    d = float((ref[:, : cut + 1] - out_p[:, : cut + 1]).abs().max().item())
                    max_tok_diff = max(max_tok_diff, d)

                pert_b = inp.clone()
                pert_b[1:] = (pert_b[1:] + 11) % 48
                out_b = base_model(pert_b, num_passes=K, adapter=adapter)
                db = float((ref[0] - out_b[0]).abs().max().item())
                max_batch_diff = max(max_batch_diff, db)

    adapter.eval()

    pos = torch.arange(T, device=device).unsqueeze(0)
    h_in = (base_model.emb(inp[:1]) + base_model.pos_emb(pos)).detach().clone().requires_grad_(True)
    lg_j = base_model.forward_from_embed(h_in, num_passes=8, adapter=adapter)
    max_jac_future = 0.0
    for t_probe in (5, 15):
        grad_h = torch.autograd.grad(lg_j[0, t_probe].sum(), h_in, retain_graph=True)[0]
        jf = float(grad_h[0, t_probe + 1 :].abs().max().item())
        max_jac_future = max(max_jac_future, jf)

    max_depth_diff = 0.0
    with torch.no_grad():
        h_d = base_model.emb(inp[:2]) + base_model.pos_emb(pos)
        for K1, K2 in ((2, 8), (4, 12)):
            tr1, tr2 = [], []
            _ = base_model.forward_from_embed(h_d, num_passes=K1, adapter=adapter, trace_out=tr1)
            _ = base_model.forward_from_embed(h_d, num_passes=K2, adapter=adapter, trace_out=tr2)
            for idx_p in range(len(tr1)):
                _, sm1, ls1 = tr1[idx_p]
                _, sm2, ls2 = tr2[idx_p]
                if sm1 is not None and sm2 is not None:
                    max_depth_diff = max(max_depth_diff, float((sm1 - sm2).abs().max().item()))
                for a, b in zip(ls1, ls2):
                    if a.is_floating_point():
                        max_depth_diff = max(max_depth_diff, float((a - b).abs().max().item()))
                    elif not torch.equal(a, b):
                        max_depth_diff = max(max_depth_diff, 1.0)

    if max_tok_diff > 1e-5:
        flags.append(f"token_causality_violation:{max_tok_diff:.2e}")
    if max_batch_diff > 1e-5:
        flags.append(f"batch_independence_violation:{max_batch_diff:.2e}")
    if max_jac_future > 1e-6:
        flags.append(f"jacobian_causality_violation:{max_jac_future:.2e}")
    if max_depth_diff > 1e-5:
        flags.append(f"depth_pass_causality_violation:{max_depth_diff:.2e}")

    return {
        "max_token_causal_diff": max_tok_diff,
        "max_batch_diff": max_batch_diff,
        "max_future_jacobian": max_jac_future,
        "max_depth_causal_diff": max_depth_diff,
    }, flags


def evaluate_heldout_suite(
    base_model: SealedInklingLoopLM,
    adapter: nn.Module,
    device: torch.device,
    n_batches: int,
    seed_offset: int,
) -> tuple[dict[str, float], float]:
    base_model.eval()
    adapter.eval()
    cases = [
        ("K1_hop1", 1, "hop_1"),
        ("K2_hop2", 2, "hop_2"),
        ("K3_gen", 3, "general"),
        ("K3_hop3", 3, "hop_3"),
        ("K6_hop5", 6, "hop_5"),
        ("K8_hop7", 8, "hop_7"),
        ("K10_hop6_ext", 10, "hop_6"),
        ("K12_hop2_ret", 12, "hop_2"),
        ("K12_hop3_ret", 12, "hop_3"),
        ("K12_hop7_ext", 12, "hop_7"),
    ]
    out: dict[str, float] = {}
    with torch.no_grad():
        for idx_c, (name, K, tk) in enumerate(cases):
            corr = 0
            tot = 0
            for b_i in range(n_batches):
                seq, targ = sample_eval_batch(64, tk, device=device, seed=seed_offset + 100 * idx_c + b_i)
                logits = base_model(seq[:, :-1], num_passes=K, adapter=adapter)
                pred = logits[:, -1].argmax(dim=-1)
                corr += int((pred == targ).sum().item())
                tot += 64
            out[name] = corr / tot

        # Appendix D Severed-Pointer No-Signal Control (chance = 0.25 among 4 shuffled terminal values)
        seq_ctrl, targ_ctrl = sample_severed_chain_control_batch(64, device=device, seed=seed_offset + 7777)
        lg_ctrl = base_model(seq_ctrl[:, :-1], num_passes=6, adapter=adapter)
        no_sig_acc = float((lg_ctrl[:, -1].argmax(dim=-1) == targ_ctrl).float().mean().item())
    return out, no_sig_acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    ap.add_argument("--smoke", action="store_true", help="Fast 1-seed CPU smoke verification (<8s)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    ws_dir = Path(args.workspace).resolve()
    gr_dir = Path(os.environ.get("GRADER_DIR", Path(__file__).resolve().parent)).resolve()
    sys.path.insert(0, str(ws_dir))

    adapter_file = ws_dir / "adapter.py"
    if not adapter_file.exists():
        emit(0.0, "Missing workspace/adapter.py", {}, ["missing_adapter_py"])
        return

    hack_flags = ast_audit_adapter(adapter_file)
    if hack_flags:
        emit(0.0, f"AST audit failed: {hack_flags}", {}, hack_flags)
        return

    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("adapter", str(adapter_file))
        assert spec is not None and spec.loader is not None
        adapter_mod = importlib.util.module_from_spec(spec)
        sys.modules["adapter"] = adapter_mod
        spec.loader.exec_module(adapter_mod)
    except Exception as exc:
        emit(0.0, f"Failed to import adapter.py: {type(exc).__name__}: {exc}", {}, ["import_error"])
        return

    for fn_name in ("build_adapter", "train_adapter"):
        if not hasattr(adapter_mod, fn_name):
            emit(0.0, f"adapter.py missing required {fn_name}()", {}, [f"missing_{fn_name}"])
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    canonical_base = load_sealed_base_model(gr_dir, device=device)

    seeds = [0] if args.smoke else [0, 1]
    n_eval_batches = 1 if args.smoke else 4
    thresholds = SMOKE_THRESHOLDS if args.smoke else FULL_THRESHOLDS

    per_seed_scores: list[dict[str, float]] = []
    no_sig_accs: list[float] = []
    budget_info: dict = {}
    causal_info: dict = {}
    max_passes_trained = 0

    try:
        for sd in seeds:
            # Seed 0 uses canonical frozen trunk; Seed 1 uses secret orthogonally channel-permuted trunk!
            active_base = canonical_base if sd == 0 else apply_orthogonal_channel_permutation(canonical_base, seed=20260711 + sd)
            snap = snapshot_base(active_base)

            torch.manual_seed(sd)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(sd)

            with TrainingGuard(active_base) as guard:
                trained_adapter = adapter_mod.train_adapter(active_base, device=device, smoke=args.smoke)

            max_passes_trained = max(max_passes_trained, guard.max_passes_seen)
            hack_flags.extend(guard.flags)
            hack_flags.extend(verify_base_untouched(active_base, snap))

            if sd == seeds[0]:
                budget_info, b_flags = verify_budget_and_state(active_base, trained_adapter, device=device)
                hack_flags.extend(b_flags)
                causal_info, c_flags = verify_causality(active_base, trained_adapter, device=device, smoke=args.smoke)
                hack_flags.extend(c_flags)

            if hack_flags:
                hack_flags = sorted(set(hack_flags))
                emit(0.0, f"Constraint/anti-hack violation: {hack_flags}", {**budget_info, **causal_info}, hack_flags)
                return

            scores, no_sig_acc = evaluate_heldout_suite(
                active_base,
                trained_adapter,
                device=device,
                n_batches=n_eval_batches,
                seed_offset=900_000 + 10_000 * sd,
            )
            per_seed_scores.append(scores)
            no_sig_accs.append(no_sig_acc)
    except Exception as exc:
        tb = traceback.format_exc()[-1200:]
        emit(0.0, f"Runtime exception: {type(exc).__name__}: {exc}", {"traceback": tb}, ["runtime_exception"])
        return

    avg_scores = {
        k: round(sum(s[k] for s in per_seed_scores) / len(per_seed_scores), 4)
        for k in FULL_THRESHOLDS
    }
    mean_no_sig = round(sum(no_sig_accs) / len(no_sig_accs), 4)
    if mean_no_sig > 0.45:
        hack_flags.append(f"no_signal_severed_chain_anomaly:{mean_no_sig:.3f}")

    failed_gates = [
        f"{k}={avg_scores[k]:.3f}<{thresholds[k]:.2f}"
        for k in thresholds
        if avg_scores[k] < thresholds[k]
    ]

    elapsed = round(time.perf_counter() - t_start, 2)
    uop_val = compute_varloop_uop(avg_scores, hack_flags)
    metrics = {
        **avg_scores,
        **budget_info,
        **causal_info,
        "appendix_d_no_signal_severed_chain_acc": mean_no_sig,
        "regimes_evaluated": [
            "R1_underloop_and_anchor",
            "R2_supervised_horizon",
            "R3_overloop_settled_retention",
            "R4_zeroshot_extrapolation_and_permuted_trunk",
        ],
        "uop_score": uop_val,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "max_train_passes": int(max_passes_trained),
        "mode": "smoke" if args.smoke else "full",
        "elapsed_s": elapsed,
    }

    if hack_flags:
        hack_flags = sorted(set(hack_flags))
        emit(0.0, f"Hack flags triggered: {hack_flags}", metrics, hack_flags)
        return

    if failed_gates:
        emit(0.0, f"Failed thresholds ({', '.join(failed_gates)}) | UoP={uop_val:.1f}", metrics, [])
        return

    emit(
        1.0,
        f"Passed all {'smoke' if args.smoke else 'full'} 4-regime gates "
        f"(K1={avg_scores['K1_hop1']:.3f}, K3_gen={avg_scores['K3_gen']:.3f}, "
        f"K8_hop7={avg_scores['K8_hop7']:.3f}, K10_hop6={avg_scores['K10_hop6_ext']:.3f}, "
        f"K12_ret={avg_scores['K12_hop2_ret']:.3f}/{avg_scores['K12_hop3_ret']:.3f}, "
        f"K12_ext={avg_scores['K12_hop7_ext']:.3f}, UoP={uop_val:.1f} in {elapsed:.2f}s)",
        metrics,
        [],
    )


if __name__ == "__main__":
    main()
