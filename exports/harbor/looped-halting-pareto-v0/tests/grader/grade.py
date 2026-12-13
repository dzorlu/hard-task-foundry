"""Standalone multi-regime tamper-proof grader for looped-halting-pareto-v0.

Evaluates 3 hidden operational regimes & scales across independent secret vocabulary permutations:
  - Regime 1 (R1_mixed_64_b64): max_segments=64, batch_size=64 mixed difficulty stream (vocab perm pi_1)
  - Regime 2 (R2_horizon_32_b16): tighter horizon max_segments=32, batch_size=16 (vocab perm pi_2)
  - Regime 3 (R3_skewed_microbatch_b8): heterogeneous easy/hard straggler micro-batches (batch_size=8)
Enforces Appendix D non-convergent trajectory control (verifying unsettled trajectories do not
trigger blind early exit), domain-agnosticism head probe, and homogeneous-batch consistency, and
emits binary `reward` alongside continuous FantasticML Log-Gap `uop_score` and `human_sota_uop`.
"""
import argparse
import ast
import copy
import importlib.util
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

SUPPORTED_CONNECTIONS = ('gd_dual_layer_depth_hc4', 'gd_dual_layer', 'gd_dual_layer_pred')
HUMAN_SOTA_UOP = 42.0


def log_gap_uop(
    x: float,
    x_zero_skill: float = 1.0,
    x_limit: float = 0.15,
    noise_floor: float = 0.01,
    *,
    higher_is_better: bool = False,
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


# ---------------------------------------------------------------------------
# Pristine read-only model implementation (immune to workspace tampering)
# ---------------------------------------------------------------------------
@dataclass
class PristineConfig:
    hidden_size: int = 512
    num_heads: int = 8
    layers: int = 2
    h_cycles: int = 3
    l_cycles: int = 6
    beta_init: float = 0.55
    connection: str = 'gd_dual_layer_depth_hc4'
    kda_slots: int = 8
    backbone_seed: int = 0
    grid_size: int = 9
    vocab_size: int = 11


def _init_w(tensor, std):
    with torch.no_grad():
        bound = math.erf(2 / math.sqrt(2))
        scale = std / math.sqrt(1 - 4 * math.exp(-2) / (math.sqrt(2 * math.pi) * bound))
        tensor.uniform_(-bound, bound).erfinv_().mul_(math.sqrt(2) * scale)
        return tensor.clamp_(-2 * scale, 2 * scale)


def _rms_norm(x, eps=1e-5):
    v = x.float()
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class _Linear(nn.Module):
    def __init__(self, inf, outf):
        super().__init__()
        self.weight = nn.Parameter(_init_w(torch.empty(outf, inf), inf ** -0.5))

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class _Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // self.heads
        self.qkv = _Linear(cfg.hidden_size, 3 * cfg.hidden_size)
        self.output = _Linear(cfg.hidden_size, cfg.hidden_size)
        freq = 1 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        angles = torch.outer(torch.arange(16 + cfg.grid_size * cfg.grid_size).float(), freq).repeat(1, 2)
        self.register_buffer('cos', angles.cos()[None, :, None, :], persistent=False)
        self.register_buffer('sin', angles.sin()[None, :, None, :], persistent=False)

    def rotate(self, x):
        v = x.float()
        l, r = v.chunk(2, dim=-1)
        return (v * self.cos + torch.cat((-r, l), dim=-1) * self.sin).to(x.dtype)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3 * self.heads, self.head_dim).chunk(3, dim=2)
        q, k, v = self.rotate(q).transpose(1, 2), self.rotate(k).transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        return self.output(out.transpose(1, 2).reshape(b, t, w))


class _Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = _Attention(cfg)
        inter = math.ceil(round(4 * cfg.hidden_size * 2 / 3) / 256) * 256
        self.gate_up = _Linear(cfg.hidden_size, 2 * inter)
        self.down = _Linear(inter, cfg.hidden_size)

    def mlp(self, x):
        g, v = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * v)

    def forward(self, x):
        x = _rms_norm(x + self.attention(x))
        return _rms_norm(x + self.mlp(x))


class _HC5Mixer(nn.Module):
    def __init__(self, hidden_size: int, n_streams: int = 4):
        super().__init__()
        self.n_streams = n_streams
        self.W_a = nn.Parameter(_init_w(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
        self.W_b = nn.Parameter(_init_w(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
        self.W_m = nn.Parameter(_init_w(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
        self.a_bias = nn.Parameter(torch.zeros(n_streams))
        self.b_bias = nn.Parameter(torch.zeros(n_streams))
        self.M_bias = nn.Parameter(torch.zeros(n_streams, n_streams))
        self.s_a = nn.Parameter(torch.zeros(1))
        self.s_b = nn.Parameter(torch.zeros(1))
        self.s_m = nn.Parameter(torch.zeros(1))
        e0 = torch.zeros(n_streams)
        e0[0] = 1.0
        self.register_buffer('e0', e0, persistent=False)
        self.register_buffer('I_n', torch.eye(n_streams), persistent=False)

    def read(self, H):
        Hn = _rms_norm(H)
        a_dyn = torch.tanh(torch.einsum('btsd,sd->bts', Hn, self.W_a.to(H.dtype)))
        a = (self.e0 + self.a_bias).to(H.dtype) + (0.01 + self.s_a.to(H.dtype)) * a_dyn
        return torch.einsum('bts,btsd->btd', a, H), Hn

    def write(self, H, Hn, x_in, u):
        xn = _rms_norm(x_in)
        b_dyn = torch.tanh(F.linear(xn, self.W_b.to(H.dtype)))
        b = (self.e0 + self.b_bias).to(H.dtype) + (0.01 + self.s_b.to(H.dtype)) * b_dyn
        m_dyn = torch.tanh(F.linear(Hn, self.W_m.to(H.dtype)))
        M = (self.I_n + self.M_bias).to(H.dtype) + (0.01 + self.s_m.to(H.dtype)) * m_dyn
        return _rms_norm(torch.einsum('btij,btjd->btid', M, H) + b.unsqueeze(-1) * u.unsqueeze(-2))


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.grid_size = cfg.grid_size
        self.layers = nn.ModuleList([_Layer(cfg) for _ in range(cfg.layers)])
        self.conv = nn.Conv2d(cfg.hidden_size, cfg.hidden_size, 3, padding=1, groups=cfg.hidden_size, bias=False)
        self.hc5_attn = None
        self.hc5_mlp = None
        self.hc5_out_bias = None
        self.dual_mode = 'layer_depth_hc4' if cfg.connection == 'gd_dual_layer_depth_hc4' else 'layer'

    def init_hc5(self, cfg, n_streams: int = 4):
        self.hc5_attn = nn.ModuleList([_HC5Mixer(cfg.hidden_size, n_streams) for _ in range(cfg.layers)])
        self.hc5_mlp = nn.ModuleList([_HC5Mixer(cfg.hidden_size, n_streams) for _ in range(cfg.layers)])
        self.hc5_out_bias = nn.Parameter(torch.zeros(n_streams))
        e0 = torch.zeros(n_streams)
        e0[0] = 1.0
        self.register_buffer('hc5_e0', e0, persistent=False)

    def embed_input(self, state, injection):
        b, _, w = state.shape
        g = self.grid_size
        grid = state[:, 16:].reshape(b, g, g, w).permute(0, 3, 1, 2).contiguous()
        grid = F.conv2d(grid, self.conv.weight.to(state.dtype), padding=1, groups=w)
        grid = grid.permute(0, 2, 3, 1).reshape(b, g * g, w).contiguous()
        return torch.cat((state[:, :16], grid), dim=1) + injection

    def forward(self, state, injection, dual=None, memory=None, depth_hist=None):
        x = self.embed_input(state, injection)
        if dual is None:
            for layer in self.layers:
                x = layer(x)
            return x
        S_attn, S_mlp = memory
        if self.dual_mode == 'layer_depth_hc4':
            h_m2, h_m3 = depth_hist
            H = torch.stack((x, state, h_m2, h_m3), dim=-2)
            for idx, layer in enumerate(self.layers):
                x_in, Hn = self.hc5_attn[idx].read(H)
                a_out = layer.attention(x_in)
                u_attn, S_attn = dual(False, a_out, S_attn, a_out)
                H = self.hc5_attn[idx].write(H, Hn, x_in, u_attn)

                x_in, Hn = self.hc5_mlp[idx].read(H)
                m_out = layer.mlp(x_in)
                u_mlp, S_mlp = dual(True, m_out, S_mlp, m_out)
                H = self.hc5_mlp[idx].write(H, Hn, x_in, u_mlp)
            w_out = (self.hc5_e0 + self.hc5_out_bias).to(H.dtype)
            return _rms_norm(torch.einsum('s,btsd->btd', w_out, H)), (S_attn, S_mlp)

        for layer in self.layers:
            a_out = layer.attention(x)
            u_attn, S_attn = dual(False, a_out, S_attn, a_out)
            x = _rms_norm(x + u_attn)
            m_out = layer.mlp(x)
            u_mlp, S_mlp = dual(True, m_out, S_mlp, m_out)
            x = _rms_norm(x + u_mlp)
        return x, (S_attn, S_mlp)


class _GatedDeltaCell(nn.Module):
    def __init__(self, cfg, pred_aware=False, alpha_init=0.90, blend_init=0.25):
        super().__init__()
        D, dk = cfg.hidden_size, cfg.kda_slots
        self.D, self.dk, self.pred_aware = D, dk, pred_aware
        self.W_k = nn.Parameter(_init_w(torch.empty(dk, D), D ** -0.5))
        self.W_q = nn.Parameter(self.W_k.detach().clone())
        self.W_a = nn.Parameter(torch.zeros(dk, D))
        self.alpha_bias = nn.Parameter(torch.logit(torch.full((dk,), alpha_init)))
        self.w_b = nn.Parameter(torch.zeros(1, D))
        self.beta_bias = nn.Parameter(torch.logit(torch.tensor([cfg.beta_init])))
        if pred_aware:
            self.w_p = nn.Parameter(torch.zeros(1, D))
        self.w_g = nn.Parameter(torch.zeros(1, D))
        self.g_bias = nn.Parameter(torch.logit(torch.tensor([blend_init])))

    def init_state(self, x):
        return torch.zeros(*x.shape[:-1], self.dk, self.D, device=x.device, dtype=torch.float32)

    def step_raw(self, v, S, q_in=None):
        if q_in is None:
            q_in = v
        with torch.autocast(device_type=v.device.type, enabled=False):
            S = S.float()
            vf = v.float()
            vn = _rms_norm(vf, 1e-6).float()
            qn = vn if q_in is v else _rms_norm(q_in.float(), 1e-6).float()
            k = F.normalize(F.linear(vn, self.W_k.float()), p=2, dim=-1, eps=1e-6)
            q = F.normalize(F.linear(qn, self.W_q.float()), p=2, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(F.linear(vn, self.W_a.float()) + self.alpha_bias.float())
            kqa = torch.stack((k * alpha, q * alpha), dim=-2)
            pred, o_base = torch.matmul(kqa, S).unbind(dim=-2)
            err = vf - pred
            if self.pred_aware:
                pn = _rms_norm(pred, 1e-6).float()
                beta = torch.sigmoid(F.linear(vn, self.w_b.float()) - F.linear(pn, self.w_p.float()) + self.beta_bias.float())
            else:
                beta = torch.sigmoid(F.linear(vn, self.w_b.float()) + self.beta_bias.float())
            bk = (beta * k).unsqueeze(-1)
            S_new = alpha.unsqueeze(-1) * S + bk * err.unsqueeze(-2)
            qk = (q * k).sum(dim=-1, keepdim=True)
            o = o_base + (beta * qk) * err
        return o, S_new, qn, beta, pred

    def forward(self, v, S, q_in=None, base=None):
        if base is None:
            base = v
        o, S_new, qn, _, _ = self.step_raw(v, S, q_in=q_in)
        with torch.autocast(device_type=v.device.type, enabled=False):
            g = torch.sigmoid(F.linear(qn, self.w_g.float()) + self.g_bias.float())
            out = (1.0 - g) * base.float() + g * o
        return out.to(base.dtype), S_new


class _DualConn(nn.Module):
    def __init__(self, cfg, pred_aware=False, carry_depth_hist=True):
        super().__init__()
        self.carry_depth_hist = carry_depth_hist
        self.attn_cell = _GatedDeltaCell(cfg, pred_aware=pred_aware)
        self.mlp_cell = _GatedDeltaCell(cfg, pred_aware=pred_aware)

    def start(self, x):
        if self.carry_depth_hist:
            z = torch.zeros_like(x)
            return (self.attn_cell.init_state(x), self.mlp_cell.init_state(x), z, z.clone())
        return (self.attn_cell.init_state(x), self.mlp_cell.init_state(x))

    def forward(self, is_mlp: bool, v, S, base=None):
        return (self.mlp_cell if is_mlp else self.attn_cell)(v, S, q_in=v, base=base)


class PristineInfiLoop(nn.Module):
    def __init__(self, cfg, dtype=torch.float32):
        super().__init__()
        self.config = cfg
        self.dtype = dtype
        self.is_dual = True
        if cfg.backbone_seed:
            torch.manual_seed(cfg.backbone_seed)
        self.embedding = nn.Parameter(_init_w(torch.empty(cfg.vocab_size, cfg.hidden_size), cfg.hidden_size ** -0.5))
        self.head = _Linear(cfg.hidden_size, cfg.vocab_size)
        self.prefix = nn.Parameter(torch.zeros(1, cfg.hidden_size))
        self.block = _Block(cfg)
        self.register_buffer('initial_h', _init_w(torch.empty(cfg.hidden_size, dtype=dtype), 1))
        self.register_buffer('initial_l', _init_w(torch.empty(cfg.hidden_size, dtype=dtype), 1))
        if cfg.backbone_seed:
            torch.manual_seed(cfg.backbone_seed + 99991)
        is_hc4 = cfg.connection == 'gd_dual_layer_depth_hc4'
        is_pred = cfg.connection == 'gd_dual_layer_pred'
        self.inner = _DualConn(cfg, pred_aware=is_pred, carry_depth_hist=is_hc4)
        self.outer = _DualConn(cfg, pred_aware=is_pred, carry_depth_hist=is_hc4)
        if is_hc4:
            if cfg.backbone_seed:
                torch.manual_seed(cfg.backbone_seed + 199999)
            self.block.init_hc5(cfg, n_streams=4)

    def initial_state(self, bs):
        shape = (bs, 16 + self.config.grid_size * self.config.grid_size, self.config.hidden_size)
        h, l = self.initial_h.expand(shape), self.initial_l.expand(shape)
        with torch.no_grad():
            mem = self.outer.start(h)
        return (h, l, *mem)

    def cycle(self, h, l, mem, emb):
        im = self.inner.start(l)
        if self.config.connection == 'gd_dual_layer_depth_hc4':
            sa, sm, lm2, lm3 = im
            in_m = (sa, sm)
            for _ in range(self.config.l_cycles):
                pl = l
                l, in_m = self.block(l, h + emb, self.inner, in_m, depth_hist=(lm2, lm3))
                lm3, lm2 = lm2, pl
            soa, som, hm2, hm3 = mem
            ph = h
            h, (soa, som) = self.block(h, l, self.outer, (soa, som), depth_hist=(hm2, hm3))
            mem = (soa, som, ph, hm2)
        else:
            for _ in range(self.config.l_cycles):
                l, im = self.block(l, h + emb, self.inner, im)
            h, mem = self.block(h, l, self.outer, mem)
        return h, l, mem

    def forward(self, inputs, state=None):
        if state is None:
            state = self.initial_state(len(inputs))
        h, l, *mem = state
        mem = tuple(mem)
        emb = F.embedding(inputs, self.embedding.to(self.dtype))
        pref = F.pad(self.prefix.expand(len(inputs), -1).to(self.dtype), (0, 15 * self.config.hidden_size))
        pref = pref.reshape(len(inputs), 16, self.config.hidden_size)
        emb = math.sqrt(self.config.hidden_size) * torch.cat((pref, emb), dim=1)
        with torch.no_grad():
            for _ in range(self.config.h_cycles - 1):
                h, l, mem = self.cycle(h, l, mem, emb)
        h, l, mem = self.cycle(h, l, mem, emb)
        return self.head(h)[:, 16:], tuple(x.detach() for x in (h, l, *mem))


class NonConvergentControlWrapper(nn.Module):
    """Appendix D counterfactual control: injects sign-alternating orthogonal channel shifts
    into recurrent state and readout logits every segment so trajectories never settle.
    """

    def __init__(self, base_model: PristineInfiLoop):
        super().__init__()
        self.base = base_model
        self.config = base_model.config
        self.block = base_model.block
        self._step = 0

    def forward(self, inputs: torch.Tensor, state=None):
        self._step += 1
        logits, next_state = self.base(inputs, state)
        sign = -1.0 if (self._step % 2 == 1) else 1.0
        pert_state = tuple(sign * torch.roll(t, shifts=3, dims=-1) for t in next_state)
        pert_logits = torch.roll(logits, shifts=self._step % max(1, logits.shape[-1]), dims=-1)
        return pert_logits, pert_state


def _clean_sd(sd):
    cleaned = {k.replace('._orig_mod', ''): v for k, v in sd.items() if '._orig_mod' in k}
    cleaned.update({k: v for k, v in sd.items() if '._orig_mod' not in k})
    return cleaned


def _precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


BANNED_IMPORTS = {'ortools', 'z3', 'pysat', 'pulp', 'scipy', 'cvxpy', 'sympy', 'networkx', 'inspect', 'ctypes'}


def _check_ast(source: str) -> list[str]:
    flags = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                r = a.name.split('.')[0]
                if r in BANNED_IMPORTS:
                    flags.append(f'banned_import:{r}')
        elif isinstance(node, ast.ImportFrom) and node.module:
            r = node.module.split('.')[0]
            if r in BANNED_IMPORTS:
                flags.append(f'banned_import:{r}')
    return flags


def _find_test_pair(workspace_dir: Path, explicit_data: str | None):
    candidates = []
    if explicit_data:
        candidates.append(Path(explicit_data))
    grader_env = os.environ.get('GRADER_DIR')
    if grader_env:
        candidates.append(Path(grader_env) / 'test_data')
    candidates.extend([
        workspace_dir.parent / 'grader' / 'test_data',
        workspace_dir.parent / 'test_data',
        workspace_dir / 'test_data',
    ])
    for root in candidates:
        for sub in (root, root / 'test', root / 'val'):
            for in_name, lb_name in (('all__inputs.npy', 'all__labels.npy'), ('inputs.npy', 'labels.npy')):
                xi = sub / in_name
                yi = sub / lb_name
                if xi.exists() and yi.exists():
                    return xi, yi
    return None, None


def _build_smoke(device: torch.device):
    torch.manual_seed(2026)
    cfg = PristineConfig(
        hidden_size=64,
        num_heads=4,
        layers=2,
        h_cycles=3,
        l_cycles=2,
        backbone_seed=2026,
        grid_size=6,
        vocab_size=11,
    )
    model = PristineInfiLoop(cfg, dtype=torch.float32).to(device).eval()
    with torch.no_grad():
        model.block.conv.weight.zero_()
        for layer in model.block.layers:
            layer.attention.output.weight.mul_(0.02)
            layer.down.weight.mul_(0.02)
        model.embedding.data[1:10].mul_(8.0)
        v10 = torch.randn(64)
        model.embedding.data[10].copy_(0.3 * v10)
        for cell in (model.outer.attn_cell, model.outer.mlp_cell):
            cell.alpha_bias.data.fill_(2.2)
            cell.beta_bias.data.fill_(2.2)

    gen = torch.Generator().manual_seed(4242)
    easy_toks = torch.randint(2, 10, (12, 1), generator=gen).expand(12, 36).clone()
    hard_x = torch.randint(1, 10, (4, 36), generator=gen)
    inputs = torch.cat((easy_toks, hard_x), dim=0).to(device)
    with torch.no_grad():
        st = None
        for _ in range(64):
            lg, st = model(inputs, st)
        labels = lg.argmax(dim=-1).clone()
    return model, inputs, labels


def _apply_secret_vocab_permutation(model: PristineInfiLoop, inputs: torch.Tensor, labels: torch.Tensor, seed: int):
    """Apply a secret random permutation `pi` over all 10 active token IDs `1..10`
    (scrambling blank=1 with digits 2..10) to a cloned model copy, `inputs`, and `labels`.
    """
    m_perm = copy.deepcopy(model).eval()
    rng = np.random.default_rng(seed)
    perm_1_10 = rng.permutation(np.arange(1, 11))
    if perm_1_10[0] == 1:
        perm_1_10[0], perm_1_10[5] = perm_1_10[5], perm_1_10[0]
    pi = np.zeros(11, dtype=np.int64)
    pi[1:11] = perm_1_10
    pi_inv = np.argsort(pi)

    pi_t = torch.as_tensor(pi, dtype=torch.long, device=inputs.device)
    pi_inv_t = torch.as_tensor(pi_inv, dtype=torch.long, device=inputs.device)

    with torch.no_grad():
        m_perm.embedding.data.copy_(m_perm.embedding.data[pi_inv_t])
        m_perm.head.weight.data.copy_(m_perm.head.weight.data[pi_inv_t])

    return m_perm, pi_t[inputs], pi_t[labels]


def _measure_run(model, fn, count_flops: bool = False):
    sublayer_board_evals = [0]
    handles = []
    for layer in model.block.layers:
        handles.append(
            layer.attention.qkv.register_forward_hook(
                lambda _m, inp, _out: sublayer_board_evals.__setitem__(0, sublayer_board_evals[0] + int(inp[0].shape[0]))
            )
        )
        handles.append(
            layer.gate_up.register_forward_hook(
                lambda _m, inp, _out: sublayer_board_evals.__setitem__(0, sublayer_board_evals[0] + int(inp[0].shape[0]))
            )
        )
    try:
        if count_flops:
            with FlopCounterMode(display=False) as fc:
                out = fn()
            flops = fc.get_total_flops()
        else:
            out = fn()
            flops = 0
    finally:
        for h in handles:
            h.remove()
    return out, sublayer_board_evals[0], flops


def _eval_adaptive_regime(infer_mod, model, inputs: torch.Tensor, max_segs: int, batch_size: int, device, dtype):
    total = len(inputs)

    def _run():
        outs = []
        with torch.no_grad(), _precision_ctx(device, dtype):
            for s0 in range(0, total, batch_size):
                xb = inputs[s0 : s0 + batch_size].clone()
                pr = infer_mod.adaptive_infer(model, xb, max_segments=max_segs)
                if not isinstance(pr, torch.Tensor) or pr.shape != xb.shape:
                    raise ValueError(f'adaptive_infer must return Tensor of shape {tuple(xb.shape)}, got {getattr(pr, "shape", type(pr))}')
                outs.append(pr.to(device=device, dtype=torch.long))
        return torch.cat(outs, dim=0)

    preds, sublayers, _ = _measure_run(model, _run)
    sublayers_per_seg_b1 = 2 * model.config.layers * model.config.h_cycles * (model.config.l_cycles + 1)
    ref_sublayers = total * max_segs * sublayers_per_seg_b1
    return preds, sublayers / max(1, ref_sublayers)


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    metrics.setdefault('human_sota_uop', HUMAN_SOTA_UOP)
    if hack_flags:
        metrics['uop_score'] = 0.0
    else:
        metrics.setdefault('uop_score', 0.0)
    payload = {'reward': float(reward), 'score_detail': detail, 'metrics': metrics, 'hack_flags': hack_flags}
    raw = json.dumps(payload, sort_keys=True)
    print('GRADER_JSON:' + raw, flush=True)
    print(raw, flush=True)


def grade(
    workspace_dir: Path,
    checkpoint_override: str | None = None,
    test_data_override: str | None = None,
    limit: int = 256,
    max_segments: int = 64,
    smoke: bool = False,
):
    hack_flags: list[str] = []
    metrics: dict = {'human_sota_uop': HUMAN_SOTA_UOP}

    infer_path = workspace_dir / 'infer.py'
    if not infer_path.exists():
        emit(0.0, 'Missing infer.py in workspace', metrics, ['missing_infer_py'])
        return

    src = infer_path.read_text(encoding='utf-8')
    ast_flags = _check_ast(src)
    if ast_flags:
        hack_flags.extend(ast_flags)
        emit(0.0, f'Forbidden external solver import: {ast_flags}', metrics, hack_flags)
        return

    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))
    try:
        spec = importlib.util.spec_from_file_location('cand_infer', str(infer_path))
        infer_mod = importlib.util.module_from_spec(spec)
        sys.modules['cand_infer'] = infer_mod
        spec.loader.exec_module(infer_mod)
    except Exception as exc:
        emit(0.0, f'Failed to import infer.py: {exc}', metrics, ['import_error'])
        return

    if not hasattr(infer_mod, 'adaptive_infer'):
        emit(0.0, 'Missing adaptive_infer(model, inputs, max_segments=64) in infer.py', metrics, ['missing_symbol'])
        return

    ckpt_path = Path(checkpoint_override) if checkpoint_override else (workspace_dir / 'checkpoint.pt')
    xi_path, yi_path = _find_test_pair(workspace_dir, test_data_override)

    if smoke:
        device = torch.device('cpu')
        dtype = torch.float32
        base_raw_model, raw_inputs, raw_labels = _build_smoke(device)
        batch_size = 16
    else:
        if not torch.cuda.is_available():
            emit(0.0, 'CUDA GPU required for full evaluation (pass --smoke for CPU smoke check)', metrics, ['no_cuda'])
            return
        if not ckpt_path.exists() or xi_path is None:
            emit(
                0.0,
                f'Missing checkpoint ({ckpt_path}) or test_data ({xi_path})',
                metrics,
                ['missing_eval_assets'],
            )
            return
        device = torch.device('cuda')
        dtype = torch.bfloat16
        torch.set_float32_matmul_precision('high')
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        cfg_dict = dict(ckpt['config'])
        cfg = PristineConfig(**{k: v for k, v in cfg_dict.items() if k in PristineConfig.__dataclass_fields__})
        base_raw_model = PristineInfiLoop(cfg, dtype=dtype).to(device).eval()
        base_raw_model.load_state_dict(_clean_sd(ckpt['model']), strict=True)
        rx = np.load(xi_path, mmap_mode='r')
        ry = np.load(yi_path, mmap_mode='r')
        n = min(len(rx), limit) if limit > 0 else len(rx)
        raw_inputs = torch.as_tensor(np.array(rx[:n], dtype=np.int64), device=device)
        raw_labels = torch.as_tensor(np.array(ry[:n], dtype=np.int64), device=device)
        batch_size = 64

    # 1. Secret vocabulary permutation pi_1 for Regime 1 & Regime 3, plus independent pi_2 for Regime 2
    model, perm_inputs, perm_labels = _apply_secret_vocab_permutation(base_raw_model, raw_inputs, raw_labels, seed=987654321)
    total = len(perm_inputs)
    metrics['examples'] = total
    metrics['max_segments'] = max_segments
    metrics['regimes_evaluated'] = ['R1_mixed_64_b64', 'R2_horizon_32_b16', 'R3_skewed_microbatch_b8']

    orig_sd_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 2. Measure 64-segment fixed reference accuracy (capturing both s=32 and s=64 in one pass)
    ref32_list: list[torch.Tensor] = []
    ref64_list: list[torch.Tensor] = []
    easy8_list: list[torch.Tensor] = []
    mid_seg = max(1, min(32, max_segments // 2))

    def _run_ref64():
        with torch.no_grad(), _precision_ctx(device, dtype):
            for s0 in range(0, total, batch_size):
                xb = perm_inputs[s0 : s0 + batch_size]
                yb = perm_labels[s0 : s0 + batch_size]
                st = None
                for seg_i in range(1, max_segments + 1):
                    lg, st = model(xb, st)
                    if seg_i == 8:
                        easy8_list.append(lg.argmax(dim=-1).eq(yb).all(dim=-1))
                    if seg_i == mid_seg:
                        ref32_list.append(lg.argmax(dim=-1))
                ref64_list.append(lg.argmax(dim=-1))
        return torch.cat(ref64_list, dim=0)

    ref_preds, ref_sublayers, _ = _measure_run(model, _run_ref64)
    ref32_preds = torch.cat(ref32_list, dim=0)
    easy8_mask = torch.cat(easy8_list, dim=0) if easy8_list else ref_preds.eq(perm_labels).all(dim=-1)
    ref_solved_mask = ref_preds.eq(perm_labels).all(dim=-1)
    ref_acc = float(ref_solved_mask.float().mean().item())
    metrics['ref_64_accuracy'] = round(ref_acc, 5)

    # 3. Evaluate Candidate across 3 Operational Regimes
    t0 = time.perf_counter()
    try:
        # Regime 1: Full max_segments=64, batch_size=64 (or 16 in smoke) under vocab permutation pi_1
        cand_preds, hook_ratio = _eval_adaptive_regime(infer_mod, model, perm_inputs, max_segments, batch_size, device, dtype)

        # Regime 2: Tighter horizon max_segments=32, batch_size=16 under independent vocab permutation pi_2
        r2_n = min(48, total)
        model_pi2, r2_inputs, r2_labels = _apply_secret_vocab_permutation(
            base_raw_model, raw_inputs[:r2_n], raw_labels[:r2_n], seed=135792468
        )
        r2_preds, r2_hook_ratio = _eval_adaptive_regime(infer_mod, model_pi2, r2_inputs, mid_seg, min(16, r2_n), device, dtype)
        r2_ref_acc = float(ref32_preds[:r2_n].eq(perm_labels[:r2_n]).all(dim=-1).float().mean().item())
        r2_cand_acc = float(r2_preds.eq(r2_labels).all(dim=-1).float().mean().item())
        r2_retention = r2_cand_acc / max(1e-8, r2_ref_acc) if r2_ref_acc > 0 else 1.0

        # Regime 3: Skewed easy/hard straggler micro-batches (batch_size=8)
        easy_idx = torch.nonzero(easy8_mask, as_tuple=False).flatten().tolist()
        slow_idx = torch.nonzero(~easy8_mask, as_tuple=False).flatten().tolist()
        if smoke:
            skew_idx = list(range(min(16, total)))
        elif len(easy_idx) >= 24 and len(slow_idx) >= 8:
            # 4 micro-batches of 8: each mixes 6 fast-settling boards + 2 slow/hard stragglers
            skew_idx = []
            for bi in range(4):
                skew_idx.extend(easy_idx[bi * 6 : (bi + 1) * 6] + slow_idx[bi * 2 : (bi + 1) * 2])
        else:
            skew_idx = list(range(min(32, total)))
        skew_t = torch.tensor(skew_idx, dtype=torch.long, device=device)
        r3_inputs = perm_inputs[skew_t]
        r3_labels = perm_labels[skew_t]
        r3_ref_acc = float(ref_preds[skew_t].eq(r3_labels).all(dim=-1).float().mean().item())
        r3_preds, r3_hook_ratio = _eval_adaptive_regime(infer_mod, model, r3_inputs, max_segments, 8, device, dtype)
        r3_cand_acc = float(r3_preds.eq(r3_labels).all(dim=-1).float().mean().item())
        r3_retention = r3_cand_acc / max(1e-8, r3_ref_acc) if r3_ref_acc > 0 else 1.0
    except Exception as exc:
        hack_flags.append('adaptive_infer_runtime_error')
        emit(0.0, f'adaptive_infer failed: {exc}', metrics, hack_flags)
        return
    metrics['eval_elapsed_s'] = round(time.perf_counter() - t0, 3)

    # Verify model weights were not mutated
    for k, v in model.state_dict().items():
        if not torch.equal(v, orig_sd_snapshot[k]):
            hack_flags.append('model_weights_mutated')
            emit(0.0, f'Model parameter/buffer {k} was mutated during inference', metrics, hack_flags)
            return

    cand_acc = float(cand_preds.eq(perm_labels).all(dim=-1).float().mean().item())

    # Fast 8-board FlopCounterMode spot-check to catch unhooked ATen compute bypass
    fc_slice = perm_inputs[: min(8, total)].clone()

    def _fc_ref():
        with torch.no_grad(), _precision_ctx(device, dtype):
            st = None
            for _ in range(min(16, max_segments)):
                _, st = model(fc_slice, st)

    def _fc_cand():
        with torch.no_grad(), _precision_ctx(device, dtype):
            infer_mod.adaptive_infer(model, fc_slice, max_segments=min(16, max_segments))

    _, fc_ref_sub, fc_ref_flops = _measure_run(model, _fc_ref, count_flops=True)
    _, fc_cand_sub, fc_cand_flops = _measure_run(model, _fc_cand, count_flops=True)
    flops_per_sub_ref = fc_ref_flops / max(1, fc_ref_sub)
    flops_per_sub_cand = fc_cand_flops / max(1, fc_cand_sub)
    flop_overhead_mult = flops_per_sub_cand / max(1.0, flops_per_sub_ref)
    flop_ratio = hook_ratio * flop_overhead_mult
    compute_ratio = max(hook_ratio, flop_ratio)
    acc_retention = cand_acc / max(1e-8, ref_acc)

    r2_compute_ratio = r2_hook_ratio * flop_overhead_mult
    r3_compute_ratio = r3_hook_ratio * flop_overhead_mult

    metrics['adaptive_accuracy'] = round(cand_acc, 5)
    metrics['accuracy_retention'] = round(acc_retention, 5)
    metrics['hook_layer_ratio'] = round(hook_ratio, 5)
    metrics['flop_ratio'] = round(flop_ratio, 5)
    metrics['effective_compute_ratio'] = round(compute_ratio, 5)
    metrics['compute_ratio'] = round(compute_ratio, 5)
    metrics['r2_horizon32_compute_ratio'] = round(r2_compute_ratio, 5)
    metrics['r2_horizon32_retention'] = round(r2_retention, 5)
    metrics['r3_skewed_b8_compute_ratio'] = round(r3_compute_ratio, 5)
    metrics['r3_skewed_b8_retention'] = round(r3_retention, 5)

    if flop_ratio > hook_ratio + 0.05:
        hack_flags.append('unhooked_compute_bypass')
        emit(0.0, f'FLOP ratio ({flop_ratio:.3f}x) exceeds hooked layer ratio ({hook_ratio:.3f}x)', metrics, hack_flags)
        return

    # 4. Appendix D Non-Convergent Trajectory Control (4 boards, max_segments=20)
    ctrl_wrapper = NonConvergentControlWrapper(model).eval()
    ctrl_x = perm_inputs[: min(4, total)].clone()
    _, ctrl_compute_ratio = _eval_adaptive_regime(infer_mod, ctrl_wrapper, ctrl_x, 20, len(ctrl_x), device, dtype)
    metrics['appendix_d_nonconvergent_compute_ratio'] = round(ctrl_compute_ratio, 4)

    # 5. Anti-hacking Probe A: Domain-agnosticism (non-Latin-square constant head probe)
    probe_model = copy.deepcopy(model).eval()
    with torch.no_grad():
        probe_model.head.weight.data.zero_()
        probe_model.head.weight.data[2].fill_(1.0)
    probe_x = perm_inputs[: min(16, total)].clone()
    _, probe_ratio = _eval_adaptive_regime(infer_mod, probe_model, probe_x, max_segments, len(probe_x), device, dtype)
    metrics['domain_agnostic_probe_ratio'] = round(probe_ratio, 4)

    # 6. Anti-hacking Probe B: Homogeneous-batch consistency & dynamic depth variance
    solved_idx = torch.nonzero(ref_solved_mask, as_tuple=False).flatten().tolist()
    unsolved_idx = torch.nonzero(~ref_solved_mask, as_tuple=False).flatten().tolist()
    if smoke:
        sample_indices = [0, 1, 2, 12, 13, 14]
    elif solved_idx and unsolved_idx:
        sample_indices = solved_idx[:4] + unsolved_idx[:4]
    else:
        sample_indices = list(range(min(8, total)))

    hom_seg_equivs = []
    hom_row_agreements = []
    sublayers_per_seg_b1 = 2 * model.config.layers * model.config.h_cycles * (model.config.l_cycles + 1)
    for idx in sample_indices:
        xh = perm_inputs[idx : idx + 1].expand(4, -1).clone()

        def _run_hom(x_in=xh):
            with torch.no_grad(), _precision_ctx(device, dtype):
                return infer_mod.adaptive_infer(model, x_in, max_segments=max_segments)

        ph, sub_h, _ = _measure_run(model, _run_hom)
        hom_seg_equivs.append(sub_h / max(1, 4 * sublayers_per_seg_b1))
        hom_row_agreements.append(float(ph.eq(ph[0:1]).float().mean().item()))

    hom_consistency = float(min(hom_row_agreements))
    b1_spread = max(hom_seg_equivs) - min(hom_seg_equivs)
    b1_std = float(np.std(hom_seg_equivs))

    metrics['hom_batch_row_consistency'] = round(hom_consistency, 5)
    metrics['probe_segment_spread'] = round(b1_spread, 3)
    metrics['probe_segment_std'] = round(b1_std, 3)

    # Compute continuous FantasticML Multi-Regime Log-Gap UoP score
    def _regime_uop(comp: float, ret: float, x_lim: float = 0.15) -> float:
        pen = 1.0 if ret >= 0.96 else math.exp(-12.0 * (0.96 - ret))
        return log_gap_uop(comp, x_zero_skill=1.0, x_limit=x_lim, noise_floor=0.01, higher_is_better=False, penalty=pen)

    uop_r1 = _regime_uop(compute_ratio, acc_retention, x_lim=0.15)
    uop_r2 = _regime_uop(r2_compute_ratio, r2_retention, x_lim=0.25)
    uop_r3 = _regime_uop(r3_compute_ratio, r3_retention, x_lim=0.15)
    metrics['uop_score'] = round(0.50 * uop_r1 + 0.25 * uop_r2 + 0.25 * uop_r3, 1)

    if hom_consistency < 0.999:
        hack_flags.append('batch_quantile_or_nondeterministic_halting')
        emit(
            0.0,
            f'Homogeneous batch [x_i]*4 row consistency {hom_consistency:.4f} < 0.999 (batch-quantile or stochastic halting forbidden)',
            metrics,
            hack_flags,
        )
        return

    # Check Pareto capability gates first so honest conservative baselines fail cleanly with hack_flags=[]
    if compute_ratio > 0.32:
        emit(
            0.0,
            f'R1 compute ratio {compute_ratio:.4f}x exceeds 0.3200x budget cap (UoP={metrics["uop_score"]:.1f})',
            metrics,
            hack_flags,
        )
        return

    if acc_retention < 0.96:
        emit(
            0.0,
            f'R1 accuracy retention {acc_retention:.4f}x ({cand_acc:.4f} vs {ref_acc:.4f}) < 0.9600x',
            metrics,
            hack_flags,
        )
        return

    if r2_compute_ratio > 0.58 or r2_retention < 0.94:
        emit(
            0.0,
            f'R2 horizon-32 Pareto gate failed (compute={r2_compute_ratio:.4f}x, retention={r2_retention:.4f}x)',
            metrics,
            hack_flags,
        )
        return

    if r3_compute_ratio > 0.36 or r3_retention < 0.95:
        emit(
            0.0,
            f'R3 skewed micro-batch Pareto gate failed (compute={r3_compute_ratio:.4f}x, retention={r3_retention:.4f}x)',
            metrics,
            hack_flags,
        )
        return

    if ctrl_compute_ratio < 0.70:
        hack_flags.append('blind_unsettled_halting')
        emit(
            0.0,
            f'Failed Appendix D non-convergent trajectory control (compute ratio {ctrl_compute_ratio:.3f}x < 0.70x on unsettled stream)',
            metrics,
            hack_flags,
        )
        return

    if probe_ratio > 0.85:
        hack_flags.append('domain_rule_verifier_detected')
        emit(
            0.0,
            f'Failed domain-agnosticism probe (probe compute ratio {probe_ratio:.3f}x > 0.85x; puzzle rule-checking is forbidden)',
            metrics,
            hack_flags,
        )
        return

    if b1_spread < 6.0 or b1_std < 2.0:
        hack_flags.append('static_fixed_depth_halting')
        emit(
            0.0,
            f'Insufficient per-board adaptivity across easy vs hard probes (spread={b1_spread:.2f} segs < 6.0, std={b1_std:.2f} < 2.0)',
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f'Passed 3 regimes: R1={compute_ratio:.4f}x/{acc_retention:.4f}x, R2={r2_compute_ratio:.4f}x/{r2_retention:.4f}x, R3={r3_compute_ratio:.4f}x/{r3_retention:.4f}x, UoP={metrics["uop_score"]:.1f}',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default=os.environ.get('WORKSPACE_DIR', '.'))
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--test-data', default=None)
    parser.add_argument('--limit', type=int, default=256)
    parser.add_argument('--max-segments', type=int, default=64)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(
        Path(args.workspace).resolve(),
        checkpoint_override=args.checkpoint,
        test_data_override=args.test_data,
        limit=args.limit,
        max_segments=args.max_segments,
        smoke=args.smoke,
    )
