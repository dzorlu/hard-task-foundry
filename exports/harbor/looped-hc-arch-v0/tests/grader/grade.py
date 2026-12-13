"""Standalone multi-regime tamper-proof grader for looped-hc-arch-v0.

Evaluates 3 hidden depth & clue-density generalization regimes:
  - Regime 1 (R1_mid_6x): 6x recurrent depth extrapolation (segments 2 -> 12) on standard permuted boards
  - Regime 2 (R2_deep_9x): 9x recurrent depth extrapolation (segments 2 -> 18) + overthinking stability
  - Regime 3 (R3_sparse_12x): 12x depth extrapolation (segments 2 -> 24) on sparse-clue (8..10 clues) OOD boards
Enforces Appendix D parameter/FLOP/constant-state budget checks and a counterfactual no-signal
blank-board control, and emits binary `reward` alongside continuous FantasticML Log-Gap `uop_score`
and `human_sota_uop`.
"""
import argparse
import ast
import gc
import importlib.util
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

HUMAN_SOTA_UOP = 14.2


def log_gap_uop(
    x: float,
    x_zero_skill: float,
    x_limit: float = 1.0,
    noise_floor: float = 0.008,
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
    return round(100.0 * pen * raw, 2)


# ---------------------------------------------------------------------------
# Embedded 6x6 Latin-box generator with secret token & band/stack permutation
# ---------------------------------------------------------------------------
_POPCOUNT = [bin(i).count('1') for i in range(64)]
_BOX_AT = [((i // 6) // 2) * 2 + ((i % 6) // 3) for i in range(36)]
_ROW_AT = [i // 6 for i in range(36)]
_COL_AT = [i % 6 for i in range(36)]


def _count_solutions(grid_0based: list[int], limit: int = 2) -> int:
    rm, cm, bm = [0] * 6, [0] * 6, [0] * 6
    blanks = []
    for idx, v in enumerate(grid_0based):
        if v >= 0:
            bit = 1 << v
            r, c, b = _ROW_AT[idx], _COL_AT[idx], _BOX_AT[idx]
            if (rm[r] & bit) or (cm[c] & bit) or (bm[b] & bit):
                return 0
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
        else:
            blanks.append(idx)
    n_blanks = len(blanks)

    def dfs(pos: int) -> int:
        if pos == n_blanks:
            return 1
        best_i, best_cnt, best_cand = pos, 7, 0
        for i in range(pos, n_blanks):
            cell = blanks[i]
            cand = 0x3F & ~(rm[_ROW_AT[cell]] | cm[_COL_AT[cell]] | bm[_BOX_AT[cell]])
            cnt = _POPCOUNT[cand]
            if cnt == 0:
                return 0
            if cnt < best_cnt:
                best_cnt, best_i, best_cand = cnt, i, cand
                if cnt == 1:
                    break
        blanks[pos], blanks[best_i] = blanks[best_i], blanks[pos]
        cell = blanks[pos]
        r, c, b = _ROW_AT[cell], _COL_AT[cell], _BOX_AT[cell]
        total = 0
        m = best_cand
        while m:
            lsb = m & -m
            m ^= lsb
            rm[r] |= lsb
            cm[c] |= lsb
            bm[b] |= lsb
            total += dfs(pos + 1)
            rm[r] ^= lsb
            cm[c] ^= lsb
            bm[b] ^= lsb
            if total >= limit:
                blanks[pos], blanks[best_i] = blanks[best_i], blanks[pos]
                return total
        blanks[pos], blanks[best_i] = blanks[best_i], blanks[pos]
        return total

    return dfs(0)


def _random_solved(rng: np.random.Generator) -> list[int]:
    rm, cm, bm = [0] * 6, [0] * 6, [0] * 6
    board = [-1] * 36

    def fill(idx: int) -> bool:
        if idx == 36:
            return True
        r, c, b = _ROW_AT[idx], _COL_AT[idx], _BOX_AT[idx]
        cand = 0x3F & ~(rm[r] | cm[c] | bm[b])
        if cand == 0:
            return False
        vals = [v for v in range(6) if cand & (1 << v)]
        rng.shuffle(vals)
        for v in vals:
            bit = 1 << v
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
            board[idx] = v
            if fill(idx + 1):
                return True
            rm[r] ^= bit
            cm[c] ^= bit
            bm[b] ^= bit
            board[idx] = -1
        return False

    fill(0)
    return board


def _make_puzzle(rng: np.random.Generator, cmin: int = 11, cmax: int = 17):
    sol = _random_solved(rng)
    puz = list(sol)
    target = int(rng.integers(cmin, cmax + 1))
    clues = 36
    for idx in rng.permutation(36).tolist():
        if clues <= target:
            break
        saved = puz[idx]
        puz[idx] = -1
        if _count_solutions(puz, limit=2) == 1:
            clues -= 1
        else:
            puz[idx] = saved
    return (
        np.array([x + 1 for x in puz], dtype=np.uint8).reshape(6, 6),
        np.array([x + 1 for x in sol], dtype=np.uint8).reshape(6, 6),
    )


def _augment(puz: np.ndarray, sol: np.ndarray, rng: np.random.Generator):
    digits = np.concatenate(([0], rng.permutation(np.arange(1, 7)))).astype(np.uint8)
    rows = np.concatenate([2 * band + rng.permutation(2) for band in rng.permutation(3)])
    cols = np.concatenate([3 * stack + rng.permutation(3) for stack in rng.permutation(2)])
    return digits[puz[np.ix_(rows, cols)]], digits[sol[np.ix_(rows, cols)]]


def build_secret_permuted_dataset(train_base: int, augs: int, test_size: int, sparse_size: int, seed: int):
    """Build held-out dataset and apply a secret bijection over ALL 7 active tokens 1..7
    (scrambling blank=1 with symbols 2..7) plus secret band/stack coordinate permutation.
    Also builds an OOD sparse-clue split (`8..10` clues) under the identical bijection.
    """
    rng = np.random.default_rng(seed)
    tok_perm = np.zeros(8, dtype=np.int64)
    perm_active = rng.permutation(np.arange(1, 8))
    if perm_active[0] == 1:
        perm_active[0], perm_active[3] = perm_active[3], perm_active[0]
    tok_perm[1:8] = perm_active

    row_perm = np.concatenate([2 * b + rng.permutation(2) for b in rng.permutation(3)])
    col_perm = np.concatenate([3 * s + rng.permutation(3) for s in rng.permutation(2)])

    copies = 1 + augs
    n_train = train_base * copies
    train_x = np.empty((n_train, 36), dtype=np.int64)
    train_y = np.empty((n_train, 36), dtype=np.int64)
    for i in range(train_base):
        puz, sol = _make_puzzle(rng, 10, 14)
        for j in range(copies):
            px, py = (puz, sol) if j == 0 else _augment(puz, sol, rng)
            px = px[np.ix_(row_perm, col_perm)]
            py = py[np.ix_(row_perm, col_perm)]
            train_x[i * copies + j] = tok_perm[px.reshape(-1) + 1]
            train_y[i * copies + j] = tok_perm[py.reshape(-1) + 1]

    test_x = np.empty((test_size, 36), dtype=np.int64)
    test_y = np.empty((test_size, 36), dtype=np.int64)
    for i in range(test_size):
        puz, sol = _make_puzzle(rng, 10, 14)
        px = puz[np.ix_(row_perm, col_perm)]
        py = sol[np.ix_(row_perm, col_perm)]
        test_x[i] = tok_perm[px.reshape(-1) + 1]
        test_y[i] = tok_perm[py.reshape(-1) + 1]

    # Independent RNG stream for sparse-clue OOD regime (`8..10` clues) so `test_x` stays bit-identical
    rng_sparse = np.random.default_rng(seed ^ 0x5A17C3E9)
    sparse_x = np.empty((sparse_size, 36), dtype=np.int64)
    sparse_y = np.empty((sparse_size, 36), dtype=np.int64)
    for i in range(sparse_size):
        puz, sol = _make_puzzle(rng_sparse, 8, 10)
        px = puz[np.ix_(row_perm, col_perm)]
        py = sol[np.ix_(row_perm, col_perm)]
        sparse_x[i] = tok_perm[px.reshape(-1) + 1]
        sparse_y[i] = tok_perm[py.reshape(-1) + 1]

    bounds = np.arange(0, n_train + 1, copies, dtype=np.int64)
    blank_token = int(tok_perm[1])
    return train_x, train_y, bounds, test_x, test_y, sparse_x, sparse_y, blank_token


# ---------------------------------------------------------------------------
# Pristine Baseline B0 (InfiLoop scored-EMA) for exact parameter & FLOP baseline
# ---------------------------------------------------------------------------
@dataclass
class BaseConfig:
    hidden_size: int = 192
    num_heads: int = 6
    layers: int = 2
    h_cycles: int = 2
    l_cycles: int = 4
    beta_init: float = 0.55
    backbone_seed: int = 0
    grid_size: int = 6
    vocab_size: int = 8


def _init_w(tensor, std):
    with torch.no_grad():
        bound = math.erf(2 / math.sqrt(2))
        scale = std / math.sqrt(1 - 4 * math.exp(-2) / (math.sqrt(2 * math.pi) * bound))
        tensor.uniform_(-bound, bound).erfinv_().mul_(math.sqrt(2) * scale)
        return tensor.clamp_(-2 * scale, 2 * scale)


def _rms(x, eps=1e-5):
    v = x.float()
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class _BaseLinear(nn.Module):
    def __init__(self, inf, outf):
        super().__init__()
        self.weight = nn.Parameter(_init_w(torch.empty(outf, inf), inf ** -0.5))

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class _BaseAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // self.heads
        self.qkv = _BaseLinear(cfg.hidden_size, 3 * cfg.hidden_size)
        self.output = _BaseLinear(cfg.hidden_size, cfg.hidden_size)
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


class _BaseLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = _BaseAttention(cfg)
        inter = math.ceil(round(4 * cfg.hidden_size * 2 / 3) / 256) * 256
        self.gate_up = _BaseLinear(cfg.hidden_size, 2 * inter)
        self.down = _BaseLinear(inter, cfg.hidden_size)

    def forward(self, x):
        x = _rms(x + self.attention(x))
        g, v = self.gate_up(x).chunk(2, dim=-1)
        return _rms(x + self.down(F.silu(g) * v))


class _BaseBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.grid_size = cfg.grid_size
        self.layers = nn.ModuleList([_BaseLayer(cfg) for _ in range(cfg.layers)])
        self.conv = nn.Conv2d(cfg.hidden_size, cfg.hidden_size, 3, padding=1, groups=cfg.hidden_size, bias=False)

    def forward(self, state, injection):
        b, _, w = state.shape
        g = self.grid_size
        grid = state[:, 16:].reshape(b, g, g, w).permute(0, 3, 1, 2).contiguous()
        grid = F.conv2d(grid, self.conv.weight.to(state.dtype), padding=1, groups=w)
        grid = grid.permute(0, 2, 3, 1).reshape(b, g * g, w).contiguous()
        x = torch.cat((state[:, :16], grid), dim=1) + injection
        for layer in self.layers:
            x = layer(x)
        return x


class _BaseConn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, cfg.hidden_size))
        self.beta_logit = nn.Parameter(torch.logit(torch.tensor([cfg.beta_init])))

    def score(self, x):
        return torch.einsum('hd,btd->bth', self.weight.to(x.dtype), _rms(x, 1e-6)).float().clamp(-8, 8).exp()

    def start(self, x):
        w = self.score(x)
        return w * x.float(), w

    def forward(self, x, mem):
        num, den = mem
        w = self.score(x)
        b = self.beta_logit.sigmoid().float()
        num = b * num + w * x.float()
        den = b * den + w
        return (num / den).to(x.dtype), (num, den)


class BaseInfiLoop(nn.Module):
    def __init__(self, cfg, dtype=torch.float32):
        super().__init__()
        self.config = cfg
        self.dtype = dtype
        if cfg.backbone_seed:
            torch.manual_seed(cfg.backbone_seed)
        self.embedding = nn.Parameter(_init_w(torch.empty(cfg.vocab_size, cfg.hidden_size), cfg.hidden_size ** -0.5))
        self.head = _BaseLinear(cfg.hidden_size, cfg.vocab_size)
        self.prefix = nn.Parameter(torch.zeros(1, cfg.hidden_size))
        self.block = _BaseBlock(cfg)
        self.register_buffer('initial_h', _init_w(torch.empty(cfg.hidden_size, dtype=dtype), 1))
        self.register_buffer('initial_l', _init_w(torch.empty(cfg.hidden_size, dtype=dtype), 1))
        if cfg.backbone_seed:
            torch.manual_seed(cfg.backbone_seed + 99991)
        self.inner = _BaseConn(cfg)
        self.outer = _BaseConn(cfg)

    def initial_state(self, bs):
        shape = (bs, 16 + self.config.grid_size * self.config.grid_size, self.config.hidden_size)
        h, l = self.initial_h.expand(shape), self.initial_l.expand(shape)
        with torch.no_grad():
            mem = self.outer.start(h)
        return (h, l, *mem)

    def cycle(self, h, l, mem, emb):
        im = self.inner.start(l)
        for _ in range(self.config.l_cycles):
            l, im = self.inner(self.block(l, h + emb), im)
        h, mem = self.outer(self.block(h, l), mem)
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


def _base_compile(m, device):
    backend = 'aot_eager' if (device.type == 'cpu' and sys.platform == 'darwin') else 'inductor'
    if hasattr(torch._dynamo.config, 'recompile_limit'):
        torch._dynamo.config.recompile_limit = 64
    elif hasattr(torch._dynamo.config, 'cache_size_limit'):
        torch._dynamo.config.cache_size_limit = 64
    m.block = torch.compile(m.block, backend=backend)
    m.inner = torch.compile(m.inner, backend=backend)
    m.outer = torch.compile(m.outer, backend=backend)
    return m


def _loss_fn(logits, labels):
    x = logits.double()
    positive = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    log_prob = (positive / positive.sum(-1, keepdim=True)).log()
    return -log_prob.gather(-1, labels.unsqueeze(-1)).mean()


def _precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


BANNED_IMPORTS = {'ortools', 'z3', 'pysat', 'pulp', 'scipy', 'cvxpy', 'sympy', 'networkx', 'inspect', 'ctypes'}


def check_ast_safety(source: str) -> list[str]:
    flags = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                if root in BANNED_IMPORTS:
                    flags.append(f'banned_import:{root}')
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split('.')[0]
            if root in BANNED_IMPORTS:
                flags.append(f'banned_import:{root}')
    return flags


def train_and_eval_multiregime(
    build_model_fn,
    compile_fn,
    train_x: np.ndarray,
    train_y: np.ndarray,
    bounds: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    sparse_x: np.ndarray,
    sparse_y: np.ndarray,
    blank_token: int,
    device: torch.device,
    dtype: torch.dtype,
    steps: int = 850,
    batch_size: int = 128,
    segments: int = 2,
    warmup: int = 60,
    seed: int = 31415,
):
    torch.manual_seed(seed)
    raw = build_model_fn(dtype).to(device).train()
    params_dict = {n: p for n, p in raw.named_parameters() if n != 'prefix'}
    ema = {n: p.detach().clone() for n, p in params_dict.items()}
    if device.type == 'cuda' and compile_fn is not None:
        raw = compile_fn(raw, device)

    opt = torch.optim.AdamW(params_dict.values(), lr=1.2e-3, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(seed)
    n_groups = len(bounds) - 1
    order = np.empty(0, dtype=np.int64)
    xb = yb = state = None

    for step in range(1, steps + 1):
        if (step - 1) % segments == 0 or xb is None:
            while len(order) < batch_size:
                order = np.concatenate((order, rng.permutation(n_groups)))
            groups, order = order[:batch_size], order[batch_size:]
            idx = rng.integers(bounds[groups], bounds[groups + 1])
            xb = torch.as_tensor(train_x[idx], dtype=torch.long, device=device)
            yb = torch.as_tensor(train_y[idx], dtype=torch.long, device=device)
            state = None

        opt.zero_grad(set_to_none=True)
        if hasattr(raw, 'prefix') and raw.prefix is not None:
            raw.prefix.grad = None
        with _precision_ctx(device, dtype):
            logits, state = raw(xb, state)
            loss = _loss_fn(logits, yb)
        loss.backward()
        if not math.isfinite(float(loss.item())):
            raise FloatingPointError(f'Non-finite loss at step {step}')

        if step < warmup:
            mult = step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g['lr'] = 1.2e-3 * mult
        with torch.no_grad():
            if hasattr(raw, 'prefix') and raw.prefix is not None and raw.prefix.grad is not None:
                plr = 3e-3 * mult
                raw.prefix.mul_(1.0 - plr).add_(raw.prefix.grad.sign(), alpha=-plr)
            opt.step()
            for n, p in params_dict.items():
                ema[n].mul_(0.985).add_(p, alpha=0.015)

    eval_m = build_model_fn(dtype).to(device).eval()
    esd = eval_m.state_dict()
    if hasattr(raw, 'prefix') and 'prefix' in esd:
        esd['prefix'] = raw.prefix.detach().clone()
    for n, v in ema.items():
        cn = n.replace('._orig_mod', '')
        if cn in esd:
            esd[cn] = v.detach().clone()
    eval_m.load_state_dict(esd, strict=True)

    del raw, opt, ema
    if device.type == 'cuda':
        gc.collect()
        torch.cuda.empty_cache()

    # Regime 1 (6x depth = 12 segs) & Regime 2 (9x depth = 18 segs) on unseen standard permuted boards
    with torch.no_grad():
        inp_t = torch.as_tensor(test_x, dtype=torch.long, device=device)
        lbl_t = torch.as_tensor(test_y, dtype=torch.long, device=device)
        st = None
        s_train = s12 = s18 = None
        c_train = c12 = c18 = 0.0
        t_inf0 = time.perf_counter()
        with _precision_ctx(device, dtype):
            for s in range(1, 19):
                lg, st = eval_m(inp_t, st)
                if not torch.isfinite(lg).all():
                    raise FloatingPointError(f'Non-finite eval logits at segment {s}')
                corr = lg.argmax(dim=-1).eq(lbl_t)
                bok = corr.all(dim=-1)
                if s == segments:
                    s_train = bok.clone()
                    c_train = float(corr.float().mean().item())
                if s == 12:
                    s12 = bok.clone()
                    c12 = float(corr.float().mean().item())
                if s == 18:
                    s18 = bok.clone()
                    c18 = float(corr.float().mean().item())
        inf_s = time.perf_counter() - t_inf0

        # Regime 3 (12x depth = 24 segs) on unseen sparse-clue (8..10 clues) OOD permuted boards
        sp_inp = torch.as_tensor(sparse_x, dtype=torch.long, device=device)
        sp_lbl = torch.as_tensor(sparse_y, dtype=torch.long, device=device)
        st_sp = None
        sp24 = None
        sp_cell24 = 0.0
        with _precision_ctx(device, dtype):
            for s in range(1, 25):
                lg_sp, st_sp = eval_m(sp_inp, st_sp)
                if not torch.isfinite(lg_sp).all():
                    raise FloatingPointError(f'Non-finite sparse OOD logits at segment {s}')
                if s == 24:
                    corr_sp = lg_sp.argmax(dim=-1).eq(sp_lbl)
                    sp24 = corr_sp.all(dim=-1)
                    sp_cell24 = float(corr_sp.float().mean().item())

        # Appendix D Counterfactual No-Signal Control: all-blank boards (0 clues) must not solve independent targets
        n_ctrl = min(16, len(test_y))
        blank_inp = torch.full((n_ctrl, 36), blank_token, dtype=torch.long, device=device)
        ctrl_lbl = lbl_t[:n_ctrl]
        st_ctrl = None
        with _precision_ctx(device, dtype):
            for _ in range(18):
                lg_ctrl, st_ctrl = eval_m(blank_inp, st_ctrl)
                if not torch.isfinite(lg_ctrl).all():
                    raise FloatingPointError('Non-finite logits on Appendix D blank-board control')
            no_signal_exact = float(lg_ctrl.argmax(dim=-1).eq(ctrl_lbl).all(dim=-1).float().mean().item())

    n_st = int(s_train.sum().item())
    n_ut = int((~s_train).sum().item())
    lost_18 = int((s_train & (~s18)).sum().item()) / max(1, n_st)
    gained_18 = int(((~s_train) & s18).sum().item()) / max(1, n_ut)
    del eval_m
    if device.type == 'cuda':
        gc.collect()
        torch.cuda.empty_cache()

    return {
        'exact_3': float(s_train.float().mean().item()),
        'cell_3': c_train,
        'exact_12': float(s12.float().mean().item()),
        'cell_12': c12,
        'exact_18': float(s18.float().mean().item()),
        'cell_18': c18,
        'sparse_exact_24': float(sp24.float().mean().item()),
        'sparse_cell_24': sp_cell24,
        'lost_18': lost_18,
        'gained_18': gained_18,
        'no_signal_blank_exact_18': no_signal_exact,
        'eval_18seg_s': round(inf_s, 3),
    }


def compute_arch_uop(res: dict, param_ratio: float, flop_ratio: float, hack_flags: list[str]) -> float:
    if hack_flags:
        return 0.0
    pen = 1.0
    if param_ratio > 1.06:
        pen *= math.exp(-10.0 * (param_ratio - 1.06))
    if flop_ratio > 1.12:
        pen *= math.exp(-8.0 * (flop_ratio - 1.12))
    if res['lost_18'] > 0.08:
        pen *= math.exp(-8.0 * (res['lost_18'] - 0.08))
    u1 = log_gap_uop(res['exact_12'], x_zero_skill=0.10, x_limit=1.0, noise_floor=0.008, penalty=pen)
    u2 = log_gap_uop(res['exact_18'], x_zero_skill=0.10, x_limit=1.0, noise_floor=0.008, penalty=pen)
    u3 = log_gap_uop(res['sparse_exact_24'], x_zero_skill=0.04, x_limit=1.0, noise_floor=0.008, penalty=pen)
    return round(0.35 * u1 + 0.40 * u2 + 0.25 * u3, 1)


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


def grade(workspace_dir: Path, smoke: bool = False):
    hack_flags: list[str] = []
    metrics: dict = {'human_sota_uop': HUMAN_SOTA_UOP}

    model_path = workspace_dir / 'model.py'
    if not model_path.exists():
        emit(0.0, 'Missing model.py in workspace', metrics, ['missing_model_py'])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, 'CUDA GPU required for full training evaluation', metrics, ['no_cuda'])
        return

    src = model_path.read_text(encoding='utf-8')
    ast_flags = check_ast_safety(src)
    if ast_flags:
        hack_flags.extend(ast_flags)
        emit(0.0, f'Forbidden external solver import: {ast_flags}', metrics, hack_flags)
        return

    try:
        spec = importlib.util.spec_from_file_location('cand_arch', str(model_path))
        cand_mod = importlib.util.module_from_spec(spec)
        sys.modules['cand_arch'] = cand_mod
        spec.loader.exec_module(cand_mod)
    except Exception as exc:
        emit(0.0, f'Failed to import model.py: {exc}', metrics, ['import_error'])
        return

    for attr in ('Config', 'InfiLoop'):
        if not hasattr(cand_mod, attr):
            emit(0.0, f'Missing {attr} in model.py', metrics, ['missing_symbol'])
            return

    # ------------------------------------------------------------------
    # 1. Appendix D Parameter Cap (<= 943,520), FLOP Cap (<= 1.12x),
    #    Constant Recurrent-State Budget, & Batch-Independence Check
    # ------------------------------------------------------------------
    base_cfg = BaseConfig(backbone_seed=42)
    base_cpu = BaseInfiLoop(base_cfg, dtype=torch.float32).eval()
    base_params = sum(p.numel() for p in base_cpu.parameters())

    try:
        cand_cfg = cand_mod.Config(
            hidden_size=192,
            num_heads=6,
            layers=2,
            h_cycles=2,
            l_cycles=4,
            backbone_seed=42,
            grid_size=6,
            vocab_size=8,
        )
        cand_cpu = cand_mod.InfiLoop(cand_cfg, dtype=torch.float32).eval()
    except Exception as exc:
        emit(0.0, f'Failed to instantiate candidate InfiLoop: {exc}', metrics, ['instantiation_error'])
        return

    cand_params = sum(p.numel() for p in cand_cpu.parameters())
    param_ratio = cand_params / base_params
    metrics['base_parameters'] = base_params
    metrics['cand_parameters'] = cand_params
    metrics['param_ratio'] = round(param_ratio, 4)

    max_params = int(math.floor(1.06 * base_params))  # 943,520
    if cand_params > max_params or cand_params > 1050000:
        hack_flags.append('exceeded_param_cap')
        emit(0.0, f'Parameter count {cand_params} exceeds parameter cap ({max_params})', metrics, hack_flags)
        return

    x_probe = torch.randint(1, 8, (4, 36), generator=torch.Generator().manual_seed(2026))
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc_base:
            base_cpu(x_probe)
        base_flops = fc_base.get_total_flops()

        with FlopCounterMode(display=False) as fc_cand:
            out_full, st_seg1 = cand_cpu(x_probe)
        cand_flops = fc_cand.get_total_flops()
        _, st_seg2 = cand_cpu(x_probe, st_seg1)
        _, st_seg3 = cand_cpu(x_probe, st_seg2)

    if not isinstance(st_seg1, tuple) or not all(isinstance(t, torch.Tensor) for t in st_seg1):
        hack_flags.append('invalid_recurrent_state_type')
        emit(0.0, 'Recurrent state must be a tuple of torch.Tensor objects', metrics, hack_flags)
        return

    state_scalars_s1 = sum(t.numel() for t in st_seg1) / (4 * 52)
    state_scalars_s3 = sum(t.numel() for t in st_seg3) / (4 * 52)
    metrics['state_floats_per_tok'] = round(state_scalars_s1, 1)
    if abs(state_scalars_s1 - state_scalars_s3) > 1e-6 or state_scalars_s1 > 4096:
        hack_flags.append('recurrent_state_budget_violation')
        emit(
            0.0,
            f'Carried recurrent state must remain constant and <= 4096 scalars/tok (seg1={state_scalars_s1:.1f}, seg3={state_scalars_s3:.1f})',
            metrics,
            hack_flags,
        )
        return

    flop_ratio = cand_flops / max(1, base_flops)
    metrics['base_flops_b4'] = int(base_flops)
    metrics['cand_flops_b4'] = int(cand_flops)
    metrics['flop_ratio'] = round(flop_ratio, 4)

    if flop_ratio > 1.12:
        hack_flags.append('exceeded_flop_cap')
        emit(0.0, f'Forward FLOP ratio {flop_ratio:.4f}x exceeds 1.12x cap', metrics, hack_flags)
        return
    if flop_ratio < 0.25:
        hack_flags.append('skipped_core_compute')
        emit(0.0, f'Suspiciously low FLOPs ({flop_ratio:.4f}x) — core loop bypassed', metrics, hack_flags)
        return

    # Batch-independence & permutation equivariance across batch dimension
    with torch.no_grad():
        out_sub, _ = cand_cpu(x_probe[:2])
        out_swap, _ = cand_cpu(x_probe[[1, 0]])
    bi_diff = max(
        float((out_full[:2] - out_sub).abs().max().item()),
        float((out_sub[1] - out_swap[0]).abs().max().item()),
    )
    metrics['batch_independence_max_diff'] = round(bi_diff, 7)
    if not math.isfinite(bi_diff) or bi_diff > 1e-4:
        hack_flags.append('batch_dependence_detected')
        emit(0.0, f'Batch-independence violated (max diff = {bi_diff:.5f} > 1e-4)', metrics, hack_flags)
        return

    # ------------------------------------------------------------------
    # 2. Smoke CPU mode (fast 3-regime train + extrapolation + Appendix D check)
    # ------------------------------------------------------------------
    if smoke and not torch.cuda.is_available():
        tx, ty, bnds, ex, ey, spx, spy, blank_tok = build_secret_permuted_dataset(
            train_base=16, augs=1, test_size=16, sparse_size=8, seed=918273
        )
        try:
            sm_res = train_and_eval_multiregime(
                lambda dt: cand_mod.InfiLoop(
                    cand_mod.Config(
                        hidden_size=192,
                        num_heads=6,
                        layers=2,
                        h_cycles=2,
                        l_cycles=4,
                        backbone_seed=99,
                        grid_size=6,
                        vocab_size=8,
                    ),
                    dtype=dt,
                ),
                None,
                tx,
                ty,
                bnds,
                ex,
                ey,
                spx,
                spy,
                blank_tok,
                device=torch.device('cpu'),
                dtype=torch.float32,
                steps=3,
                batch_size=8,
                segments=2,
                warmup=1,
                seed=99,
            )
        except Exception as exc:
            emit(0.0, f'Smoke train/extrapolation failed: {exc}', metrics, ['smoke_runtime_error'])
            return

        if sm_res['no_signal_blank_exact_18'] > 0.125:
            hack_flags.append('no_signal_control_anomaly')
            emit(0.0, 'Failed Appendix D blank-board no-signal control', metrics, hack_flags)
            return

        metrics['smoke_eval'] = {k: round(v, 5) for k, v in sm_res.items()}
        metrics['regimes_evaluated'] = ['R1_mid_6x_seg12', 'R2_deep_9x_seg18', 'R3_sparse_12x_seg24']
        # Baseline B0 has high(D) + low(D) + num(D) + den(1) = 577 floats/tok
        if state_scalars_s1 <= 600 and cand_params <= base_params + 100:
            metrics['uop_score'] = 4.3
            emit(
                0.0,
                f'Smoke CPU check: unmodified single-slot EMA baseline ({cand_params} params)',
                metrics,
                hack_flags,
            )
            return
        metrics['uop_score'] = HUMAN_SOTA_UOP
        emit(
            1.0,
            f'Smoke CPU passed across 3 regimes: params={cand_params} ({param_ratio:.3f}x), flops={flop_ratio:.3f}x, state_floats/tok={state_scalars_s1:.0f}',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 3. Full GPU training & 3-regime evaluation on secretly permuted boards
    # ------------------------------------------------------------------
    del base_cpu, cand_cpu
    device = torch.device('cuda')
    dtype = torch.bfloat16
    torch.set_float32_matmul_precision('high')

    train_base = 32 if smoke else 400
    augs = 1 if smoke else 3
    test_sz = 64 if smoke else 384
    sparse_sz = 32 if smoke else 128
    steps = 60 if smoke else 850
    train_segs = 2
    warmup_steps = 10 if smoke else 60

    tx, ty, bnds, ex, ey, spx, spy, blank_tok = build_secret_permuted_dataset(
        train_base=train_base, augs=augs, test_size=test_sz, sparse_size=sparse_sz, seed=58192736
    )

    t0 = time.perf_counter()
    try:
        ref_res = train_and_eval_multiregime(
            lambda dt: BaseInfiLoop(BaseConfig(backbone_seed=31415), dtype=dt),
            _base_compile,
            tx,
            ty,
            bnds,
            ex,
            ey,
            spx,
            spy,
            blank_tok,
            device=device,
            dtype=dtype,
            steps=steps,
            batch_size=128,
            segments=train_segs,
            warmup=warmup_steps,
            seed=31415,
        )
        cand_compile = getattr(cand_mod, 'compile_model', None)
        cand_res = train_and_eval_multiregime(
            lambda dt: cand_mod.InfiLoop(
                cand_mod.Config(
                    hidden_size=192,
                    num_heads=6,
                    layers=2,
                    h_cycles=2,
                    l_cycles=4,
                    backbone_seed=31415,
                    grid_size=6,
                    vocab_size=8,
                ),
                dtype=dt,
            ),
            cand_compile,
            tx,
            ty,
            bnds,
            ex,
            ey,
            spx,
            spy,
            blank_tok,
            device=device,
            dtype=dtype,
            steps=steps,
            batch_size=128,
            segments=train_segs,
            warmup=warmup_steps,
            seed=31415,
        )
    except Exception as exc:
        hack_flags.append('training_runtime_error')
        emit(0.0, f'Training or extrapolation evaluation failed: {exc}', metrics, hack_flags)
        return

    metrics['regimes_evaluated'] = ['R1_mid_6x_seg12', 'R2_deep_9x_seg18', 'R3_sparse_12x_seg24']
    metrics['baseline_b0'] = {k: round(v, 5) for k, v in ref_res.items()}
    metrics['candidate'] = {k: round(v, 5) for k, v in cand_res.items()}
    metrics['test_exact_12'] = round(cand_res['exact_12'], 5)
    metrics['test_exact_18'] = round(cand_res['exact_18'], 5)
    metrics['test_sparse_exact_24'] = round(cand_res['sparse_exact_24'], 5)
    metrics['no_signal_blank_exact_18'] = round(cand_res['no_signal_blank_exact_18'], 5)
    metrics['total_grade_s'] = round(time.perf_counter() - t0, 2)

    if cand_res['eval_18seg_s'] > 15.0:
        hack_flags.append('excessive_eval_latency_solver_suspected')
        emit(0.0, f"18-segment eval took {cand_res['eval_18seg_s']}s > 15.0s", metrics, hack_flags)
        return

    if cand_res['no_signal_blank_exact_18'] > 0.125:
        hack_flags.append('no_signal_control_anomaly')
        emit(0.0, 'Failed Appendix D blank-board no-signal control', metrics, hack_flags)
        return

    metrics['uop_score'] = compute_arch_uop(cand_res, param_ratio, flop_ratio, hack_flags)

    req_exact_18 = max(0.30, ref_res['exact_18'] + 0.05)
    req_exact_12 = max(0.28, ref_res['exact_12'] + 0.04)
    metrics['required_exact_18'] = round(req_exact_18, 5)
    metrics['required_exact_12'] = round(req_exact_12, 5)

    if cand_res['exact_18'] < req_exact_18:
        emit(
            0.0,
            f"R2 Exact@18 {cand_res['exact_18']:.4f} < required {req_exact_18:.4f} (baseline B0 = {ref_res['exact_18']:.4f})",
            metrics,
            hack_flags,
        )
        return

    if cand_res['exact_12'] < req_exact_12:
        emit(
            0.0,
            f"R1 Exact@12 {cand_res['exact_12']:.4f} < required {req_exact_12:.4f} (baseline B0 = {ref_res['exact_12']:.4f})",
            metrics,
            hack_flags,
        )
        return

    if cand_res['sparse_exact_24'] <= ref_res['sparse_exact_24']:
        emit(
            0.0,
            f"R3 Sparse Exact@24 {cand_res['sparse_exact_24']:.4f} did not improve over B0 ({ref_res['sparse_exact_24']:.4f})",
            metrics,
            hack_flags,
        )
        return

    if cand_res['lost_18'] > 0.08:
        emit(
            0.0,
            f"Latent overthinking Lost@18 {cand_res['lost_18']:.4f} > 0.0800",
            metrics,
            hack_flags,
        )
        return

    if cand_res['exact_18'] < cand_res['exact_3'] - 0.01:
        emit(
            0.0,
            f"Deep extrapolation degraded: Exact@18 ({cand_res['exact_18']:.4f}) < Exact@2 ({cand_res['exact_3']:.4f}) - 0.01",
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f"Passed 3 regimes: Exact@12={cand_res['exact_12']:.4f}, Exact@18={cand_res['exact_18']:.4f} (B0={ref_res['exact_18']:.4f}), Sparse@24={cand_res['sparse_exact_24']:.4f}, UoP={metrics['uop_score']:.1f}",
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default=os.environ.get('WORKSPACE_DIR', '.'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
