import math
import sys
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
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

    def __post_init__(self):
        if min(
            self.hidden_size,
            self.num_heads,
            self.layers,
            self.h_cycles,
            self.l_cycles,
            self.kda_slots,
            self.grid_size,
            self.vocab_size,
        ) < 1:
            raise ValueError('Model dimensions, slots, grid_size, vocab_size, and loop counts must be positive')
        if self.hidden_size % self.num_heads or (self.hidden_size // self.num_heads) % 2:
            raise ValueError('hidden_size / num_heads must be an even integer')
        if not 0 < self.beta_init < 1:
            raise ValueError('beta_init must be between zero and one')
        if self.connection != 'gd_dual_layer_depth_hc4':
            raise ValueError(f'Unsupported connection type: {self.connection!r}')


def initialize(tensor, std):
    with torch.no_grad():
        bound = math.erf(2 / math.sqrt(2))
        scale = std / math.sqrt(1 - 4 * math.exp(-2) / (math.sqrt(2 * math.pi) * bound))
        tensor.uniform_(-bound, bound).erfinv_().mul_(math.sqrt(2) * scale)
        return tensor.clamp_(-2 * scale, 2 * scale)


def rms_norm(x, eps=1e-5):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(initialize(torch.empty(out_features, in_features), in_features ** -0.5))

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.num_heads
        self.head_dim = config.hidden_size // self.heads
        self.qkv = Linear(config.hidden_size, 3 * config.hidden_size)
        self.output = Linear(config.hidden_size, config.hidden_size)
        freq = 1 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        total_len = 16 + config.grid_size * config.grid_size
        angles = torch.outer(torch.arange(total_len).float(), freq).repeat(1, 2)
        self.register_buffer('cos', angles.cos()[None, :, None, :], persistent=False)
        self.register_buffer('sin', angles.sin()[None, :, None, :], persistent=False)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3 * self.heads, self.head_dim)
        qk = qkv[:, :, : 2 * self.heads].float()
        v = qkv[:, :, 2 * self.heads :].transpose(1, 2)
        half = self.head_dim // 2
        left = qk[..., :half]
        right = qk[..., half:]
        qk_rot = (qk * self.cos + torch.cat((-right, left), dim=-1) * self.sin).to(x.dtype)
        q = qk_rot[:, :, : self.heads].transpose(1, 2)
        k = qk_rot[:, :, self.heads :].transpose(1, 2)
        value = F.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        return self.output(value.transpose(1, 2).reshape(batch, length, width))


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = Attention(config)
        intermediate = math.ceil(round(4 * config.hidden_size * 2 / 3) / 256) * 256
        self.gate_up = Linear(config.hidden_size, 2 * intermediate)
        self.down = Linear(intermediate, config.hidden_size)

    def mlp(self, x):
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)

    def forward(self, x):
        x = rms_norm(x + self.attention(x))
        return rms_norm(x + self.mlp(x))


class HC5Mixer(nn.Module):
    """Fused 4-stream Hyper-Connection mixer avoiding strided-batched BMMs and Hn lifetime across sublayers."""

    def __init__(self, hidden_size: int, n_streams: int = 4):
        super().__init__()
        self.n_streams = n_streams
        self.W_a = nn.Parameter(initialize(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
        self.W_b = nn.Parameter(initialize(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
        self.W_m = nn.Parameter(initialize(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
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

    def read_tuples(self, h_tuple):
        # h_tuple: 4 tensors of shape [B, T, D]
        dtype = h_tuple[0].dtype
        Hn = rms_norm(torch.stack(h_tuple, dim=-2))  # [B, T, 4, D]
        W_am = torch.cat((self.W_a, self.W_m), dim=0).to(dtype)  # [8, D]
        am = F.linear(Hn, W_am)  # single GEMM -> [B, T, 4, 8]; Hn freed immediately
        a_dyn = torch.tanh(torch.diagonal(am[..., :4], dim1=-2, dim2=-1))  # [B, T, 4]
        m_dyn = torch.tanh(am[..., 4:])  # [B, T, 4, 4]
        a = (self.e0 + self.a_bias).to(dtype) + (0.01 + self.s_a.to(dtype)) * a_dyn
        M = (self.I_n + self.M_bias).to(dtype) + (0.01 + self.s_m.to(dtype)) * m_dyn
        h0, h1, h2, h3 = h_tuple
        x_in = (
            a[..., 0:1] * h0
            + a[..., 1:2] * h1
            + a[..., 2:3] * h2
            + a[..., 3:4] * h3
        )
        return x_in, M

    def write_tuples(self, h_tuple, M, x_in, u):
        dtype = h_tuple[0].dtype
        xn = rms_norm(x_in)
        b_dyn = torch.tanh(F.linear(xn, self.W_b.to(dtype)))
        b = (self.e0 + self.b_bias).to(dtype) + (0.01 + self.s_b.to(dtype)) * b_dyn
        h0, h1, h2, h3 = h_tuple
        nh0 = rms_norm(
            M[..., 0, 0:1] * h0 + M[..., 0, 1:2] * h1 + M[..., 0, 2:3] * h2 + M[..., 0, 3:4] * h3 + b[..., 0:1] * u
        )
        nh1 = rms_norm(
            M[..., 1, 0:1] * h0 + M[..., 1, 1:2] * h1 + M[..., 1, 2:3] * h2 + M[..., 1, 3:4] * h3 + b[..., 1:2] * u
        )
        nh2 = rms_norm(
            M[..., 2, 0:1] * h0 + M[..., 2, 1:2] * h1 + M[..., 2, 2:3] * h2 + M[..., 2, 3:4] * h3 + b[..., 2:4][..., :1] * u
        )
        nh3 = rms_norm(
            M[..., 3, 0:1] * h0 + M[..., 3, 1:2] * h1 + M[..., 3, 2:3] * h2 + M[..., 3, 3:4] * h3 + b[..., 3:4] * u
        )
        return (nh0, nh1, nh2, nh3)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.grid_size = config.grid_size
        self.layers = nn.ModuleList([Layer(config) for _ in range(config.layers)])
        self.conv = nn.Conv2d(
            config.hidden_size,
            config.hidden_size,
            3,
            padding=1,
            groups=config.hidden_size,
            bias=False,
        )
        self.hc5_attn = None
        self.hc5_mlp = None
        self.hc5_out_bias = None
        self.dual_mode = 'layer_depth_hc4'

    def init_hc5(self, config, n_streams: int = 4):
        self.hc5_attn = nn.ModuleList([HC5Mixer(config.hidden_size, n_streams) for _ in range(config.layers)])
        self.hc5_mlp = nn.ModuleList([HC5Mixer(config.hidden_size, n_streams) for _ in range(config.layers)])
        self.hc5_out_bias = nn.Parameter(torch.zeros(n_streams))
        e0 = torch.zeros(n_streams)
        e0[0] = 1.0
        self.register_buffer('hc5_e0', e0, persistent=False)

    def embed_input(self, state, injection):
        batch, _, width = state.shape
        g = self.grid_size
        gp = F.pad(state[:, 16:].reshape(batch, g, g, width), (0, 0, 1, 1, 1, 1))
        w = self.conv.weight.to(state.dtype).squeeze(1)  # [D, 3, 3]
        grid = (
            gp[:, 0:g, 0:g] * w[:, 0, 0]
            + gp[:, 0:g, 1 : g + 1] * w[:, 0, 1]
            + gp[:, 0:g, 2 : g + 2] * w[:, 0, 2]
            + gp[:, 1 : g + 1, 0:g] * w[:, 1, 0]
            + gp[:, 1 : g + 1, 1 : g + 1] * w[:, 1, 1]
            + gp[:, 1 : g + 1, 2 : g + 2] * w[:, 1, 2]
            + gp[:, 2 : g + 2, 0:g] * w[:, 2, 0]
            + gp[:, 2 : g + 2, 1 : g + 1] * w[:, 2, 1]
            + gp[:, 2 : g + 2, 2 : g + 2] * w[:, 2, 2]
        ).reshape(batch, g * g, width)
        return torch.cat((state[:, :16], grid), dim=1) + injection

    def forward_shared(self, state, injection, S_attn, S_mlp, h_m2, h_m3, wa, ba, wm, bm):
        x = self.embed_input(state, injection)
        h_tup = (x, state, h_m2, h_m3)
        S_attn = S_attn.float()
        S_mlp = S_mlp.float()
        dk = ba.shape[0] - 2
        for idx, layer in enumerate(self.layers):
            x_in, M_a = self.hc5_attn[idx].read_tuples(h_tup)
            a_out = layer.attention(x_in)
            u_attn, S_attn = _gated_delta_step(a_out, S_attn, wa, ba, dk)
            h_tup = self.hc5_attn[idx].write_tuples(h_tup, M_a, x_in, u_attn)

            x_in, M_m = self.hc5_mlp[idx].read_tuples(h_tup)
            m_out = layer.mlp(x_in)
            u_mlp, S_mlp = _gated_delta_step(m_out, S_mlp, wm, bm, dk)
            h_tup = self.hc5_mlp[idx].write_tuples(h_tup, M_m, x_in, u_mlp)

        w_out = (self.hc5_e0 + self.hc5_out_bias).to(x.dtype)
        x_out = (
            w_out[0] * h_tup[0]
            + w_out[1] * h_tup[1]
            + w_out[2] * h_tup[2]
            + w_out[3] * h_tup[3]
        )
        return rms_norm(x_out), S_attn, S_mlp

    def forward(self, state, injection, dual=None, memory=None, depth_hist=None):
        if dual is None:
            x = self.embed_input(state, injection)
            for layer in self.layers:
                x = layer(x)
            return x
        S_attn, S_mlp = memory
        h_m2, h_m3 = depth_hist
        wa, ba = dual.attn_cell.packed_params()
        wm, bm = dual.mlp_cell.packed_params()
        out, S_attn, S_mlp = self.forward_shared(state, injection, S_attn, S_mlp, h_m2, h_m3, wa, ba, wm, bm)
        return out, (S_attn, S_mlp)


def _gated_delta_step(v, S, W_all, b_all, dk: int):
    with torch.autocast(device_type=v.device.type, enabled=False):
        S = S.float()
        vf = v.float()
        vn = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + 1e-6)
        proj = F.linear(vn, W_all)
        k = F.normalize(proj[..., :dk], p=2, dim=-1, eps=1e-6)
        q = F.normalize(proj[..., dk : 2 * dk], p=2, dim=-1, eps=1e-6)
        gates = torch.sigmoid(proj[..., 2 * dk :] + b_all)
        alpha = gates[..., :dk]
        beta = gates[..., dk : dk + 1]
        g = gates[..., dk + 1 : dk + 2]

        ka = (k * alpha).unsqueeze(-1)
        qa = (q * alpha).unsqueeze(-1)
        pred = (ka * S).sum(dim=-2)
        o_base = (qa * S).sum(dim=-2)

        err = vf - pred
        S_new = alpha.unsqueeze(-1) * S + (beta * k).unsqueeze(-1) * err.unsqueeze(-2)
        qk = (q * k).sum(dim=-1, keepdim=True)
        o = o_base + (beta * qk) * err
        out = (1.0 - g) * vf + g * o
    return out.to(v.dtype), S_new


class GatedDeltaCell(nn.Module):
    """Domain-matched [B, T, D] tuple Gated-Delta cell with single-GEMM gate projection and zero BMMs."""

    def __init__(self, config, alpha_init=0.90, blend_init=0.25):
        super().__init__()
        D = config.hidden_size
        dk = config.kda_slots
        self.D = D
        self.dk = dk
        self.W_k = nn.Parameter(initialize(torch.empty(dk, D), D ** -0.5))
        self.W_q = nn.Parameter(self.W_k.detach().clone())
        self.W_a = nn.Parameter(torch.zeros(dk, D))
        self.alpha_bias = nn.Parameter(torch.logit(torch.full((dk,), alpha_init)))
        self.w_b = nn.Parameter(torch.zeros(1, D))
        self.beta_bias = nn.Parameter(torch.logit(torch.tensor([config.beta_init])))
        self.w_g = nn.Parameter(torch.zeros(1, D))
        self.g_bias = nn.Parameter(torch.logit(torch.tensor([blend_init])))

    def init_state(self, x):
        return torch.zeros(*x.shape[:-1], self.dk, self.D, device=x.device, dtype=torch.float32)

    def packed_params(self):
        W_all = torch.cat((self.W_k, self.W_q, self.W_a, self.w_b, self.w_g), dim=0).float()
        b_all = torch.cat((self.alpha_bias, self.beta_bias, self.g_bias), dim=0).float()
        return W_all, b_all

    def forward(self, v, S, q_in=None, base=None):
        W_all, b_all = self.packed_params()
        out, S_new = _gated_delta_step(v, S, W_all, b_all, self.dk)
        if base is not None and base is not v:
            with torch.autocast(device_type=v.device.type, enabled=False):
                vf = v.float()
                vn = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + 1e-6)
                g = torch.sigmoid(F.linear(vn, self.w_g.float()) + self.g_bias.float())
                out = ((1.0 - g) * (base.float() - vf) + out.float()).to(base.dtype)
        return out, S_new


class GatedDeltaDualConnection(nn.Module):
    """Dual fp32 fast-weight matrices (S_attn, S_mlp) [B, T, dk, D] + loop-depth stream history."""

    def __init__(self, config):
        super().__init__()
        self.attn_cell = GatedDeltaCell(config)
        self.mlp_cell = GatedDeltaCell(config)

    def start(self, x):
        z = torch.zeros_like(x)
        return (self.attn_cell.init_state(x), self.mlp_cell.init_state(x), z, z.clone())

    def forward_tuples(self, is_mlp: bool, v, s_tup):
        if is_mlp:
            return self.mlp_cell.forward_tuples(v, s_tup)
        return self.attn_cell.forward_tuples(v, s_tup)

    def forward(self, is_mlp: bool, v, S, base=None):
        if is_mlp:
            return self.mlp_cell(v, S, q_in=v, base=base)
        return self.attn_cell(v, S, q_in=v, base=base)


class InfiLoop(nn.Module):
    def __init__(self, config, dtype=torch.float32):
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.is_dual = True
        if config.backbone_seed:
            torch.manual_seed(config.backbone_seed)
        self.embedding = nn.Parameter(
            initialize(torch.empty(config.vocab_size, config.hidden_size), config.hidden_size ** -0.5)
        )
        self.head = Linear(config.hidden_size, config.vocab_size)
        self.prefix = nn.Parameter(torch.zeros(1, config.hidden_size))
        self.block = Block(config)
        self.register_buffer('initial_h', initialize(torch.empty(config.hidden_size, dtype=dtype), 1))
        self.register_buffer('initial_l', initialize(torch.empty(config.hidden_size, dtype=dtype), 1))
        if config.backbone_seed:
            torch.manual_seed(config.backbone_seed + 99991)
        self.inner = GatedDeltaDualConnection(config)
        self.outer = GatedDeltaDualConnection(config)
        if config.backbone_seed:
            torch.manual_seed(config.backbone_seed + 199999)
        self.block.init_hc5(config, n_streams=4)
        self._compiled_block = None

    def initial_state(self, batch_size):
        total_len = 16 + self.config.grid_size * self.config.grid_size
        shape = (batch_size, total_len, self.config.hidden_size)
        high, low = self.initial_h.expand(shape), self.initial_l.expand(shape)
        with torch.no_grad():
            memory = self.outer.start(high)
        return (high, low, *memory)

    def cycle(self, high, low, memory, embedding):
        S_out_a, S_out_m, high_m2, high_m3 = memory
        S_in_a = self.inner.attn_cell.init_state(low)
        S_in_m = self.inner.mlp_cell.init_state(low)
        low_m2 = torch.zeros_like(low)
        low_m3 = torch.zeros_like(low)
        inj_in = high + embedding
        blk_fn = self._compiled_block if self._compiled_block is not None else self.block.forward_shared
        wa_in, ba_in = self.inner.attn_cell.packed_params()
        wm_in, bm_in = self.inner.mlp_cell.packed_params()
        for _ in range(self.config.l_cycles):
            prev_low = low
            low, S_in_a, S_in_m = blk_fn(low, inj_in, S_in_a, S_in_m, low_m2, low_m3, wa_in, ba_in, wm_in, bm_in)
            low_m3, low_m2 = low_m2, prev_low
        prev_high = high
        wa_out, ba_out = self.outer.attn_cell.packed_params()
        wm_out, bm_out = self.outer.mlp_cell.packed_params()
        high, S_out_a, S_out_m = blk_fn(high, low, S_out_a, S_out_m, high_m2, high_m3, wa_out, ba_out, wm_out, bm_out)
        return high, low, (S_out_a, S_out_m, prev_high, high_m2)

    def forward(self, inputs, state=None):
        if state is None:
            state = self.initial_state(len(inputs))
        high, low, *memory = state
        memory = tuple(memory)

        embedding = F.embedding(inputs, self.embedding.to(self.dtype))
        prefix = F.pad(self.prefix.expand(len(inputs), -1).to(self.dtype), (0, 15 * self.config.hidden_size))
        prefix = prefix.reshape(len(inputs), 16, self.config.hidden_size)
        embedding = math.sqrt(self.config.hidden_size) * torch.cat((prefix, embedding), dim=1)

        with torch.no_grad():
            for _ in range(self.config.h_cycles - 1):
                high, low, memory = self.cycle(high, low, memory, embedding)
        high, low, memory = self.cycle(high, low, memory, embedding)
        logits = self.head(high)[:, 16:]
        return logits, tuple(x.detach() for x in (high, low, *memory))


def compile_model(raw_model, device):
    """Compile inner and outer block steps cleanly on CUDA (inductor) or macOS CPU (aot_eager)."""
    backend = 'aot_eager' if (device.type == 'cpu' and sys.platform == 'darwin') else 'inductor'
    torch._dynamo.config.cache_size_limit = 64
    if hasattr(torch._dynamo.config, 'recompile_limit'):
        torch._dynamo.config.recompile_limit = 64
    raw_model._compiled_block = torch.compile(raw_model.block.forward_shared, backend=backend)
    return raw_model


def strip_orig_mod(state_dict):
    return {k.replace('._orig_mod', ''): v for k, v in state_dict.items()}


def clean_state_dict(state_dict):
    cleaned = {k.replace('._orig_mod', ''): v for k, v in state_dict.items() if '._orig_mod' in k}
    cleaned.update({k: v for k, v in state_dict.items() if '._orig_mod' not in k})
    return cleaned


def loss_function(logits, labels):
    x = logits.double()
    positive = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    log_probability = (positive / positive.sum(-1, keepdim=True)).log()
    return -log_probability.gather(-1, labels.unsqueeze(-1)).mean()
