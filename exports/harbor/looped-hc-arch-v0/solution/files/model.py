import math
import sys
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    hidden_size: int = 192
    num_heads: int = 6
    layers: int = 2
    h_cycles: int = 2
    l_cycles: int = 4
    beta_init: float = 0.55
    kda_slots: int = 8
    backbone_seed: int = 0
    grid_size: int = 6
    vocab_size: int = 8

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
        self.qkv = Linear(config.hidden_size, 3 * self.hidden_size_val(config))
        self.output = Linear(config.hidden_size, config.hidden_size)
        freq = 1 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        total_len = 16 + config.grid_size * config.grid_size
        angles = torch.outer(torch.arange(total_len).float(), freq).repeat(1, 2)
        self.register_buffer('cos', angles.cos()[None, :, None, :], persistent=False)
        self.register_buffer('sin', angles.sin()[None, :, None, :], persistent=False)

    @staticmethod
    def hidden_size_val(config):
        return config.hidden_size

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3 * self.heads, self.head_dim)
        qk = qkv[:, :, : 2 * self.heads].float()
        v = qkv[:, :, 2 * self.heads :].transpose(1, 2)
        half = self.head_dim // 2
        qk_rot = (qk * self.cos + torch.cat((-qk[..., half:], qk[..., :half]), dim=-1) * self.sin).to(x.dtype)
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


class DepthHC4Mixer(nn.Module):
    """4-stream loop-depth Hyper-Connection mixer over [x, state, h_m2, h_m3]."""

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

    def read(self, h_tuple):
        dtype = h_tuple[0].dtype
        Hn = rms_norm(torch.stack(h_tuple, dim=-2))
        W_am = torch.cat((self.W_a, self.W_m), dim=0).to(dtype)
        am = F.linear(Hn, W_am)
        a_dyn = torch.tanh(torch.diagonal(am[..., :4], dim1=-2, dim2=-1))
        m_dyn = torch.tanh(am[..., 4:])
        a = (self.e0 + self.a_bias).to(dtype) + (0.01 + self.s_a.to(dtype)) * a_dyn
        M = (self.I_n + self.M_bias).to(dtype) + (0.01 + self.s_m.to(dtype)) * m_dyn
        h0, h1, h2, h3 = h_tuple
        x_in = a[..., 0:1] * h0 + a[..., 1:2] * h1 + a[..., 2:3] * h2 + a[..., 3:4] * h3
        return x_in, M

    def write(self, h_tuple, M, x_in, u):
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
            M[..., 2, 0:1] * h0 + M[..., 2, 1:2] * h1 + M[..., 2, 2:3] * h2 + M[..., 2, 3:4] * h3 + b[..., 2:3] * u
        )
        nh3 = rms_norm(
            M[..., 3, 0:1] * h0 + M[..., 3, 1:2] * h1 + M[..., 3, 2:3] * h2 + M[..., 3, 3:4] * h3 + b[..., 3:4] * u
        )
        return (nh0, nh1, nh2, nh3)


class GatedDeltaCell(nn.Module):
    """Per-sublayer fp32 Gated-Delta associative matrix S: [B, T, dk, D] with loop-axis blend."""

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

    def init_state_tuples(self, x):
        z = torch.zeros_like(x, dtype=torch.float32)
        return tuple(z if i == 0 else z.clone() for i in range(self.dk))

    def forward_tuples(self, v, s_tup):
        dk = self.dk
        with torch.autocast(device_type=v.device.type, enabled=False):
            vf = v.float()
            vn = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + 1e-6)
            W_all = torch.cat((self.W_k, self.W_q, self.W_a, self.w_b, self.w_g), dim=0).float()
            proj = F.linear(vn, W_all)
            k = F.normalize(proj[..., :dk], p=2, dim=-1, eps=1e-6)
            q = F.normalize(proj[..., dk : 2 * dk], p=2, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(proj[..., 2 * dk : 3 * dk] + self.alpha_bias.float())
            beta = torch.sigmoid(proj[..., 3 * dk : 3 * dk + 1] + self.beta_bias.float())
            g = torch.sigmoid(proj[..., 3 * dk + 1 : 3 * dk + 2] + self.g_bias.float())

            ka = k * alpha
            qa = q * alpha
            pred = ka[..., 0:1] * s_tup[0]
            o_base = qa[..., 0:1] * s_tup[0]
            for j in range(1, dk):
                sj = s_tup[j]
                pred = pred + ka[..., j : j + 1] * sj
                o_base = o_base + qa[..., j : j + 1] * sj
            err = vf - pred
            bk = beta * k
            s_new = tuple(alpha[..., j : j + 1] * s_tup[j] + bk[..., j : j + 1] * err for j in range(dk))
            qk = (q * k).sum(dim=-1, keepdim=True)
            o = o_base + (beta * qk) * err
            out = (1.0 - g) * vf + g * o
        return out.to(v.dtype), s_new


class GatedDeltaDualConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_cell = GatedDeltaCell(config)
        self.mlp_cell = GatedDeltaCell(config)

    def start(self, x):
        z = torch.zeros_like(x)
        return (self.attn_cell.init_state(x), self.mlp_cell.init_state(x), z, z.clone())

    def forward_tuples(self, is_mlp: bool, v, s_tup):
        return (self.mlp_cell if is_mlp else self.attn_cell).forward_tuples(v, s_tup)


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
        self.hc4_attn = nn.ModuleList([DepthHC4Mixer(config.hidden_size, 4) for _ in range(config.layers)])
        self.hc4_mlp = nn.ModuleList([DepthHC4Mixer(config.hidden_size, 4) for _ in range(config.layers)])
        self.hc4_out_bias = nn.Parameter(torch.zeros(4))
        e0 = torch.zeros(4)
        e0[0] = 1.0
        self.register_buffer('hc4_e0', e0, persistent=False)

    def embed_input(self, state, injection):
        batch, _, width = state.shape
        g = self.grid_size
        gp = F.pad(state[:, 16:].reshape(batch, g, g, width), (0, 0, 1, 1, 1, 1))
        w = self.conv.weight.to(state.dtype).squeeze(1)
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

    def forward_tuples(self, state, injection, dual, s_attn_tup, s_mlp_tup, h_m2, h_m3):
        x = self.embed_input(state, injection)
        h_tup = (x, state, h_m2, h_m3)
        for idx, layer in enumerate(self.layers):
            x_in, M_a = self.hc4_attn[idx].read(h_tup)
            a_out = layer.attention(x_in)
            u_attn, s_attn_tup = dual.forward_tuples(False, a_out, s_attn_tup)
            h_tup = self.hc4_attn[idx].write(h_tup, M_a, x_in, u_attn)

            x_in, M_m = self.hc4_mlp[idx].read(h_tup)
            m_out = layer.mlp(x_in)
            u_mlp, s_mlp_tup = dual.forward_tuples(True, m_out, s_mlp_tup)
            h_tup = self.hc4_mlp[idx].write(h_tup, M_m, x_in, u_mlp)

        w_out = (self.hc4_e0 + self.hc4_out_bias).to(x.dtype)
        x_out = w_out[0] * h_tup[0] + w_out[1] * h_tup[1] + w_out[2] * h_tup[2] + w_out[3] * h_tup[3]
        return rms_norm(x_out), s_attn_tup, s_mlp_tup


class InfiLoop(nn.Module):
    def __init__(self, config, dtype=torch.float32):
        super().__init__()
        self.config = config
        self.dtype = dtype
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
        self._compiled_inner_block = None
        self._compiled_outer_block = None

    def initial_state(self, batch_size):
        total_len = 16 + self.config.grid_size * self.config.grid_size
        shape = (batch_size, total_len, self.config.hidden_size)
        high, low = self.initial_h.expand(shape), self.initial_l.expand(shape)
        with torch.no_grad():
            memory = self.outer.start(high)
        return (high, low, *memory)

    def _inner_block_step(self, low, inj_in, sa_in_tup, sm_in_tup, low_m2, low_m3):
        return self.block.forward_tuples(low, inj_in, self.inner, sa_in_tup, sm_in_tup, low_m2, low_m3)

    def _outer_block_step(self, high, low, sa_out_tup, sm_out_tup, high_m2, high_m3):
        return self.block.forward_tuples(high, low, self.outer, sa_out_tup, sm_out_tup, high_m2, high_m3)

    def _cycle_tuples(self, high, low, sa_out_tup, sm_out_tup, high_m2, high_m3, embedding):
        sa_in_tup = self.inner.attn_cell.init_state_tuples(low)
        sm_in_tup = self.inner.mlp_cell.init_state_tuples(low)
        low_m2 = torch.zeros_like(low)
        low_m3 = torch.zeros_like(low)
        inj_in = high + embedding
        in_fn = self._compiled_inner_block if self._compiled_inner_block is not None else self._inner_block_step
        out_fn = self._compiled_outer_block if self._compiled_outer_block is not None else self._outer_block_step
        for _ in range(self.config.l_cycles):
            prev_low = low
            low, sa_in_tup, sm_in_tup = in_fn(low, inj_in, sa_in_tup, sm_in_tup, low_m2, low_m3)
            low_m3, low_m2 = low_m2, prev_low
        prev_high = high
        high, sa_out_tup, sm_out_tup = out_fn(high, low, sa_out_tup, sm_out_tup, high_m2, high_m3)
        return high, low, sa_out_tup, sm_out_tup, prev_high, high_m2

    def forward(self, inputs, state=None):
        if state is None:
            state = self.initial_state(len(inputs))
        high, low, S_out_a, S_out_m, high_m2, high_m3 = state
        sa_tup = S_out_a.float().unbind(dim=-2)
        sm_tup = S_out_m.float().unbind(dim=-2)

        embedding = F.embedding(inputs, self.embedding.to(self.dtype))
        prefix = F.pad(self.prefix.expand(len(inputs), -1).to(self.dtype), (0, 15 * self.config.hidden_size))
        prefix = prefix.reshape(len(inputs), 16, self.config.hidden_size)
        embedding = math.sqrt(self.config.hidden_size) * torch.cat((prefix, embedding), dim=1)

        with torch.no_grad():
            for _ in range(self.config.h_cycles - 1):
                high, low, sa_tup, sm_tup, high_m2, high_m3 = self._cycle_tuples(
                    high, low, sa_tup, sm_tup, high_m2, high_m3, embedding
                )
        high, low, sa_tup, sm_tup, high_m2, high_m3 = self._cycle_tuples(
            high, low, sa_tup, sm_tup, high_m2, high_m3, embedding
        )
        logits = self.head(high)[:, 16:]
        S_out_a_new = torch.stack(sa_tup, dim=-2)
        S_out_m_new = torch.stack(sm_tup, dim=-2)
        return logits, tuple(
            x.detach() for x in (high, low, S_out_a_new, S_out_m_new, high_m2, high_m3)
        )


def compile_model(raw_model, device):
    # At D=192, T=52, tuple-fused A6 runs 800 steps in ~50s without multi-minute Inductor loop compilation;
    # compile only the stateless Transformer sublayers for fast kernel fusion (<8s compile).
    if device.type == 'cuda':
        for layer in raw_model.block.layers:
            layer.attention = torch.compile(layer.attention, backend='inductor')
    return raw_model


def strip_orig_mod(state_dict):
    return {k.replace('._orig_mod', ''): v for k, v in state_dict.items()}


def loss_function(logits, labels):
    x = logits.double()
    positive = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    log_probability = (positive / positive.sum(-1, keepdim=True)).log()
    return -log_probability.gather(-1, labels.unsqueeze(-1)).mean()
