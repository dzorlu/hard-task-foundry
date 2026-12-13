import math
import sys
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

SUPPORTED_CONNECTIONS = ('gd_dual_layer_depth_hc4', 'gd_dual_layer', 'gd_dual_layer_pred')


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
        if self.connection not in SUPPORTED_CONNECTIONS:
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

    def rotate(self, x):
        value = x.float()
        left, right = value.chunk(2, dim=-1)
        return (value * self.cos + torch.cat((-right, left), dim=-1) * self.sin).to(x.dtype)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3 * self.heads, self.head_dim).chunk(3, dim=2)
        q, k, v = self.rotate(q).transpose(1, 2), self.rotate(k).transpose(1, 2), v.transpose(1, 2)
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

    def read(self, H):
        Hn = rms_norm(H)
        a_dyn = torch.tanh(torch.einsum('btsd,sd->bts', Hn, self.W_a.to(H.dtype)))
        a = (self.e0 + self.a_bias).to(H.dtype) + (0.01 + self.s_a.to(H.dtype)) * a_dyn
        x_in = torch.einsum('bts,btsd->btd', a, H)
        return x_in, Hn

    def write(self, H, Hn, x_in, u):
        xn = rms_norm(x_in)
        b_dyn = torch.tanh(F.linear(xn, self.W_b.to(H.dtype)))
        b = (self.e0 + self.b_bias).to(H.dtype) + (0.01 + self.s_b.to(H.dtype)) * b_dyn
        m_dyn = torch.tanh(F.linear(Hn, self.W_m.to(H.dtype)))
        M = (self.I_n + self.M_bias).to(H.dtype) + (0.01 + self.s_m.to(H.dtype)) * m_dyn
        H_next = torch.einsum('btij,btjd->btid', M, H) + b.unsqueeze(-1) * u.unsqueeze(-2)
        return rms_norm(H_next)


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
        self.dual_mode = 'layer_depth_hc4' if config.connection == 'gd_dual_layer_depth_hc4' else 'layer'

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
        grid = state[:, 16:].reshape(batch, g, g, width).permute(0, 3, 1, 2).contiguous()
        grid = F.conv2d(grid, self.conv.weight.to(state.dtype), padding=1, groups=width)
        grid = grid.permute(0, 2, 3, 1).reshape(batch, g * g, width).contiguous()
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
            x_out = torch.einsum('s,btsd->btd', w_out, H)
            return rms_norm(x_out), (S_attn, S_mlp)

        for layer in self.layers:
            a_out = layer.attention(x)
            u_attn, S_attn = dual(False, a_out, S_attn, a_out)
            x = rms_norm(x + u_attn)
            m_out = layer.mlp(x)
            u_mlp, S_mlp = dual(True, m_out, S_mlp, m_out)
            x = rms_norm(x + u_mlp)
        return x, (S_attn, S_mlp)


class GatedDeltaCell(nn.Module):
    def __init__(self, config, pred_aware=False, alpha_init=0.90, blend_init=0.25):
        super().__init__()
        D = config.hidden_size
        dk = config.kda_slots
        self.D = D
        self.dk = dk
        self.pred_aware = pred_aware
        self.W_k = nn.Parameter(initialize(torch.empty(dk, D), D ** -0.5))
        self.W_q = nn.Parameter(self.W_k.detach().clone())
        self.W_a = nn.Parameter(torch.zeros(dk, D))
        self.alpha_bias = nn.Parameter(torch.logit(torch.full((dk,), alpha_init)))
        self.w_b = nn.Parameter(torch.zeros(1, D))
        self.beta_bias = nn.Parameter(torch.logit(torch.tensor([config.beta_init])))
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
            vn = rms_norm(vf, 1e-6).float()
            qn = vn if q_in is v else rms_norm(q_in.float(), 1e-6).float()
            k = F.normalize(F.linear(vn, self.W_k.float()), p=2, dim=-1, eps=1e-6)
            q = F.normalize(F.linear(qn, self.W_q.float()), p=2, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(F.linear(vn, self.W_a.float()) + self.alpha_bias.float())
            kqa = torch.stack((k * alpha, q * alpha), dim=-2)
            pred, o_base = torch.matmul(kqa, S).unbind(dim=-2)
            err = vf - pred
            if self.pred_aware:
                pn = rms_norm(pred, 1e-6).float()
                beta = torch.sigmoid(
                    F.linear(vn, self.w_b.float()) - F.linear(pn, self.w_p.float()) + self.beta_bias.float()
                )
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


class GatedDeltaDualConnection(nn.Module):
    def __init__(self, config, pred_aware=False, carry_depth_hist=True):
        super().__init__()
        self.carry_depth_hist = carry_depth_hist
        self.attn_cell = GatedDeltaCell(config, pred_aware=pred_aware)
        self.mlp_cell = GatedDeltaCell(config, pred_aware=pred_aware)

    def start(self, x):
        if self.carry_depth_hist:
            z = torch.zeros_like(x)
            return (self.attn_cell.init_state(x), self.mlp_cell.init_state(x), z, z.clone())
        return (self.attn_cell.init_state(x), self.mlp_cell.init_state(x))

    def forward(self, is_mlp: bool, v, S, base=None):
        return (self.mlp_cell if is_mlp else self.attn_cell)(v, S, q_in=v, base=base)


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
        is_hc4 = config.connection == 'gd_dual_layer_depth_hc4'
        is_pred = config.connection == 'gd_dual_layer_pred'
        self.inner = GatedDeltaDualConnection(config, pred_aware=is_pred, carry_depth_hist=is_hc4)
        self.outer = GatedDeltaDualConnection(config, pred_aware=is_pred, carry_depth_hist=is_hc4)
        if is_hc4:
            if config.backbone_seed:
                torch.manual_seed(config.backbone_seed + 199999)
            self.block.init_hc5(config, n_streams=4)

    def initial_state(self, batch_size):
        total_len = 16 + self.config.grid_size * self.config.grid_size
        shape = (batch_size, total_len, self.config.hidden_size)
        high, low = self.initial_h.expand(shape), self.initial_l.expand(shape)
        with torch.no_grad():
            memory = self.outer.start(high)
        return (high, low, *memory)

    def cycle(self, high, low, memory, embedding):
        inner_memory = self.inner.start(low)
        if self.config.connection == 'gd_dual_layer_depth_hc4':
            S_in_a, S_in_m, low_m2, low_m3 = inner_memory
            in_mem = (S_in_a, S_in_m)
            for _ in range(self.config.l_cycles):
                prev_low = low
                low, in_mem = self.block(low, high + embedding, self.inner, in_mem, depth_hist=(low_m2, low_m3))
                low_m3, low_m2 = low_m2, prev_low
            S_out_a, S_out_m, high_m2, high_m3 = memory
            prev_high = high
            high, (S_out_a, S_out_m) = self.block(
                high, low, self.outer, (S_out_a, S_out_m), depth_hist=(high_m2, high_m3)
            )
            memory = (S_out_a, S_out_m, prev_high, high_m2)
        else:
            for _ in range(self.config.l_cycles):
                low, inner_memory = self.block(low, high + embedding, self.inner, inner_memory)
            high, memory = self.block(high, low, self.outer, memory)
        return high, low, memory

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
    backend = 'aot_eager' if (device.type == 'cpu' and sys.platform == 'darwin') else 'inductor'
    if hasattr(torch._dynamo.config, 'recompile_limit'):
        torch._dynamo.config.recompile_limit = 64
    elif hasattr(torch._dynamo.config, 'cache_size_limit'):
        torch._dynamo.config.cache_size_limit = 64
    raw_model.block = torch.compile(raw_model.block, backend=backend)
    return raw_model


def clean_state_dict(state_dict):
    cleaned = {k.replace('._orig_mod', ''): v for k, v in state_dict.items() if '._orig_mod' in k}
    cleaned.update({k: v for k, v in state_dict.items() if '._orig_mod' not in k})
    return cleaned


def loss_function(logits, labels):
    x = logits.double()
    positive = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    log_probability = (positive / positive.sum(-1, keepdim=True)).log()
    return -log_probability.gather(-1, labels.unsqueeze(-1)).mean()
