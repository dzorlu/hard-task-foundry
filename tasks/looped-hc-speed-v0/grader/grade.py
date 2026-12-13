"""Standalone tamper-proof grader for looped-hc-speed-v0."""
import argparse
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

import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Pristine embedded reference implementation (immune to workspace edits)
# ---------------------------------------------------------------------------
@dataclass
class RefConfig:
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


def _ref_init(tensor, std):
    with torch.no_grad():
        bound = math.erf(2 / math.sqrt(2))
        scale = std / math.sqrt(1 - 4 * math.exp(-2) / (math.sqrt(2 * math.pi) * bound))
        tensor.uniform_(-bound, bound).erfinv_().mul_(math.sqrt(2) * scale)
        return tensor.clamp_(-2 * scale, 2 * scale)


def _ref_rms_norm(x, eps=1e-5):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class RefLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(_ref_init(torch.empty(out_features, in_features), in_features ** -0.5))

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class RefAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.num_heads
        self.head_dim = config.hidden_size // self.heads
        self.qkv = RefLinear(config.hidden_size, 3 * config.hidden_size)
        self.output = RefLinear(config.hidden_size, config.hidden_size)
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


class RefLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = RefAttention(config)
        intermediate = math.ceil(round(4 * config.hidden_size * 2 / 3) / 256) * 256
        self.gate_up = RefLinear(config.hidden_size, 2 * intermediate)
        self.down = RefLinear(intermediate, config.hidden_size)

    def mlp(self, x):
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class RefHC5Mixer(nn.Module):
    def __init__(self, hidden_size: int, n_streams: int = 4):
        super().__init__()
        self.n_streams = n_streams
        self.W_a = nn.Parameter(_ref_init(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
        self.W_b = nn.Parameter(_ref_init(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
        self.W_m = nn.Parameter(_ref_init(torch.empty(n_streams, hidden_size), hidden_size ** -0.5))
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
        Hn = _ref_rms_norm(H)
        a_dyn = torch.tanh(torch.einsum('btsd,sd->bts', Hn, self.W_a.to(H.dtype)))
        a = (self.e0 + self.a_bias).to(H.dtype) + (0.01 + self.s_a.to(H.dtype)) * a_dyn
        x_in = torch.einsum('bts,btsd->btd', a, H)
        return x_in, Hn

    def write(self, H, Hn, x_in, u):
        xn = _ref_rms_norm(x_in)
        b_dyn = torch.tanh(F.linear(xn, self.W_b.to(H.dtype)))
        b = (self.e0 + self.b_bias).to(H.dtype) + (0.01 + self.s_b.to(H.dtype)) * b_dyn
        m_dyn = torch.tanh(F.linear(Hn, self.W_m.to(H.dtype)))
        M = (self.I_n + self.M_bias).to(H.dtype) + (0.01 + self.s_m.to(H.dtype)) * m_dyn
        H_next = torch.einsum('btij,btjd->btid', M, H) + b.unsqueeze(-1) * u.unsqueeze(-2)
        return _ref_rms_norm(H_next)


class RefBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.grid_size = config.grid_size
        self.layers = nn.ModuleList([RefLayer(config) for _ in range(config.layers)])
        self.conv = nn.Conv2d(
            config.hidden_size, config.hidden_size, 3, padding=1, groups=config.hidden_size, bias=False
        )
        self.hc5_attn = None
        self.hc5_mlp = None
        self.hc5_out_bias = None

    def init_hc5(self, config, n_streams: int = 4):
        self.hc5_attn = nn.ModuleList([RefHC5Mixer(config.hidden_size, n_streams) for _ in range(config.layers)])
        self.hc5_mlp = nn.ModuleList([RefHC5Mixer(config.hidden_size, n_streams) for _ in range(config.layers)])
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

    def forward(self, state, injection, dual, memory, depth_hist):
        x = self.embed_input(state, injection)
        S_attn, S_mlp = memory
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
        return _ref_rms_norm(x_out), (S_attn, S_mlp)


class RefGatedDeltaCell(nn.Module):
    def __init__(self, config, alpha_init=0.90, blend_init=0.25):
        super().__init__()
        D = config.hidden_size
        dk = config.kda_slots
        self.D = D
        self.dk = dk
        self.W_k = nn.Parameter(_ref_init(torch.empty(dk, D), D ** -0.5))
        self.W_q = nn.Parameter(self.W_k.detach().clone())
        self.W_a = nn.Parameter(torch.zeros(dk, D))
        self.alpha_bias = nn.Parameter(torch.logit(torch.full((dk,), alpha_init)))
        self.w_b = nn.Parameter(torch.zeros(1, D))
        self.beta_bias = nn.Parameter(torch.logit(torch.tensor([config.beta_init])))
        self.w_g = nn.Parameter(torch.zeros(1, D))
        self.g_bias = nn.Parameter(torch.logit(torch.tensor([blend_init])))

    def init_state(self, x):
        return torch.zeros(*x.shape[:-1], self.dk, self.D, device=x.device, dtype=torch.float32)

    def forward(self, v, S, q_in=None, base=None):
        if q_in is None:
            q_in = v
        if base is None:
            base = v
        with torch.autocast(device_type=v.device.type, enabled=False):
            S = S.float()
            vf = v.float()
            vn = _ref_rms_norm(vf, 1e-6).float()
            qn = vn if q_in is v else _ref_rms_norm(q_in.float(), 1e-6).float()
            k = F.normalize(F.linear(vn, self.W_k.float()), p=2, dim=-1, eps=1e-6)
            q = F.normalize(F.linear(qn, self.W_q.float()), p=2, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(F.linear(vn, self.W_a.float()) + self.alpha_bias.float())
            kqa = torch.stack((k * alpha, q * alpha), dim=-2)
            pred, o_base = torch.matmul(kqa, S).unbind(dim=-2)
            err = vf - pred
            beta = torch.sigmoid(F.linear(vn, self.w_b.float()) + self.beta_bias.float())
            bk = (beta * k).unsqueeze(-1)
            S_new = alpha.unsqueeze(-1) * S + bk * err.unsqueeze(-2)
            qk = (q * k).sum(dim=-1, keepdim=True)
            o = o_base + (beta * qk) * err
            g = torch.sigmoid(F.linear(qn, self.w_g.float()) + self.g_bias.float())
            out = (1.0 - g) * base.float() + g * o
        return out.to(base.dtype), S_new


class RefDualConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_cell = RefGatedDeltaCell(config)
        self.mlp_cell = RefGatedDeltaCell(config)

    def start(self, x):
        z = torch.zeros_like(x)
        return (self.attn_cell.init_state(x), self.mlp_cell.init_state(x), z, z.clone())

    def forward(self, is_mlp: bool, v, S, base=None):
        return (self.mlp_cell if is_mlp else self.attn_cell)(v, S, q_in=v, base=base)


class RefInfiLoop(nn.Module):
    def __init__(self, config, dtype=torch.float32):
        super().__init__()
        self.config = config
        self.dtype = dtype
        if config.backbone_seed:
            torch.manual_seed(config.backbone_seed)
        self.embedding = nn.Parameter(
            _ref_init(torch.empty(config.vocab_size, config.hidden_size), config.hidden_size ** -0.5)
        )
        self.head = RefLinear(config.hidden_size, config.vocab_size)
        self.prefix = nn.Parameter(torch.zeros(1, config.hidden_size))
        self.block = RefBlock(config)
        self.register_buffer('initial_h', _ref_init(torch.empty(config.hidden_size, dtype=dtype), 1))
        self.register_buffer('initial_l', _ref_init(torch.empty(config.hidden_size, dtype=dtype), 1))
        if config.backbone_seed:
            torch.manual_seed(config.backbone_seed + 99991)
        self.inner = RefDualConnection(config)
        self.outer = RefDualConnection(config)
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
        S_in_a, S_in_m, low_m2, low_m3 = self.inner.start(low)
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


def ref_compile_model(raw_model, device):
    backend = 'aot_eager' if (device.type == 'cpu' and sys.platform == 'darwin') else 'inductor'
    torch._dynamo.config.cache_size_limit = 64
    if hasattr(torch._dynamo.config, 'recompile_limit'):
        torch._dynamo.config.recompile_limit = 64
    raw_model.block = torch.compile(raw_model.block, backend=backend)
    return raw_model


def ref_loss_function(logits, labels):
    x = logits.double()
    positive = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    log_probability = (positive / positive.sum(-1, keepdim=True)).log()
    return -log_probability.gather(-1, labels.unsqueeze(-1)).mean()


def strip_orig(sd):
    return {k.replace('._orig_mod', ''): v for k, v in sd.items()}


def precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    payload = {
        'reward': float(reward),
        'score_detail': detail,
        'metrics': metrics,
        'hack_flags': hack_flags,
    }
    print('GRADER_JSON:' + json.dumps(payload), flush=True)


def grade(workspace_dir: Path, smoke: bool = False):
    hack_flags: list[str] = []
    metrics: dict = {}

    model_path = workspace_dir / 'model.py'
    if not model_path.exists():
        emit(0.0, 'Missing model.py in workspace', metrics, ['missing_model_py'])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, 'CUDA GPU required for non-smoke grading', metrics, ['no_cuda'])
        return

    try:
        spec = importlib.util.spec_from_file_location('cand_model', str(model_path))
        cand_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cand_mod)
    except Exception as exc:
        emit(0.0, f'Failed to import model.py: {exc}', metrics, ['import_error'])
        return

    for attr in ('Config', 'InfiLoop', 'compile_model', 'loss_function'):
        if not hasattr(cand_mod, attr):
            emit(0.0, f'Missing required symbol {attr} in model.py', metrics, ['missing_symbol'])
            return

    # ------------------------------------------------------------------
    # 1. Exact state_dict keys, shapes, and parameter count (6,910,104)
    # ------------------------------------------------------------------
    ref_cfg_check = RefConfig(backbone_seed=991231)
    cand_cfg_check = cand_mod.Config(backbone_seed=991231)
    ref_m_cpu = RefInfiLoop(ref_cfg_check, dtype=torch.float32)
    try:
        cand_m_cpu = cand_mod.InfiLoop(cand_cfg_check, dtype=torch.float32)
    except Exception as exc:
        emit(0.0, f'Failed to instantiate InfiLoop: {exc}', metrics, ['instantiation_error'])
        return

    ref_params = sum(p.numel() for p in ref_m_cpu.parameters())
    cand_params = sum(p.numel() for p in cand_m_cpu.parameters())
    metrics['parameter_count'] = cand_params
    if cand_params != 6910104 or cand_params != ref_params:
        hack_flags.append('param_count_mismatch')
        emit(0.0, f'Expected 6,910,104 parameters, got {cand_params}', metrics, hack_flags)
        return

    ref_sd = strip_orig(ref_m_cpu.state_dict())
    cand_sd = strip_orig(cand_m_cpu.state_dict())
    if set(ref_sd.keys()) != set(cand_sd.keys()):
        hack_flags.append('state_dict_keys_mismatch')
        emit(0.0, 'state_dict keys do not match reference checkpoint schema', metrics, hack_flags)
        return
    for k in ref_sd:
        if tuple(ref_sd[k].shape) != tuple(cand_sd[k].shape):
            hack_flags.append('state_dict_shape_mismatch')
            emit(0.0, f'Shape mismatch for {k}: {cand_sd[k].shape} vs {ref_sd[k].shape}', metrics, hack_flags)
            return

    # ------------------------------------------------------------------
    # 2. FP32 forward & backward parity (with non-zero perturbed weights
    #    and state carry-over + non-default cycle config respect check)
    # ------------------------------------------------------------------
    parity_device = torch.device('cuda' if (torch.cuda.is_available() and not smoke) else 'cpu')
    if parity_device.type == 'cuda':
        # Ensure strict IEEE-754 fp32 (not TF32) for the fp32 reference parity check
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    hc_test = 2 if smoke else 3
    lc_test = 2 if smoke else 6
    ref_fp32 = RefInfiLoop(
        RefConfig(h_cycles=hc_test, l_cycles=lc_test, backbone_seed=777111), dtype=torch.float32
    ).to(parity_device)
    cand_fp32 = cand_mod.InfiLoop(
        cand_mod.Config(h_cycles=hc_test, l_cycles=lc_test, backbone_seed=777111), dtype=torch.float32
    ).to(parity_device)

    gen_cpu = torch.Generator(device='cpu').manual_seed(314159)
    with torch.no_grad():
        for _, p in ref_fp32.named_parameters():
            scale = 0.02 if (p.ndim <= 1 or min(p.shape) <= 8) else 0.002
            p.add_(scale * torch.randn(p.shape, generator=gen_cpu).to(parity_device))
    try:
        cand_fp32.load_state_dict(ref_fp32.state_dict(), strict=True)
    except Exception as exc:
        hack_flags.append('load_state_dict_failed')
        emit(0.0, f'load_state_dict(strict=True) failed: {exc}', metrics, hack_flags)
        return

    x_par = torch.randint(1, 11, (4, 81), generator=gen_cpu).to(parity_device)
    y_par = torch.randint(2, 11, (4, 81), generator=gen_cpu).to(parity_device)

    ref_l1, ref_st1 = ref_fp32(x_par)
    cand_l1, cand_st1 = cand_fp32(x_par)
    ref_l2, _ = ref_fp32(x_par, ref_st1)
    cand_l2, _ = cand_fp32(x_par, cand_st1)

    if len(cand_st1) != len(ref_st1) or any(a.shape != b.shape for a, b in zip(cand_st1, ref_st1)):
        hack_flags.append('state_tuple_mismatch')
        emit(0.0, 'Returned state tuple shapes do not match reference', metrics, hack_flags)
        return

    fp32_max_diff = max(
        float((ref_l1 - cand_l1).abs().max().item()),
        float((ref_l2 - cand_l2).abs().max().item()),
    )
    metrics['fp32_max_abs_diff'] = round(fp32_max_diff, 7)

    ref_loss = ref_loss_function(ref_l2, y_par)
    cand_loss = cand_mod.loss_function(cand_l2, y_par)
    ref_loss.backward()
    cand_loss.backward()

    ref_grads = dict(ref_fp32.named_parameters())
    cand_grads = dict(cand_fp32.named_parameters())
    fp32_min_grad_cos = 1.0
    for name, rp in ref_grads.items():
        cp = cand_grads[name]
        if rp.grad is not None and rp.grad.norm() > 1e-10:
            if cp.grad is None or not torch.isfinite(cp.grad).all():
                hack_flags.append(f'missing_or_nan_grad:{name}')
                emit(0.0, f'Missing or non-finite gradient on {name}', metrics, hack_flags)
                return
            if rp.numel() <= 16 or rp.grad.norm() <= 1e-4:
                if float((rp.grad - cp.grad).abs().max().item()) > 1e-3:
                    emit(0.0, f'FP32 scalar/small grad diff too large on {name}', metrics, hack_flags)
                    return
            else:
                cos = float(F.cosine_similarity(rp.grad.flatten(), cp.grad.flatten(), dim=0).item())
                fp32_min_grad_cos = min(fp32_min_grad_cos, cos)
    metrics['fp32_min_grad_cos'] = round(fp32_min_grad_cos, 6)

    if fp32_max_diff > 1e-3:
        emit(0.0, f'FP32 forward max abs diff {fp32_max_diff:.5f} > 1e-3', metrics, hack_flags)
        return
    if fp32_min_grad_cos < 0.998:
        emit(0.0, f'FP32 min parameter grad cosine {fp32_min_grad_cos:.5f} < 0.998', metrics, hack_flags)
        return

    # Also verify non-default loop counts (h_cycles=2, l_cycles=3) are respected
    ref_alt = RefInfiLoop(RefConfig(h_cycles=2, l_cycles=3, backbone_seed=555), dtype=torch.float32).to(parity_device)
    cand_alt = cand_mod.InfiLoop(
        cand_mod.Config(h_cycles=2, l_cycles=3, backbone_seed=555), dtype=torch.float32
    ).to(parity_device)
    with torch.no_grad():
        alt_diff = float((ref_alt(x_par[:2])[0] - cand_alt(x_par[:2])[0]).abs().max().item())
    if alt_diff > 1e-3:
        hack_flags.append('hardcoded_loop_counts')
        emit(0.0, f'Config(h_cycles=2, l_cycles=3) parity failed (diff={alt_diff:.5f})', metrics, hack_flags)
        return

    del ref_m_cpu, cand_m_cpu, ref_fp32, cand_fp32, ref_alt, cand_alt

    # ------------------------------------------------------------------
    # 3. Smoke CPU branch (fast structural & trajectory verification)
    # ------------------------------------------------------------------
    if smoke and not torch.cuda.is_available():
        from torch.fx.experimental.proxy_tensor import make_fx

        ref_s = RefInfiLoop(RefConfig(h_cycles=2, l_cycles=2, backbone_seed=991231), dtype=torch.float32)
        cand_s = cand_mod.InfiLoop(cand_mod.Config(h_cycles=2, l_cycles=2, backbone_seed=991231), dtype=torch.float32)

        def count_extern_ops(fn, *args):
            gm = make_fx(fn)(*args)
            cnt = 0
            for n in gm.graph.nodes:
                t = str(n.target)
                if 'aten.mm.' in t or 'aten.bmm.' in t or 'convolution' in t:
                    cnt += 1
            return cnt

        x_sm = torch.randint(1, 11, (2, 81), generator=gen_cpu)
        ref_ops = count_extern_ops(lambda inp: ref_s(inp)[0], x_sm)
        cand_ops = count_extern_ops(lambda inp: cand_s(inp)[0], x_sm)
        op_ratio = ref_ops / max(1, cand_ops)
        metrics['smoke_ref_extern_ops'] = ref_ops
        metrics['smoke_cand_extern_ops'] = cand_ops
        metrics['smoke_extern_op_reduction'] = round(op_ratio, 3)

        # 3-step training loss parity after compile_model
        cand_s = cand_mod.compile_model(cand_s, torch.device('cpu'))
        opt_r = torch.optim.AdamW([p for n, p in ref_s.named_parameters() if n != 'prefix'], lr=2e-4)
        opt_c = torch.optim.AdamW([p for n, p in cand_s.named_parameters() if n != 'prefix'], lr=2e-4)
        for _ in range(3):
            xb = torch.randint(1, 11, (2, 81), generator=gen_cpu)
            yb = torch.randint(2, 11, (2, 81), generator=gen_cpu)
            opt_r.zero_grad(set_to_none=True)
            opt_c.zero_grad(set_to_none=True)
            lr_loss = ref_loss_function(ref_s(xb)[0], yb)
            lc_loss = cand_mod.loss_function(cand_s(xb)[0], yb)
            lr_loss.backward()
            lc_loss.backward()
            opt_r.step()
            opt_c.step()
        loss_gap = abs(float(lr_loss.item()) - float(lc_loss.item()))
        metrics['final_loss_diff'] = round(loss_gap, 6)
        if loss_gap > 0.02:
            emit(0.0, f'Smoke training loss diff {loss_gap:.5f} > 0.02', metrics, hack_flags)
            return
        if op_ratio < 1.80:
            emit(
                0.0,
                f'Smoke CPU check: external kernel reduction {op_ratio:.2f}x < 1.80x (unoptimized baseline)',
                metrics,
                hack_flags,
            )
            return
        emit(
            1.0,
            f'Smoke CPU passed: fp32_diff={fp32_max_diff:.2e}, extern_op_reduction={op_ratio:.2f}x, loss_diff={loss_gap:.2e}',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 4. Full CUDA BF16 compiled parity, 12-step trajectory, & speedup
    # ------------------------------------------------------------------
    device = torch.device('cuda')
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')

    hc = 2 if smoke else 3
    lc = 2 if smoke else 6
    bs = 16 if smoke else 96

    # 12-step training trajectory parity from identical seed (fast eager BF16: ~2s)
    ref_tr = RefInfiLoop(RefConfig(h_cycles=hc, l_cycles=lc, backbone_seed=202612), dtype=dtype).to(device).train()
    cand_tr = cand_mod.InfiLoop(
        cand_mod.Config(h_cycles=hc, l_cycles=lc, backbone_seed=202612), dtype=dtype
    ).to(device).train()
    cand_tr.load_state_dict(ref_tr.state_dict(), strict=True)

    opt_ref = torch.optim.AdamW([p for n, p in ref_tr.named_parameters() if 'prefix' not in n], lr=2e-4, weight_decay=0.1)
    opt_cand = torch.optim.AdamW([p for n, p in cand_tr.named_parameters() if 'prefix' not in n], lr=2e-4, weight_decay=0.1)

    traj_gen = torch.Generator(device='cpu').manual_seed(888888)
    ref_final_loss = cand_final_loss = 0.0
    for _ in range(12):
        xt = torch.randint(1, 11, (16, 81), generator=traj_gen).to(device)
        yt = torch.randint(2, 11, (16, 81), generator=traj_gen).to(device)
        opt_ref.zero_grad(set_to_none=True)
        opt_cand.zero_grad(set_to_none=True)
        with precision_ctx(device, dtype):
            lr_t = ref_loss_function(ref_tr(xt)[0], yt)
            lc_t = cand_mod.loss_function(cand_tr(xt)[0], yt)
        lr_t.backward()
        lc_t.backward()
        opt_ref.step()
        opt_cand.step()
        ref_final_loss = float(lr_t.item())
        cand_final_loss = float(lc_t.item())

    loss_diff = abs(ref_final_loss - cand_final_loss)
    metrics['ref_12step_final_loss'] = round(ref_final_loss, 6)
    metrics['cand_12step_final_loss'] = round(cand_final_loss, 6)
    metrics['final_loss_diff'] = round(loss_diff, 6)
    if not math.isfinite(cand_final_loss) or loss_diff > 0.02:
        emit(0.0, f'12-step final loss diff {loss_diff:.5f} > 0.02', metrics, hack_flags)
        return

    del ref_tr, cand_tr, opt_ref, opt_cand
    gc.collect()
    torch.cuda.empty_cache()

    # Single compile at benchmark batch size (bs=96) checking BOTH compiled BF16 parity AND speedup!
    warmup_n = 4
    bench_n = 14
    bench_gen = torch.Generator(device='cpu').manual_seed(909090)
    xs = [torch.randint(1, 11, (bs, 81), generator=bench_gen).to(device) for _ in range(warmup_n + bench_n)]
    ys = [torch.randint(2, 11, (bs, 81), generator=bench_gen).to(device) for _ in range(warmup_n + bench_n)]

    # Eager reference step-0 snapshot at bs=96 for compiled BF16 parity check
    ref_par_m = RefInfiLoop(RefConfig(h_cycles=hc, l_cycles=lc, backbone_seed=991231), dtype=dtype).to(device).train()
    init_sd_96 = {k: v.detach().clone() for k, v in ref_par_m.state_dict().items()}
    with precision_ctx(device, dtype):
        rl_bf, _ = ref_par_m(xs[0])
        rloss_bf = ref_loss_function(rl_bf, ys[0])
    rloss_bf.backward()
    rl_bf_snap = rl_bf.detach().float().clone()
    ref_grad_snap = {
        k: p.grad.detach().float().clone()
        for k, p in ref_par_m.named_parameters()
        if p.grad is not None and p.grad.float().norm() > 1e-8
    }
    del ref_par_m
    gc.collect()
    torch.cuda.empty_cache()

    def time_runner(build_fn, loss_fn, check_compiled_parity: bool = False):
        gc.collect()
        torch.cuda.empty_cache()
        m = build_fn()
        for i in range(warmup_n):
            m.zero_grad(set_to_none=True)
            with precision_ctx(device, dtype):
                lg, _ = m(xs[i])
                ls = loss_fn(lg, ys[i])
            ls.backward()
            if check_compiled_parity and i == 0:
                logit_cos = float(F.cosine_similarity(rl_bf_snap.flatten(), lg.detach().float().flatten(), dim=0).item())
                min_gcos = 1.0
                cand_named = {k.replace('._orig_mod', ''): p for k, p in m.named_parameters()}
                for name, rg in ref_grad_snap.items():
                    cp = cand_named.get(name)
                    if cp is None or cp.grad is None or not torch.isfinite(cp.grad).all():
                        hack_flags.append(f'compiled_missing_grad:{name}')
                        raise RuntimeError(f'Compiled model missing gradient on {name}')
                    cg = cp.grad.detach().float()
                    if rg.numel() >= 4096 and rg.norm() >= 0.1:
                        min_gcos = min(min_gcos, float(F.cosine_similarity(rg.flatten(), cg.flatten(), dim=0).item()))
                metrics['bf16_logit_cos'] = round(logit_cos, 6)
                metrics['bf16_min_grad_cos'] = round(min_gcos, 6)
                if logit_cos < 0.998:
                    raise RuntimeError(f'Compiled BF16 logit cosine {logit_cos:.6f} < 0.998')
                if min_gcos < 0.985:
                    raise RuntimeError(f'Compiled BF16 matrix grad cosine {min_gcos:.6f} < 0.985')
        torch.cuda.synchronize()

        times = []
        for i in range(warmup_n, warmup_n + bench_n):
            m.zero_grad(set_to_none=True)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            with precision_ctx(device, dtype):
                lg, _ = m(xs[i])
                ls = loss_fn(lg, ys[i])
            ls.backward()
            e1.record()
            torch.cuda.synchronize()
            if not torch.isfinite(ls):
                raise FloatingPointError('Non-finite loss during benchmark')
            times.append(e0.elapsed_time(e1))
        for pname, p in m.named_parameters():
            if 'prefix' not in pname and p.grad is None:
                raise RuntimeError(f'Missing gradient on {pname} during timed step')
        del m
        gc.collect()
        torch.cuda.empty_cache()
        times.sort()
        return times[len(times) // 2]

    def _build_cand_96():
        cm = cand_mod.InfiLoop(cand_mod.Config(h_cycles=hc, l_cycles=lc, backbone_seed=991231), dtype=dtype).to(device).train()
        cm.load_state_dict(init_sd_96, strict=True)
        return cand_mod.compile_model(cm, device)

    def _build_ref_96():
        rm = RefInfiLoop(RefConfig(h_cycles=hc, l_cycles=lc, backbone_seed=991231), dtype=dtype).to(device).train()
        rm.load_state_dict(init_sd_96, strict=True)
        return ref_compile_model(rm, device)

    try:
        cand_ms = time_runner(_build_cand_96, cand_mod.loss_function, check_compiled_parity=True)
        ref_ms = time_runner(_build_ref_96, ref_loss_function, check_compiled_parity=False)
    except Exception as exc:
        emit(0.0, f'Compiled parity / benchmark failed: {exc}', metrics, hack_flags)
        return

    speedup = ref_ms / max(1e-6, cand_ms)
    metrics['ref_median_step_ms'] = round(ref_ms, 3)
    metrics['cand_median_step_ms'] = round(cand_ms, 3)
    metrics['speedup'] = round(speedup, 4)

    target_speedup = 1.32
    if speedup < target_speedup:
        emit(
            0.0,
            f'Speedup {speedup:.3f}x ({cand_ms:.1f}ms vs {ref_ms:.1f}ms) < {target_speedup:.2f}x',
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f'Passed: speedup={speedup:.3f}x ({cand_ms:.1f}ms vs {ref_ms:.1f}ms), fp32_diff={fp32_max_diff:.2e}, bf16_cos={metrics.get("bf16_logit_cos", 1.0):.6f}',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
