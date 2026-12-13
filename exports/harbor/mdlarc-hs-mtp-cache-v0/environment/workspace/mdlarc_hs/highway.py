"""Eager PyTorch baseline for 4-lane HC highway and 8-slot Gated-Delta depth memory."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from .config import rms_norm_no_weight


def loop_extension_shapes(config: Any) -> Dict[str, Tuple[int, ...]]:
    """Return state_dict shapes for loop_hs extension parameters."""
    if config.loop_iterations <= 1 or not getattr(config, "loop_hs", False):
        return {}
    width = int(config.d_model)
    span = int(config.loop_end_layer) - int(config.loop_start_layer)
    sub = 2 * span
    return {
        "loop_hs_hc_wa": (sub, 4, width),
        "loop_hs_hc_wb": (sub, 4, width),
        "loop_hs_hc_wm": (sub, 4, width),
        "loop_hs_hc_abias": (sub, 4),
        "loop_hs_hc_bbias": (sub, 4),
        "loop_hs_hc_mbias": (sub, 4, 4),
        "loop_hs_hc_scales": (sub, 3),
        "loop_hs_out_bias": (4,),
        "loop_hs_gd_w": (sub, 26, width),
        "loop_hs_gd_bias": (sub, 10),
        "loop_hs_gd_scale": (sub,),
    }


def init_loop_hs_parameters(config: Any, *, seed: int = 1729) -> Dict[str, torch.Tensor]:
    """Initialize loop_hs parameters for exact step-0 identity and 2-step full gradient flow."""
    shapes = loop_extension_shapes(config)
    if not shapes:
        return {}
    gen = torch.Generator().manual_seed(int(seed))
    std = float(config.d_model) ** -0.5
    params: Dict[str, torch.Tensor] = {}
    for name, shape in shapes.items():
        if name in ("loop_hs_hc_wa", "loop_hs_hc_wb", "loop_hs_hc_wm"):
            val = torch.randn(shape, generator=gen) * std
        elif name == "loop_hs_gd_w":
            val = torch.zeros(shape)
            wk = torch.randn((shape[0], 8, shape[2]), generator=gen) * std
            wq = torch.randn((shape[0], 8, shape[2]), generator=gen) * std
            val[:, 0:8, :] = wk
            val[:, 8:16, :] = wq
        elif name == "loop_hs_gd_bias":
            val = torch.zeros(shape)
            val[:, 0:8] = math.log(0.90 / 0.10)
            val[:, 8] = math.log(0.55 / 0.45)
            val[:, 9] = math.log(0.25 / 0.75)
        else:
            val = torch.zeros(shape)
        params[name] = val
    return params


def gated_delta_8(
    v: torch.Tensor,
    S: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eager unrolled 8-slot per-token Gated-Delta memory update: (v [..., D], S [..., 8, D]) -> (out, S_new)."""
    orig_shape = v.shape
    D = orig_shape[-1]
    N = v.numel() // D
    with torch.autocast(device_type=v.device.type, enabled=False):
        vf = v.float().reshape(N, D)
        Sf = S.float().reshape(N, 8, D)
        kf = k.float().reshape(N, 8)
        qf = q.float().reshape(N, 8)
        af = alpha.float().reshape(N, 8)
        bf = beta.float().reshape(N, 1)
        gf = g.float().reshape(N, 1)

        pred = torch.zeros_like(vf)
        o_base = torch.zeros_like(vf)
        decayed_slots = []
        for slot in range(8):
            d_slot = af[:, slot : slot + 1] * Sf[:, slot, :]
            decayed_slots.append(d_slot)
            pred = pred + kf[:, slot : slot + 1] * d_slot
            o_base = o_base + qf[:, slot : slot + 1] * d_slot

        err = vf - pred
        be = bf * err
        new_slots = []
        qk = torch.zeros((N, 1), device=v.device, dtype=torch.float32)
        for slot in range(8):
            new_slots.append(decayed_slots[slot] + kf[:, slot : slot + 1] * be)
            qk = qk + qf[:, slot : slot + 1] * kf[:, slot : slot + 1]

        S_new = torch.stack(new_slots, dim=1)
        o = o_base + qk * be
        out = (1.0 - gf) * vf + gf * o
    return out.to(v.dtype).reshape(orig_shape), S_new.to(S.dtype).reshape(*orig_shape[:-1], 8, D)


def hs_gd_step(
    u_raw: torch.Tensor,
    S: torch.Tensor,
    gd_w: torch.Tensor,
    gd_bias: torch.Tensor,
    gd_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sublayer Gated-Delta projection and 8-slot depth-memory update."""
    with torch.autocast(device_type=u_raw.device.type, enabled=False):
        S_f = S.float()
        vf = u_raw.float()
        vn = rms_norm_no_weight(vf, eps=1e-6)
        proj = F.linear(vn, gd_w.float())
        k = F.normalize(proj[..., :8], p=2, dim=-1, eps=1e-6)
        q = F.normalize(proj[..., 8:16], p=2, dim=-1, eps=1e-6)
        bf = gd_bias.float()
        alpha = torch.sigmoid(proj[..., 16:24] + bf[:8])
        beta = torch.sigmoid(proj[..., 24:25] + bf[8:9])
        g_dyn = torch.sigmoid(proj[..., 25:26] + bf[9:10])
        g = gd_scale.float() * g_dyn
        out, S_new = gated_delta_8(u_raw, S_f, k, q, alpha, beta, g)
    return out.to(u_raw.dtype), S_new


def hs_hc_read(
    H: torch.Tensor,
    wa: torch.Tensor,
    abias: torch.Tensor,
    s_a: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read a lane combination from the 4-lane highway H [..., 4, D]."""
    dtype = H.dtype
    Hn = rms_norm_no_weight(H)
    a_dyn = torch.tanh((Hn * wa.to(dtype)).sum(dim=-1))
    a = (0.25 + abias.to(dtype)) + s_a.to(dtype) * a_dyn
    x_in = (a.unsqueeze(-1) * H).sum(dim=-2)
    return x_in, Hn


def hs_hc_write(
    H: torch.Tensor,
    Hn: torch.Tensor,
    x_in: torch.Tensor,
    u: torch.Tensor,
    wb: torch.Tensor,
    wm: torch.Tensor,
    bbias: torch.Tensor,
    mbias: torch.Tensor,
    s_b: torch.Tensor,
    s_m: torch.Tensor,
) -> torch.Tensor:
    """Mix lanes of H [..., 4, D] and write gated sublayer output u [..., D]."""
    dtype = H.dtype
    xn = rms_norm_no_weight(x_in)
    b_dyn = torch.tanh(F.linear(xn, wb.to(dtype)))
    b = (1.0 + bbias.to(dtype)) + s_b.to(dtype) * b_dyn
    m_dyn = torch.tanh(F.linear(Hn, wm.to(dtype)))
    eye = torch.eye(4, device=H.device, dtype=dtype)
    M = (eye + mbias.to(dtype)) + s_m.to(dtype) * m_dyn
    H_mix = torch.matmul(M, H)
    return H_mix + b.unsqueeze(-1) * u.unsqueeze(-2)
