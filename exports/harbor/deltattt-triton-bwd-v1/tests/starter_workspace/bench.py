"""Local validation & competing-baseline benchmark for deltattt-triton-bwd-v1.

Compares three implementations on forward + loss + backward:
  1. Starter sequential tokenwise PyTorch recurrence (1.00x baseline).
  2. Competing blockwise WY PyTorch reference (vectorized C=32 triangular solve + bmm).
  3. Candidate implementation in `deltattt.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from deltattt import DeltaTTTConfig, DeltaTTTLayer, deltattt_forward


def _bench_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def precision_ctx(device: torch.device, dtype: torch.dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def tokenwise_baseline_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    sa0: torch.Tensor,
    sb0: torch.Tensor,
) -> torch.Tensor:
    """Baseline 1 (1.0x): Exact token-by-token sequential PyTorch recurrence."""
    B, H, T, D = q.shape
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        af, bf = alpha.float(), beta.float()
        gaf, gbf = g_a.float(), g_b.float()
        sa = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sa0.ndim == 3 else sa0.float().clone()
        sb = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sb0.ndim == 3 else sb0.float().clone()

        outs: list[torch.Tensor] = []
        for t in range(T):
            kt, vt, qt = kf[:, :, t], vf[:, :, t], qf[:, :, t]
            at = af[:, :, t].unsqueeze(-1)
            bt = bf[:, :, t].unsqueeze(-1)
            dec_a = torch.exp(gaf[:, :, t]).unsqueeze(-1).unsqueeze(-1)
            dec_b = torch.exp(gbf[:, :, t]).unsqueeze(-1).unsqueeze(-1)

            sa_dec = dec_a * sa
            ka_pre = torch.einsum("bhd,bhde->bhe", kt, sa_dec)
            ht = F.silu(ka_pre)
            sa = sa_dec + (at * kt).unsqueeze(-1) * (vt - ka_pre).unsqueeze(-2)

            sb_dec = dec_b * sb
            hb_pre = torch.einsum("bhd,bhde->bhe", ht, sb_dec)
            sb = sb_dec + (bt * ht).unsqueeze(-1) * (vt - hb_pre).unsqueeze(-2)

            rt = F.silu(torch.einsum("bhd,bhde->bhe", qt, sa))
            outs.append(torch.einsum("bhd,bhde->bhe", rt, sb))
        return torch.stack(outs, dim=2).to(q.dtype)


def blockwise_wy_pytorch_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    sa0: torch.Tensor,
    sb0: torch.Tensor,
) -> torch.Tensor:
    """Baseline 2: Competing chunked WY PyTorch reference (C=32 triangular solve + batched GEMMs)."""
    B, H, T, D = q.shape
    BH = B * H
    C = 32
    N = (T + C - 1) // C
    Tp = N * C
    pad = Tp - T
    BHN = BH * N
    idx = torch.arange(C, device=q.device)
    sm = idx[:, None] > idx[None, :]
    cm = idx[:, None] >= idx[None, :]
    eye = torch.eye(C, device=q.device, dtype=torch.float32)

    with torch.autocast(device_type=q.device.type, enabled=False):
        if pad:
            qf = F.pad(q.float(), (0, 0, 0, pad))
            kf = F.pad(k.float(), (0, 0, 0, pad))
            vf = F.pad(v.float(), (0, 0, 0, pad))
            af = F.pad(alpha.float(), (0, pad))
            bf = F.pad(beta.float(), (0, pad))
            gaf = F.pad(g_a.float(), (0, pad))
            gbf = F.pad(g_b.float(), (0, pad))
        else:
            qf, kf, vf = q.float(), k.float(), v.float()
            af, bf, gaf, gbf = alpha.float(), beta.float(), g_a.float(), g_b.float()

        Q = qf.reshape(BHN, C, D)
        K = kf.reshape(BHN, C, D)
        V = vf.reshape(BHN, C, D)
        af_c = af.reshape(BHN, C)
        bf_c = bf.reshape(BHN, C)
        cs_a = gaf.reshape(BHN, C).cumsum(-1)
        cs_b = gbf.reshape(BHN, C).cumsum(-1)
        sa = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone() if sa0.ndim == 3 else sa0.float().reshape(BH, D, D).clone()
        sb = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, D, D).clone() if sb0.ndim == 3 else sb0.float().reshape(BH, D, D).clone()

        Ks = torch.where(sm, torch.exp(torch.where(sm, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0) * torch.bmm(K, K.transpose(1, 2))
        pi_a = torch.exp(cs_a)
        sol_a = torch.linalg.solve_triangular(
            eye + af_c.unsqueeze(-1) * Ks,
            torch.cat((af_c.unsqueeze(-1) * V, (af_c * pi_a).unsqueeze(-1) * K), dim=-1),
            upper=False,
            unitriangular=True,
        )
        wva, wka = sol_a[:, :, :D].view(BH, N, C, D), sol_a[:, :, D:].view(BH, N, C, D)
        pba = torch.exp((cs_a[:, -1:] - cs_a).clamp_max(0.0)).view(BH, N, C, 1)
        pea = torch.exp(cs_a[:, -1]).view(BH, N, 1, 1)
        K4 = K.view(BH, N, C, D)
        sap, ua = [], []
        for c in range(N):
            sap.append(sa)
            u = wva[:, c] - torch.bmm(wka[:, c], sa)
            ua.append(u)
            sa = pea[:, c] * sa + torch.bmm((pba[:, c] * K4[:, c]).transpose(1, 2), u)
        sap_f = torch.stack(sap, dim=1).reshape(BHN, D, D)
        ua_f = torch.stack(ua, dim=1).reshape(BHN, C, D)

        Hm = F.silu(pi_a.unsqueeze(-1) * torch.bmm(K, sap_f) + torch.bmm(Ks, ua_f))
        Qc = torch.where(cm, torch.exp(torch.where(cm, cs_a[:, :, None] - cs_a[:, None, :], 0.0)), 0.0) * torch.bmm(Q, K.transpose(1, 2))
        Rm = F.silu(pi_a.unsqueeze(-1) * torch.bmm(Q, sap_f) + torch.bmm(Qc, ua_f))

        Hs = torch.where(sm, torch.exp(torch.where(sm, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0) * torch.bmm(Hm, Hm.transpose(1, 2))
        pi_b = torch.exp(cs_b)
        sol_b = torch.linalg.solve_triangular(
            eye + bf_c.unsqueeze(-1) * Hs,
            torch.cat((bf_c.unsqueeze(-1) * V, (bf_c * pi_b).unsqueeze(-1) * Hm), dim=-1),
            upper=False,
            unitriangular=True,
        )
        wvb, whb = sol_b[:, :, :D].view(BH, N, C, D), sol_b[:, :, D:].view(BH, N, C, D)
        pbb = torch.exp((cs_b[:, -1:] - cs_b).clamp_max(0.0)).view(BH, N, C, 1)
        peb = torch.exp(cs_b[:, -1]).view(BH, N, 1, 1)
        H4 = Hm.view(BH, N, C, D)
        sbp, ub = [], []
        for c in range(N):
            sbp.append(sb)
            u = wvb[:, c] - torch.bmm(whb[:, c], sb)
            ub.append(u)
            sb = peb[:, c] * sb + torch.bmm((pbb[:, c] * H4[:, c]).transpose(1, 2), u)
        sbp_f = torch.stack(sbp, dim=1).reshape(BHN, D, D)
        ub_f = torch.stack(ub, dim=1).reshape(BHN, C, D)
        Rc = torch.where(cm, torch.exp(torch.where(cm, cs_b[:, :, None] - cs_b[:, None, :], 0.0)), 0.0) * torch.bmm(Rm, Hm.transpose(1, 2))
        out = (pi_b.unsqueeze(-1) * torch.bmm(Rm, sbp_f) + torch.bmm(Rc, ub_f)).view(B, H, Tp, D)
        return out[:, :, :T, :].to(q.dtype)


class _BaselineLayerWrapper(nn.Module):
    def __init__(self, ref_layer: nn.Module, kernel_fn):
        super().__init__()
        self.cfg = ref_layer.cfg
        self.kernel_fn = kernel_fn
        D, H, dh, r = self.cfg.d_model, self.cfg.num_heads, self.cfg.head_dim, self.cfg.init_rank
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wa = nn.Linear(D, H, bias=True)
        self.wb = nn.Linear(D, H, bias=True)
        self.wga = nn.Linear(D, H, bias=True)
        self.wgb = nn.Linear(D, H, bias=True)
        self.wo = nn.Linear(D, D, bias=False)
        self.sa0 = nn.Parameter(torch.empty(H, dh, dh))
        self.sb0_l = nn.Parameter(torch.empty(H, dh, r))
        self.sb0_r = nn.Parameter(torch.empty(H, r, dh))
        self.register_buffer("eye_dh", torch.eye(dh), persistent=False)
        self.load_state_dict(ref_layer.state_dict(), strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.cfg.num_heads, self.cfg.head_dim
        q = F.normalize(self.wq(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(self.wk(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        v = self.wv(x).view(B, T, H, dh).transpose(1, 2)
        alpha = torch.sigmoid(self.wa(x).float()).transpose(1, 2)
        beta = torch.sigmoid(self.wb(x).float()).transpose(1, 2)
        g_a = (-0.001 - 0.249 * torch.sigmoid(self.wga(x).float())).transpose(1, 2)
        g_b = (-0.001 - 0.249 * torch.sigmoid(self.wgb(x).float())).transpose(1, 2)
        sb0 = torch.bmm(self.sb0_l.float(), self.sb0_r.float()) + 0.5 * self.eye_dh.unsqueeze(0)
        o = self.kernel_fn(q, k, v, alpha, beta, g_a, g_b, self.sa0.float(), sb0)
        return self.wo(_bench_rms_norm(o.transpose(1, 2).contiguous()).reshape(B, T, D))


def measure_saved_mb(fn, device: torch.device, smoke: bool) -> float:
    B = 2 if smoke else 4
    H = 4 if smoke else 8
    T = 192 if smoke else 1024
    D = 32 if smoke else 64
    g = torch.Generator().manual_seed(2026)
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    q = F.normalize(torch.randn(B, H, T, D, generator=g), dim=-1).to(device=device, dtype=dt).requires_grad_(True)
    k = F.normalize(torch.randn(B, H, T, D, generator=g), dim=-1).to(device=device, dtype=dt).requires_grad_(True)
    v = (torch.randn(B, H, T, D, generator=g) * 0.5).to(device=device, dtype=dt).requires_grad_(True)
    a = torch.sigmoid(torch.randn(B, H, T, generator=g) - 1.2).to(device).requires_grad_(True)
    b = torch.sigmoid(torch.randn(B, H, T, generator=g) - 1.5).to(device).requires_grad_(True)
    ga = (-0.001 - 0.249 * torch.sigmoid(torch.randn(B, H, T, generator=g) - 1.0)).to(device).requires_grad_(True)
    gb = (-0.001 - 0.249 * torch.sigmoid(torch.randn(B, H, T, generator=g) - 1.2)).to(device).requires_grad_(True)
    sa0 = (torch.randn(H, D, D, generator=g) * 0.02).to(device).requires_grad_(True)
    sb0 = (0.5 * torch.eye(D, device=device).unsqueeze(0) + torch.randn(H, D, D, generator=g).to(device) * 0.02).requires_grad_(True)

    inputs = (q, k, v, a, b, ga, gb, sa0, sb0)
    ignore = {t.untyped_storage().data_ptr() for t in inputs}
    seen: set[int] = set()
    tot = 0

    def pack_hook(t: torch.Tensor):
        nonlocal tot
        p = t.untyped_storage().data_ptr()
        if p not in ignore and p not in seen:
            seen.add(p)
            tot += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda z: z):
        out = fn(*inputs)
        loss = out.float().square().mean()
    loss.backward()
    return tot / (1024.0 * 1024.0)


def time_layer(layer: nn.Module, xs: list[torch.Tensor], warmup: int, iters: int, device: torch.device, dtype: torch.dtype) -> float:
    has_cuda = device.type == "cuda"
    for i in range(warmup):
        layer.zero_grad(set_to_none=True)
        if xs[i].grad is not None:
            xs[i].grad = None
        with precision_ctx(device, dtype):
            out = layer(xs[i])
            loss = out.float().square().mean()
        loss.backward()
    if has_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for i in range(warmup, warmup + iters):
        layer.zero_grad(set_to_none=True)
        if xs[i].grad is not None:
            xs[i].grad = None
        if has_cuda:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            with precision_ctx(device, dtype):
                out = layer(xs[i])
                loss = out.float().square().mean()
            loss.backward()
            e1.record()
            torch.cuda.synchronize()
            times_ms.append(e0.elapsed_time(e1))
        else:
            t0 = time.perf_counter()
            with precision_ctx(device, dtype):
                out = layer(xs[i])
                loss = out.float().square().mean()
            loss.backward()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        if not math.isfinite(float(loss.item())):
            raise FloatingPointError("Non-finite loss during benchmark")
    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device("cuda" if has_cuda else "cpu")
    dtype = torch.bfloat16 if has_cuda else torch.float32
    if has_cuda:
        torch.set_float32_matmul_precision("high")

    cfg = DeltaTTTConfig(
        d_model=128 if args.smoke else 512,
        num_heads=4 if args.smoke else 8,
        head_dim=32 if args.smoke else 64,
        init_rank=16 if args.smoke else 32,
        seed=42,
    )
    batch_size = 2 if args.smoke else 4
    seq_len = 173 if args.smoke else 1024
    warmup = 1 if args.smoke else 4
    iters = 3 if args.smoke else 10

    cand_layer = DeltaTTTLayer(cfg).to(device).train()
    base1_layer = _BaselineLayerWrapper(cand_layer, tokenwise_baseline_forward).to(device).train()
    base2_layer = _BaselineLayerWrapper(cand_layer, blockwise_wy_pytorch_forward).to(device).train()

    # Quick parity check on non-multiple-of-32 sequence length
    g_chk = torch.Generator().manual_seed(909)
    x_chk = torch.randn(2, 101, cfg.d_model, generator=g_chk, dtype=torch.float32).to(device)
    x_r = x_chk.clone().requires_grad_(True)
    x_c = x_chk.clone().requires_grad_(True)
    y_r = base1_layer(x_r)
    y_c = cand_layer(x_c)
    y_r.square().mean().backward()
    y_c.square().mean().backward()
    max_abs_diff = float((y_r - y_c).abs().max().item())
    min_grad_cos = float(F.cosine_similarity(x_r.grad.flatten(), x_c.grad.flatten(), dim=0).item())

    base1_saved_mb = measure_saved_mb(tokenwise_baseline_forward, device, smoke=args.smoke)
    base2_saved_mb = measure_saved_mb(blockwise_wy_pytorch_forward, device, smoke=args.smoke)
    cand_saved_mb = measure_saved_mb(
        lambda *inp: deltattt_forward(*inp, return_final_state=False), device, smoke=args.smoke
    )

    g = torch.Generator().manual_seed(1001)
    xs = [
        torch.randn(batch_size, seq_len, cfg.d_model, generator=g, dtype=dtype).to(device).requires_grad_(True)
        for _ in range(warmup + iters)
    ]

    base1_ms = time_layer(base1_layer, xs, warmup=1, iters=max(2, iters // 2), device=device, dtype=dtype)
    base2_ms = time_layer(base2_layer, xs, warmup=warmup, iters=iters, device=device, dtype=dtype)
    cand_ms = time_layer(cand_layer, xs, warmup=warmup, iters=iters, device=device, dtype=dtype)

    print(
        json.dumps(
            {
                "device": str(device),
                "dtype": str(dtype),
                "shape": [batch_size, seq_len, cfg.d_model],
                "parameters": sum(p.numel() for p in cand_layer.parameters()),
                "parity_T101_fp32": {
                    "max_abs_diff": round(max_abs_diff, 7),
                    "input_grad_cos": round(min_grad_cos, 7),
                },
                "baselines": {
                    "starter_tokenwise_1x": {
                        "median_step_ms": round(base1_ms, 3),
                        "saved_autograd_mb": round(base1_saved_mb, 3),
                        "speedup": 1.0,
                    },
                    "competing_blockwise_wy_pytorch": {
                        "median_step_ms": round(base2_ms, 3),
                        "saved_autograd_mb": round(base2_saved_mb, 3),
                        "speedup_vs_starter": round(base1_ms / max(base2_ms, 1e-6), 3),
                    },
                },
                "candidate": {
                    "median_step_ms": round(cand_ms, 3),
                    "saved_autograd_mb": round(cand_saved_mb, 3),
                    "saved_ratio_vs_blockwise": round(cand_saved_mb / max(base2_saved_mb, 1e-6), 4),
                    "speedup_vs_starter": round(base1_ms / max(cand_ms, 1e-6), 3),
                    "speedup_vs_blockwise_pytorch": round(base2_ms / max(cand_ms, 1e-6), 3),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
