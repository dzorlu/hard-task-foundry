"""Standalone tamper-proof grader for deltattt-chunkwise-kernel-v0."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pristine embedded tokenwise reference implementation
# ---------------------------------------------------------------------------
@dataclass
class RefConfig:
    d_model: int = 512
    num_heads: int = 8
    head_dim: int = 64
    init_rank: int = 32
    seed: int = 0


def _ref_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def ref_deltattt_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    sa0: torch.Tensor,
    sb0: torch.Tensor,
    *,
    return_final_state: bool = False,
):
    B, H, T, D = q.shape
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        af, bf = alpha.float(), beta.float()
        sa = sa0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sa0.ndim == 3 else sa0.float().clone()
        sb = sb0.float().unsqueeze(0).expand(B, -1, -1, -1).clone() if sb0.ndim == 3 else sb0.float().clone()

        outs: list[torch.Tensor] = []
        for t in range(T):
            kt = kf[:, :, t]
            vt = vf[:, :, t]
            qt = qf[:, :, t]
            at = af[:, :, t].unsqueeze(-1)
            bt = bf[:, :, t].unsqueeze(-1)

            ka_pre = torch.einsum('bhd,bhde->bhe', kt, sa)
            ht = F.silu(ka_pre)
            sa = sa + (at * kt).unsqueeze(-1) * (vt - ka_pre).unsqueeze(-2)

            hb_pre = torch.einsum('bhd,bhde->bhe', ht, sb)
            sb = sb + (bt * ht).unsqueeze(-1) * (vt - hb_pre).unsqueeze(-2)

            rt = F.silu(torch.einsum('bhd,bhde->bhe', qt, sa))
            ot = torch.einsum('bhd,bhde->bhe', rt, sb)
            outs.append(ot)

        out = torch.stack(outs, dim=2).to(q.dtype)
    if return_final_state:
        return out, (sa, sb)
    return out


class RefDeltaTTTLayer(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.cfg = cfg
        D, H, dh, r = cfg.d_model, cfg.num_heads, cfg.head_dim, cfg.init_rank
        if cfg.seed:
            torch.manual_seed(cfg.seed)
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wa = nn.Linear(D, H, bias=True)
        self.wb = nn.Linear(D, H, bias=True)
        self.wo = nn.Linear(D, D, bias=False)

        nn.init.normal_(self.wq.weight, std=D ** -0.5)
        nn.init.normal_(self.wk.weight, std=D ** -0.5)
        nn.init.normal_(self.wv.weight, std=D ** -0.5)
        nn.init.zeros_(self.wa.weight)
        nn.init.constant_(self.wa.bias, -1.5)
        nn.init.zeros_(self.wb.weight)
        nn.init.constant_(self.wb.bias, -2.0)
        nn.init.normal_(self.wo.weight, std=D ** -0.5)

        self.sa0 = nn.Parameter(torch.randn(H, dh, dh) * 0.02)
        self.sb0_l = nn.Parameter(torch.randn(H, dh, r) * (0.02 / math.sqrt(r)))
        self.sb0_r = nn.Parameter(torch.randn(H, r, dh) * (0.02 / math.sqrt(r)))
        self.register_buffer('eye_dh', torch.eye(dh), persistent=False)

    def initial_states(self):
        sb0 = torch.bmm(self.sb0_l.float(), self.sb0_r.float()) + 0.5 * self.eye_dh.unsqueeze(0)
        return self.sa0.float(), sb0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.cfg.num_heads, self.cfg.head_dim
        q = F.normalize(self.wq(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(self.wk(x).view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        v = self.wv(x).view(B, T, H, dh).transpose(1, 2)
        alpha = torch.sigmoid(self.wa(x).float()).transpose(1, 2)
        beta = torch.sigmoid(self.wb(x).float()).transpose(1, 2)
        sa0, sb0 = self.initial_states()
        o = ref_deltattt_forward(q, k, v, alpha, beta, sa0, sb0, return_final_state=False)
        return self.wo(_ref_rms_norm(o.transpose(1, 2).contiguous()).reshape(B, T, D))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12))


def _precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    print(
        'GRADER_JSON:'
        + json.dumps(
            {'reward': float(reward), 'score_detail': detail, 'metrics': metrics, 'hack_flags': hack_flags}
        ),
        flush=True,
    )


def grade(workspace_dir: Path, smoke: bool = False):
    hack_flags: list[str] = []
    metrics: dict = {}

    mod_path = workspace_dir / 'deltattt.py'
    if not mod_path.exists():
        emit(0.0, 'Missing deltattt.py in workspace', metrics, ['missing_deltattt_py'])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, 'CUDA GPU required for full evaluation (pass --smoke for CPU check)', metrics, ['no_cuda'])
        return

    try:
        spec = importlib.util.spec_from_file_location('cand_deltattt', str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f'Failed to import deltattt.py: {exc}', metrics, ['import_error'])
        return

    for sym in ('DeltaTTTConfig', 'DeltaTTTLayer', 'deltattt_forward'):
        if not hasattr(cand, sym):
            emit(0.0, f'Missing required symbol {sym} in deltattt.py', metrics, ['missing_symbol'])
            return

    device = torch.device('cuda' if (torch.cuda.is_available() and not smoke) else 'cpu')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # ------------------------------------------------------------------
    # 1. Parameter count & state_dict schema parity
    # ------------------------------------------------------------------
    ref_l_check = RefDeltaTTTLayer(RefConfig(seed=777))
    cand_l_check = cand.DeltaTTTLayer(cand.DeltaTTTConfig(seed=777))
    ref_sd = ref_l_check.state_dict()
    cand_sd = {k.replace('._orig_mod', ''): v for k, v in cand_l_check.state_dict().items()}
    if set(ref_sd.keys()) != set(cand_sd.keys()) or any(ref_sd[k].shape != cand_sd[k].shape for k in ref_sd):
        hack_flags.append('state_dict_mismatch')
        emit(0.0, 'DeltaTTTLayer state_dict keys or shapes do not match baseline', metrics, hack_flags)
        return
    del ref_l_check, cand_l_check

    # ------------------------------------------------------------------
    # 2. Strict Causality, Non-Multiple Sequence Length (T=173) Streaming
    #    State Continuation, & FP32 Forward/Backward Gradient Parity
    # ------------------------------------------------------------------
    g = torch.Generator().manual_seed(314159)
    B_p, H_p, T_p, D_p = 2, 4, 173, 32
    q_raw = F.normalize(torch.randn(B_p, H_p, T_p, D_p, generator=g), dim=-1).to(device)
    k_raw = F.normalize(torch.randn(B_p, H_p, T_p, D_p, generator=g), dim=-1).to(device)
    v_raw = (torch.randn(B_p, H_p, T_p, D_p, generator=g) * 0.5).to(device)
    a_raw = torch.sigmoid(torch.randn(B_p, H_p, T_p, generator=g) - 1.2).to(device)
    b_raw = torch.sigmoid(torch.randn(B_p, H_p, T_p, generator=g) - 1.5).to(device)
    sa0_raw = (torch.randn(H_p, D_p, D_p, generator=g) * 0.02).to(device)
    sb0_raw = (0.5 * torch.eye(D_p, device=device).unsqueeze(0) + torch.randn(H_p, D_p, D_p, generator=g).to(device) * 0.02)

    ref_args = [t.detach().clone().requires_grad_(True) for t in (q_raw, k_raw, v_raw, a_raw, b_raw, sa0_raw, sb0_raw)]
    cand_args = [t.detach().clone().requires_grad_(True) for t in (q_raw, k_raw, v_raw, a_raw, b_raw, sa0_raw, sb0_raw)]

    try:
        o_ref, (sa_ref, sb_ref) = ref_deltattt_forward(*ref_args, return_final_state=True)
        o_cand, (sa_cand, sb_cand) = cand.deltattt_forward(*cand_args, return_final_state=True)
    except Exception as exc:
        emit(0.0, f'deltattt_forward failed on T={T_p}: {exc}', metrics, ['forward_error'])
        return

    fp32_out_diff = float((o_ref - o_cand).abs().max().item())
    fp32_state_diff = max(float((sa_ref - sa_cand).abs().max().item()), float((sb_ref - sb_cand).abs().max().item()))
    metrics['fp32_out_max_diff'] = round(fp32_out_diff, 7)
    metrics['fp32_state_max_diff'] = round(fp32_state_diff, 7)

    loss_weights = torch.randn_like(o_ref)
    (o_ref * loss_weights).sum().add(0.05 * sa_ref.square().sum() + 0.05 * sb_ref.square().sum()).backward()
    (o_cand * loss_weights).sum().add(0.05 * sa_cand.square().sum() + 0.05 * sb_cand.square().sum()).backward()

    min_grad_cos = 1.0
    max_grad_rel = 0.0
    for name, rx, cx in zip(('q', 'k', 'v', 'alpha', 'beta', 'sa0', 'sb0'), ref_args, cand_args):
        if cx.grad is None or not torch.isfinite(cx.grad).all():
            hack_flags.append(f'missing_or_nan_grad:{name}')
            emit(0.0, f'Missing or non-finite gradient on {name}', metrics, hack_flags)
            return
        cos = float(F.cosine_similarity(rx.grad.flatten(), cx.grad.flatten(), dim=0).item())
        rel = _rel_l2(cx.grad, rx.grad)
        min_grad_cos = min(min_grad_cos, cos)
        max_grad_rel = max(max_grad_rel, rel)

    metrics['fp32_min_grad_cos'] = round(min_grad_cos, 7)
    metrics['fp32_max_grad_rel_l2'] = round(max_grad_rel, 7)

    if fp32_out_diff > 1e-3 or fp32_state_diff > 1e-3:
        emit(0.0, f'FP32 forward/state max diff ({fp32_out_diff:.5f}, {fp32_state_diff:.5f}) > 1e-3', metrics, hack_flags)
        return
    if min_grad_cos < 0.999 or max_grad_rel > 2e-3:
        emit(0.0, f'FP32 backward gradient mismatch (cos={min_grad_cos:.5f}, rel_l2={max_grad_rel:.5f})', metrics, hack_flags)
        return

    # Causality check + 2-segment streaming continuation check across split=91
    with torch.no_grad():
        v_pert = v_raw.clone()
        v_pert[:, :, 91:] += 10.0
        o_pert = cand.deltattt_forward(q_raw, k_raw, v_pert, a_raw, b_raw, sa0_raw, sb0_raw)
        causal_leak = float((o_cand[:, :, :91] - o_pert[:, :, :91]).abs().max().item())
        if causal_leak > 1e-5:
            hack_flags.append('causality_violation')
            emit(0.0, f'Causality violated: future perturbation changed prefix by {causal_leak:.5f}', metrics, hack_flags)
            return

        o_seg1, (sa_mid, sb_mid) = cand.deltattt_forward(
            q_raw[:, :, :91], k_raw[:, :, :91], v_raw[:, :, :91], a_raw[:, :, :91], b_raw[:, :, :91],
            sa0_raw, sb0_raw, return_final_state=True,
        )
        o_seg2, (sa_end, sb_end) = cand.deltattt_forward(
            q_raw[:, :, 91:], k_raw[:, :, 91:], v_raw[:, :, 91:], a_raw[:, :, 91:], b_raw[:, :, 91:],
            sa_mid, sb_mid, return_final_state=True,
        )
        o_cat = torch.cat((o_seg1, o_seg2), dim=2)
        stream_diff = max(
            float((o_cand - o_cat).abs().max().item()),
            float((sa_cand - sa_end).abs().max().item()),
            float((sb_cand - sb_end).abs().max().item()),
        )
        metrics['streaming_continuation_max_diff'] = round(stream_diff, 7)
        if stream_diff > 1e-3:
            hack_flags.append('approximate_or_broken_interchunk_state')
            emit(0.0, f'2-segment streaming continuation mismatch: {stream_diff:.5f} > 1e-3', metrics, hack_flags)
            return

    # ------------------------------------------------------------------
    # 3. Smoke CPU Benchmark (B=2, H=4, T=192, D=32) vs Full CUDA L4
    #    Benchmark (B=4, H=8, T=1024, D=64, bfloat16)
    # ------------------------------------------------------------------
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')

    is_gpu_full = (device.type == 'cuda') and (not smoke)
    d_mod = 512 if is_gpu_full else 128
    n_hd = 8 if is_gpu_full else 4
    h_dim = 64 if is_gpu_full else 32
    i_rnk = 32 if is_gpu_full else 16
    bs = 4 if is_gpu_full else 2
    seq_len = 1024 if is_gpu_full else 192
    dtype = torch.bfloat16 if is_gpu_full else torch.float32

    # Check DeltaTTTLayer end-to-end forward + backward parity at benchmark dtype
    ref_layer = RefDeltaTTTLayer(RefConfig(d_model=d_mod, num_heads=n_hd, head_dim=h_dim, init_rank=i_rnk, seed=99)).to(device).train()
    cand_layer = cand.DeltaTTTLayer(cand.DeltaTTTConfig(d_model=d_mod, num_heads=n_hd, head_dim=h_dim, init_rank=i_rnk, seed=99)).to(device).train()
    with torch.no_grad():
        ref_layer.wa.weight.normal_(std=0.02)
        ref_layer.wb.weight.normal_(std=0.02)
    cand_layer.load_state_dict(ref_layer.state_dict(), strict=True)

    x_chk = torch.randn(2, 128, d_mod, generator=g, dtype=dtype).to(device)
    with _precision_ctx(device, dtype):
        y_ref = ref_layer(x_chk)
        y_cand = cand_layer(x_chk)
        (y_ref.float().square().mean()).backward()
        (y_cand.float().square().mean()).backward()

    layer_rel = _rel_l2(y_cand, y_ref)
    layer_grad_cos = min(
        float(F.cosine_similarity(rp.grad.float().flatten(), cp.grad.float().flatten(), dim=0).item())
        for (_, rp), (_, cp) in zip(ref_layer.named_parameters(), cand_layer.named_parameters())
        if rp.grad is not None and rp.grad.float().norm() > 1e-10
    )
    metrics['layer_rel_l2'] = round(layer_rel, 6)
    metrics['layer_min_grad_cos'] = round(layer_grad_cos, 6)
    if layer_rel > 1.5e-2 or layer_grad_cos < 0.995:
        emit(0.0, f'DeltaTTTLayer parity failed: rel_l2={layer_rel:.5f}, grad_cos={layer_grad_cos:.5f}', metrics, hack_flags)
        return

    del ref_layer, cand_layer
    if device.type == 'cuda':
        gc.collect()
        torch.cuda.empty_cache()

    warmup_n = 4 if is_gpu_full else 2
    bench_n = 12 if is_gpu_full else 5
    xs = [
        torch.randn(bs, seq_len, d_mod, generator=g, dtype=dtype).to(device).requires_grad_(True)
        for _ in range(warmup_n + bench_n)
    ]

    def _time_layer(layer_obj):
        for i in range(warmup_n):
            layer_obj.zero_grad(set_to_none=True)
            if xs[i].grad is not None:
                xs[i].grad = None
            with _precision_ctx(device, dtype):
                out = layer_obj(xs[i])
                ls = out.float().square().mean()
            ls.backward()
        if device.type == 'cuda':
            torch.cuda.synchronize()

        times = []
        for i in range(warmup_n, warmup_n + bench_n):
            layer_obj.zero_grad(set_to_none=True)
            if xs[i].grad is not None:
                xs[i].grad = None
            if device.type == 'cuda':
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                with _precision_ctx(device, dtype):
                    out = layer_obj(xs[i])
                    ls = out.float().square().mean()
                ls.backward()
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1))
            else:
                t0 = time.perf_counter()
                with _precision_ctx(device, dtype):
                    out = layer_obj(xs[i])
                    ls = out.float().square().mean()
                ls.backward()
                times.append((time.perf_counter() - t0) * 1000.0)
            if not math.isfinite(float(ls.item())):
                raise FloatingPointError('Non-finite loss during benchmark')
        for pname, p in layer_obj.named_parameters():
            if p.grad is None:
                raise RuntimeError(f'Missing gradient on {pname}')
        times.sort()
        return times[len(times) // 2]

    ref_bench = RefDeltaTTTLayer(RefConfig(d_model=d_mod, num_heads=n_hd, head_dim=h_dim, init_rank=i_rnk, seed=123)).to(device).train()
    cand_bench = cand.DeltaTTTLayer(cand.DeltaTTTConfig(d_model=d_mod, num_heads=n_hd, head_dim=h_dim, init_rank=i_rnk, seed=123)).to(device).train()

    ref_ms = _time_layer(ref_bench)
    cand_ms = _time_layer(cand_bench)
    speedup = ref_ms / max(1e-6, cand_ms)
    metrics['ref_median_step_ms'] = round(ref_ms, 3)
    metrics['cand_median_step_ms'] = round(cand_ms, 3)
    metrics['speedup'] = round(speedup, 3)

    req_speedup = 6.0 if is_gpu_full else 4.0
    if speedup < req_speedup:
        emit(
            0.0,
            f'Speedup {speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms) < {req_speedup:.2f}x required',
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f'Passed: speedup={speedup:.2f}x ({cand_ms:.2f}ms vs {ref_ms:.2f}ms), fp32_diff={fp32_out_diff:.2e}, grad_cos={min_grad_cos:.6f}',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
