"""Local multi-episode parity & competing-baseline benchmark for srwm-cuda-grad-v0.

Compares three implementations on multi-episode forward + carried-state backward:
  1. Starter eager Python `einsum` per-timestep recurrence (1.00x baseline).
  2. Competing `@torch.jit.script` fused-`bmm` PyTorch reference recurrence.
  3. Candidate `SRWMlayer` (`backend="kernel"` on CUDA GPU, `backend="python"` on CPU `--smoke`).
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from srwm_layer import SRWMlayer


def eager_einsum_srwm_recurrence(x: torch.Tensor, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline 1 (1.0x): Eager per-timestep `einsum` PyTorch recurrence."""
    N, H, L, E = x.shape
    ys = []
    for t in range(L):
        xt = x[:, :, t]
        out = torch.einsum("nhe,nhem->nhm", xt, W)
        y, q, k, b = out.split([E, E, E, 4], -1)
        q = F.softmax(q, -1)
        k = F.softmax(k, -1)
        beta = torch.sigmoid(b)
        qk = torch.stack([q, k], 2)
        vv = torch.einsum("nhse,nhem->nhsm", qk, W)
        diff = vv[:, :, 0] - vv[:, :, 1]
        lr = torch.cat(
            [
                beta[..., 0:1].expand(-1, -1, E),
                beta[..., 1:2].expand(-1, -1, E),
                beta[..., 2:3].expand(-1, -1, E),
                beta[..., 3:4].expand(-1, -1, 4),
            ],
            -1,
        )
        ins = lr * diff
        W = W + k.unsqueeze(-1) * ins.unsqueeze(-2)
        ys.append(y)
    return torch.stack(ys, 2), W


@torch.jit.script
def scripted_bmm_srwm_recurrence(x: torch.Tensor, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline 2: Competing TorchScript fused-`bmm` flattened-head PyTorch recurrence."""
    N, H, L, E = x.shape
    NH = N * H
    M = 3 * E + 4
    xf = x.permute(2, 0, 1, 3).reshape(L, NH, 1, E)
    Wf = W.reshape(NH, E, M)
    ys = torch.empty((L, NH, E), device=x.device, dtype=x.dtype)
    two_e = 2 * E
    three_e = 3 * E

    for t in range(L):
        proj = torch.bmm(xf[t], Wf).squeeze(1)
        ys[t] = proj[:, :E]
        q = torch.softmax(proj[:, E:two_e], dim=-1)
        k = torch.softmax(proj[:, two_e:three_e], dim=-1)
        beta = torch.sigmoid(proj[:, three_e:])
        dqk = (q - k).unsqueeze(1)
        diff = torch.bmm(dqk, Wf).squeeze(1)
        ins = torch.cat(
            (
                beta[:, 0:1] * diff[:, :E],
                beta[:, 1:2] * diff[:, E:two_e],
                beta[:, 2:3] * diff[:, two_e:three_e],
                beta[:, 3:4] * diff[:, three_e:],
            ),
            dim=-1,
        )
        Wf = Wf + torch.bmm(k.unsqueeze(2), ins.unsqueeze(1))

    y_out = ys.reshape(L, N, H, E).permute(1, 2, 0, 3).contiguous()
    return y_out, Wf.reshape(N, H, E, M)


def ref_layer_step(
    params: dict[str, torch.Tensor],
    h: torch.Tensor,
    state: torch.Tensor | None,
    H: int,
    E: int,
    rec_fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    L, B, D = h.shape
    x = h.reshape(L, B, H, E).permute(1, 2, 0, 3)
    base = torch.cat([params["W_y"], params["W_q"], params["W_k"], params["w_b"]], dim=-1)
    W = base.expand(B, -1, -1, -1)
    if state is not None:
        W = W + state
    y, W_out = rec_fn(x, W)
    y_flat = y.transpose(1, 2).reshape(B, L, D).transpose(0, 1)
    proj = F.linear(y_flat, params["out_linear.weight"])
    normed = F.layer_norm(h, (D,), params["layer_norm.weight"], params["layer_norm.bias"])
    return normed + proj, W_out - base


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-8))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if has_cuda else "cpu")
    cand_backend = "kernel" if has_cuda else "python"

    torch.manual_seed(0)
    B_p, H_p, E_p = 2, 4, 16
    D_p = H_p * E_p
    ep_lengths = [20, 16] if args.smoke else [160, 48]

    layer = SRWMlayer(num_head=H_p, dim_head=E_p, in_dim=D_p, dropout=0.0, beta_init=0.8, backend=cand_backend).to(device)
    layer.eval()

    hs_cand = [torch.randn(L_ep, B_p, D_p, device=device, requires_grad=True) for L_ep in ep_lengths]
    hs_ref = [t.detach().clone().requires_grad_(True) for t in hs_cand]
    gos = [torch.randn(L_ep, B_p, D_p, device=device) for L_ep in ep_lengths]
    gs = torch.randn(B_p, H_p, E_p, 3 * E_p + 4, device=device)

    ref_params = {k: v.detach().clone().requires_grad_(True) for k, v in layer.named_parameters()}
    st_r = None
    outs_r = []
    for hr in hs_ref:
        o_r, st_r = ref_layer_step(ref_params, hr, st_r, H_p, E_p, eager_einsum_srwm_recurrence)
        outs_r.append(o_r)
    (sum((o_r * go).sum() for o_r, go in zip(outs_r, gos)) + 0.25 * (st_r * gs).sum()).backward()

    layer.zero_grad(set_to_none=True)
    st_c = None
    outs_c = []
    for hc in hs_cand:
        o_c, st_c = layer(hc, st_c)
        outs_c.append(o_c)
    (sum((o_c * go).sum() for o_c, go in zip(outs_c, gos)) + 0.25 * (st_c * gs).sum()).backward()

    max_out_rl2 = max(rel_l2(oc, or_) for oc, or_ in zip(outs_c, outs_r))
    max_in_grad_rl2 = max(rel_l2(hc.grad, hr.grad) for hc, hr in zip(hs_cand, hs_ref))
    max_param_grad_rl2 = max(rel_l2(p.grad, ref_params[nm].grad) for nm, p in layer.named_parameters())

    # Timing benchmark against both working PyTorch baselines
    Bb, Hb, Lb, Eb = (4, 4, 32, 16) if (args.smoke and not has_cuda) else ((8, 8, 64, 16) if args.smoke else (16, 16, 96, 16))
    Db = Hb * Eb
    bench_layer = SRWMlayer(num_head=Hb, dim_head=Eb, in_dim=Db, dropout=0.0, backend=cand_backend).to(device)
    b_params1 = {k: v.detach().clone().requires_grad_(True) for k, v in bench_layer.named_parameters()}
    b_params2 = {k: v.detach().clone().requires_grad_(True) for k, v in bench_layer.named_parameters()}
    hb = torch.randn(Lb, Bb, Db, device=device)

    warmup = 1 if args.smoke else 3
    iters = 3 if args.smoke else 8

    def time_ref(rec_fn, p_dict):
        for _ in range(warmup):
            x_in = hb.clone().requires_grad_(True)
            o, s = ref_layer_step(p_dict, x_in, None, Hb, Eb, rec_fn)
            (o.sum() + s.sum()).backward()
            for p in p_dict.values():
                p.grad = None
        if has_cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            x_in = hb.clone().requires_grad_(True)
            t0 = time.perf_counter()
            o, s = ref_layer_step(p_dict, x_in, None, Hb, Eb, rec_fn)
            (o.sum() + s.sum()).backward()
            if has_cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
            for p in p_dict.values():
                p.grad = None
        ts.sort()
        return ts[len(ts) // 2]

    def time_cand():
        for _ in range(warmup):
            x_in = hb.clone().requires_grad_(True)
            o, s = bench_layer(x_in, None)
            (o.sum() + s.sum()).backward()
            bench_layer.zero_grad(set_to_none=True)
        if has_cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            x_in = hb.clone().requires_grad_(True)
            t0 = time.perf_counter()
            o, s = bench_layer(x_in, None)
            (o.sum() + s.sum()).backward()
            if has_cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
            bench_layer.zero_grad(set_to_none=True)
        ts.sort()
        return ts[len(ts) // 2]

    base1_ms = time_ref(eager_einsum_srwm_recurrence, b_params1)
    base2_ms = time_ref(scripted_bmm_srwm_recurrence, b_params2)
    cand_ms = time_cand()

    print(
        json.dumps(
            {
                "device": device.type,
                "candidate_backend": cand_backend,
                "multi_episode_parity": {
                    "episode_lengths": ep_lengths,
                    "max_out_rel_l2": round(max_out_rl2, 7),
                    "max_input_grad_rel_l2": round(max_in_grad_rl2, 7),
                    "max_param_grad_rel_l2": round(max_param_grad_rl2, 7),
                },
                "bench_shape": {"B": Bb, "H": Hb, "L": Lb, "E": Eb},
                "baselines": {
                    "starter_eager_einsum_1x": {
                        "median_fwd_bwd_ms": round(base1_ms, 3),
                        "speedup": 1.0,
                    },
                    "competing_torchscript_bmm": {
                        "median_fwd_bwd_ms": round(base2_ms, 3),
                        "speedup_vs_starter": round(base1_ms / max(base2_ms, 1e-6), 2),
                    },
                },
                "candidate": {
                    "median_fwd_bwd_ms": round(cand_ms, 3),
                    "speedup_vs_starter": round(base1_ms / max(cand_ms, 1e-6), 2),
                    "speedup_vs_torchscript_bmm": round(base2_ms / max(cand_ms, 1e-6), 2),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
