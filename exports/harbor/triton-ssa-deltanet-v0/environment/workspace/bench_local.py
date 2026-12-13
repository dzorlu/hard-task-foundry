"""Local parity, AST, and competing-baseline benchmark for triton-ssa-deltanet-v0.

Compares three implementations on forward + backward:
  1. Starter sequential chunk-token PyTorch reference (`ssa_sync_deltanet_ref`, 1.00x).
  2. Competing intra-chunk WY vectorized PyTorch baseline (`ssa_sync_deltanet_wy_pytorch`).
  3. Candidate implementation (`ssa_sync_deltanet_triton` in `triton_ssa.py`).
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ref_ssa import ssa_sync_deltanet_ref
from triton_ssa import ssa_sync_deltanet_triton

REL_L2_TOL = 3e-3
MAX_ABS_TOL = 2e-2


def rel_l2(cand: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (cand.float() - ref.float()).norm().item()
    denom = ref.float().norm().item() + 1e-8
    return diff / denom


def ssa_sync_deltanet_wy_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    cp_tau: float = 0.04,
    cp_gamma: float = 25.0,
    ssa_margin: float = 0.03,
    ssa_gamma: float = 30.0,
    chunk_size: int = 16,
    m_stack: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Baseline 2: Competing intra-chunk vectorized WY triangular-solve PyTorch autograd baseline."""
    B, H, T, D = q.shape
    C = chunk_size
    nc = T // C
    half = C // 2

    qc = q.reshape(B, H, nc, C, D)
    kc = k.reshape(B, H, nc, C, D)
    vc = v.reshape(B, H, nc, C, D)
    bc = beta.reshape(B, H, nc, C)

    L_kk = torch.tril(kc @ kc.transpose(-1, -2), diagonal=-1)
    eye = torch.eye(C, device=q.device, dtype=q.dtype)
    Kb = bc.unsqueeze(-1) * kc
    Vb = bc.unsqueeze(-1) * vc
    sol = torch.linalg.solve_triangular(
        eye + bc.unsqueeze(-1) * L_kk,
        torch.cat((Kb, Vb), dim=-1),
        upper=False,
        unitriangular=True,
    )
    W = sol[..., :D]
    U0 = sol[..., D:]
    M_qk = torch.tril(qc @ kc.transpose(-1, -2), diagonal=0)

    S = q.new_zeros(B, H, D, D)
    stack_S = q.new_zeros(B, H, m_stack, D, D)
    top_survival = q.new_zeros(B)
    ring_top = torch.zeros(B, dtype=torch.long, device=q.device)
    stack_depth = torch.zeros(B, dtype=torch.long, device=q.device)
    ys = []

    for c in range(nc):
        S_prev = S
        S_prev_t = S_prev.transpose(-1, -2)
        U_tent = U0[:, :, c] - W[:, :, c] @ S_prev_t
        ys.append(qc[:, :, c] @ S_prev_t + M_qk[:, :, c] @ U_tent)

        P_diff = L_kk[:, :, c] @ U_tent
        delta_h = (P_diff[:, :, half:, :] * vc[:, :, c, half:, :]).sum(dim=-1).mean(dim=-1)
        g_c = torch.sigmoid(cp_gamma * (delta_h - cp_tau)).mean(dim=1)

        under_slot = (ring_top - 1) % m_stack
        idx_u = under_slot.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
        S_under = stack_S.gather(2, idx_u).squeeze(2)

        audit_h = ((kc[:, :, c] @ (S_prev - S_under).transpose(-1, -2)) * vc[:, :, c]).sum(dim=(-1, -2)) / C
        new_survival = top_survival + audit_h.mean(dim=1)

        has_ckpt = (stack_depth > 0).to(q.dtype)
        rb_gate = has_ckpt * torch.sigmoid(ssa_gamma * (-new_survival - ssa_margin))
        S_base = S_prev + rb_gate.view(B, 1, 1, 1) * (S_under - S_prev)

        popped = (stack_depth > 0) & (rb_gate.detach() > 0.5)
        top_mid = torch.where(popped, under_slot, ring_top)
        depth_mid = torch.where(popped, stack_depth - 1, stack_depth)
        surv_mid = torch.where(popped, q.new_zeros(B), new_survival)

        U_rep = U0[:, :, c] - W[:, :, c] @ S_base.transpose(-1, -2)
        S = S_base + g_c.view(B, 1, 1, 1) * (U_rep.transpose(-1, -2) @ kc[:, :, c])

        pushed = g_c.detach() > 0.5
        next_top = torch.where(pushed, (top_mid + 1) % m_stack, top_mid)
        next_depth = torch.where(pushed, (depth_mid + 1).clamp(max=m_stack - 1), depth_mid)
        idx_w = next_top.view(B, 1, 1, 1, 1).expand(B, H, 1, D, D)
        cur_slot = stack_S.gather(2, idx_w)
        new_slot = torch.where(pushed.view(B, 1, 1, 1, 1), S.unsqueeze(2), cur_slot)
        stack_S = stack_S.scatter(2, idx_w, new_slot)
        top_survival = torch.where(pushed, q.new_zeros(B), surv_mid)
        ring_top = next_top
        stack_depth = next_depth

    return torch.cat(ys, dim=2), S, stack_S, top_survival, ring_top, stack_depth


def make_regime_inputs(
    B: int,
    H: int,
    T: int,
    D: int,
    regime: str,
    seed: int,
    device: torch.device,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    nc = T // chunk_size
    q = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1)
    k = torch.empty(B, H, T, D, device=device)
    v = torch.empty(B, H, T, D, device=device)

    anchor_k = F.normalize(torch.randn(B, H, 4, D, device=device), dim=-1)
    anchor_v = F.normalize(torch.randn(B, H, 4, D, device=device), dim=-1)

    for c in range(nc):
        t0, t1 = c * chunk_size, (c + 1) * chunk_size
        if regime == "clean":
            ck = F.normalize(torch.randn(B, H, 4, D, device=device), dim=-1)
            cv = F.normalize(torch.randn(B, H, 4, D, device=device), dim=-1)
            k[:, :, t0:t1] = ck.repeat(1, 1, chunk_size // 4, 1)
            v[:, :, t0:t1] = cv.repeat(1, 1, chunk_size // 4, 1)
        elif regime == "noisy":
            if c < 2:
                k[:, :, t0:t1] = anchor_k.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = anchor_v.repeat(1, 1, chunk_size // 4, 1)
            else:
                k[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, device=device), dim=-1)
                v[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, device=device), dim=-1)
        else:
            if c == 0:
                k[:, :, t0:t1] = anchor_k.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = anchor_v.repeat(1, 1, chunk_size // 4, 1)
            elif c in (3, 11):
                k[: B // 2, :, t0:t1] = anchor_k[: B // 2].repeat(1, 1, chunk_size // 4, 1)
                v[: B // 2, :, t0:t1] = -anchor_v[: B // 2].repeat(1, 1, chunk_size // 4, 1)
                k[B // 2 :, :, t0:t1] = F.normalize(
                    torch.randn(B - B // 2, H, chunk_size, D, device=device), dim=-1
                )
                v[B // 2 :, :, t0:t1] = F.normalize(
                    torch.randn(B - B // 2, H, chunk_size, D, device=device), dim=-1
                )
            elif c in (4, 12):
                k[: B // 2, :, t0:t1] = anchor_k[: B // 2].repeat(1, 1, chunk_size // 4, 1)
                v[: B // 2, :, t0:t1] = anchor_v[: B // 2].repeat(1, 1, chunk_size // 4, 1)
                ck = F.normalize(torch.randn(B - B // 2, H, 4, D, device=device), dim=-1)
                cv = F.normalize(torch.randn(B - B // 2, H, 4, D, device=device), dim=-1)
                k[B // 2 :, :, t0:t1] = ck.repeat(1, 1, chunk_size // 4, 1)
                v[B // 2 :, :, t0:t1] = cv.repeat(1, 1, chunk_size // 4, 1)
            elif c == nc - 1:
                k[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, device=device), dim=-1)
                v[:, :, t0:t1] = F.normalize(torch.randn(B, H, chunk_size, D, device=device), dim=-1)
            else:
                ck = F.normalize(torch.randn(B, H, 4, D, device=device), dim=-1)
                cv = F.normalize(torch.randn(B, H, 4, D, device=device), dim=-1)
                k[:, :, t0:t1] = ck.repeat(1, 1, chunk_size // 4, 1)
                v[:, :, t0:t1] = cv.repeat(1, 1, chunk_size // 4, 1)

    beta = torch.sigmoid(torch.randn(B, H, T, device=device) + 0.4)
    return q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous()


def check_ast_has_triton_jit(path: Path) -> bool:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_s = ast.unparse(dec)
                if "triton.jit" in dec_s or dec_s == "jit":
                    return True
    return False


def time_fn(fn, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, b: torch.Tensor, warmup: int, iters: int) -> float:
    has_cuda = q.is_cuda
    for _ in range(warmup):
        qt, kt, vt, bt = [t.clone().requires_grad_(True) for t in (q, k, v, b)]
        yt, St, _, _, _, _ = fn(qt, kt, vt, bt)
        (yt.sum() + 0.1 * St.sum()).backward()
    if has_cuda:
        torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        qt, kt, vt, bt = [t.clone().requires_grad_(True) for t in (q, k, v, b)]
        if has_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yt, St, _, _, _, _ = fn(qt, kt, vt, bt)
        (yt.sum() + 0.1 * St.sum()).backward()
        if has_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seq-len", type=int, default=2048)
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device("cuda" if has_cuda else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    has_jit = check_ast_has_triton_jit(Path("triton_ssa.py"))
    worst_rel = 0.0
    T_par = args.seq_len if has_cuda else min(args.seq_len, 192)
    B_par = 4 if has_cuda else 2

    cases = [("clean", 32, 16), ("noisy", 64, 16), ("rollback", 32, 32), ("rollback", 64, 16)]
    for idx_case, (regime, D, C_sz) in enumerate(cases):
        q, k, v, b = make_regime_inputs(B_par, 6, T_par, D, regime=regime, seed=100 + idx_case, device=device, chunk_size=C_sz)

        qr, kr, vr, br = [t.clone().requires_grad_(True) for t in (q, k, v, b)]
        yr, Sr, str_, survr, topr, depr = ssa_sync_deltanet_ref(qr, kr, vr, br, chunk_size=C_sz)
        gy = torch.randn_like(yr)
        gS = torch.randn_like(Sr)
        gst = torch.randn_like(str_)
        gsurv = torch.randn_like(survr)
        loss_r = (yr * gy).sum() + 0.25 * (Sr * gS).sum() + 0.1 * (str_ * gst).sum() + 0.2 * (survr * gsurv).sum()
        dqr, dkr, dvr, dbr = torch.autograd.grad(loss_r, [qr, kr, vr, br])

        qt, kt, vt, bt = [t.clone().requires_grad_(True) for t in (q, k, v, b)]
        yt, St, stt, survt, topt, dept = ssa_sync_deltanet_triton(qt, kt, vt, bt, chunk_size=C_sz)
        loss_t = (yt * gy).sum() + 0.25 * (St * gS).sum() + 0.1 * (stt * gst).sum() + 0.2 * (survt * gsurv).sum()
        dqt, dkt, dvt, dbt = torch.autograd.grad(loss_t, [qt, kt, vt, bt])

        assert torch.equal(topt, topr), f"{regime} D={D} C={C_sz}: ring_top mismatch {topt} vs {topr}"
        assert torch.equal(dept, depr), f"{regime} D={D} C={C_sz}: stack_depth mismatch {dept} vs {depr}"

        for name, cand, ref in [
            ("y", yt, yr),
            ("S", St, Sr),
            ("stack_S", stt, str_),
            ("top_survival", survt, survr),
            ("dq", dqt, dqr),
            ("dk", dkt, dkr),
            ("dv", dvt, dvr),
            ("dbeta", dbt, dbr),
        ]:
            rl2 = rel_l2(cand, ref)
            mabs = (cand - ref).abs().max().item()
            worst_rel = max(worst_rel, rl2)
            assert (rl2 <= REL_L2_TOL or mabs <= 1e-4) and mabs <= MAX_ABS_TOL, (
                f"{regime} D={D} C={C_sz} {name} failed: rel_l2={rl2:.4e}, max_abs={mabs:.4e}"
            )

    B_b, H_b, T_b, D_b = (8, 8, 2048, 32) if has_cuda else (2, 4, 192, 32)
    qb, kb, vb, bb = make_regime_inputs(B_b, H_b, T_b, D_b, regime="rollback", seed=777, device=device)
    warmup = 3 if has_cuda else 1
    iters = 8 if has_cuda else 3

    ref_ms = time_fn(ssa_sync_deltanet_ref, qb, kb, vb, bb, warmup=1, iters=max(2, iters // 2))
    wy_ms = time_fn(ssa_sync_deltanet_wy_pytorch, qb, kb, vb, bb, warmup=warmup, iters=iters)
    cand_ms = time_fn(ssa_sync_deltanet_triton, qb, kb, vb, bb, warmup=warmup, iters=iters)

    out = {
        "device": device.type,
        "has_triton_jit_ast": has_jit,
        "worst_rel_l2": round(worst_rel, 7),
        "bench_shape": [B_b, H_b, T_b, D_b],
        "baselines": {
            "starter_sequential_1x": {
                "median_fwd_bwd_ms": round(ref_ms, 3),
                "speedup": 1.0,
            },
            "competing_wy_chunked_pytorch": {
                "median_fwd_bwd_ms": round(wy_ms, 3),
                "speedup_vs_starter": round(ref_ms / max(wy_ms, 1e-6), 2),
            },
        },
        "candidate": {
            "median_fwd_bwd_ms": round(cand_ms, 3),
            "speedup_vs_starter": round(ref_ms / max(cand_ms, 1e-6), 2),
            "speedup_vs_wy_pytorch": round(wy_ms / max(cand_ms, 1e-6), 2),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
