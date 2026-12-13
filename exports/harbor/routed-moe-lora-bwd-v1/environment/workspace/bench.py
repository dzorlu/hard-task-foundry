"""Local validation & competing-baseline benchmark for routed-moe-lora-bwd-v1.

Compares three implementations on forward + loss + backward:
  1. Starter eager full-bank dequantizing Python loop (1.00x baseline).
  2. Competing device-sorted streaming-dequantization PyTorch reference (batched outer LoRA bmm).
  3. Candidate implementation in `routed_lora_bwd.py`.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from routed_lora_bwd import routed_moe_lora_forward


def _dequantize_q4_symmetric(w_q: torch.Tensor, w_scales: torch.Tensor) -> torch.Tensor:
    lo = ((w_q & 0x0F).to(torch.int16) - 8).to(torch.bfloat16)
    hi = ((w_q >> 4).to(torch.int16) - 8).to(torch.bfloat16)
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*w_q.shape[:-1], w_q.shape[-1] * 2)
    grouped = unpacked.reshape(*w_q.shape[:-1], w_scales.shape[-1], 64) * w_scales.unsqueeze(-1)
    return grouped.reshape(*w_q.shape[:-1], w_q.shape[-1] * 2)


def eager_full_dequant_baseline(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q: torch.Tensor,
    w2_scales: torch.Tensor,
    gate_up_lora_a: torch.Tensor,
    gate_up_lora_b: torch.Tensor,
    down_lora_a: torch.Tensor,
    down_lora_b: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    adapter_id: torch.Tensor,
    adapter_ranks: tuple[int, ...],
    lora_scales: torch.Tensor,
    ep_rank: torch.Tensor,
    *,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Baseline 1 (1.0x): Eager full-bank dequantization + per-expert/per-adapter Python loop."""
    n_tokens, d_model = x.shape
    if n_tokens == 0:
        return torch.zeros_like(x)
    e_local, two_f, _ = w13_q.shape
    f_dim = two_f // 2
    r_max = down_lora_b.shape[-1]
    num_adapters = len(adapter_ranks)

    w13_full = _dequantize_q4_symmetric(w13_q, w13_scales)
    w2_full = _dequantize_q4_symmetric(w2_q, w2_scales)
    local_start = int(ep_rank[0].item()) * e_local
    compute_dtype = torch.float32 if x.dtype == torch.float32 else torch.bfloat16

    y_accum = torch.zeros((n_tokens, d_model), device=x.device, dtype=torch.float32)
    h_by_adapter = []
    for a in range(num_adapters):
        r_a = adapter_ranks[a]
        hg = F.linear(x.to(compute_dtype), gate_up_lora_a[a, :r_a, :].to(compute_dtype)).float()
        hu = F.linear(x.to(compute_dtype), gate_up_lora_a[a, r_max : r_max + r_a, :].to(compute_dtype)).float()
        h_by_adapter.append((hg, hu))

    inner_accum = [
        torch.zeros((n_tokens, adapter_ranks[a]), device=x.device, dtype=torch.float32)
        for a in range(num_adapters)
    ]
    for e in range(e_local):
        tok_idx, choice_idx = torch.nonzero(topk_ids == (local_start + e), as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        x_e = x[tok_idx].to(compute_dtype)
        gu_e = F.linear(x_e, w13_full[e].to(compute_dtype)).float()
        gu_g, gu_u = gu_e[:, :f_dim], gu_e[:, f_dim:]
        aid_e = adapter_id[tok_idx]
        for a in range(num_adapters):
            a_sel = aid_e == a
            if not bool(a_sel.any().item()):
                continue
            r_a = adapter_ranks[a]
            s_a = lora_scales[a].float()
            t_a = tok_idx[a_sel]
            sel_rows = torch.nonzero(a_sel, as_tuple=True)[0]
            gu_g = gu_g.index_add(
                0,
                sel_rows,
                s_a * F.linear(h_by_adapter[a][0][t_a].to(compute_dtype), gate_up_lora_b[a, e, :f_dim, :r_a].to(compute_dtype)).float(),
            )
            gu_u = gu_u.index_add(
                0,
                sel_rows,
                s_a * F.linear(h_by_adapter[a][1][t_a].to(compute_dtype), gate_up_lora_b[a, e, f_dim:, :r_a].to(compute_dtype)).float(),
            )
        gam = topk_weights[tok_idx, choice_idx].float().unsqueeze(-1)
        act_e = (gate_cap * torch.tanh(gu_g / gate_cap) * torch.sigmoid(gu_g) * up_cap * torch.tanh(gu_u / up_cap) * gam).to(compute_dtype)
        y_accum = y_accum.index_add(0, tok_idx, F.linear(act_e, w2_full[e].to(compute_dtype)).float())
        for a in range(num_adapters):
            a_sel = aid_e == a
            if not bool(a_sel.any().item()):
                continue
            r_a = adapter_ranks[a]
            in_a = F.linear(act_e[a_sel], down_lora_a[a, e, :r_a, :].to(compute_dtype)).float()
            inner_accum[a] = inner_accum[a].index_add(0, tok_idx[a_sel], in_a)

    for a in range(num_adapters):
        r_a = adapter_ranks[a]
        s_a = lora_scales[a].float()
        a_mask = (adapter_id == a).float().unsqueeze(-1)
        y_accum = y_accum + (s_a * F.linear(inner_accum[a].to(compute_dtype), down_lora_b[a, :, :r_a].to(compute_dtype)).float()) * a_mask
    return y_accum.to(x.dtype)


def sorted_streaming_pytorch_baseline(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q: torch.Tensor,
    w2_scales: torch.Tensor,
    gate_up_lora_a: torch.Tensor,
    gate_up_lora_b: torch.Tensor,
    down_lora_a: torch.Tensor,
    down_lora_b: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    adapter_id: torch.Tensor,
    adapter_ranks: tuple[int, ...],
    lora_scales: torch.Tensor,
    ep_rank: torch.Tensor,
    *,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Baseline 2: Competing device-sorted streaming-dequantization PyTorch reference (batched outer bmm)."""
    n_tokens, d_model = x.shape
    if n_tokens == 0:
        return torch.zeros_like(x)
    e_local, two_f, _ = w13_q.shape
    f_dim = two_f // 2
    top_k = topk_ids.shape[1]
    r_max = down_lora_b.shape[-1]
    comp_dtype = torch.float32 if x.dtype == torch.float32 else torch.bfloat16

    ranks_t = torch.tensor(adapter_ranks, dtype=torch.int32, device=x.device)
    rmask = (torch.arange(r_max, dtype=torch.int32, device=x.device).unsqueeze(0) < ranks_t.unsqueeze(1)).float()
    rmask2 = torch.cat((rmask, rmask), dim=1)

    flat_e = topk_ids.reshape(-1).to(torch.int32) - ep_rank[0].to(torch.int32) * e_local
    is_local = (flat_e >= 0) & (flat_e < e_local)
    sort_key = torch.where(is_local, flat_e, e_local)
    perm = torch.argsort(sort_key, stable=True)
    sorted_key = sort_key[perm]
    offsets = torch.searchsorted(sorted_key, torch.arange(e_local + 1, device=x.device, dtype=sorted_key.dtype))
    tok_idx = perm // top_k
    gamma_sorted = topk_weights.reshape(-1)[perm].float()

    aid_c = adapter_id.to(torch.int32)
    safe_aid = aid_c.clamp_min(0).long()
    has_lora = (aid_c >= 0).to(comp_dtype).unsqueeze(-1)
    gu_a_masked = (gate_up_lora_a.float() * rmask2.unsqueeze(-1)).to(comp_dtype)
    h_tok = torch.bmm(x.to(comp_dtype).unsqueeze(1), gu_a_masked[safe_aid].transpose(1, 2)).squeeze(1) * has_lora

    m_rows = n_tokens * top_k
    x_routed = x[tok_idx].to(comp_dtype)
    h_routed = h_tok[tok_idx]
    aid_routed = aid_c[tok_idx].clamp_min(0).long()
    has_routed_lora = (aid_c[tok_idx] >= 0).float().unsqueeze(-1)
    scale_routed = lora_scales.float()[aid_routed].unsqueeze(-1) * has_routed_lora

    y_routed = torch.zeros((m_rows, d_model), device=x.device, dtype=torch.float32)
    inner_routed = torch.zeros((m_rows, r_max), device=x.device, dtype=torch.float32)
    offs_cpu = offsets.tolist()
    for e in range(e_local):
        s, en = offs_cpu[e], offs_cpu[e + 1]
        if s >= en:
            continue
        w13_e = _dequantize_q4_symmetric(w13_q[e], w13_scales[e]).to(comp_dtype)
        gu_base = F.linear(x_routed[s:en], w13_e).float()
        ar_e = aid_routed[s:en]
        b_e = (gate_up_lora_b[:, e].float() * rmask.unsqueeze(1)).to(comp_dtype)[ar_e]
        dg = torch.bmm(h_routed[s:en, :r_max].unsqueeze(1), b_e[:, :f_dim, :].transpose(1, 2)).squeeze(1).float()
        du = torch.bmm(h_routed[s:en, r_max:].unsqueeze(1), b_e[:, f_dim:, :].transpose(1, 2)).squeeze(1).float()
        gu = gu_base + scale_routed[s:en] * torch.cat((dg, du), dim=-1)
        g_p, u_p = gu[:, :f_dim], gu[:, f_dim:]
        act = (gate_cap * torch.tanh(g_p / gate_cap) * torch.sigmoid(g_p) * up_cap * torch.tanh(u_p / up_cap) * gamma_sorted[s:en].unsqueeze(-1)).to(comp_dtype)

        w2_e = _dequantize_q4_symmetric(w2_q[e], w2_scales[e]).to(comp_dtype)
        y_routed[s:en] = F.linear(act, w2_e).float()
        da_e = (down_lora_a[:, e].float() * rmask.unsqueeze(-1)).to(comp_dtype)[ar_e]
        inner_routed[s:en] = torch.bmm(act.unsqueeze(1), da_e.transpose(1, 2)).squeeze(1).float() * has_routed_lora[s:en]

    y_out = torch.zeros((n_tokens, d_model), device=x.device, dtype=torch.float32)
    y_out.index_add_(0, tok_idx, y_routed)
    inner_tok = torch.zeros((n_tokens, r_max), device=x.device, dtype=torch.float32)
    inner_tok.index_add_(0, tok_idx, inner_routed)

    dn_b_scaled = (down_lora_b.float() * (rmask * lora_scales.float().unsqueeze(-1)).unsqueeze(1)).to(comp_dtype)
    y_lora = torch.bmm(inner_tok.to(comp_dtype).unsqueeze(1), dn_b_scaled[safe_aid].transpose(1, 2)).squeeze(1)
    y_out = y_out + y_lora.float() * (aid_c >= 0).float().unsqueeze(-1)
    return y_out.to(x.dtype)


def make_problem(
    n_tokens: int,
    e_local: int,
    top_k: int,
    d_model: int,
    f_dim: int,
    adapter_ranks: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
):
    g = torch.Generator().manual_seed(seed)
    num_adapters = len(adapter_ranks)
    r_max = max(adapter_ranks)

    x = (torch.randn(n_tokens, d_model, generator=g, dtype=dtype) * 0.6).to(device).requires_grad_(True)
    w13_q = torch.randint(0, 256, (e_local, 2 * f_dim, d_model // 2), generator=g, dtype=torch.uint8).to(device)
    w13_s = (torch.rand(e_local, 2 * f_dim, d_model // 64, generator=g, dtype=torch.bfloat16) * 0.015 + 0.002).to(device)
    w2_q = torch.randint(0, 256, (e_local, d_model, f_dim // 2), generator=g, dtype=torch.uint8).to(device)
    w2_s = (torch.rand(e_local, d_model, f_dim // 64, generator=g, dtype=torch.bfloat16) * 0.015 + 0.002).to(device)

    gu_a = (torch.randn(num_adapters, 2 * r_max, d_model, generator=g, dtype=dtype) * 0.05).to(device).requires_grad_(True)
    gu_b = (torch.randn(num_adapters, e_local, 2 * f_dim, r_max, generator=g, dtype=dtype) * 0.05).to(device).requires_grad_(True)
    dn_a = (torch.randn(num_adapters, e_local, r_max, f_dim, generator=g, dtype=dtype) * 0.05).to(device).requires_grad_(True)
    dn_b = (torch.randn(num_adapters, d_model, r_max, generator=g, dtype=dtype) * 0.05).to(device).requires_grad_(True)

    scores = torch.randn(n_tokens, e_local, generator=g)
    topk_vals, topk_ids = torch.topk(scores, top_k, dim=-1)
    topk_weights = topk_vals.softmax(dim=-1).to(device)
    topk_ids = topk_ids.to(torch.int32).to(device)
    adapter_id = torch.randint(-1, num_adapters, (n_tokens,), generator=g, dtype=torch.int32).to(device)
    lora_scales = torch.tensor([2.0 / r for r in adapter_ranks], dtype=torch.float32, device=device)
    ep_rank = torch.zeros((1,), dtype=torch.int32, device=device)

    return {
        "x": x,
        "w13_q": w13_q,
        "w13_scales": w13_s,
        "w2_q": w2_q,
        "w2_scales": w2_s,
        "gate_up_lora_a": gu_a,
        "gate_up_lora_b": gu_b,
        "down_lora_a": dn_a,
        "down_lora_b": dn_b,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "adapter_id": adapter_id,
        "adapter_ranks": adapter_ranks,
        "lora_scales": lora_scales,
        "ep_rank": ep_rank,
    }


def clone_prob(prob: dict) -> dict:
    return {
        k: (v.detach().clone().requires_grad_(v.requires_grad) if isinstance(v, torch.Tensor) else v)
        for k, v in prob.items()
    }


def measure_saved_mb(fn, prob: dict) -> float:
    p_copy = clone_prob(prob)
    ignore = {t.untyped_storage().data_ptr() for t in p_copy.values() if isinstance(t, torch.Tensor)}
    seen: set[int] = set()
    saved_bytes = 0

    def pack_h(t: torch.Tensor):
        nonlocal saved_bytes
        p = t.untyped_storage().data_ptr()
        if p not in ignore and p not in seen:
            seen.add(p)
            saved_bytes += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack_h, lambda z: z):
        y = fn(**p_copy)
        loss = y.float().square().mean()
    loss.backward()
    return saved_bytes / (1024.0 * 1024.0)


def time_fn(fn, prob: dict, warmup: int, iters: int, has_cuda: bool) -> float:
    p_run = clone_prob(prob)
    trainables = [p_run["x"], p_run["gate_up_lora_a"], p_run["gate_up_lora_b"], p_run["down_lora_a"], p_run["down_lora_b"]]
    for _ in range(warmup):
        for t in trainables:
            t.grad = None
        fn(**p_run).float().square().mean().backward()
    if has_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        for t in trainables:
            t.grad = None
        t0 = time.perf_counter()
        fn(**p_run).float().square().mean().backward()
        if has_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device("cuda" if has_cuda else "cpu")
    dtype = torch.bfloat16

    n_tokens = 64 if args.smoke else 384
    e_local = 12 if args.smoke else 48
    top_k = 4
    d_model = 128 if args.smoke else 1024
    f_dim = 64 if args.smoke else 512
    ranks = (8, 16, 24, 32)

    prob = make_problem(n_tokens, e_local, top_k, d_model, f_dim, ranks, device, dtype, seed=42)

    # Parity check against starter baseline
    p_ref = clone_prob(prob)
    p_cand = clone_prob(prob)
    y_ref = eager_full_dequant_baseline(**p_ref)
    y_cand = routed_moe_lora_forward(**p_cand)
    y_ref.float().square().mean().backward()
    y_cand.float().square().mean().backward()
    fwd_rel_l2 = float((y_cand.float() - y_ref.float()).norm().item() / max(y_ref.float().norm().item(), 1e-12))
    grad_cos = min(
        float(F.cosine_similarity(p_cand[k].grad.float().flatten(), p_ref[k].grad.float().flatten(), dim=0).item())
        for k in ("x", "gate_up_lora_a", "gate_up_lora_b", "down_lora_a", "down_lora_b")
    )

    base1_saved = measure_saved_mb(eager_full_dequant_baseline, prob)
    base2_saved = measure_saved_mb(sorted_streaming_pytorch_baseline, prob)
    cand_saved = measure_saved_mb(routed_moe_lora_forward, prob)

    warmup = 1 if args.smoke else 4
    iters = 3 if args.smoke else 10
    base1_ms = time_fn(eager_full_dequant_baseline, prob, warmup=1, iters=max(2, iters // 2), has_cuda=has_cuda)
    base2_ms = time_fn(sorted_streaming_pytorch_baseline, prob, warmup=warmup, iters=iters, has_cuda=has_cuda)
    cand_ms = time_fn(routed_moe_lora_forward, prob, warmup=warmup, iters=iters, has_cuda=has_cuda)

    print(
        json.dumps(
            {
                "device": str(device),
                "shape": {"tokens": n_tokens, "e_local": e_local, "top_k": top_k, "d_model": d_model, "f_dim": f_dim},
                "parity": {
                    "fwd_rel_l2": round(fwd_rel_l2, 6),
                    "min_grad_cos": round(grad_cos, 6),
                },
                "baselines": {
                    "starter_eager_full_dequant_1x": {
                        "median_step_ms": round(base1_ms, 3),
                        "saved_extra_mb": round(base1_saved, 3),
                        "speedup": 1.0,
                    },
                    "competing_sorted_streaming_pytorch": {
                        "median_step_ms": round(base2_ms, 3),
                        "saved_extra_mb": round(base2_saved, 3),
                        "speedup_vs_starter": round(base1_ms / max(base2_ms, 1e-6), 3),
                    },
                },
                "candidate": {
                    "median_step_ms": round(cand_ms, 3),
                    "saved_extra_mb": round(cand_saved, 3),
                    "saved_ratio_vs_starter": round(cand_saved / max(base1_saved, 1e-6), 4),
                    "speedup_vs_starter": round(base1_ms / max(cand_ms, 1e-6), 3),
                    "speedup_vs_streaming_pytorch": round(base2_ms / max(cand_ms, 1e-6), 3),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
