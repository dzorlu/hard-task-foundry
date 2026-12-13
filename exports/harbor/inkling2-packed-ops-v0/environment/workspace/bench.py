"""Local benchmark & saved-memory inspector for inkling2-packed-ops-v0."""
from __future__ import annotations

import argparse
import json
import time

import torch

from inkling2_ops import Inkling2OpsConfig, Inkling2PackedBlock


def make_inputs(n_tokens: int, cfg: Inkling2OpsConfig, device: torch.device, dtype: torch.dtype, seed: int):
    g = torch.Generator().manual_seed(seed)
    H, dh, d_ff = cfg.num_heads, cfg.head_dim, cfg.d_ff
    q = (torch.randn(n_tokens, H, dh, generator=g, dtype=dtype) * 1.8).to(device).requires_grad_(True)
    k = (torch.randn(n_tokens, H, dh, generator=g, dtype=dtype) * 1.8).to(device).requires_grad_(True)
    v = torch.randn(n_tokens, H, dh, generator=g, dtype=dtype).to(device).requires_grad_(True)
    attn_out = torch.randn(n_tokens, H, dh, generator=g, dtype=dtype).to(device).requires_grad_(True)
    mlp_gate_up = (torch.randn(n_tokens, 2 * d_ff, generator=g, dtype=dtype) * 3.0).to(device).requires_grad_(True)
    mlp_down_in = torch.randn(n_tokens, H, dh, generator=g, dtype=dtype).to(device).requires_grad_(True)
    dyn_weights = (torch.randn(n_tokens, 4, H, 4, generator=g, dtype=dtype) * 0.1).to(device).requires_grad_(True)

    # Ragged document boundaries including short & medium documents
    cuts = [0]
    pos = 0
    step_lens = [1, 3, 0, 17, 64, 129, 255, 512]
    idx = 0
    while pos < n_tokens:
        nxt = min(n_tokens, pos + step_lens[idx % len(step_lens)])
        cuts.append(nxt)
        pos = nxt
        idx += 1
    cu_seqlens = torch.tensor(cuts, dtype=torch.int32, device=device)
    return (q, k, v, attn_out, mlp_gate_up, mlp_down_in, dyn_weights, cu_seqlens)


def measure_saved_bytes(block: Inkling2PackedBlock, inputs):
    seen_ptrs: set[int] = set()
    total_bytes = 0

    def pack_hook(t: torch.Tensor):
        nonlocal total_bytes
        ptr = t.untyped_storage().data_ptr()
        # Exclude model parameter storages
        if ptr not in param_ptrs and ptr not in input_ptrs and ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_bytes += t.numel() * t.element_size()
        return t

    param_ptrs = {p.untyped_storage().data_ptr() for p in block.parameters()}
    input_ptrs = {t.untyped_storage().data_ptr() for t in inputs if isinstance(t, torch.Tensor)}
    block.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
        outs = block(*inputs)
        loss = sum(o.float().square().mean() for o in outs)
    loss.backward()
    return total_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device('cuda' if has_cuda else 'cpu')
    dtype = torch.bfloat16

    cfg = Inkling2OpsConfig(
        num_heads=8 if args.smoke else 24,
        head_dim=32 if args.smoke else 64,
        d_ff=512 if args.smoke else 4608,
        seed=42,
    )
    n_tokens = 512 if args.smoke else 8192
    warmup = 2 if args.smoke else 4
    iters = 4 if args.smoke else 12

    block = Inkling2PackedBlock(cfg).to(device)
    inp0 = make_inputs(n_tokens, cfg, device, dtype, seed=100)
    saved_extra_mb = measure_saved_bytes(block, inp0) / (1024.0 * 1024.0)

    peak_extra_mb = None
    if has_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        block.zero_grad(set_to_none=True)
        for t in inp0[:-1]:
            t.grad = None
        outs = block(*inp0)
        loss = sum(o.float().square().mean() for o in outs)
        loss.backward()
        torch.cuda.synchronize()
        peak_extra_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 * 1024.0)

    batches = [make_inputs(n_tokens, cfg, device, dtype, seed=200 + i) for i in range(warmup + iters)]
    for i in range(warmup):
        block.zero_grad(set_to_none=True)
        outs = block(*batches[i])
        sum(o.float().square().mean() for o in outs).backward()
    if has_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for i in range(warmup, warmup + iters):
        block.zero_grad(set_to_none=True)
        if has_cuda:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            outs = block(*batches[i])
            sum(o.float().square().mean() for o in outs).backward()
            e1.record()
            torch.cuda.synchronize()
            times_ms.append(e0.elapsed_time(e1))
        else:
            t0 = time.perf_counter()
            outs = block(*batches[i])
            sum(o.float().square().mean() for o in outs).backward()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    print(
        json.dumps(
            {
                'device': str(device),
                'dtype': str(dtype),
                'n_tokens': n_tokens,
                'saved_extra_autogen_mb': round(saved_extra_mb, 3),
                'cuda_peak_extra_mb': round(peak_extra_mb, 3) if peak_extra_mb is not None else None,
                'median_step_ms': round(times_ms[len(times_ms) // 2], 3),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
