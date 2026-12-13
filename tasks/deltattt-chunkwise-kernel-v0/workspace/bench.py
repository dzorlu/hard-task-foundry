"""Local training-step benchmark for deltattt-chunkwise-kernel-v0."""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext

import torch

from deltattt import DeltaTTTConfig, DeltaTTTLayer


def precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device('cuda' if has_cuda else 'cpu')
    dtype = torch.bfloat16 if has_cuda else torch.float32
    if has_cuda:
        torch.set_float32_matmul_precision('high')

    cfg = DeltaTTTConfig(
        d_model=128 if args.smoke else 512,
        num_heads=4 if args.smoke else 8,
        head_dim=32 if args.smoke else 64,
        init_rank=16 if args.smoke else 32,
        seed=42,
    )
    batch_size = 2 if args.smoke else 4
    seq_len = 192 if args.smoke else 1024
    warmup = 2 if args.smoke else 4
    iters = 4 if args.smoke else 12

    layer = DeltaTTTLayer(cfg).to(device).train()
    g = torch.Generator().manual_seed(1001)
    xs = [
        torch.randn(batch_size, seq_len, cfg.d_model, generator=g, dtype=dtype).to(device).requires_grad_(True)
        for _ in range(warmup + iters)
    ]

    for i in range(warmup):
        layer.zero_grad(set_to_none=True)
        with precision_ctx(device, dtype):
            out = layer(xs[i])
            loss = out.float().square().mean()
        loss.backward()
    if has_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for i in range(warmup, warmup + iters):
        layer.zero_grad(set_to_none=True)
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

    times_ms.sort()
    print(
        json.dumps(
            {
                'device': str(device),
                'dtype': str(dtype),
                'shape': [batch_size, seq_len, cfg.d_model],
                'parameters': sum(p.numel() for p in layer.parameters()),
                'median_step_ms': round(times_ms[len(times_ms) // 2], 3),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
