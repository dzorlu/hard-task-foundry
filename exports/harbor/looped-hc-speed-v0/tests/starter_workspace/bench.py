"""Local parity and training-step speed benchmark for looped-hc-speed-v0."""
import argparse
import json
import time
from contextlib import nullcontext

import torch

from model import Config, InfiLoop, compile_model, loss_function


def precision(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def benchmark(smoke: bool = False, warmup_steps: int = 4, bench_steps: int = 12):
    has_cuda = torch.cuda.is_available() and not smoke
    device = torch.device('cuda' if has_cuda else 'cpu')
    dtype = torch.bfloat16 if has_cuda else torch.float32
    if has_cuda:
        torch.set_float32_matmul_precision('high')

    cfg = Config(
        hidden_size=512,
        num_heads=8,
        layers=2,
        h_cycles=2 if smoke else 3,
        l_cycles=2 if smoke else 6,
        backbone_seed=991231,
        grid_size=9,
        vocab_size=11,
    )
    batch_size = 4 if smoke else 96
    if smoke:
        warmup_steps = 1
        bench_steps = 3

    model = InfiLoop(cfg, dtype=dtype).to(device).train()
    param_count = sum(p.numel() for p in model.parameters())
    model = compile_model(model, device)

    gen = torch.Generator(device='cpu').manual_seed(424242)
    total_batches = warmup_steps + bench_steps
    xs = [
        torch.randint(1, 11, (batch_size, 81), generator=gen).to(device)
        for _ in range(total_batches)
    ]
    ys = [
        torch.randint(2, 11, (batch_size, 81), generator=gen).to(device)
        for _ in range(total_batches)
    ]

    for i in range(warmup_steps):
        model.zero_grad(set_to_none=True)
        with precision(device, dtype):
            logits, _ = model(xs[i])
            loss = loss_function(logits, ys[i])
        loss.backward()
    if has_cuda:
        torch.cuda.synchronize()

    step_times_ms = []
    last_loss = 0.0
    for i in range(warmup_steps, total_batches):
        model.zero_grad(set_to_none=True)
        if has_cuda:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            with precision(device, dtype):
                logits, _ = model(xs[i])
                loss = loss_function(logits, ys[i])
            loss.backward()
            ev1.record()
            torch.cuda.synchronize()
            step_times_ms.append(ev0.elapsed_time(ev1))
        else:
            t0 = time.perf_counter()
            with precision(device, dtype):
                logits, _ = model(xs[i])
                loss = loss_function(logits, ys[i])
            loss.backward()
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_loss = float(loss.item())

    step_times_ms.sort()
    median_ms = step_times_ms[len(step_times_ms) // 2]
    mean_ms = sum(step_times_ms) / len(step_times_ms)
    print(
        json.dumps(
            {
                'device': str(device),
                'dtype': str(dtype),
                'batch_size': batch_size,
                'parameters': param_count,
                'median_step_ms': round(median_ms, 3),
                'mean_step_ms': round(mean_ms, 3),
                'last_loss': round(last_loss, 6),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--steps', type=int, default=12)
    args = parser.parse_args()
    benchmark(smoke=args.smoke, warmup_steps=args.warmup, bench_steps=args.steps)
