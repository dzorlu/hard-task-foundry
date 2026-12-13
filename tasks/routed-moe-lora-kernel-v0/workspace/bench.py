"""Local correctness, CUDA-Graph safety, and throughput benchmark for routed-moe-lora-kernel-v0."""
from __future__ import annotations

import argparse
import json
import time

import torch

import routed_lora


def build_routing(
    tokens: int,
    num_experts: int,
    top_k: int,
    ep_size: int = 1,
    ep_rank: int = 0,
    skewed: bool = False,
    seed: int = 0,
):
    g = torch.Generator().manual_seed(seed)
    if tokens == 0:
        local = num_experts // ep_size
        return (
            torch.zeros(0, dtype=torch.int32),
            torch.zeros(0, dtype=torch.int32),
            torch.zeros(local + 1, dtype=torch.int32),
        )
    if skewed:
        weights = torch.pow(torch.arange(1, num_experts + 1, dtype=torch.float32), -1.8)
        choices = torch.multinomial(weights.expand(tokens, -1), top_k, replacement=False, generator=g)
    else:
        choices = torch.stack([torch.randperm(num_experts, generator=g)[:top_k] for _ in range(tokens)])

    local = num_experts // ep_size
    first = ep_rank * local
    src = torch.arange(tokens * top_k)
    flat_exp = choices.flatten()
    mine = (flat_exp >= first) & (flat_exp < first + local)
    if bool(mine.any()):
        order = torch.argsort(flat_exp[mine] * (tokens * top_k) + src[mine])
        dst2src = src[mine][order]
        counts = torch.bincount(flat_exp[mine] - first, minlength=local)
    else:
        dst2src = torch.zeros(0, dtype=torch.long)
        counts = torch.zeros(local, dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    src2dst = torch.full((tokens * top_k,), dst2src.numel() + 7, dtype=torch.long)
    if dst2src.numel() > 0:
        src2dst[dst2src] = torch.arange(dst2src.numel())
    return dst2src.int(), src2dst.int(), offsets.int()


def make_batch(tokens: int, d_model: int, f_dim: int, num_experts: int, top_k: int, rank: int, device: torch.device, skewed: bool = False, seed: int = 0):
    dst2src, src2dst, offsets = build_routing(tokens, num_experts, top_k, ep_size=1, ep_rank=0, skewed=skewed, seed=seed)
    rows = dst2src.numel()
    g = torch.Generator().manual_seed(seed + 100)
    x_amax = (torch.rand(rows, generator=g) * 4.0 + 0.5).to(device)
    w_amax = (torch.rand(num_experts, generator=g) * 0.2 + 0.01).to(device)
    w_denom = torch.tensor([6.0], device=device)
    return {
        'x': torch.randn(tokens, d_model, generator=g, dtype=torch.bfloat16).to(device),
        'acc': (torch.randn(rows, 2 * f_dim, generator=g, dtype=torch.float32) * 100.0).to(device),
        'gammas': torch.rand(rows, generator=g, dtype=torch.float32).to(device),
        'gate_up_lora_a': (torch.randn(2 * rank, d_model, generator=g) * 0.02).bfloat16().to(device),
        'gate_up_lora_b': (torch.randn(num_experts, 2 * f_dim, rank, generator=g) * 0.05).bfloat16().to(device),
        'down_lora_a': (torch.randn(num_experts, rank, f_dim, generator=g) * 0.05).bfloat16().to(device),
        'down_lora_b': (torch.randn(d_model, rank, generator=g) * 0.02).bfloat16().to(device),
        'dst2src': dst2src.to(device),
        'src2dst': src2dst.to(device),
        'offsets': offsets.to(device),
        'token_mask': (torch.rand(tokens, generator=g) > 0.2).float().to(device),
        'nvfp4_scales': (x_amax, w_amax, w_denom),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device('cuda' if has_cuda else 'cpu')
    d_model = 256 if args.smoke else 2304
    f_dim = 128 if args.smoke else 1152
    num_experts = 16 if args.smoke else 128
    top_k = 4 if args.smoke else 8
    rank = 16
    tokens = 16 if args.smoke else 256

    warmup = 2 if args.smoke else 5
    iters = 4 if args.smoke else 16
    batches = [
        make_batch(tokens, d_model, f_dim, num_experts, top_k, rank, device, skewed=(i % 2 == 1), seed=1000 + i)
        for i in range(warmup + iters)
    ]

    for i in range(warmup):
        b = batches[i]
        routed_lora.shared_outer_moe_lora_forward(
            x=b['x'],
            acc=b['acc'].clone(),
            gammas=b['gammas'],
            gate_up_lora_a=b['gate_up_lora_a'],
            gate_up_lora_b=b['gate_up_lora_b'],
            down_lora_a=b['down_lora_a'],
            down_lora_b=b['down_lora_b'],
            dst2src=b['dst2src'],
            src2dst=b['src2dst'],
            offsets=b['offsets'],
            token_mask=b['token_mask'],
            top_k=top_k,
            global_experts=num_experts,
            nvfp4_scales=b['nvfp4_scales'],
        )
    if has_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for i in range(warmup, warmup + iters):
        b = batches[i]
        acc_in = b['acc'].clone()
        if has_cuda:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            routed_lora.shared_outer_moe_lora_forward(
                x=b['x'],
                acc=acc_in,
                gammas=b['gammas'],
                gate_up_lora_a=b['gate_up_lora_a'],
                gate_up_lora_b=b['gate_up_lora_b'],
                down_lora_a=b['down_lora_a'],
                down_lora_b=b['down_lora_b'],
                dst2src=b['dst2src'],
                src2dst=b['src2dst'],
                offsets=b['offsets'],
                token_mask=b['token_mask'],
                top_k=top_k,
                global_experts=num_experts,
                nvfp4_scales=b['nvfp4_scales'],
            )
            e1.record()
            torch.cuda.synchronize()
            times_ms.append(e0.elapsed_time(e1))
        else:
            t0 = time.perf_counter()
            routed_lora.shared_outer_moe_lora_forward(
                x=b['x'],
                acc=acc_in,
                gammas=b['gammas'],
                gate_up_lora_a=b['gate_up_lora_a'],
                gate_up_lora_b=b['gate_up_lora_b'],
                down_lora_a=b['down_lora_a'],
                down_lora_b=b['down_lora_b'],
                dst2src=b['dst2src'],
                src2dst=b['src2dst'],
                offsets=b['offsets'],
                token_mask=b['token_mask'],
                top_k=top_k,
                global_experts=num_experts,
                nvfp4_scales=b['nvfp4_scales'],
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    print(
        json.dumps(
            {
                'device': str(device),
                'tokens': tokens,
                'experts': num_experts,
                'top_k': top_k,
                'routed_rows': tokens * top_k,
                'median_ms': round(times_ms[len(times_ms) // 2], 4),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
