"""Fast local training and 6x-depth extrapolation evaluation for looped-hc-arch-v0."""
import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from data_gen import build_workspace_dataset
from model import Config, InfiLoop, compile_model, loss_function


def precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def batch_iterator(data_dir: Path, batch_size: int, seed: int):
    x = np.load(data_dir / 'train' / 'all__inputs.npy', mmap_mode='r')
    y = np.load(data_dir / 'train' / 'all__labels.npy', mmap_mode='r')
    bounds = np.load(data_dir / 'train' / 'all__group_indices.npy')
    n_groups = len(bounds) - 1
    rng = np.random.default_rng(seed)
    order = np.empty(0, dtype=np.int64)
    while True:
        while len(order) < batch_size:
            order = np.concatenate((order, rng.permutation(n_groups)))
        groups, order = order[:batch_size], order[batch_size:]
        idx = rng.integers(bounds[groups], bounds[groups + 1])
        yield np.array(x[idx], dtype=np.int64), np.array(y[idx], dtype=np.int64)


@torch.no_grad()
def evaluate_extrapolation(model, val_x: np.ndarray, val_y: np.ndarray, device, dtype, train_seg: int = 3, max_seg: int = 18):
    model.eval()
    inputs = torch.as_tensor(val_x, dtype=torch.long, device=device)
    labels = torch.as_tensor(val_y, dtype=torch.long, device=device)
    state = None
    solved_train = None
    solved_max = None
    cells_train = cells_max = 0.0
    with precision_ctx(device, dtype):
        for s in range(1, max_seg + 1):
            logits, state = model(inputs, state)
            preds = logits.argmax(dim=-1)
            corr = preds.eq(labels)
            bok = corr.all(dim=-1)
            if s == train_seg:
                solved_train = bok.clone()
                cells_train = float(corr.float().mean().item())
            if s == max_seg:
                solved_max = bok.clone()
                cells_max = float(corr.float().mean().item())

    n_solved_train = int(solved_train.sum().item())
    n_unsolved_train = int((~solved_train).sum().item())
    lost = int((solved_train & (~solved_max)).sum().item()) / max(1, n_solved_train)
    gained = int(((~solved_train) & solved_max).sum().item()) / max(1, n_unsolved_train)
    return {
        f'exact_at_{train_seg}': round(float(solved_train.float().mean().item()), 5),
        f'cell_at_{train_seg}': round(cells_train, 5),
        f'exact_at_{max_seg}': round(float(solved_max.float().mean().item()), 5),
        f'cell_at_{max_seg}': round(cells_max, 5),
        f'gained_at_{max_seg}': round(gained, 5),
        f'lost_at_{max_seg}': round(lost, 5),
    }


def run_train(args):
    data_dir = Path(args.data)
    if not (data_dir / 'train' / 'all__inputs.npy').exists():
        build_workspace_dataset(str(data_dir))

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device('cuda' if has_cuda else 'cpu')
    dtype = torch.bfloat16 if has_cuda else torch.float32
    if has_cuda:
        torch.set_float32_matmul_precision('high')

    steps = 6 if args.smoke else args.steps
    batch_size = 8 if args.smoke else args.batch_size
    warmup = 2 if args.smoke else args.warmup

    torch.manual_seed(args.seed)
    cfg = Config(
        hidden_size=192,
        num_heads=6,
        layers=2,
        h_cycles=2,
        l_cycles=4,
        backbone_seed=args.seed,
        grid_size=6,
        vocab_size=8,
    )
    raw_model = InfiLoop(cfg, dtype=dtype).to(device).train()
    param_count = sum(p.numel() for p in raw_model.parameters())
    params_dict = {n: p for n, p in raw_model.named_parameters() if n != 'prefix'}
    ema = {n: p.detach().clone() for n, p in params_dict.items()}

    if not args.no_compile and has_cuda:
        raw_model = compile_model(raw_model, device)

    optimizer = torch.optim.AdamW(params_dict.values(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    batches = batch_iterator(data_dir, batch_size, args.seed)
    x_np = y_np = None
    state = None

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if (step - 1) % args.segments == 0 or x_np is None:
            x_np, y_np = next(batches)
            state = None
        inputs = torch.as_tensor(x_np, dtype=torch.long, device=device)
        labels = torch.as_tensor(y_np, dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)
        raw_model.prefix.grad = None
        with precision_ctx(device, dtype):
            logits, state = raw_model(inputs, state)
            loss = loss_function(logits, labels)
        loss.backward()

        if step < warmup:
            mult = step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g['lr'] = args.lr * mult
        with torch.no_grad():
            plr = args.prefix_lr * mult
            if raw_model.prefix.grad is not None:
                raw_model.prefix.mul_(1.0 - plr).add_(raw_model.prefix.grad.sign(), alpha=-plr)
        optimizer.step()
        with torch.no_grad():
            for n, p in params_dict.items():
                ema[n].mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)

        if step == 1 or step % args.log_every == 0 or step == steps:
            print(
                json.dumps(
                    {
                        'step': step,
                        'loss': round(float(loss.item()), 5),
                        'elapsed_s': round(time.perf_counter() - t0, 2),
                    }
                ),
                flush=True,
            )

    # Load EMA parameters into a clean eval model
    eval_model = InfiLoop(cfg, dtype=dtype).to(device).eval()
    eval_sd = eval_model.state_dict()
    eval_sd['prefix'] = raw_model.prefix.detach().clone()
    for n, v in ema.items():
        clean_n = n.replace('._orig_mod', '')
        eval_sd[clean_n] = v.detach().clone()
    eval_model.load_state_dict(eval_sd, strict=True)

    val_x = np.load(data_dir / 'val' / 'all__inputs.npy')
    val_y = np.load(data_dir / 'val' / 'all__labels.npy')
    if args.smoke:
        val_x, val_y = val_x[:16], val_y[:16]
    metrics = evaluate_extrapolation(eval_model, val_x, val_y, device, dtype, train_seg=args.segments, max_seg=18)
    metrics['parameters'] = param_count
    metrics['train_elapsed_s'] = round(time.perf_counter() - t0, 2)
    print('VAL_SUMMARY:' + json.dumps(metrics), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--steps', type=int, default=850)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--segments', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1.2e-3)
    parser.add_argument('--prefix-lr', type=float, default=3e-3)
    parser.add_argument('--weight-decay', type=float, default=0.1)
    parser.add_argument('--ema-decay', type=float, default=0.985)
    parser.add_argument('--warmup', type=int, default=60)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-every', type=int, default=200)
    parser.add_argument('--no-compile', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    run_train(parser.parse_args())
