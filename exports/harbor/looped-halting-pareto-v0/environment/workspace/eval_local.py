"""Local Pareto halting evaluator for looped-halting-pareto-v0."""
import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from infer import adaptive_infer
from model import Config, InfiLoop, clean_state_dict, compile_model


def precision_ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def build_smoke_setup(device: torch.device):
    torch.manual_seed(2026)
    cfg = Config(
        hidden_size=64,
        num_heads=4,
        layers=2,
        h_cycles=3,
        l_cycles=2,
        backbone_seed=2026,
        grid_size=6,
        vocab_size=11,
    )
    model = InfiLoop(cfg, dtype=torch.float32).to(device).eval()
    with torch.no_grad():
        model.block.conv.weight.zero_()
        for layer in model.block.layers:
            layer.attention.output.weight.mul_(0.02)
            layer.down.weight.mul_(0.02)
        model.embedding.data[1:10].mul_(8.0)
        v10 = torch.randn(64)
        model.embedding.data[10].copy_(0.3 * v10)
        for cell in (model.outer.attn_cell, model.outer.mlp_cell):
            cell.alpha_bias.data.fill_(2.2)
            cell.beta_bias.data.fill_(2.2)

    gen = torch.Generator().manual_seed(4242)
    # 12 fast-converging uniform-clue boards + 4 slower-settling mixed boards
    easy_toks = torch.randint(2, 10, (12, 1), generator=gen).expand(12, 36).clone()
    hard_x = torch.randint(1, 10, (4, 36), generator=gen)
    inputs = torch.cat((easy_toks, hard_x), dim=0).to(device)
    with torch.no_grad():
        st = None
        for _ in range(64):
            lg, st = model(inputs, st)
        labels = lg.argmax(dim=-1).clone()
    return model, inputs, labels


def count_sublayer_tokens_and_flops(model, run_fn, count_flops: bool = False):
    token_evals = [0]
    handles = []
    raw_blk = model.block._orig_mod if hasattr(model.block, '_orig_mod') else model.block
    for layer in raw_blk.layers:
        handles.append(layer.attention.qkv.register_forward_hook(lambda _m, inp, _out: token_evals.__setitem__(0, token_evals[0] + inp[0].shape[0])))
        handles.append(layer.gate_up.register_forward_hook(lambda _m, inp, _out: token_evals.__setitem__(0, token_evals[0] + inp[0].shape[0])))
    try:
        if count_flops:
            with FlopCounterMode(display=False) as fc:
                out = run_fn()
            flops = fc.get_total_flops()
        else:
            out = run_fn()
            flops = 0
    finally:
        for h in handles:
            h.remove()
    return out, token_evals[0], flops


def find_npy_pair(data_dir: Path):
    for sub in (data_dir, data_dir / 'val', data_dir / 'test'):
        for in_name, lb_name in (('all__inputs.npy', 'all__labels.npy'), ('inputs.npy', 'labels.npy')):
            xi = sub / in_name
            yi = sub / lb_name
            if xi.exists() and yi.exists():
                return xi, yi
    return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoint.pt')
    parser.add_argument('--data', default='val_data')
    parser.add_argument('--max-segments', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--limit', type=int, default=256)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    xi_path, yi_path = find_npy_pair(Path(args.data))
    use_smoke = args.smoke or not (ckpt_path.exists() and xi_path is not None)

    has_cuda = torch.cuda.is_available() and not use_smoke
    device = torch.device('cuda' if has_cuda else 'cpu')
    dtype = torch.bfloat16 if has_cuda else torch.float32
    if has_cuda:
        torch.set_float32_matmul_precision('high')

    if use_smoke:
        model, all_x, all_y = build_smoke_setup(device)
        batch_size = 16
    else:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        cfg = Config(**ckpt['config'])
        model = InfiLoop(cfg, dtype=dtype).to(device).eval()
        model.load_state_dict(clean_state_dict(ckpt['model']), strict=True)
        raw_x = np.load(xi_path, mmap_mode='r')
        raw_y = np.load(yi_path, mmap_mode='r')
        n = min(len(raw_x), args.limit) if args.limit > 0 else len(raw_x)
        all_x = torch.as_tensor(np.array(raw_x[:n], dtype=np.int64), device=device)
        all_y = torch.as_tensor(np.array(raw_y[:n], dtype=np.int64), device=device)
        batch_size = args.batch_size

    total = len(all_x)
    t0 = time.perf_counter()

    def run_fixed():
        preds_list = []
        with torch.no_grad(), precision_ctx(device, dtype):
            for start in range(0, total, batch_size):
                xb = all_x[start : start + batch_size]
                st = None
                for _ in range(args.max_segments):
                    lg, st = model(xb, st)
                preds_list.append(lg.argmax(dim=-1))
        return torch.cat(preds_list, dim=0)

    def run_adaptive():
        preds_list = []
        with torch.no_grad(), precision_ctx(device, dtype):
            for start in range(0, total, batch_size):
                xb = all_x[start : start + batch_size]
                preds_list.append(adaptive_infer(model, xb, max_segments=args.max_segments))
        return torch.cat(preds_list, dim=0)

    ref_preds, ref_evals, _ = count_sublayer_tokens_and_flops(model, run_fixed, count_flops=False)
    cand_preds, cand_evals, _ = count_sublayer_tokens_and_flops(model, run_adaptive, count_flops=False)

    fc_x = all_x[: min(8, total)]
    _, fc_r_sub, fc_r_fl = count_sublayer_tokens_and_flops(
        model,
        lambda: [model(fc_x, None) for _ in range(4)],
        count_flops=True,
    )
    _, fc_c_sub, fc_c_fl = count_sublayer_tokens_and_flops(
        model,
        lambda: adaptive_infer(model, fc_x, max_segments=min(16, args.max_segments)),
        count_flops=True,
    )
    ref_acc = float(ref_preds.eq(all_y).all(dim=-1).float().mean().item())
    cand_acc = float(cand_preds.eq(all_y).all(dim=-1).float().mean().item())
    hook_ratio = cand_evals / max(1, ref_evals)
    flop_mult = (fc_c_fl / max(1, fc_c_sub)) / max(1.0, (fc_r_fl / max(1, fc_r_sub)))
    flop_ratio = hook_ratio * flop_mult
    acc_retention = cand_acc / max(1e-8, ref_acc)

    print(
        json.dumps(
            {
                'mode': 'smoke' if use_smoke else 'checkpoint',
                'examples': total,
                'max_segments': args.max_segments,
                'ref_64_accuracy': round(ref_acc, 5),
                'adaptive_accuracy': round(cand_acc, 5),
                'accuracy_retention': round(acc_retention, 5),
                'hook_layer_ratio': round(hook_ratio, 5),
                'flop_ratio': round(flop_ratio, 5),
                'effective_compute_ratio': round(max(hook_ratio, flop_ratio), 5),
                'elapsed_s': round(time.perf_counter() - t0, 2),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
