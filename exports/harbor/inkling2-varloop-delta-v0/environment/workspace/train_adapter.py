"""Local runner & budget/causality sanity checker for inkling2-varloop-delta-v0."""
from __future__ import annotations

import argparse
import json
import time
import torch

if not torch.cuda.is_available():
    torch.set_num_threads(1)

import adapter as adapter_mod
from base_model import load_frozen_base_model, sample_training_batch


def evaluate_in_distribution_and_overloop(base_model, adapter, device: torch.device, n_batches: int = 3) -> dict:
    """Evaluate on visible training task_kinds (`hop_1..hop_5` and `general`) across shallow, K=3, K=6, and K=12."""
    base_model.eval()
    if adapter is not None:
        adapter.eval()
    cases = [
        ("K1_hop1", 1, "hop_1"),
        ("K2_hop2", 2, "hop_2"),
        ("K3_gen", 3, "general"),
        ("K3_hop3", 3, "hop_3"),
        ("K6_hop5", 6, "hop_5"),
        ("K12_hop2_ret", 12, "hop_2"),
        ("K12_hop3_ret", 12, "hop_3"),
    ]
    out: dict[str, float] = {}
    with torch.no_grad():
        for name, K, tk in cases:
            corr = 0
            tot = 0
            for b_i in range(n_batches):
                seq, targ = sample_training_batch(64, tk, device=device, seed=40_000 + b_i)
                logits = base_model(seq[:, :-1], num_passes=K, adapter=adapter)
                pred = logits[:, -1].argmax(dim=-1)
                corr += int((pred == targ).sum().item())
                tot += 64
            out[name] = round(corr / tot, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke run")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_frozen_base_model(device=device)
    base_params = sum(p.numel() for p in base.parameters())

    print(f"Device: {device} | Frozen base params: {base_params:,}")
    print("Frozen K=3 base eval:", json.dumps(evaluate_in_distribution_and_overloop(base, None, device, n_batches=2)))

    t0 = time.perf_counter()
    torch.manual_seed(0)
    adp = adapter_mod.train_adapter(base, device=device, smoke=args.smoke)
    elapsed = time.perf_counter() - t0

    adp_params = sum(p.numel() for p in adp.parameters()) + sum(b.numel() for b in adp.buffers())
    pct = 100.0 * adp_params / base_params
    print(f"Adapter params+buffers: {adp_params:,} ({pct:.2f}% <= 6.00%) | Trained in {elapsed:.2f}s")
    print("Adapter local eval:", json.dumps(evaluate_in_distribution_and_overloop(base, adp, device, n_batches=3)))


if __name__ == "__main__":
    main()
