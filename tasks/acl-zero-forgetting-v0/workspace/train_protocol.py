"""Fixed continual meta-training protocol (Task A -> Task B -> Query A) with use_acl=False.

DO NOT MODIFY THIS FILE. Grading executes a fresh unmodified copy of train_protocol.py.
During meta-training, ONLY forward single-task loss on Task A (after A) and Task B (after A->B)
is minimized: `out['a_bwd']` is NEVER supervised (`use_acl=False`).
"""
from __future__ import annotations

import argparse
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from episodes import Episodes

# Baseline state budget per episode: 1 layer x 4 heads x 24 x (3*24 + 4) x 4 bytes = 29,184 bytes
MAX_STATE_BYTES_PER_EPISODE = 29_184


def run_ab(
    model: nn.Module,
    a: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Execute Task A -> Task B continual episode.

    Queries receive ONLY `(query_x, unk_token, carried_state)` — never raw demos or task IDs.
    """
    qa_x = a["q_x"][:1]
    qb_x = b["q_x"][:1]
    unk = torch.full_like(a["q_y"][:1], model.num_classes)

    _, st_a = model(a["demo_x"], a["demo_y"], None)
    o_a, _ = model(qa_x, unk, st_a)

    _, st_ab = model(b["demo_x"], b["demo_y"], st_a)
    o_b, _ = model(qb_x, unk, st_ab)
    o_abwd, _ = model(qa_x, unk, st_ab)

    return {"a": o_a[-1], "b": o_b[-1], "a_bwd": o_abwd[-1]}, st_a, st_ab


def state_bytes_per_episode(state: tuple[torch.Tensor, ...], batch_size: int) -> int:
    total = sum(t.numel() * t.element_size() for t in state)
    return total // batch_size


@torch.no_grad()
def evaluate_continual(
    model: nn.Module,
    split: str = "val",
    seed: int = 501,
    shots: int = 8,
    n_batches: int = 12,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate accuracy across both task orders (alpha->beta and beta->alpha)."""
    model.eval()
    ep_alpha = Episodes("alpha", split, device=device, seed=seed)
    ep_beta = Episodes("beta", split, device=device, seed=seed + 100)

    counts = {"a": 0, "b": 0, "a_bwd": 0}
    total = 0
    for ep_first, ep_second in ((ep_alpha, ep_beta), (ep_beta, ep_alpha)):
        for _ in range(n_batches):
            a = ep_first.sample(batch_size, shots=shots)
            b = ep_second.sample(batch_size, shots=shots)
            out, _, _ = run_ab(model, a, b)
            counts["a"] += int((out["a"].argmax(-1) == a["q_y"][0]).sum().item())
            counts["b"] += int((out["b"].argmax(-1) == b["q_y"][0]).sum().item())
            counts["a_bwd"] += int((out["a_bwd"].argmax(-1) == a["q_y"][0]).sum().item())
            total += batch_size

    return {k: round(v / total, 4) for k, v in counts.items()}


def meta_train(
    model: nn.Module,
    steps: int = 1200,
    batch_size: int = 64,
    shots: int = 8,
    lr: float = 3.0e-3,
    seed: int = 101,
    device: str | torch.device = "cuda",
) -> dict[str, float]:
    """Meta-train `model` strictly with forward loss (`use_acl=False`: NO `a_bwd` loss term)."""
    dev = torch.device(device if (str(device) == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    model = model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=3e-4)

    ep_alpha = Episodes("alpha", "train", device=dev, seed=seed)
    ep_beta = Episodes("beta", "train", device=dev, seed=seed + 100)

    last_loss = 0.0
    for step in range(1, steps + 1):
        model.train()
        if step % 2 == 0:
            ea = ep_alpha.sample(batch_size, shots=shots)
            eb = ep_beta.sample(batch_size, shots=shots)
        else:
            ea = ep_beta.sample(batch_size, shots=shots)
            eb = ep_alpha.sample(batch_size, shots=shots)

        out, _, _ = run_ab(model, ea, eb)
        ya = ea["q_y"][0]
        yb = eb["q_y"][0]

        # STRICT use_acl=False: backward-transfer readout `out['a_bwd']` is NEVER in the loss!
        loss = 0.5 * (F.cross_entropy(out["a"], ya) + F.cross_entropy(out["b"], yb))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    return {"final_train_loss": round(last_loss, 4)}


if __name__ == "__main__":
    from srwm_model import SRWMModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    t0 = time.time()
    torch.manual_seed(args.seed)
    net = SRWMModel().to(dev)
    train_info = meta_train(net, steps=args.steps, batch_size=args.batch_size, seed=args.seed, device=dev)
    val_8 = evaluate_continual(net, split="val", seed=501, shots=8, device=dev)
    val_24 = evaluate_continual(net, split="val", seed=601, shots=24, n_batches=6, device=dev)
    print(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "train": train_info,
                "val_8shot": val_8,
                "val_24shot": val_24,
            },
            indent=2,
        )
    )
