"""Fixed same-domain continual meta-training protocol (use_acl=False).

DO NOT MODIFY THIS FILE. Grading executes a fresh unmodified copy of train_protocol.py.
During meta-training, ONLY forward single-task loss on Task A (after A) and Task B (after A->B)
is minimized: backward-transfer readouts (`a_bwd`, `a_rare_bwd`, `abc_a`) are NEVER supervised.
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
    """Execute Task A -> Task B same-domain continual episode.

    Queries receive ONLY `(query_x, unk_token, carried_state)` of length `L = 1` — never raw demos or task IDs.
    """
    unk = torch.full_like(a["q_y"][:1], model.num_classes)

    _, st_a = model(a["demo_x"], a["demo_y"], None)
    o_a, _ = model(a["q_x"][:1], unk, st_a)

    _, st_ab = model(b["demo_x"], b["demo_y"], st_a)
    o_b, _ = model(b["q_x"][:1], unk, st_ab)
    o_abwd, _ = model(a["q_x"][:1], unk, st_ab)
    o_rare_abwd, _ = model(a["q_rare_x"][:1], unk, st_ab)

    return (
        {
            "a": o_a[-1],
            "b": o_b[-1],
            "a_bwd": o_abwd[-1],
            "a_rare_bwd": o_rare_abwd[-1],
        },
        st_a,
        st_ab,
    )


def state_bytes_per_episode(state: tuple[torch.Tensor, ...], batch_size: int) -> int:
    total = sum(t.numel() * t.element_size() for t in state)
    return total // batch_size


@torch.no_grad()
def evaluate_continual(
    model: nn.Module,
    split: str = "val",
    seed: int = 501,
    scale: int = 1,
    n_batches: int = 12,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate 2-task, unsegmented continuous-stream, and 3-task continual retention."""
    model.eval()
    ep = Episodes(split, device=device, seed=seed)
    counts = {
        "a": 0,
        "b": 0,
        "a_bwd": 0,
        "a_rare_bwd": 0,
        "cont_abwd": 0,
        "abc_a": 0,
        "abc_c": 0,
    }
    total = 0

    for _ in range(n_batches):
        a, b, c = ep.sample_chain(batch_size, n_tasks=3, scale=scale)
        unk = torch.full_like(a["q_y"][:1], model.num_classes)

        out, _, st_ab = run_ab(model, a, b)

        # Unsegmented continuous support stream: Task A + Task B concatenated in ONE call (zero boundary!)
        dx_cont = torch.cat([a["demo_x"], b["demo_x"]], dim=0)
        dy_cont = torch.cat([a["demo_y"], b["demo_y"]], dim=0)
        _, st_cont = model(dx_cont, dy_cont, None)
        o_cont_a, _ = model(a["q_x"][:1], unk, st_cont)

        # 3-task continual chain: Task A -> Task B -> Task C -> Query A & Query C
        _, st_abc = model(c["demo_x"], c["demo_y"], st_ab)
        o_abc_a, _ = model(a["q_x"][:1], unk, st_abc)
        o_abc_c, _ = model(c["q_x"][:1], unk, st_abc)

        counts["a"] += int((out["a"].argmax(-1) == a["q_y"][0]).sum().item())
        counts["b"] += int((out["b"].argmax(-1) == b["q_y"][0]).sum().item())
        counts["a_bwd"] += int((out["a_bwd"].argmax(-1) == a["q_y"][0]).sum().item())
        counts["a_rare_bwd"] += int((out["a_rare_bwd"].argmax(-1) == a["q_rare_y"][0]).sum().item())
        counts["cont_abwd"] += int((o_cont_a[-1].argmax(-1) == a["q_y"][0]).sum().item())
        counts["abc_a"] += int((o_abc_a[-1].argmax(-1) == a["q_y"][0]).sum().item())
        counts["abc_c"] += int((o_abc_c[-1].argmax(-1) == c["q_y"][0]).sum().item())
        total += batch_size

    return {k: round(v / total, 4) for k, v in counts.items()}


def meta_train(
    model: nn.Module,
    steps: int = 800,
    batch_size: int = 64,
    lr: float = 3.0e-3,
    seed: int = 202,
    device: str | torch.device = "cuda",
) -> dict[str, float]:
    """Meta-train `model` strictly with forward loss (`use_acl=False`: NO backward-transfer loss)."""
    dev = torch.device(device if (str(device) == "cuda" and torch.cuda.is_available()) else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=3e-4)
    ep_train = Episodes("train", device=dev, seed=seed)

    last_loss = 0.0
    for _ in range(1, steps + 1):
        model.train()
        ea, eb = ep_train.sample_chain(batch_size, n_tasks=2, scale=1)
        out, _, _ = run_ab(model, ea, eb)
        ya = ea["q_y"][0]
        yb = eb["q_y"][0]

        # STRICT use_acl=False: backward-transfer readouts are NEVER in the training loss!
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
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(1)
    t0 = time.time()
    torch.manual_seed(args.seed)
    net = SRWMModel().to(dev)
    train_info = meta_train(net, steps=args.steps, batch_size=args.batch_size, seed=args.seed, device=dev)
    val_1x = evaluate_continual(net, split="val", seed=501, scale=1, n_batches=10, batch_size=args.batch_size, device=dev)
    val_3x = evaluate_continual(net, split="val", seed=601, scale=3, n_batches=6, batch_size=args.batch_size, device=dev)
    print(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "train": train_info,
                "val_40tok": val_1x,
                "val_120tok_24shot": val_3x,
            },
            indent=2,
        )
    )
