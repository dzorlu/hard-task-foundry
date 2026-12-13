"""Test-time support demonstration fine-tuning utilities."""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from .looped_solver import (
    LoopedGridModel,
    SupportAdapter,
    collate_episodes,
    compute_episode_loss,
    encode_episode,
)
from .symmetry_palette import prepare_episode_view
from .tasks_gen import GridPair


def fit_support_adapter(
    model: LoopedGridModel,
    demos: Sequence[GridPair],
    *,
    device: torch.device,
    steps: int = 3,
    lr: float = 2.4e-2,
    num_loops: int = 2,
    rank: int = 6,
    seed: int = 0,
) -> Optional[SupportAdapter]:
    """Fit a task-local `SupportAdapter` strictly on support demonstration pairs.

    Constructs `M` hold-one-support-pair-out episodes `(demos \\ {j}) -> demo_j`
    so the adapter adapts token embeddings and output projections to the puzzle's
    demonstrated rule without accessing any unlabeled test queries.
    """
    M = len(demos)
    if steps <= 0 or M < 2:
        return None

    model.eval()
    episodes = []
    for j in range(M):
        ctx_j: List[GridPair] = [demos[i] for i in range(M) if i != j]
        held_j = demos[j]
        if held_j.out is None:
            continue
        v_demos, v_qin, _ = prepare_episode_view(ctx_j, [held_j.inp])
        episodes.append(encode_episode(v_demos, v_qin, [held_j.out]))

    if not episodes:
        return None

    train_batch = collate_episodes(episodes, device=device)
    adapter = SupportAdapter(model.cfg.d_model, rank=rank, seed=seed).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(train_batch, num_loops=num_loops, adapter=adapter)
        loss = compute_episode_loss(
            out["shape_logits"],
            out["canvas_logits"],
            train_batch["target_shapes"],
            train_batch["target_canvases"],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()

    adapter.eval()
    for p in adapter.parameters():
        p.requires_grad_(False)
    return adapter
