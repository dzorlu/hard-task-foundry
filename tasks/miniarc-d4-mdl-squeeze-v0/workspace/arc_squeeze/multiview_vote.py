"""Baseline test-time inference solvers and public `solve_task` entrypoint."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .looped_solver import LoopedGridModel, collate_episodes, encode_episode
from .mdl_ttt import fit_support_adapter
from .symmetry_palette import EpisodeView, prepare_episode_view, restore_grid_prediction
from .tasks_gen import RectangularARCTask, idx_to_shape


def _decode_top2_candidates(
    shape_logits: torch.Tensor,
    canvas_logits: torch.Tensor,
    view: EpisodeView,
) -> Dict[str, Any]:
    """Decode distinct top-1 and top-2 candidate grids from single-view model logits."""
    s_lp = F.log_softmax(shape_logits.double(), dim=-1).cpu().numpy()
    c_lp = F.log_softmax(canvas_logits.double(), dim=-1).cpu().numpy()

    top_shapes = np.argsort(-s_lp)[:2]
    s1 = int(top_shapes[0])
    h1, w1 = idx_to_shape(s1)
    sub1 = c_lp[:h1, :w1, :]
    g1_raw = np.argmax(sub1, axis=-1).astype(np.int64)
    attempt_1 = restore_grid_prediction(g1_raw, view)
    score_1 = float(s_lp[s1] + np.sum(np.max(sub1, axis=-1)))

    # Candidate A: lowest-margin single-cell runner-up within top-1 shape
    sorted_c = np.sort(sub1, axis=-1)
    margins = (sorted_c[:, :, -1] - sorted_c[:, :, -2]).reshape(-1)
    min_pos = int(np.argmin(margins))
    r_flip, c_flip = min_pos // w1, min_pos % w1
    second_col = int(np.argsort(sub1[r_flip, c_flip])[-2])
    g_flip_raw = g1_raw.copy()
    g_flip_raw[r_flip, c_flip] = second_col
    cand_flip = restore_grid_prediction(g_flip_raw, view)
    score_flip = score_1 - float(margins[min_pos])

    # Candidate B: MAP grid under second-best predicted shape
    s2 = int(top_shapes[1])
    h2, w2 = idx_to_shape(s2)
    sub2 = c_lp[:h2, :w2, :]
    g2_raw = np.argmax(sub2, axis=-1).astype(np.int64)
    cand_s2 = restore_grid_prediction(g2_raw, view)
    score_s2 = float(s_lp[s2] + np.sum(np.max(sub2, axis=-1)))

    if score_s2 > score_flip and not (cand_s2.shape == attempt_1.shape and np.array_equal(cand_s2, attempt_1)):
        attempt_2 = cand_s2
    else:
        attempt_2 = cand_flip

    return {
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "candidates": [attempt_1, attempt_2],
        "shape_log_probs": s_lp,
        "top_log_prob": score_1,
    }


@torch.no_grad()
def single_pass_direct_greedy(
    model: LoopedGridModel,
    task: RectangularARCTask,
    *,
    device: Optional[torch.device] = None,
    num_loops: int = 5,
) -> List[Dict[str, Any]]:
    """Direct frozen-model inference without test-time parameter updates."""
    dev = device or next(model.parameters()).device
    model.eval()
    clean_task = task.stripped_for_inference()

    v_demos, v_queries, view = prepare_episode_view(
        clean_task.demos, [q.inp for q in clean_task.tests]
    )
    batch = collate_episodes([encode_episode(v_demos, v_queries, None)], device=dev)
    out = model(batch, num_loops=num_loops, adapter=None)

    s_all = out["shape_logits"][0].detach().cpu()
    c_all = out["canvas_logits"][0].detach().cpu()
    return [_decode_top2_candidates(s_all[q_i], c_all[q_i], view) for q_i in range(len(clean_task.tests))]


def uniform_support_finetune(
    model: LoopedGridModel,
    task: RectangularARCTask,
    *,
    device: Optional[torch.device] = None,
    steps: int = 3,
    lr: float = 2.4e-2,
    num_loops: int = 5,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Adapt a lightweight `SupportAdapter` on `task.demos`, then decode `task.tests`."""
    dev = device or next(model.parameters()).device
    model.eval()
    clean_task = task.stripped_for_inference()

    adapter = fit_support_adapter(
        model,
        clean_task.demos,
        device=dev,
        steps=steps,
        lr=lr,
        num_loops=2,
        seed=seed,
    )

    v_demos, v_queries, view = prepare_episode_view(
        clean_task.demos, [q.inp for q in clean_task.tests]
    )
    batch = collate_episodes([encode_episode(v_demos, v_queries, None)], device=dev)
    with torch.no_grad():
        out = model(batch, num_loops=num_loops, adapter=adapter)

    s_all = out["shape_logits"][0].detach().cpu()
    c_all = out["canvas_logits"][0].detach().cpu()
    return [_decode_top2_candidates(s_all[q_i], c_all[q_i], view) for q_i in range(len(clean_task.tests))]


def solve_task(
    model: LoopedGridModel,
    task: RectangularARCTask,
    *,
    device: Optional[torch.device] = None,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Default puzzle solver entrypoint (`uniform_support_finetune` baseline)."""
    return uniform_support_finetune(model, task, device=device, seed=seed)
