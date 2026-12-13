"""Log-probability space multi-view `(Shape, Grid)` marginalization & solver entrypoint.

Combines Leave-One-Demo-Out MDL view description lengths (`2^{-MDL_bits(v)}`) and
settled fast-weight state change (`exp(-beta * delta_s_v)`) to weight `D4 x Palette`
views, inverts each view distribution back to canonical coordinates and task colors,
marginalizes `log P(shape)` and `log P(grid | shape)`, and emits top-ranked distinct
candidate grids (`attempt_1`, `attempt_2`, `candidates`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .looped_solver import (
    LoopedGridModel,
    TaskLoRAAdapter,
    collate_episodes,
    compute_episode_loss,
    encode_episode,
)
from .mdl_ttt import select_and_adapt_mdl
from .symmetry_palette import (
    ViewTransform,
    generate_inference_views,
    invert_view_log_probs,
)
from .tasks_gen import NUM_SHAPES, RectangularARCTask, idx_to_shape

LN2 = math.log(2.0)


def _logsumexp(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    res = m + np.log(np.clip(np.sum(np.exp(arr - m), axis=axis, keepdims=True), 1e-30, None))
    return np.squeeze(res, axis=axis)


def compute_view_log_weights(
    views: Sequence[ViewTransform],
    *,
    delta_s_per_view: Optional[Sequence[float]] = None,
    d4_mdl_bits: Optional[np.ndarray] = None,
    mdl_temperature: float = 0.30,
    settling_beta: float = 4.0,
) -> np.ndarray:
    """Compute normalized view log-posterior `log w_v` from LOO-MDL bits + settled `delta_s`."""
    V = len(views)
    raw = np.zeros(V, dtype=np.float64)

    if d4_mdl_bits is not None and len(d4_mdl_bits) == 8:
        min_bits = float(np.min(d4_mdl_bits))
        for v, vf in enumerate(views):
            excess_bits = max(0.0, float(d4_mdl_bits[vf.d4_id]) - min_bits)
            raw[v] -= mdl_temperature * LN2 * excess_bits

    if delta_s_per_view is not None and len(delta_s_per_view) == V:
        ds = np.nan_to_num(np.asarray(delta_s_per_view, dtype=np.float64), nan=1.0, posinf=2.0, neginf=0.0)
        raw -= settling_beta * (ds - float(np.min(ds)))

    return raw - float(_logsumexp(raw, axis=0))


def aggregate_multiview_predictions(
    view_shape_logits: Sequence[torch.Tensor | np.ndarray],
    view_canvas_logits: Sequence[torch.Tensor | np.ndarray],
    views: Sequence[ViewTransform],
    *,
    delta_s_per_view: Optional[Sequence[float]] = None,
    d4_mdl_bits: Optional[np.ndarray] = None,
    mdl_temperature: float = 0.30,
    settling_beta: float = 4.0,
    max_candidates: int = 12,
) -> Dict[str, Any]:
    """Marginalize `(shape, grid)` distributions across `V` views in canonical log-prob space."""
    V = len(views)
    if V == 0:
        raise ValueError("aggregate_multiview_predictions requires at least 1 view")

    log_w = compute_view_log_weights(
        views,
        delta_s_per_view=delta_s_per_view,
        d4_mdl_bits=d4_mdl_bits,
        mdl_temperature=mdl_temperature,
        settling_beta=settling_beta,
    )

    canon_shapes = np.empty((V, NUM_SHAPES), dtype=np.float64)
    canon_cells_per_view: List[Dict[int, np.ndarray]] = []
    for v in range(V):
        s_lp, cell_map = invert_view_log_probs(view_shape_logits[v], view_canvas_logits[v], views[v])
        canon_shapes[v] = s_lp
        canon_cells_per_view.append(cell_map)

    mix_shape_logp = _logsumexp(log_w[:, None] + canon_shapes, axis=0)  # [25]

    top_shape_indices = np.argsort(-mix_shape_logp)[:4]
    marg_cells_by_shape: Dict[int, np.ndarray] = {}
    candidate_pool: Dict[Tuple[int, int, bytes], Tuple[int, np.ndarray]] = {}

    def _register(s_idx: int, grid: np.ndarray) -> None:
        g_c = np.ascontiguousarray(grid, dtype=np.int64)
        key = (g_c.shape[0], g_c.shape[1], g_c.tobytes())
        if key not in candidate_pool:
            candidate_pool[key] = (s_idx, g_c)

    for s_idx_int in top_shape_indices:
        s_idx = int(s_idx_int)
        log_r = log_w + canon_shapes[:, s_idx] - mix_shape_logp[s_idx]  # [V]
        stacked_cells = np.stack([canon_cells_per_view[v][s_idx] for v in range(V)], axis=0)
        marg_cell_lp = _logsumexp(log_r[:, None, None, None] + stacked_cells, axis=0)
        marg_cells_by_shape[s_idx] = marg_cell_lp

        g_map = np.argmax(marg_cell_lp, axis=-1).astype(np.int64)
        _register(s_idx, g_map)

        sorted_lp = np.sort(marg_cell_lp, axis=-1)
        margins = sorted_lp[:, :, -1] - sorted_lp[:, :, -2]
        flat_order = np.argsort(margins.reshape(-1))
        second_colors = np.argsort(marg_cell_lp, axis=-1)[:, :, -2]
        w_dim = g_map.shape[1]
        for f_pos in flat_order[:3]:
            rr, cc = int(f_pos // w_dim), int(f_pos % w_dim)
            g_alt = g_map.copy()
            g_alt[rr, cc] = int(second_colors[rr, cc])
            _register(s_idx, g_alt)

        for v in range(V):
            if int(np.argmax(canon_shapes[v])) == s_idx:
                g_v = np.argmax(canon_cells_per_view[v][s_idx], axis=-1).astype(np.int64)
                _register(s_idx, g_v)

    scored: List[Tuple[float, np.ndarray]] = []
    for s_idx, grid in candidate_pool.values():
        marg_lp = marg_cells_by_shape[s_idx]
        rr_idx, cc_idx = np.indices(grid.shape)
        cell_ll = float(np.sum(marg_lp[rr_idx, cc_idx, grid]))
        joint_ll = float(mix_shape_logp[s_idx]) + cell_ll
        scored.append((joint_ll, grid))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    ranked_grids = [g for _, g in scored[:max_candidates]]

    attempt_1 = ranked_grids[0]
    if len(ranked_grids) >= 2:
        attempt_2 = ranked_grids[1]
    else:
        attempt_2 = attempt_1.copy()
        attempt_2[0, 0] = (int(attempt_2[0, 0]) + 1) % 10

    return {
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "candidates": ranked_grids,
        "shape_log_probs": mix_shape_logp,
        "top_log_prob": float(scored[0][0]),
    }


@torch.no_grad()
def single_pass_direct_greedy(
    model: LoopedGridModel,
    task: RectangularARCTask,
    *,
    device: Optional[torch.device] = None,
    num_loops: int = 5,
) -> List[Dict[str, Any]]:
    """Direct single-pass baseline without symmetry views or adaptation."""
    dev = device or next(model.parameters()).device
    model.eval()
    clean_task = task.stripped_for_inference()
    batch = collate_episodes([encode_episode(clean_task.demos, [q.inp for q in clean_task.tests], None)], device=dev)
    out = model(batch, num_loops=num_loops)
    preds: List[Dict[str, Any]] = []
    for q_i in range(len(clean_task.tests)):
        s_logits = out["shape_logits"][0, q_i]
        c_logits = out["canvas_logits"][0, q_i]
        top2 = torch.topk(s_logits, k=2).indices.cpu().tolist()
        h1, w1 = idx_to_shape(int(top2[0]))
        h2, w2 = idx_to_shape(int(top2[1]))
        g1 = np.ascontiguousarray(c_logits[:h1, :w1].argmax(dim=-1).cpu().numpy(), dtype=np.int64)
        g2 = np.ascontiguousarray(c_logits[:h2, :w2].argmax(dim=-1).cpu().numpy(), dtype=np.int64)
        preds.append({"attempt_1": g1, "attempt_2": g2, "candidates": [g1, g2]})
    return preds


def uniform_support_finetune(
    model: LoopedGridModel,
    task: RectangularARCTask,
    *,
    device: Optional[torch.device] = None,
    steps: int = 8,
    lr: float = 4.5e-2,
    num_loops: int = 5,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Baseline uniform support-pair low-rank fine-tuning without symmetry views."""
    dev = device or next(model.parameters()).device
    model.eval()
    clean_task = task.stripped_for_inference()
    M = len(clean_task.demos)
    eps = []
    for j in range(M):
        ctx = [clean_task.demos[i] for i in range(M) if i != j]
        tgt = clean_task.demos[j]
        if tgt.out is not None:
            eps.append(encode_episode(ctx, [tgt.inp], [tgt.out]))
    adapter = TaskLoRAAdapter(model.cfg.d_model, rank=6, num_folds=0, seed=seed).to(dev)
    if eps and steps > 0:
        tr_batch = collate_episodes(eps, device=dev)
        opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            out_tr = model(tr_batch, num_loops=min(4, num_loops), adapter=adapter)
            loss = compute_episode_loss(
                out_tr["shape_logits"], out_tr["canvas_logits"], tr_batch["target_shapes"], tr_batch["target_canvases"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
    adapter.eval()
    with torch.no_grad():
        batch = collate_episodes([encode_episode(clean_task.demos, [q.inp for q in clean_task.tests], None)], device=dev)
        out = model(batch, num_loops=num_loops, adapter=adapter)
    preds: List[Dict[str, Any]] = []
    for q_i in range(len(clean_task.tests)):
        s_logits = out["shape_logits"][0, q_i]
        c_logits = out["canvas_logits"][0, q_i]
        top2 = torch.topk(s_logits, k=2).indices.cpu().tolist()
        h1, w1 = idx_to_shape(int(top2[0]))
        h2, w2 = idx_to_shape(int(top2[1]))
        g1 = np.ascontiguousarray(c_logits[:h1, :w1].argmax(dim=-1).cpu().numpy(), dtype=np.int64)
        g2 = np.ascontiguousarray(c_logits[:h2, :w2].argmax(dim=-1).cpu().numpy(), dtype=np.int64)
        preds.append({"attempt_1": g1, "attempt_2": g2, "candidates": [g1, g2]})
    return preds


def solve_task(
    model: LoopedGridModel,
    task: RectangularARCTask,
    *,
    device: Optional[torch.device] = None,
    num_views: int = 16,
    candidate_depths: Sequence[int] = (1, 2, 4, 6),
    eval_steps: Sequence[int] = (0, 3, 6),
    ttt_lr: float = 3.5e-2,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """End-to-end transductive inductive solver for a `RectangularARCTask`."""
    dev = device or next(model.parameters()).device
    model.eval()

    clean_task = task.stripped_for_inference()

    adapter, mdl_info = select_and_adapt_mdl(
        model,
        clean_task,
        device=dev,
        candidate_depths=candidate_depths,
        eval_steps=eval_steps,
        lr=ttt_lr,
        seed=seed,
    )

    clean_task = RectangularARCTask(
        task_id=clean_task.task_id,
        family=clean_task.family,
        demos=mdl_info.denoised_demos,
        tests=clean_task.tests,
    )
    view_tuples = generate_inference_views(clean_task, num_views=num_views)
    encoded_views = []
    view_transforms: List[ViewTransform] = []
    for v_demos, v_queries, v_tf in view_tuples:
        encoded_views.append(encode_episode(v_demos, v_queries, None))
        view_transforms.append(v_tf)

    batch = collate_episodes(encoded_views, device=dev)
    with torch.no_grad():
        out = model(
            batch,
            num_loops=mdl_info.best_depth,
            adapter=adapter,
            return_all_exits=False,
            return_delta_s=True,
        )

    shape_logits_all = out["shape_logits"].detach().cpu()
    canvas_logits_all = out["canvas_logits"].detach().cpu()
    final_delta_s = out["delta_s"][-1].detach().cpu().numpy()

    num_queries = len(clean_task.tests)
    predictions: List[Dict[str, Any]] = []
    for q_idx in range(num_queries):
        q_shapes = [shape_logits_all[v, q_idx] for v in range(num_views)]
        q_canvases = [canvas_logits_all[v, q_idx] for v in range(num_views)]
        q_ds = [float(final_delta_s[v, q_idx]) for v in range(num_views)]
        agg = aggregate_multiview_predictions(
            q_shapes,
            q_canvases,
            view_transforms,
            delta_s_per_view=q_ds,
            d4_mdl_bits=mdl_info.d4_total_bits,
        )
        agg["mdl_best_step"] = mdl_info.best_step
        agg["mdl_best_depth"] = mdl_info.best_depth
        agg["mdl_best_d4"] = mdl_info.best_d4
        agg["mdl_bits_per_cell"] = mdl_info.best_bits_per_cell
        predictions.append(agg)

    return predictions
