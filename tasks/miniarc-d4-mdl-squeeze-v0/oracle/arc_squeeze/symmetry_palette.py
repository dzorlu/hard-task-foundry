"""Non-Abelian D4 dihedral group x context-observable palette canonicalization.

Handles rectangular grids (H != W) where odd D4 elements swap (H, W) <-> (W, H),
bijective order-of-appearance color canonicalization (with no assumption that
color 0 is background), and exact distribution-level inverse transforms back to
canonical task coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .tasks_gen import (
    GridPair,
    NUM_COLORS,
    NUM_SHAPES,
    RectangularARCTask,
    idx_to_shape,
    shape_to_idx,
)


@dataclass(frozen=True)
class ViewTransform:
    """Metadata needed to invert a D4 x Palette view back to canonical space."""

    d4_id: int
    forward_perm: np.ndarray  # int64 [10]: view_color = forward_perm[orig_color]
    inverse_perm: np.ndarray  # int64 [10]: orig_color = inverse_perm[view_color]
    palette_shift: int = 0


def d4_swaps_axes(d4_id: int) -> bool:
    """Return True iff `d4_id` swaps (H, W) <-> (W, H) (90/270 rotations & transposed reflections)."""
    if not (0 <= d4_id < 8):
        raise ValueError(f"d4_id must be in 0..7, got {d4_id}")
    return bool((d4_id & 3) % 2 == 1)


def apply_d4_shape(h: int, w: int, d4_id: int) -> Tuple[int, int]:
    """Return transformed grid dimensions `(H_v, W_v)` after `apply_d4(..., d4_id)`."""
    return (w, h) if d4_swaps_axes(d4_id) else (h, w)


def invert_d4_shape(h_v: int, w_v: int, d4_id: int) -> Tuple[int, int]:
    """Return canonical grid dimensions `(H_c, W_c)` before `apply_d4(..., d4_id)`."""
    return (w_v, h_v) if d4_swaps_axes(d4_id) else (h_v, w_v)


def apply_d4(arr: np.ndarray, d4_id: int) -> np.ndarray:
    """Apply dihedral symmetry `d4_id in 0..7` across spatial axes `(0, 1)`.

    Works on both 2D integer grids `[H, W]` and 3D logit/prob tensors `[H, W, C]`.
    """
    if not (0 <= d4_id < 8):
        raise ValueError(f"d4_id must be in 0..7, got {d4_id}")
    rot = d4_id & 3
    flip = (d4_id >> 2) & 1
    out = np.rot90(arr, k=rot, axes=(0, 1)) if rot else arr
    if flip:
        out = np.flip(out, axis=1)
    return np.ascontiguousarray(out)


def invert_d4(arr: np.ndarray, d4_id: int) -> np.ndarray:
    """Exact group inverse of `apply_d4` across spatial axes `(0, 1)`.

    Because `apply_d4` applies `flip_lr` AFTER `rot90(k=rot)`, the exact inverse
    must undo `flip_lr` FIRST and `rot90(k=(4 - rot) % 4)` SECOND.
    """
    if not (0 <= d4_id < 8):
        raise ValueError(f"d4_id must be in 0..7, got {d4_id}")
    rot = d4_id & 3
    flip = (d4_id >> 2) & 1
    out = arr
    if flip:
        out = np.flip(out, axis=1)
    if rot:
        out = np.rot90(out, k=(4 - rot) % 4, axes=(0, 1))
    return np.ascontiguousarray(out)


def compute_canonical_palette(
    demos: Sequence[GridPair],
    query_inputs: Optional[Sequence[np.ndarray]] = None,
    *,
    palette_shift: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a bijective color permutation in S_10 by scan order of first appearance in `demos`.

    Scans support demonstrations ONLY (`demo.inp`, `demo.out` for each demo in order,
    row-major) so palette canonicalization is strictly invariant to sibling test queries
    and never reads any test labels. Never assumes color `0` is background.

    When `palette_shift > 0`, cyclically shifts the `m` observed canonical slots
    `0..m-1` while keeping unseen colors bijectively mapped to `m..9`.
    """
    _ = query_inputs
    first_order: List[int] = []
    counts = np.zeros(NUM_COLORS, dtype=np.int64)

    def _scan(grid: np.ndarray) -> None:
        for val in grid.flat:
            c = int(val)
            if 0 <= c < NUM_COLORS:
                if counts[c] == 0:
                    first_order.append(c)
                counts[c] += 1

    for pair in demos:
        _scan(pair.inp)
        if pair.out is not None:
            _scan(pair.out)

    # S_10-equivariant ordering: recurring support colors (count >= 2) in scan order first,
    # followed by 1-cell singleton outliers in scan order, then unseen colors.
    recurring = [c for c in first_order if counts[c] >= 2]
    singletons = [c for c in first_order if counts[c] == 1]
    seen = recurring if recurring else first_order
    tail_colors = singletons + [c for c in range(NUM_COLORS) if counts[c] == 0]
    m = len(seen)

    forward_perm = np.empty(NUM_COLORS, dtype=np.int64)
    for idx, orig_c in enumerate(seen):
        dest_c = (idx + palette_shift) % m if m > 0 else idx
        forward_perm[orig_c] = dest_c
    for offset, orig_c in enumerate(tail_colors):
        forward_perm[orig_c] = m + offset

    inverse_perm = np.empty(NUM_COLORS, dtype=np.int64)
    inverse_perm[forward_perm] = np.arange(NUM_COLORS, dtype=np.int64)
    return forward_perm, inverse_perm


def transform_grid(grid: np.ndarray, view: ViewTransform) -> np.ndarray:
    """Apply `D4` spatial transform followed by `forward_perm` color mapping."""
    g_d4 = apply_d4(grid, view.d4_id)
    return np.ascontiguousarray(view.forward_perm[g_d4], dtype=np.int64)


def invert_grid(view_grid: np.ndarray, view: ViewTransform) -> np.ndarray:
    """Invert a view-space integer color grid `[H_v, W_v]` back to canonical `[H_c, W_c]`."""
    uncolored = view.inverse_perm[np.clip(view_grid, 0, NUM_COLORS - 1)]
    return invert_d4(uncolored, view.d4_id)


def build_task_view(
    demos: Sequence[GridPair],
    query_inputs: Sequence[np.ndarray],
    *,
    d4_id: int = 0,
    palette_shift: int = 0,
    demo_order: Optional[Sequence[int]] = None,
) -> Tuple[List[GridPair], List[np.ndarray], ViewTransform]:
    """Construct a consistent `(D4, canonical_palette)` view of `(demos, query_inputs)`.

    1. Optionally reorders demos according to `demo_order`.
    2. Applies `apply_d4(..., d4_id)` to every demo `(inp, out)` and `query_inp`.
    3. Computes order-of-appearance bijective palette canonicalization in the
       D4-transformed frame (with optional cyclic `palette_shift` on seen colors)
       and maps all visible grids through `forward_perm`.
    """
    ordered_demos = [demos[i] for i in demo_order] if demo_order is not None else list(demos)
    d4_demos = [
        GridPair(
            inp=apply_d4(d.inp, d4_id),
            out=None if d.out is None else apply_d4(d.out, d4_id),
        )
        for d in ordered_demos
    ]
    d4_queries = [apply_d4(q, d4_id) for q in query_inputs]

    fwd_perm, inv_perm = compute_canonical_palette(d4_demos, d4_queries, palette_shift=palette_shift)
    view = ViewTransform(
        d4_id=int(d4_id),
        forward_perm=fwd_perm,
        inverse_perm=inv_perm,
        palette_shift=int(palette_shift),
    )

    view_demos = [
        GridPair(
            inp=np.ascontiguousarray(fwd_perm[d.inp], dtype=np.int64),
            out=None if d.out is None else np.ascontiguousarray(fwd_perm[d.out], dtype=np.int64),
        )
        for d in d4_demos
    ]
    view_queries = [np.ascontiguousarray(fwd_perm[q], dtype=np.int64) for q in d4_queries]
    return view_demos, view_queries, view


def invert_view_log_probs(
    shape_logits: torch.Tensor | np.ndarray,
    canvas_logits: torch.Tensor | np.ndarray,
    view: ViewTransform,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Invert view-space `(shape_logits [25], canvas_logits [8, 8, 10])` to canonical log-probs.

    Returns:
      - `canon_shape_logp`: float64 `[25]` normalized log-probabilities over canonical shapes `(H_c, W_c)`.
      - `canon_cell_logp_by_shape`: dict mapping canonical `shape_idx in 0..24` to
        float64 `[H_c, W_c, 10]` normalized cell color log-probabilities.
    """
    s_t = torch.as_tensor(shape_logits, dtype=torch.float64)
    c_t = torch.as_tensor(canvas_logits, dtype=torch.float64)

    view_shape_logp = F.log_softmax(s_t, dim=-1).cpu().numpy()        # [25]
    view_canvas_logp = F.log_softmax(c_t, dim=-1).cpu().numpy()       # [8, 8, 10]

    canon_shape_logp = np.empty(NUM_SHAPES, dtype=np.float64)
    canon_cell_logp_by_shape: Dict[int, np.ndarray] = {}

    for v_idx in range(NUM_SHAPES):
        h_v, w_v = idx_to_shape(v_idx)
        h_c, w_c = invert_d4_shape(h_v, w_v, view.d4_id)
        c_idx = shape_to_idx(h_c, w_c)
        canon_shape_logp[c_idx] = view_shape_logp[v_idx]

        # Crop active view subgrid [H_v, W_v, 10] BEFORE spatial D4 inversion!
        sub_view = view_canvas_logp[:h_v, :w_v, :]
        # Channel `orig_c` in canonical palette was mapped to `view_c = forward_perm[orig_c]`.
        sub_orig_colors = sub_view[:, :, view.forward_perm]
        canon_grid_logp = invert_d4(sub_orig_colors, view.d4_id)
        canon_cell_logp_by_shape[c_idx] = canon_grid_logp

    return canon_shape_logp, canon_cell_logp_by_shape


def generate_inference_views(
    task: RectangularARCTask,
    *,
    num_views: int = 16,
) -> List[Tuple[List[GridPair], List[np.ndarray], ViewTransform]]:
    """Build `num_views` deterministic `D4 x Palette` views of `task`."""
    query_inputs = [t.inp for t in task.tests]
    n_demos = len(task.demos)
    views: List[Tuple[List[GridPair], List[np.ndarray], ViewTransform]] = []
    for v in range(num_views):
        d4_id = v % 8
        p_shift = v // 8
        if p_shift > 0 and n_demos > 1:
            rot_by = p_shift % n_demos
            order = [(i + rot_by) % n_demos for i in range(n_demos)]
        else:
            order = None
        views.append(
            build_task_view(
                task.demos,
                query_inputs,
                d4_id=d4_id,
                palette_shift=p_shift,
                demo_order=order,
            )
        )
    return views
