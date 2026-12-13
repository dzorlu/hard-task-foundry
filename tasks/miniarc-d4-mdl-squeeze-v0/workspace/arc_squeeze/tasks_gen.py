"""Procedural Rectangular Mini-ARC task generator (H, W in 4..8, 10 colors 0..9).

Generates unmemorizable few-shot rule-induction tasks with 3-4 demonstration
(input, output) pairs and 1-2 withheld test queries, including non-square
rectangular grids (H != W), arbitrary non-zero background colors, and
shape-changing rules ((H, W) -> (W, H), border crops, half-folds, mirror-unfolds).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MIN_GRID_DIM = 4
MAX_GRID_DIM = 8
NUM_DIM_SIZES = MAX_GRID_DIM - MIN_GRID_DIM + 1  # 5 sizes: 4, 5, 6, 7, 8
NUM_SHAPES = NUM_DIM_SIZES * NUM_DIM_SIZES       # 25 (H, W) shape classes
NUM_COLORS = 10


def shape_to_idx(h: int, w: int) -> int:
    """Map (H, W) in [4..8] x [4..8] to integer class index in 0..24."""
    if not (MIN_GRID_DIM <= h <= MAX_GRID_DIM and MIN_GRID_DIM <= w <= MAX_GRID_DIM):
        raise ValueError(f"Grid shape {(h, w)} outside [{MIN_GRID_DIM}, {MAX_GRID_DIM}]^2")
    return (h - MIN_GRID_DIM) * NUM_DIM_SIZES + (w - MIN_GRID_DIM)


def idx_to_shape(idx: int) -> Tuple[int, int]:
    """Map integer class index in 0..24 back to (H, W) in [4..8] x [4..8]."""
    if not (0 <= idx < NUM_SHAPES):
        raise ValueError(f"Shape index {idx} outside 0..{NUM_SHAPES - 1}")
    h = MIN_GRID_DIM + (idx // NUM_DIM_SIZES)
    w = MIN_GRID_DIM + (idx % NUM_DIM_SIZES)
    return h, w


@dataclass(frozen=True)
class GridPair:
    inp: np.ndarray
    out: Optional[np.ndarray] = None


@dataclass
class RectangularARCTask:
    task_id: str
    family: str
    demos: List[GridPair]
    tests: List[GridPair]

    def stripped_for_inference(self) -> "RectangularARCTask":
        """Return a deep copy with all test outputs stripped (`out=None`)."""
        return RectangularARCTask(
            task_id=self.task_id,
            family=self.family,
            demos=[GridPair(inp=d.inp.copy(), out=None if d.out is None else d.out.copy()) for d in self.demos],
            tests=[GridPair(inp=t.inp.copy(), out=None) for t in self.tests],
        )


def _sample_distinct_colors(rng: random.Random, k: int) -> List[int]:
    return rng.sample(list(range(NUM_COLORS)), k)


def _sample_rect_hw(
    rng: random.Random,
    *,
    min_h: int = MIN_GRID_DIM,
    max_h: int = MAX_GRID_DIM,
    min_w: int = MIN_GRID_DIM,
    max_w: int = MAX_GRID_DIM,
    prefer_non_square: bool = True,
) -> Tuple[int, int]:
    for _ in range(12):
        h = rng.randint(min_h, max_h)
        w = rng.randint(min_w, max_w)
        if not prefer_non_square or h != w or (min_h == max_h == min_w == max_w):
            return h, w
    return h, w


def _populate_sparse_grid(
    rng: random.Random,
    h: int,
    w: int,
    bg: int,
    fg_colors: Sequence[int],
    density: float = 0.28,
) -> np.ndarray:
    grid = np.full((h, w), bg, dtype=np.int64)
    n_cells = max(len(fg_colors), int(round(h * w * density)))
    coords = [(r, c) for r in range(h) for c in range(w)]
    rng.shuffle(coords)
    # Guarantee every foreground color appears at least once in each example
    for idx, col in enumerate(fg_colors):
        r, c = coords[idx % len(coords)]
        grid[r, c] = col
    for idx in range(len(fg_colors), min(len(coords), n_cells)):
        r, c = coords[idx]
        grid[r, c] = rng.choice(fg_colors)
    return grid


# ---------------------------------------------------------------------------
# Public Compositional Rectangular Transformation Families (10 families)
# ---------------------------------------------------------------------------


def _gen_transpose_color_swap(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2, c3 = _sample_distinct_colors(rng, 4)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h, w = _sample_rect_hw(rng, prefer_non_square=True)
        inp = _populate_sparse_grid(rng, h, w, bg, (c1, c2, c3), density=0.30)
        out = np.ascontiguousarray(inp.T)
        swapped = out.copy()
        swapped[out == c1] = c2
        swapped[out == c2] = c1
        pairs.append(GridPair(inp=inp, out=swapped))
    return pairs


def _gen_rot90_ccw_cycle(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2, c3 = _sample_distinct_colors(rng, 4)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h, w = _sample_rect_hw(rng, prefer_non_square=True)
        inp = _populate_sparse_grid(rng, h, w, bg, (c1, c2, c3), density=0.30)
        rot = np.ascontiguousarray(np.rot90(inp, k=1))
        out = rot.copy()
        out[rot == c1] = c2
        out[rot == c2] = c3
        out[rot == c3] = c1
        pairs.append(GridPair(inp=inp, out=out))
    return pairs


def _gen_rot270_border_frame(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2 = _sample_distinct_colors(rng, 3)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h, w = _sample_rect_hw(rng, prefer_non_square=True)
        inp = _populate_sparse_grid(rng, h, w, bg, (c1,), density=0.25)
        out = np.ascontiguousarray(np.rot90(inp, k=3)).copy()
        # Paint background cells on the outer 1-cell border with c2
        mask_border = np.zeros_like(out, dtype=bool)
        mask_border[0, :] = True
        mask_border[-1, :] = True
        mask_border[:, 0] = True
        mask_border[:, -1] = True
        out[mask_border & (out == bg)] = c2
        pairs.append(GridPair(inp=inp, out=out))
    return pairs


def _gen_crop_inner_recolor(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2, border_c = _sample_distinct_colors(rng, 4)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h, w = _sample_rect_hw(rng, min_h=6, max_h=8, min_w=6, max_w=8, prefer_non_square=True)
        inp = _populate_sparse_grid(rng, h, w, bg, (c1, c2), density=0.32)
        inp[0, :] = border_c
        inp[-1, :] = border_c
        inp[:, 0] = border_c
        inp[:, -1] = border_c
        inner = inp[1:-1, 1:-1].copy()
        out = inner.copy()
        out[inner == c1] = c2
        out[inner == c2] = c1
        pairs.append(GridPair(inp=inp, out=np.ascontiguousarray(out)))
    return pairs


def _gen_fold_top_bottom_overlay(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2, c_both = _sample_distinct_colors(rng, 4)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        w = rng.randint(5, 8)
        inp = np.full((8, w), bg, dtype=np.int64)
        top = _populate_sparse_grid(rng, 4, w, bg, (c1,), density=0.28)
        bot = _populate_sparse_grid(rng, 4, w, bg, (c2,), density=0.28)
        inp[:4, :] = top
        inp[4:, :] = bot[::-1, :]
        out = np.full((4, w), bg, dtype=np.int64)
        t_fg = top != bg
        b_fg = bot != bg
        out[t_fg & ~b_fg] = c1
        out[~t_fg & b_fg] = c2
        out[t_fg & b_fg] = c_both
        pairs.append(GridPair(inp=inp, out=out))
    return pairs


def _gen_fold_left_right_overlay(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2, c_both = _sample_distinct_colors(rng, 4)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h = rng.randint(5, 8)
        inp = np.full((h, 8), bg, dtype=np.int64)
        left = _populate_sparse_grid(rng, h, 4, bg, (c1,), density=0.28)
        right = _populate_sparse_grid(rng, h, 4, bg, (c2,), density=0.28)
        inp[:, :4] = left
        inp[:, 4:] = right[:, ::-1]
        out = np.full((h, 4), bg, dtype=np.int64)
        l_fg = left != bg
        r_fg = right != bg
        out[l_fg & ~r_fg] = c1
        out[~l_fg & r_fg] = c2
        out[l_fg & r_fg] = c_both
        pairs.append(GridPair(inp=inp, out=out))
    return pairs


def _gen_unfold_horiz_mirror(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2 = _sample_distinct_colors(rng, 3)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h = rng.randint(5, 8)
        inp = _populate_sparse_grid(rng, h, 4, bg, (c1, c2), density=0.34)
        mir = inp[:, ::-1].copy()
        mir_swapped = mir.copy()
        mir_swapped[mir == c1] = c2
        mir_swapped[mir == c2] = c1
        out = np.concatenate([inp, mir_swapped], axis=1)
        pairs.append(GridPair(inp=inp, out=np.ascontiguousarray(out)))
    return pairs


def _gen_ray_cast_right_down(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c_right, c_down, c_wall = _sample_distinct_colors(rng, 4)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h, w = _sample_rect_hw(rng, min_h=5, max_h=8, min_w=5, max_w=8, prefer_non_square=True)
        inp = np.full((h, w), bg, dtype=np.int64)
        # Place 2-3 wall cells, 1-2 right emitters, 1-2 down emitters
        coords = [(r, c) for r in range(h) for c in range(w)]
        rng.shuffle(coords)
        inp[coords[0]] = c_wall
        inp[coords[1]] = c_wall
        inp[coords[2]] = c_right
        inp[coords[3]] = c_down
        if rng.random() < 0.5:
            inp[coords[4]] = c_right
        out = inp.copy()
        for r in range(h):
            for c in range(w):
                if inp[r, c] == c_right:
                    for cc in range(c + 1, w):
                        if out[r, cc] != bg:
                            break
                        out[r, cc] = c_right
        for r in range(h):
            for c in range(w):
                if inp[r, c] == c_down:
                    for rr in range(r + 1, h):
                        if out[rr, c] != bg:
                            break
                        out[rr, c] = c_down
        pairs.append(GridPair(inp=inp, out=out))
    return pairs


def _gen_bbox_fill(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c_corner, c_fill = _sample_distinct_colors(rng, 3)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h, w = _sample_rect_hw(rng, min_h=5, max_h=8, min_w=5, max_w=8, prefer_non_square=True)
        inp = np.full((h, w), bg, dtype=np.int64)
        r0 = rng.randint(0, h - 3)
        r1 = rng.randint(r0 + 2, h - 1)
        c0 = rng.randint(0, w - 3)
        c1 = rng.randint(c0 + 2, w - 1)
        for rr, cc in ((r0, c0), (r0, c1), (r1, c0), (r1, c1)):
            inp[rr, cc] = c_corner
        out = inp.copy()
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                if out[rr, cc] == bg:
                    out[rr, cc] = c_fill
        pairs.append(GridPair(inp=inp, out=out))
    return pairs


def _gen_gravity_down(rng: random.Random, n_pairs: int) -> List[GridPair]:
    bg, c1, c2 = _sample_distinct_colors(rng, 3)
    pairs: List[GridPair] = []
    for _ in range(n_pairs):
        h, w = _sample_rect_hw(rng, min_h=5, max_h=8, min_w=4, max_w=8, prefer_non_square=True)
        inp = _populate_sparse_grid(rng, h, w, bg, (c1, c2), density=0.30)
        out = np.full((h, w), bg, dtype=np.int64)
        for c in range(w):
            col_vals = [int(inp[r, c]) for r in range(h) if inp[r, c] != bg]
            if col_vals:
                out[h - len(col_vals) :, c] = col_vals
        pairs.append(GridPair(inp=inp, out=out))
    return pairs


PUBLIC_FAMILIES: Dict[str, Callable[[random.Random, int], List[GridPair]]] = {
    "transpose_color_swap": _gen_transpose_color_swap,
    "rot90_ccw_cycle": _gen_rot90_ccw_cycle,
    "rot270_border_frame": _gen_rot270_border_frame,
    "crop_inner_recolor": _gen_crop_inner_recolor,
    "fold_top_bottom_overlay": _gen_fold_top_bottom_overlay,
    "fold_left_right_overlay": _gen_fold_left_right_overlay,
    "unfold_horiz_mirror": _gen_unfold_horiz_mirror,
    "ray_cast_right_down": _gen_ray_cast_right_down,
    "bbox_fill": _gen_bbox_fill,
    "gravity_down": _gen_gravity_down,
}


def generate_public_tasks(
    num_tasks: int,
    *,
    seed: int = 2026,
    families: Optional[Sequence[str]] = None,
) -> List[RectangularARCTask]:
    """Generate `num_tasks` rectangular Mini-ARC tasks across `families`."""
    rng = random.Random(seed)
    fam_names = list(families) if families is not None else list(PUBLIC_FAMILIES.keys())
    tasks: List[RectangularARCTask] = []
    for idx in range(num_tasks):
        fam = fam_names[idx % len(fam_names)]
        n_demos = rng.choice((3, 4))
        n_tests = rng.choice((1, 2))
        pairs = PUBLIC_FAMILIES[fam](rng, n_demos + n_tests)
        tasks.append(
            RectangularARCTask(
                task_id=f"pub_{fam}_{seed}_{idx:04d}",
                family=fam,
                demos=pairs[:n_demos],
                tests=pairs[n_demos:],
            )
        )
    return tasks
