#!/usr/bin/env python3
"""Local validation benchmark comparing baseline solvers against `solve_task`.

Evaluates competing reference baselines on procedural rectangular 2D grid puzzles
(`H, W in 4..8`, including shape-changing transformations, orientation variants,
and noisy support demonstrations):
  1. `zero_skill_copy`           : Trivial input-copy anchor (`x_s`).
  2. `single_pass_direct_greedy` : Frozen pretrained model single-pass decode (0 updates).
  3. `uniform_support_finetune`  : Support-set hold-one-out fine-tuning baseline.
  4. `active_solve_task`         : Active `arc_squeeze.multiview_vote.solve_task` pipeline.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from arc_squeeze.looped_solver import LoopedGridModel, load_pretrained_model
from arc_squeeze.multiview_vote import (
    single_pass_direct_greedy,
    solve_task,
    uniform_support_finetune,
)
from arc_squeeze.tasks_gen import GridPair, RectangularARCTask, generate_public_tasks


def _rotate_or_flip(grid: np.ndarray, variant: int) -> np.ndarray:
    out = np.rot90(grid, k=variant & 3)
    if (variant >> 2) & 1:
        out = np.fliplr(out)
    return np.ascontiguousarray(out, dtype=np.int64)


def build_dev_suite(num_per_split: int = 8, seed: int = 2026) -> Dict[str, List[RectangularARCTask]]:
    """Create 3 public diagnostic splits for local solver iteration."""
    rng = random.Random(seed)
    standard = generate_public_tasks(num_per_split, seed=seed)

    reoriented: List[RectangularARCTask] = []
    base_b = generate_public_tasks(num_per_split, seed=seed + 101)
    for idx, t in enumerate(base_b):
        v = (idx % 7) + 1
        demos = [
            GridPair(inp=_rotate_or_flip(d.inp, v), out=_rotate_or_flip(d.out, v))
            for d in t.demos
            if d.out is not None
        ]
        tests = [
            GridPair(inp=_rotate_or_flip(q.inp, v), out=_rotate_or_flip(q.out, v))
            for q in t.tests
            if q.out is not None
        ]
        reoriented.append(
            RectangularARCTask(
                task_id=f"dev_reoriented_{idx:03d}",
                family=f"{t.family}_r{v}",
                demos=demos,
                tests=tests,
            )
        )

    noisy_support: List[RectangularARCTask] = []
    base_c = generate_public_tasks(num_per_split, seed=seed + 202)
    for idx, t in enumerate(base_c):
        demos = []
        for d_i, d in enumerate(t.demos):
            assert d.out is not None
            out_g = d.out.copy()
            if d_i == 0:
                rr = rng.randrange(out_g.shape[0])
                cc = rng.randrange(out_g.shape[1])
                out_g[rr, cc] = (int(out_g[rr, cc]) + 5) % 10
            demos.append(GridPair(inp=d.inp.copy(), out=out_g))
        noisy_support.append(
            RectangularARCTask(
                task_id=f"dev_noisy_{idx:03d}",
                family=f"{t.family}_noisy",
                demos=demos,
                tests=[GridPair(inp=q.inp.copy(), out=q.out.copy()) for q in t.tests if q.out is not None],
            )
        )

    return {
        "dev_standard": standard,
        "dev_reoriented": reoriented,
        "dev_noisy_support": noisy_support,
    }


def baseline_zero_skill_copy(_model: LoopedGridModel, task: RectangularARCTask, _dev: torch.device) -> List[Dict[str, Any]]:
    return [{"attempt_1": q.inp.copy(), "attempt_2": np.ascontiguousarray(q.inp.T)} for q in task.tests]


def compute_uop(x: float, x_s: float, f: float = 0.02) -> float:
    if x <= x_s:
        return 0.0
    g_s = max(1.0 - x_s, f)
    g_x = max(1.0 - min(x, 1.0), 0.0)
    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    val = 100.0 * math.log((g_s + f) / (g_x + f)) / denom
    return float(min(100.0, max(0.0, val)))


def evaluate_method(
    name: str,
    fn: Callable[[LoopedGridModel, RectangularARCTask, torch.device], List[Dict[str, Any]]],
    model: LoopedGridModel,
    splits: Dict[str, List[RectangularARCTask]],
    dev: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    split_metrics: Dict[str, Dict[str, float]] = {}
    all_top1: List[float] = []
    all_top2: List[float] = []

    for s_name, tasks in splits.items():
        t1_hits = 0
        t2_hits = 0
        cell_acc_sum = 0.0
        n_q = 0
        for task in tasks:
            inf_task = task.stripped_for_inference()
            preds = fn(model, inf_task, dev)
            for q_idx, gold_pair in enumerate(task.tests):
                assert gold_pair.out is not None
                truth = gold_pair.out
                p = preds[q_idx] if q_idx < len(preds) else {}
                a1 = np.asarray(p.get("attempt_1", np.zeros((4, 4), dtype=np.int64)))
                a2 = np.asarray(p.get("attempt_2", a1))
                hit1 = bool(a1.shape == truth.shape and np.array_equal(a1, truth))
                hit2 = hit1 or bool(a2.shape == truth.shape and np.array_equal(a2, truth))
                t1_hits += int(hit1)
                t2_hits += int(hit2)
                if a1.shape == truth.shape:
                    cell_acc_sum += float((a1 == truth).mean())
                n_q += 1
        top1 = t1_hits / max(1, n_q)
        top2 = t2_hits / max(1, n_q)
        c_acc = cell_acc_sum / max(1, n_q)
        split_metrics[s_name] = {
            "top1_exact": round(top1, 4),
            "top2_exact": round(top2, 4),
            "cell_acc": round(c_acc, 4),
        }
        all_top1.append(top1)
        all_top2.append(top2)

    return {
        "method": name,
        "mean_top1_exact": round(sum(all_top1) / len(all_top1), 4),
        "mean_top2_exact": round(sum(all_top2) / len(all_top2), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "splits": split_metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-per-split", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=WORKSPACE_ROOT / "checkpoints" / "rect_looped_hs.pt",
    )
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_pretrained_model(str(args.checkpoint), device=dev)
    splits = build_dev_suite(num_per_split=args.num_per_split, seed=args.seed)

    methods: List[tuple[str, Callable[[LoopedGridModel, RectangularARCTask, torch.device], List[Dict[str, Any]]]]] = [
        ("zero_skill_copy", baseline_zero_skill_copy),
        ("single_pass_direct_greedy", lambda m, t, d: single_pass_direct_greedy(m, t, device=d)),
        ("uniform_support_finetune", lambda m, t, d: uniform_support_finetune(m, t, device=d)),
        ("active_solve_task", lambda m, t, d: solve_task(m, t, device=d)),
    ]

    results: Dict[str, Dict[str, Any]] = {}
    for m_name, m_fn in methods:
        results[m_name] = evaluate_method(m_name, m_fn, model, splits, dev)

    xs_by_split = {s: results["zero_skill_copy"]["splits"][s]["top1_exact"] for s in splits}
    for m_name, res in results.items():
        uops = [compute_uop(res["splits"][s]["top1_exact"], xs_by_split[s], f=0.02) for s in splits]
        res["dev_uop_score"] = round(sum(uops) / len(uops), 2)
        print(
            f"[{m_name:25s}] top1={res['mean_top1_exact']:.3f} | top2={res['mean_top2_exact']:.3f} | "
            f"dev_uop={res['dev_uop_score']:5.1f} | time={res['elapsed_s']:.2f}s | splits={json.dumps(res['splits'])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
