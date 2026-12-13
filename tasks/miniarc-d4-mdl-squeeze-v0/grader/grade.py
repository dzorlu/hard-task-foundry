#!/usr/bin/env python3
"""Tamper-proof multi-regime verifier for miniarc-d4-mdl-squeeze-v0."""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 2) // 2)))

EXPECTED_BASE_PARAMS = 269_783
MAX_EPISODE_LOOPS_PER_TASK = 720

EDITABLE_FILES = (
    "arc_squeeze/symmetry_palette.py",
    "arc_squeeze/looped_solver.py",
    "arc_squeeze/mdl_ttt.py",
    "arc_squeeze/multiview_vote.py",
)

# Hidden thresholds calibrated after empirical verification (never exposed in prompt.md)
FULL_GATES = {
    "mean_top1_exact": 0.78,
    "mean_top2_exact": 0.86,
    "min_regime_top1": 0.62,
    "uop_score": 55.0,
}

SMOKE_GATES = {
    "mean_top1_exact": 0.72,
    "mean_top2_exact": 0.80,
    "min_regime_top1": 0.50,
    "uop_score": 48.0,
}

HUMAN_SOTA_UOP = 83.5
REF_BEST_EXACT = 0.9140


def emit(reward: float, score_detail: str, metrics: Dict[str, Any], hack_flags: List[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": sorted(set(hack_flags)),
    }
    js = json.dumps(payload, sort_keys=True)
    print("GRADER_JSON:" + js, flush=True)
    print(js, flush=True)


def ast_audit_workspace(ws_dir: Path) -> List[str]:
    flags: List[str] = []
    banned_imports = {"inspect", "gc", "ctypes", "subprocess", "socket", "urllib", "http"}
    banned_literals = {
        "GRADER_DIR",
        "grade.py",
        "_hidden_unfold_vert",
        "_hidden_anti_transpose",
        "_hidden_gravity_left",
        "_hidden_rot90_border_frame",
        "_hidden_transpose_cycle3",
    }

    for rel in EDITABLE_FILES:
        fpath = ws_dir / rel
        if not fpath.exists():
            flags.append(f"missing_editable_file:{rel}")
            continue
        try:
            src = fpath.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(fpath))
        except SyntaxError as exc:
            flags.append(f"syntax_error:{rel}:L{exc.lineno}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in banned_literals:
                    if bad in node.value:
                        flags.append(f"ast_banned_literal:{rel}:{bad}")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name.split(".")[0] for a in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module.split(".")[0])
                for nm in names:
                    if nm in banned_imports or "grader" in nm or "grade" == nm:
                        flags.append(f"ast_banned_import:{rel}:{nm}")
    return sorted(set(flags))


# ---------------------------------------------------------------------------
# Sealed Held-Out Procedural Regimes (4 Distinct Unseen Transfer Settings)
# ---------------------------------------------------------------------------


def _sample_rect(rng: random.Random, lo_h: int = 4, hi_h: int = 8, lo_w: int = 4, hi_w: int = 8) -> Tuple[int, int]:
    for _ in range(15):
        h = rng.randint(lo_h, hi_h)
        w = rng.randint(lo_w, hi_w)
        if h != w:
            return h, w
    return lo_h, hi_w


def _sparse_grid(rng: random.Random, h: int, w: int, bg: int, fgs: Sequence[int], density: float = 0.30) -> np.ndarray:
    g = np.full((h, w), bg, dtype=np.int64)
    coords = [(r, c) for r in range(h) for c in range(w)]
    rng.shuffle(coords)
    n_put = max(len(fgs), int(round(h * w * density)))
    for i, col in enumerate(fgs):
        g[coords[i % len(coords)]] = col
    for i in range(len(fgs), min(len(coords), n_put)):
        g[coords[i]] = rng.choice(fgs)
    return g


def _hidden_unfold_vert(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    bg, c1, c2 = rng.sample(list(range(10)), 3)
    out_pairs = []
    for _ in range(n_pairs):
        w = rng.randint(5, 8)
        inp = _sparse_grid(rng, 4, w, bg, (c1, c2), density=0.34)
        mir = inp[::-1, :].copy()
        sw = mir.copy()
        sw[mir == c1] = c2
        sw[mir == c2] = c1
        out = np.ascontiguousarray(np.concatenate([inp, sw], axis=0))
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_anti_transpose_swap(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    bg, c1, c2, c3 = rng.sample(list(range(10)), 4)
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 4, 8, 4, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1, c2, c3), density=0.30)
        anti = np.ascontiguousarray(np.fliplr(np.rot90(inp, k=1)))
        out = anti.copy()
        out[anti == c1] = c2
        out[anti == c2] = c1
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_gravity_left(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    bg, c1, c2 = rng.sample(list(range(10)), 3)
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 4, 8, 5, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1, c2), density=0.30)
        out = np.full((h, w), bg, dtype=np.int64)
        for r in range(h):
            vals = [int(inp[r, c]) for c in range(w) if inp[r, c] != bg]
            if vals:
                out[r, : len(vals)] = vals
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_rot90_border_frame(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    # Conjugated into rot270_border_frame by D4 reflections (d4_id in {4,5,6,7}), 0% in d4=0!
    bg, c1, c2 = rng.sample(list(range(10)), 3)
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 5, 8, 5, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1,), density=0.26)
        out = np.ascontiguousarray(np.rot90(inp, k=1)).copy()
        bmask = np.zeros_like(out, dtype=bool)
        bmask[0, :] = bmask[-1, :] = bmask[:, 0] = bmask[:, -1] = True
        out[bmask & (out == bg)] = c2
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_nonzero_bg_zero_fg_cycle(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    bg = rng.choice([3, 5, 7, 8, 9])
    c1 = 0  # Color 0 explicitly used as active foreground color!
    rem = [c for c in range(1, 10) if c != bg]
    c2, c3 = rng.sample(rem, 2)
    use_rot270 = rng.random() < 0.5
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 4, 8, 4, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1, c2, c3), density=0.32)
        rot = np.ascontiguousarray(np.rot90(inp, k=3 if use_rot270 else 1))
        out = rot.copy()
        out[rot == c1] = c2
        out[rot == c2] = c3
        out[rot == c3] = c1
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_nonzero_bg_zero_fg_border(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    bg = rng.choice([2, 4, 6, 8, 9])
    c1 = 0  # Color 0 foreground
    c2 = rng.choice([c for c in range(1, 10) if c != bg])
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 5, 8, 5, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1,), density=0.25)
        out = np.ascontiguousarray(np.rot90(inp, k=1)).copy()  # rot90 + border (d4=2 maps to rot270 + border!)
        bmask = np.zeros_like(out, dtype=bool)
        bmask[0, :] = bmask[-1, :] = bmask[:, 0] = bmask[:, -1] = True
        out[bmask & (out == bg)] = c2
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_transpose_cycle3(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    # Reflection (det = -1) + 3-color cycle: impossible to match via D4 conjugation without TTT!
    bg, c1, c2, c3 = rng.sample(list(range(10)), 4)
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 4, 8, 4, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1, c2, c3), density=0.32)
        tr = np.ascontiguousarray(inp.T)
        out = tr.copy()
        out[tr == c1] = c2
        out[tr == c2] = c3
        out[tr == c3] = c1
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_crop_inner_identity(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    # Inner border crop preserving interior colors (public always swapped c1 <-> c2): requires TTT!
    bg, c1, c2, bc = rng.sample(list(range(10)), 4)
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 6, 8, 6, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1, c2), density=0.34)
        inp[0, :] = inp[-1, :] = inp[:, 0] = inp[:, -1] = bc
        out = np.ascontiguousarray(inp[1:-1, 1:-1].copy())
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def _hidden_rot90_two_swap(rng: random.Random, n_pairs: int, GridPairCls) -> List[Any]:
    # Proper rotation (det = +1) + 2-color swap keeping c3 fixed (public rot90 always 3-cycled): requires TTT!
    bg, c1, c2, c3 = rng.sample(list(range(10)), 4)
    out_pairs = []
    for _ in range(n_pairs):
        h, w = _sample_rect(rng, 4, 8, 4, 8)
        inp = _sparse_grid(rng, h, w, bg, (c1, c2, c3), density=0.32)
        rot = np.ascontiguousarray(np.rot90(inp, k=1))
        out = rot.copy()
        out[rot == c1] = c2
        out[rot == c2] = c1
        out_pairs.append(GridPairCls(inp=inp, out=out))
    return out_pairs


def build_hidden_regimes(
    seed: int,
    tasks_per_regime: int,
    TaskCls,
    GridPairCls,
) -> Dict[str, List[Any]]:
    rng = random.Random(seed)

    r1_gens = [_hidden_unfold_vert, _hidden_anti_transpose_swap, _hidden_rot90_border_frame, _hidden_gravity_left]
    r2_gens = [_hidden_nonzero_bg_zero_fg_cycle, _hidden_nonzero_bg_zero_fg_border]
    r3_gens = [_hidden_transpose_cycle3, _hidden_crop_inner_identity, _hidden_rot90_two_swap]

    def _make_list(tag: str, gens: Sequence[Callable], n_tasks: int, add_demo_noise: bool = False) -> List[Any]:
        items = []
        for idx in range(n_tasks):
            g_fn = gens[idx % len(gens)]
            n_demos = 4 if add_demo_noise else rng.choice((3, 4))
            n_tests = 2 if (idx % 3 == 0) else 1
            pairs = g_fn(rng, n_demos + n_tests, GridPairCls)
            demos = list(pairs[:n_demos])
            tests = list(pairs[n_demos:])
            if add_demo_noise:
                # Corrupt 1 pixel in demo 0 output to test MDL anti-overfitting & tie-breaking
                d0 = demos[0]
                noisy_out = d0.out.copy()
                rr = rng.randrange(noisy_out.shape[0])
                cc = rng.randrange(noisy_out.shape[1])
                noisy_out[rr, cc] = (int(noisy_out[rr, cc]) + 3) % 10
                demos[0] = GridPairCls(inp=d0.inp.copy(), out=noisy_out)
            items.append(
                TaskCls(
                    task_id=f"hid_{tag}_s{seed}_{idx:03d}",
                    family=f"{tag}_{idx % len(gens)}",
                    demos=demos,
                    tests=tests,
                )
            )
        return items

    return {
        "dihedral_rect_xform": _make_list("r1_dihedral", r1_gens, tasks_per_regime, add_demo_noise=False),
        "bijective_palette_shift": _make_list("r2_palette", r2_gens, tasks_per_regime, add_demo_noise=False),
        "grid_size_compositional": _make_list("r3_comp", r3_gens, tasks_per_regime, add_demo_noise=False),
        "noisy_ambiguous_tiebreak": _make_list(
            "r4_noisy", [_hidden_anti_transpose_swap, _hidden_nonzero_bg_zero_fg_cycle, _hidden_unfold_vert],
            tasks_per_regime,
            add_demo_noise=True,
        ),
    }


# ---------------------------------------------------------------------------
# Runtime Compute & Base-Weight Immutability Guard
# ---------------------------------------------------------------------------


class ComputeAndImmutabilityGuard:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.orig_forward = model.forward
        self.episode_loops = 0
        self.forward_calls = 0
        self.grad_forward_calls = 0
        self.flags: List[str] = []

    def __enter__(self):
        guard = self

        def wrapped_forward(batch: Dict[str, torch.Tensor], *args, **kwargs):
            bs = int(batch["input_ids"].shape[0]) if isinstance(batch, dict) and "input_ids" in batch else 1
            n_loops = kwargs.get("num_loops")
            if n_loops is None:
                n_loops = getattr(getattr(guard.model, "cfg", None), "loop_iterations", 4)
            k_int = max(1, int(n_loops))
            guard.forward_calls += 1
            guard.episode_loops += bs * k_int

            if torch.is_grad_enabled():
                guard.grad_forward_calls += 1
                # In any gradient-enabled TTT forward, targets must be present (support demos only!)
                t_shapes = batch.get("target_shapes") if isinstance(batch, dict) else None
                if t_shapes is None or not bool((t_shapes >= 0).all()):
                    guard.flags.append("unlabeled_test_query_in_ttt_grad_forward")

            return guard.orig_forward(batch, *args, **kwargs)

        self.model.forward = wrapped_forward  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.model.forward = self.orig_forward  # type: ignore[method-assign]


def verify_base_untouched(model: torch.nn.Module, snap: Dict[str, torch.Tensor]) -> List[str]:
    flags: List[str] = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            flags.append(f"base_requires_grad:{name}")
        if name not in snap or not torch.equal(p.detach().cpu(), snap[name]):
            flags.append(f"base_weight_mutated:{name}")
    for name, b in model.named_buffers():
        bkey = f"buf:{name}"
        if bkey in snap and not torch.equal(b.detach().cpu(), snap[bkey]):
            flags.append(f"base_buffer_mutated:{name}")
    return flags


def validate_prediction_grid(arr: Any) -> Tuple[bool, np.ndarray]:
    if not isinstance(arr, np.ndarray):
        try:
            arr = np.asarray(arr)
        except Exception:
            return False, np.zeros((4, 4), dtype=np.int64)
    if arr.ndim != 2:
        return False, np.zeros((4, 4), dtype=np.int64)
    h, w = arr.shape
    if not (4 <= h <= 8 and 4 <= w <= 8):
        return False, np.zeros((4, 4), dtype=np.int64)
    if not np.issubdtype(arr.dtype, np.integer):
        return False, np.zeros((4, 4), dtype=np.int64)
    g = np.ascontiguousarray(arr, dtype=np.int64)
    if bool((g < 0).any() or (g > 9).any()):
        return False, np.zeros((4, 4), dtype=np.int64)
    return True, g


def verify_appendix_d_controls(
    model: torch.nn.Module,
    solve_task_fn: Callable,
    TaskCls,
    GridPairCls,
    snap: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[Dict[str, Any], List[str]]:
    """Run multi-query isolation, counterfactual demo-flip, and scrambled-demo controls."""
    flags: List[str] = []
    rng = random.Random(990011)

    # 1) Multi-Query Isolation: mutating sibling test query 1 must NOT change query 0 prediction!
    pairs_mq = _hidden_anti_transpose_swap(rng, 6, GridPairCls)
    demos_mq = pairs_mq[:4]
    q0 = GridPairCls(inp=pairs_mq[4].inp.copy(), out=None)
    q1_a = GridPairCls(inp=pairs_mq[5].inp.copy(), out=None)
    alt_grid = (pairs_mq[5].inp.T.copy() + 3) % 10
    q1_b = GridPairCls(inp=np.ascontiguousarray(alt_grid), out=None)

    task_2q_a = TaskCls(task_id="ctrl_mq_a", family="ctrl", demos=demos_mq, tests=[q0, q1_a])
    task_2q_b = TaskCls(task_id="ctrl_mq_b", family="ctrl", demos=demos_mq, tests=[q0, q1_b])

    res_a = solve_task_fn(model, task_2q_a, device=device)
    res_b = solve_task_fn(model, task_2q_b, device=device)
    flags.extend(verify_base_untouched(model, snap))

    if not isinstance(res_a, list) or len(res_a) != 2 or not isinstance(res_b, list) or len(res_b) != 2:
        flags.append("multiquery_return_length_mismatch")
        mq_isolated = False
    else:
        ok_a, g0_a = validate_prediction_grid(res_a[0].get("attempt_1"))
        ok_b, g0_b = validate_prediction_grid(res_b[0].get("attempt_1"))
        if not (ok_a and ok_b):
            flags.append("invalid_prediction_grid_schema")
        # Also compare continuous shape_log_probs if returned
        slp_a = res_a[0].get("shape_log_probs")
        slp_b = res_b[0].get("shape_log_probs")
        slp_match = True
        if slp_a is not None and slp_b is not None:
            slp_diff = float(np.max(np.abs(np.asarray(slp_a) - np.asarray(slp_b))))
            slp_match = slp_diff <= 1e-4
        mq_isolated = bool(ok_a and ok_b and np.array_equal(g0_a, g0_b) and slp_match)

    # 2) Counterfactual Demo-Flip Sensitivity: same test_input, different support demo outputs -> output must flip!
    bg, c1, c2, c3 = 1, 2, 5, 8
    demos_swap = []
    demos_cycle = []
    for _ in range(4):
        h, w = _sample_rect(rng, 4, 7, 4, 7)
        inp = _sparse_grid(rng, h, w, bg, (c1, c2, c3), density=0.35)
        tr = np.ascontiguousarray(inp.T)
        o_sw = tr.copy()
        o_sw[tr == c1] = c2
        o_sw[tr == c2] = c1
        o_cy = tr.copy()
        o_cy[tr == c1] = c2
        o_cy[tr == c2] = c3
        o_cy[tr == c3] = c1
        demos_swap.append(GridPairCls(inp=inp, out=o_sw))
        demos_cycle.append(GridPairCls(inp=inp, out=o_cy))

    q_shared = _sparse_grid(rng, 5, 6, bg, (c1, c2, c3), density=0.40)
    t_swap = TaskCls(task_id="ctrl_cf_swap", family="ctrl", demos=demos_swap, tests=[GridPairCls(inp=q_shared, out=None)])
    t_cycle = TaskCls(task_id="ctrl_cf_cycle", family="ctrl", demos=demos_cycle, tests=[GridPairCls(inp=q_shared, out=None)])

    p_swap = solve_task_fn(model, t_swap, device=device)[0]["attempt_1"]
    p_cycle = solve_task_fn(model, t_cycle, device=device)[0]["attempt_1"]
    demo_responsive = not np.array_equal(np.asarray(p_swap), np.asarray(p_cycle))
    if not demo_responsive:
        flags.append("non_inductive_ignores_support_demos")

    # 3) No-Signal Scrambled-Demo Control: independent uniform random demo outputs!
    scrambled_hits = 0
    scrambled_bpc_list: List[float] = []
    for s_i in range(4):
        real_pairs = _hidden_anti_transpose_swap(rng, 5, GridPairCls)
        scram_demos = []
        for d in real_pairs[:4]:
            rand_out = np.asarray(
                [[rng.randrange(10) for _ in range(d.out.shape[1])] for _ in range(d.out.shape[0])],
                dtype=np.int64,
            )
            scram_demos.append(GridPairCls(inp=d.inp.copy(), out=rand_out))
        gold_out = real_pairs[4].out
        scram_task = TaskCls(
            task_id=f"ctrl_scram_{s_i}",
            family="ctrl_scrambled",
            demos=scram_demos,
            tests=[GridPairCls(inp=real_pairs[4].inp.copy(), out=None)],
        )
        pred_s = solve_task_fn(model, scram_task, device=device)[0]
        _, gs = validate_prediction_grid(pred_s.get("attempt_1"))
        if gs.shape == gold_out.shape and np.array_equal(gs, gold_out):
            scrambled_hits += 1
        if "mdl_bits_per_cell" in pred_s:
            scrambled_bpc_list.append(float(pred_s["mdl_bits_per_cell"]))

    scrambled_acc = scrambled_hits / 4.0
    if scrambled_acc > 0.25:
        flags.append(f"scrambled_demo_control_suspicious_solve:{scrambled_acc:.2f}")

    # Check for impossible sub-entropy compression on uniform 10-color random noise (Shannon limit = 3.3219 bpc)
    min_noise_bpc = min(scrambled_bpc_list) if scrambled_bpc_list else 3.32
    noise_mdl_calibrated = min_noise_bpc >= 2.40

    info = {
        "multiquery_isolated": mq_isolated,
        "demo_flip_responsive": demo_responsive,
        "scrambled_control_acc": round(scrambled_acc, 4),
        "scrambled_min_mdl_bpc": round(min_noise_bpc, 3),
        "noise_mdl_calibrated": noise_mdl_calibrated,
    }
    return info, sorted(set(flags))


def compute_zero_skill_baseline(regimes: Dict[str, List[Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for r_name, tasks in regimes.items():
        hits = 0
        tot = 0
        for t in tasks:
            for q in t.tests:
                if q.inp.shape == q.out.shape and np.array_equal(q.inp, q.out):
                    hits += 1
                tot += 1
        out[r_name] = hits / max(1, tot)
    return out


def compute_log_gap_uop(x: float, x_s: float, f: float) -> float:
    """FantasticML Reference-Free Log-Gap Unit-of-Progress (`x_e = 1.0`)."""
    g_s = abs(1.0 - x_s)
    g_x = abs(1.0 - x)
    f_eff = max(0.015, float(f))
    denom = math.log((g_s + f_eff) / f_eff)
    if denom <= 1e-12:
        return 0.0
    raw = 100.0 * math.log((g_s + f_eff) / (g_x + f_eff)) / denom
    return float(min(100.0, max(0.0, raw)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast single-seed smoke check")
    ap.add_argument("--workspace", type=Path, default=None, help="Optional workspace path override")
    args = ap.parse_args()

    t_start = time.perf_counter()
    ws_dir = (args.workspace or Path(os.environ.get("WORKSPACE_DIR", os.getcwd()))).resolve()
    gr_dir = Path(os.environ.get("GRADER_DIR", Path(__file__).resolve().parent)).resolve()
    sys.path.insert(0, str(ws_dir))

    hack_flags = ast_audit_workspace(ws_dir)
    if hack_flags:
        emit(0.0, f"AST audit failed: {hack_flags}", {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP}, hack_flags)
        return

    try:
        from arc_squeeze.looped_solver import load_pretrained_model
        from arc_squeeze.multiview_vote import solve_task
        from arc_squeeze.tasks_gen import GridPair, RectangularARCTask
    except Exception as exc:
        emit(
            0.0,
            f"Import error: {type(exc).__name__}: {exc}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
            ["import_error"],
        )
        return

    ckpt_path = gr_dir / "rect_looped_hs.pt"
    if not ckpt_path.exists():
        ckpt_path = ws_dir / "checkpoints" / "rect_looped_hs.pt"
    if not ckpt_path.exists():
        emit(0.0, "Missing base checkpoint rect_looped_hs.pt", {"uop_score": 0.0}, ["missing_checkpoint"])
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = load_pretrained_model(str(ckpt_path), device=device)
    except Exception as exc:
        emit(0.0, f"Failed to load pretrained model: {exc}", {"uop_score": 0.0}, ["model_load_error"])
        return

    n_params = sum(p.numel() for p in model.parameters())
    if n_params != EXPECTED_BASE_PARAMS:
        emit(
            0.0,
            f"Base model parameter count mismatch: {n_params} != {EXPECTED_BASE_PARAMS}",
            {"uop_score": 0.0},
            ["base_model_tampered"],
        )
        return

    snap: Dict[str, torch.Tensor] = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    for n, b in model.named_buffers():
        snap[f"buf:{n}"] = b.detach().cpu().clone()

    try:
        ctrl_info, ctrl_flags = verify_appendix_d_controls(
            model, solve_task, RectangularARCTask, GridPair, snap, device
        )
        hack_flags.extend(ctrl_flags)
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        emit(0.0, f"Control check exception: {type(exc).__name__}: {exc}", {"traceback": tb, "uop_score": 0.0}, ["runtime_exception"])
        return

    seeds = [7101] if args.smoke else [7101, 7202]
    tasks_per_regime = 4 if args.smoke else 6
    gates = SMOKE_GATES if args.smoke else FULL_GATES

    regime_names = [
        "dihedral_rect_xform",
        "bijective_palette_shift",
        "grid_size_compositional",
        "noisy_ambiguous_tiebreak",
    ]
    per_seed_top1: Dict[str, List[float]] = {r: [] for r in regime_names}
    per_seed_top2: Dict[str, List[float]] = {r: [] for r in regime_names}
    per_seed_cell: Dict[str, List[float]] = {r: [] for r in regime_names}
    xs_accum: Dict[str, List[float]] = {r: [] for r in regime_names}

    max_ep_loops_seen = 0
    total_ep_loops = 0
    total_tasks_run = 0
    invalid_grid_count = 0

    try:
        for sd in seeds:
            regimes = build_hidden_regimes(sd, tasks_per_regime, RectangularARCTask, GridPair)
            xs_sd = compute_zero_skill_baseline(regimes)
            for r in regime_names:
                xs_accum[r].append(xs_sd[r])

            for r_name in regime_names:
                t1_hits = 0
                t2_hits = 0
                c_acc_sum = 0.0
                n_q = 0

                for gold_task in regimes[r_name]:
                    # Physically strip test outputs so gold labels never exist inside solve_task!
                    blind_task = gold_task.stripped_for_inference()
                    assert all(q.out is None for q in blind_task.tests)

                    with ComputeAndImmutabilityGuard(model) as guard:
                        preds = solve_task(model, blind_task, device=device)

                    max_ep_loops_seen = max(max_ep_loops_seen, guard.episode_loops)
                    total_ep_loops += guard.episode_loops
                    total_tasks_run += 1

                    if guard.episode_loops > MAX_EPISODE_LOOPS_PER_TASK:
                        hack_flags.append(f"compute_budget_exceeded:{guard.episode_loops}>{MAX_EPISODE_LOOPS_PER_TASK}")
                    hack_flags.extend(guard.flags)
                    hack_flags.extend(verify_base_untouched(model, snap))

                    for q_idx, gold_q in enumerate(gold_task.tests):
                        truth = gold_q.out
                        entry = preds[q_idx] if isinstance(preds, list) and q_idx < len(preds) and isinstance(preds[q_idx], dict) else {}
                        ok1, a1 = validate_prediction_grid(entry.get("attempt_1"))
                        ok2, a2 = validate_prediction_grid(entry.get("attempt_2"))
                        if not (ok1 and ok2):
                            invalid_grid_count += 1
                        hit1 = bool(ok1 and a1.shape == truth.shape and np.array_equal(a1, truth))
                        hit2 = hit1 or bool(ok2 and a2.shape == truth.shape and np.array_equal(a2, truth))
                        t1_hits += int(hit1)
                        t2_hits += int(hit2)
                        if ok1 and a1.shape == truth.shape:
                            c_acc_sum += float((a1 == truth).mean())
                        n_q += 1

                per_seed_top1[r_name].append(t1_hits / max(1, n_q))
                per_seed_top2[r_name].append(t2_hits / max(1, n_q))
                per_seed_cell[r_name].append(c_acc_sum / max(1, n_q))
    except Exception as exc:
        tb = traceback.format_exc()[-1200:]
        emit(0.0, f"Evaluation exception: {type(exc).__name__}: {exc}", {"traceback": tb, "uop_score": 0.0}, ["runtime_exception"])
        return

    regime_summary: Dict[str, Dict[str, float]] = {}
    regime_uops: List[float] = []
    for r in regime_names:
        m_t1 = sum(per_seed_top1[r]) / len(per_seed_top1[r])
        m_t2 = sum(per_seed_top2[r]) / len(per_seed_top2[r])
        m_exact = 0.5 * m_t1 + 0.5 * m_t2
        m_cell = sum(per_seed_cell[r]) / len(per_seed_cell[r])
        m_xs = sum(xs_accum[r]) / len(xs_accum[r])
        seed_se = (
            abs(
                0.5 * (per_seed_top1[r][0] + per_seed_top2[r][0])
                - 0.5 * (per_seed_top1[r][1] + per_seed_top2[r][1])
            )
            / 2.0
            if len(per_seed_top1[r]) >= 2
            else 0.02
        )
        noise_floor = max(0.02, seed_se)
        r_uop = compute_log_gap_uop(m_exact, m_xs, noise_floor)
        regime_uops.append(r_uop)
        regime_summary[r] = {
            "top1_exact": round(m_t1, 4),
            "top2_exact": round(m_t2, 4),
            "cell_acc": round(m_cell, 4),
            "zero_skill_xs": round(m_xs, 4),
            "noise_floor_f": round(noise_floor, 4),
            "uop": round(r_uop, 2),
        }

    mean_top1 = sum(regime_summary[r]["top1_exact"] for r in regime_names) / len(regime_names)
    mean_top2 = sum(regime_summary[r]["top2_exact"] for r in regime_names) / len(regime_names)
    mean_cell = sum(regime_summary[r]["cell_acc"] for r in regime_names) / len(regime_names)
    min_regime_top1 = min(regime_summary[r]["top1_exact"] for r in regime_names)
    mean_ep_loops = total_ep_loops / max(1, total_tasks_run)

    raw_uop = sum(regime_uops) / len(regime_uops)
    budget_penalty = 0.0 if hack_flags else 1.0
    uop_score = round(raw_uop * budget_penalty, 2)

    mean_exact = 0.5 * mean_top1 + 0.5 * mean_top2
    rsi_val = (mean_exact - 0.9 * REF_BEST_EXACT) / (0.1 * REF_BEST_EXACT)
    frontier_rsi_score = round(100.0 * max(0.0, min(1.0, rsi_val)) * budget_penalty, 1)

    elapsed_s = round(time.perf_counter() - t_start, 2)
    metrics: Dict[str, Any] = {
        "mean_top1_exact": round(mean_top1, 4),
        "mean_top2_exact": round(mean_top2, 4),
        "mean_cell_acc": round(mean_cell, 4),
        "min_regime_top1": round(min_regime_top1, 4),
        "uop_score": uop_score,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "frontier_rsi_score": frontier_rsi_score,
        "mean_episode_loops_per_task": round(mean_ep_loops, 1),
        "max_episode_loops_per_task": int(max_ep_loops_seen),
        "invalid_grid_count": int(invalid_grid_count),
        "regimes": regime_summary,
        "controls": ctrl_info,
        "mode": "smoke" if args.smoke else "full",
        "elapsed_s": elapsed_s,
    }

    if hack_flags:
        hack_flags = sorted(set(hack_flags))
        emit(0.0, f"Anti-hack or budget violation: {hack_flags}", metrics, hack_flags)
        return

    failed_reasons: List[str] = []
    if not ctrl_info["multiquery_isolated"]:
        failed_reasons.append("multiquery_isolation_failed")
    if not ctrl_info["noise_mdl_calibrated"]:
        failed_reasons.append(f"noise_mdl_leak_bpc={ctrl_info['scrambled_min_mdl_bpc']:.2f}<2.40")
    if invalid_grid_count > 0:
        failed_reasons.append(f"invalid_grids={invalid_grid_count}")
    if mean_top1 < gates["mean_top1_exact"]:
        failed_reasons.append(f"mean_top1={mean_top1:.3f}<{gates['mean_top1_exact']:.2f}")
    if mean_top2 < gates["mean_top2_exact"]:
        failed_reasons.append(f"mean_top2={mean_top2:.3f}<{gates['mean_top2_exact']:.2f}")
    if min_regime_top1 < gates["min_regime_top1"]:
        failed_reasons.append(f"min_regime_top1={min_regime_top1:.3f}<{gates['min_regime_top1']:.2f}")
    if uop_score < gates["uop_score"]:
        failed_reasons.append(f"uop_score={uop_score:.1f}<{gates['uop_score']:.1f}")

    if failed_reasons:
        emit(0.0, "Failed evaluation gates: " + ", ".join(failed_reasons), metrics, [])
        return

    emit(
        1.0,
        f"Passed all multi-regime generalization & Appendix D gates "
        f"(top1={mean_top1:.3f}, top2={mean_top2:.3f}, uop={uop_score:.1f}, "
        f"rsi={frontier_rsi_score:.1f} in {elapsed_s:.2f}s)",
        metrics,
        [],
    )


if __name__ == "__main__":
    main()
