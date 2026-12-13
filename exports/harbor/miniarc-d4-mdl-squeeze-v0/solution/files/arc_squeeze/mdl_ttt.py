"""Zero-leak Leave-One-Demo-Out Prequential MDL view, depth & TTT selector.

Computes exact lossless Shannon-Kraft description length in bits across `(D4 view,
loop depth K, low-rank TTT step t)` strictly on out-of-fold support demonstrations
`(demos \\ {j}) -> demo_j`. Never accesses test queries or withheld test outputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .looped_solver import (
    LoopedGridModel,
    TaskLoRAAdapter,
    collate_episodes,
    compute_episode_loss,
    encode_episode,
)
from .symmetry_palette import build_task_view, transform_grid
from .tasks_gen import GridPair, NUM_COLORS, NUM_SHAPES, RectangularARCTask, shape_to_idx

LN2 = math.log(2.0)


@dataclass
class MDLSelectionResult:
    best_step: int
    best_depth: int
    best_d4: int
    best_bits_per_cell: float
    zero_shot_bits_per_cell: float
    total_cells: int
    d4_total_bits: np.ndarray                 # float64 [8]: out-of-fold total bits per D4 orientation at best_depth
    denoised_demos: List[GridPair]            # out-of-fold MDL point-outlier denoised support demos
    grid_table: Dict[Tuple[int, int], float]  # (step, depth) -> bits_per_cell


def compute_lossless_episode_bits(
    shape_logits: torch.Tensor,
    canvas_logits: torch.Tensor,
    target_grids: Sequence[np.ndarray],
    *,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, int]:
    """Return per-episode lossless description length in bits `[N]` and total active cell count.

    Uses Dirichlet/Laplace mixture smoothing `P_eps = (1 - eps) * softmax(logits) + eps / K`
    so shape probabilities (`25` classes) and cell color probabilities (`10` classes) sum
    strictly to `1.0` and satisfy Kraft's inequality with equality.
    """
    N = len(target_grids)
    s_probs = (1.0 - eps) * F.softmax(shape_logits.double(), dim=-1) + (eps / float(NUM_SHAPES))
    c_probs = (1.0 - eps) * F.softmax(canvas_logits.double(), dim=-1) + (eps / float(NUM_COLORS))

    ep_bits = np.zeros(N, dtype=np.float64)
    total_cells = 0
    for idx in range(N):
        grid = target_grids[idx]
        oh, ow = grid.shape
        s_idx = shape_to_idx(oh, ow)

        p_shape = float(s_probs[idx, 0, s_idx].item())
        shape_bits = -math.log2(max(p_shape, 1e-15))

        sub_probs = c_probs[idx, 0, :oh, :ow, :]
        tgt_t = torch.as_tensor(grid, dtype=torch.long, device=sub_probs.device)
        chosen = sub_probs.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
        cell_bits = float((-torch.log2(chosen.clamp_min(1e-15))).sum().item())

        ep_bits[idx] = shape_bits + cell_bits
        total_cells += oh * ow

    return ep_bits, total_cells


def compute_adapter_mdl_bits(
    step: int,
    delta_l2_sq: float,
    *,
    step_header_bits: float = 3.5,
    prior_sigma: float = 0.25,
) -> float:
    """Description length in bits required to specify the adapted low-rank delta at `step`."""
    if step <= 0:
        return 0.0
    gauss_bits = 0.5 * float(delta_l2_sq) / ((prior_sigma ** 2) * LN2)
    return step_header_bits * float(step) + gauss_bits


def _build_d4_strict_loo_batch(
    demos: Sequence[GridPair],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], List[np.ndarray], int]:
    """Build all `8 * M` strict leave-one-demo-out validation episodes across `d4 in 0..7`."""
    M = len(demos)
    eps = []
    targets: List[np.ndarray] = []
    canonical_cells = sum(int(d.out.size) for d in demos if d.out is not None)
    for d4_id in range(8):
        for j in range(M):
            ctx_j = [demos[i] for i in range(M) if i != j]
            held_j = demos[j]
            assert held_j.out is not None
            # Canonicalize palette strictly from ctx_j + held_j.inp (never held_j.out!)
            v_demos, v_qin, view_j = build_task_view(
                ctx_j, [held_j.inp], d4_id=d4_id, palette_shift=0
            )
            v_qout = transform_grid(held_j.out, view_j)
            eps.append(encode_episode(v_demos, v_qin, [v_qout]))
            targets.append(v_qout)
    return collate_episodes(eps, device=device), targets, canonical_cells


def _build_multi_d4_strict_loo_batch(
    demos: Sequence[GridPair],
    d4_list: Sequence[int],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], List[np.ndarray]]:
    M = len(demos)
    eps = []
    targets: List[np.ndarray] = []
    for d4_id in d4_list:
        for j in range(M):
            ctx_j = [demos[i] for i in range(M) if i != j]
            held_j = demos[j]
            assert held_j.out is not None
            v_demos, v_qin, view_j = build_task_view(
                ctx_j, [held_j.inp], d4_id=int(d4_id), palette_shift=0
            )
            v_qout = transform_grid(held_j.out, view_j)
            eps.append(encode_episode(v_demos, v_qin, [v_qout]))
            targets.append(v_qout)
    return collate_episodes(eps, device=device), targets


def _build_inner_fold_train_batch(
    demos: Sequence[GridPair],
    top_d4s: Sequence[int],
    step_idx: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """For each fold `j`, build an inner LOO training episode strictly from `demos \\ {j}`."""
    M = len(demos)
    train_eps = []
    for j in range(M):
        ctx_j = [demos[i] for i in range(M) if i != j]
        n_inner = len(ctx_j)
        if n_inner < 2:
            raise ValueError("Inner leave-one-demo-out adaptation requires >= 3 support demos")
        t_pos = (step_idx + j) % n_inner
        inner_target = ctx_j[t_pos]
        inner_ctx = [ctx_j[i] for i in range(n_inner) if i != t_pos]
        assert inner_target.out is not None

        d4_id = int(top_d4s[step_idx % len(top_d4s)])
        p_shift = (step_idx // len(top_d4s)) % 2
        v_demos, v_qin, view_ij = build_task_view(
            inner_ctx, [inner_target.inp], d4_id=d4_id, palette_shift=p_shift
        )
        v_qout = transform_grid(inner_target.out, view_ij)
        train_eps.append(encode_episode(v_demos, v_qin, [v_qout]))
    return collate_episodes(train_eps, device=device)


def _build_full_support_loo_batch(
    demos: Sequence[GridPair],
    top_d4s: Sequence[int],
    step_idx: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Build `M` support-only LOO episodes across `top_d4s` (`task.tests` never touched)."""
    M = len(demos)
    eps = []
    for j in range(M):
        ctx_j = [demos[i] for i in range(M) if i != j]
        tgt_j = demos[j]
        assert tgt_j.out is not None
        d4_id = int(top_d4s[(step_idx + j) % len(top_d4s)])
        p_shift = (step_idx // max(1, len(top_d4s))) % 2
        v_demos, v_qin, view_j = build_task_view(
            ctx_j, [tgt_j.inp], d4_id=d4_id, palette_shift=p_shift
        )
        v_qout = transform_grid(tgt_j.out, view_j)
        eps.append(encode_episode(v_demos, v_qin, [v_qout]))
    return collate_episodes(eps, device=device)


def select_and_adapt_mdl(
    model: LoopedGridModel,
    task: RectangularARCTask,
    *,
    device: torch.device,
    candidate_depths: Sequence[int] = (1, 2, 4, 6),
    eval_steps: Sequence[int] = (0, 3, 6),
    lr: float = 3.5e-2,
    lora_rank: int = 6,
    eps: float = 1e-4,
    seed: int = 0,
) -> Tuple[Optional[TaskLoRAAdapter], MDLSelectionResult]:
    """Zero-leak Leave-One-Demo-Out MDL view, loop-depth, and TTT-step selector."""
    model.eval()
    demos = task.demos
    M = len(demos)
    max_k = max(candidate_depths)
    sorted_steps = sorted(set(int(s) for s in eval_steps if s >= 0))
    if 0 not in sorted_steps:
        sorted_steps.insert(0, 0)
    max_step = max(sorted_steps)

    # 1) Exact zero-shot out-of-fold LOO description length across all 8 D4 views x depths
    d4_batch, d4_targets, total_cells = _build_d4_strict_loo_batch(demos, device=device)
    with torch.no_grad():
        out_d4 = model(
            d4_batch,
            num_loops=max_k,
            adapter=None,
            return_all_exits=True,
            return_delta_s=False,
        )

    all_s_d4 = out_d4["all_shape_logits"]   # [max_k, 8*M, 1, 25]
    all_c_d4 = out_d4["all_canvas_logits"]  # [max_k, 8*M, 1, 8, 8, 10]

    bits_by_depth_d4: Dict[int, np.ndarray] = {}
    grid_table: Dict[Tuple[int, int], float] = {}

    for d in candidate_depths:
        ep_bits, _ = compute_lossless_episode_bits(
            all_s_d4[d - 1], all_c_d4[d - 1], d4_targets, eps=eps
        )
        per_d4 = ep_bits.reshape(8, M).sum(axis=1)
        bits_by_depth_d4[int(d)] = per_d4
        grid_table[(0, int(d))] = float(np.min(per_d4)) / max(1, total_cells)

    best_k0 = min(candidate_depths, key=lambda d: grid_table[(0, int(d))])
    best_d4_table = bits_by_depth_d4[int(best_k0)]
    best_d4 = int(np.argmin(best_d4_table))

    # Out-of-fold MDL point-outlier support denoiser: if an individual cell in demo_j.out costs > 8.5 bits
    # under out-of-fold prediction (demos \ {j}, demo_j.inp) while the rest of demo_j.out compresses cleanly
    # (< 0.30 bits/cell), replace that isolated corrupted cell with its out-of-fold MAP prediction.
    working_demos = [GridPair(inp=d.inp.copy(), out=None if d.out is None else d.out.copy()) for d in demos]
    if M >= 4:
        c_probs_best = (1.0 - eps) * F.softmax(all_c_d4[int(best_k0) - 1].double(), dim=-1) + (eps / float(NUM_COLORS))
        denoised_any = False
        for j in range(M):
            slot = best_d4 * M + j
            tgt_v = d4_targets[slot]
            oh_v, ow_v = tgt_v.shape
            sub_p = c_probs_best[slot, 0, :oh_v, :ow_v, :]
            tgt_t = torch.as_tensor(tgt_v, dtype=torch.long, device=sub_p.device)
            cell_b = (-torch.log2(sub_p.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1).clamp_min(1e-15))).cpu().numpy()
            max_b = float(np.max(cell_b))
            rest_mean = float((np.sum(cell_b) - max_b) / max(1, cell_b.size - 1))
            if max_b > 5.5 and rest_mean < 0.35:
                ctx_j = [demos[i] for i in range(M) if i != j]
                _, _, view_j = build_task_view(ctx_j, [demos[j].inp], d4_id=best_d4, palette_shift=0)
                fixed_v = tgt_v.copy()
                flat_pos = int(np.argmax(cell_b.reshape(-1)))
                rr_v, cc_v = flat_pos // ow_v, flat_pos % ow_v
                fixed_v[rr_v, cc_v] = int(sub_p[rr_v, cc_v].argmax().item())
                from .symmetry_palette import invert_grid
                working_demos[j] = GridPair(inp=demos[j].inp.copy(), out=invert_grid(fixed_v, view_j))
                denoised_any = True
        if denoised_any:
            demos = working_demos
            d4_batch, d4_targets, total_cells = _build_d4_strict_loo_batch(demos, device=device)
            with torch.no_grad():
                out_d4 = model(d4_batch, num_loops=int(best_k0), adapter=None, return_all_exits=False, return_delta_s=False)
            ep_bits_clean, _ = compute_lossless_episode_bits(out_d4["shape_logits"], out_d4["canvas_logits"], d4_targets, eps=eps)
            per_d4_clean = ep_bits_clean.reshape(8, M).sum(axis=1)
            bits_by_depth_d4[int(best_k0)] = per_d4_clean
            grid_table[(0, int(best_k0))] = float(np.min(per_d4_clean)) / max(1, total_cells)
            best_d4_table = per_d4_clean
            best_d4 = int(np.argmin(best_d4_table))
    # Prioritize D4 orientations whose zero-shot shape prediction matches demo shapes + lowest total bits
    shape_only_bits = np.zeros(8, dtype=np.float64)
    s_probs_k0 = (1.0 - eps) * F.softmax(all_s_d4[int(best_k0) - 1].double(), dim=-1) + (eps / float(NUM_SHAPES))
    for idx_t, grid_t in enumerate(d4_targets):
        s_idx_t = shape_to_idx(*grid_t.shape)
        shape_only_bits[idx_t // M] += -math.log2(max(float(s_probs_k0[idx_t, 0, s_idx_t].item()), 1e-15))
    ranked_d4s = sorted(range(8), key=lambda d4: (round(shape_only_bits[d4], 1), float(best_d4_table[d4])))
    top_d4s = [int(x) for x in ranked_d4s[:2]]
    zero_shot_bpc = grid_table[(0, int(best_k0))]

    adapted_d4_tables: Dict[Tuple[int, int], np.ndarray] = {}

    # 2) If zero-shot LOO compression leaves non-trivial residual bits, evaluate isolated M-fold TTT across top_d4s
    if max_step > 0 and M >= 3 and zero_shot_bpc > 0.05:
        val_batch_top, val_targets_top = _build_multi_d4_strict_loo_batch(
            demos, top_d4s, device=device
        )
        fold_adapter = TaskLoRAAdapter(
            model.cfg.d_model,
            getattr(model.cfg, "n_enc_layers", 1),
            rank=lora_rank,
            num_folds=M,
            seed=seed,
        ).to(device)
        opt = torch.optim.AdamW(fold_adapter.parameters(), lr=lr, weight_decay=0.02)
        eval_set = set(sorted_steps)

        for step_idx in range(1, max_step + 1):
            tr_batch = _build_inner_fold_train_batch(demos, top_d4s[:2], step_idx - 1, device=device)
            opt.zero_grad(set_to_none=True)
            train_k = min(max_k, max(2, int(best_k0)))
            out_tr = model(tr_batch, num_loops=train_k, adapter=fold_adapter, return_all_exits=True)
            loss = compute_episode_loss(
                out_tr["shape_logits"],
                out_tr["canvas_logits"],
                tr_batch["target_shapes"],
                tr_batch["target_canvases"],
            )
            if train_k > 1:
                loss_early = compute_episode_loss(
                    out_tr["all_shape_logits"][0],
                    out_tr["all_canvas_logits"][0],
                    tr_batch["target_shapes"],
                    tr_batch["target_canvases"],
                )
                loss = loss + 0.25 * loss_early
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fold_adapter.parameters(), 1.0)
            opt.step()

            if step_idx in eval_set:
                with torch.no_grad():
                    mean_delta_sq = float(fold_adapter.effective_delta_l2_sq().mean().item())
                    out_val = model(
                        val_batch_top,
                        num_loops=max_k,
                        adapter=fold_adapter,
                        return_all_exits=True,
                        return_delta_s=False,
                    )
                mdl_pen = compute_adapter_mdl_bits(step_idx, mean_delta_sq)
                for d in candidate_depths:
                    ep_b, _ = compute_lossless_episode_bits(
                        out_val["all_shape_logits"][d - 1],
                        out_val["all_canvas_logits"][d - 1],
                        val_targets_top,
                        eps=eps,
                    )
                    per_top = ep_b.reshape(len(top_d4s), M).sum(axis=1) + mdl_pen
                    full_table = bits_by_depth_d4[int(d)].copy() + mdl_pen
                    for ti, d4_val in enumerate(top_d4s):
                        full_table[d4_val] = per_top[ti]
                    adapted_d4_tables[(step_idx, int(d))] = full_table
                    grid_table[(step_idx, int(d))] = float(np.min(per_top)) / max(1, total_cells)

    best_key = min(grid_table.keys(), key=lambda k: (grid_table[k], k[0], k[1]))
    best_step, best_depth = best_key
    d4_bits_at_best_depth = (
        adapted_d4_tables[best_key].copy()
        if best_key in adapted_d4_tables
        else bits_by_depth_d4[int(best_depth)].copy()
    )
    fit_d4s = [int(x) for x in np.argsort(d4_bits_at_best_depth)[:2]]

    if best_step > 0 and M >= 3:
        # Fit clean support-only adapter on all M demos across post-MDL winning D4 orientations
        final_adapter = TaskLoRAAdapter(
            model.cfg.d_model,
            getattr(model.cfg, "n_enc_layers", 1),
            rank=lora_rank,
            num_folds=0,
            seed=seed + 17,
        ).to(device)
        opt_final = torch.optim.AdamW(final_adapter.parameters(), lr=lr, weight_decay=0.02)
        train_k = min(max_k, max(2, int(best_depth)))
        for step_idx in range(best_step):
            full_batch = _build_full_support_loo_batch(demos, fit_d4s, step_idx, device=device)
            opt_final.zero_grad(set_to_none=True)
            out_f = model(full_batch, num_loops=train_k, adapter=final_adapter)
            loss_f = compute_episode_loss(
                out_f["shape_logits"],
                out_f["canvas_logits"],
                full_batch["target_shapes"],
                full_batch["target_canvases"],
            )
            loss_f.backward()
            torch.nn.utils.clip_grad_norm_(final_adapter.parameters(), 1.0)
            opt_final.step()
        final_adapter.eval()
        for p in final_adapter.parameters():
            p.requires_grad_(False)
    else:
        final_adapter = None

    result = MDLSelectionResult(
        best_step=int(best_step),
        best_depth=int(best_depth),
        best_d4=int(np.argmin(d4_bits_at_best_depth)),
        best_bits_per_cell=float(grid_table[best_key]),
        zero_shot_bits_per_cell=float(zero_shot_bpc),
        total_cells=int(total_cells),
        d4_total_bits=d4_bits_at_best_depth,
        denoised_demos=working_demos,
        grid_table=grid_table,
    )
    return final_adapter, result
