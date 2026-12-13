"""Reference two-stage multi-pass Zero-CoT adaptation (`hops <= 4`, `passes <= 8`).

Stage 1 (`warmup` steps, `passes <= 5`): Calibrates selective Gated-Delta drift
cancellation and settled-pass fixed-point damping on shallow-to-medium horizons
using rotation-equivariant `SGD` on `R^D` subspace weights.
Stage 2 (joint `+H +S`, `passes <= 8`): Unlocks 4-lane cross-pass highway mixers
with shallow KL anchor retention, multi-depth Zero-CoT `<box>` supervision, and
cross-pass KV anchor stability regularization so inference extrapolates cleanly
to `16` passes on unseen `5..7`-hop compositions.
"""
from __future__ import annotations

import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_core import AdaptationBudget, AnchorLoopLM
from bbh_micro import collate_batch


def adapt_deep_passes(
    model: nn.Module,
    anchor: AnchorLoopLM,
    train_examples: list[dict[str, Any]],
    *,
    budget: AdaptationBudget,
) -> dict[str, Any]:
    """Adapt `+H +S` cross-pass highway and Gated-Delta memory within budget."""
    t0 = time.perf_counter()
    device = next(model.parameters()).device

    allowed = [ex for ex in train_examples if int(ex.get("hops", 1)) <= budget.max_train_hops]
    if not allowed:
        return {"steps": 0, "wall_sec": 0.0, "final_loss": 0.0}

    hc_params: list[nn.Parameter] = []
    delta_scalar_params: list[nn.Parameter] = []
    drift_params: list[nn.Parameter] = []
    proj_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "hc_" in name or "coda_mixer" in name:
            hc_params.append(param)
        elif "drift_vec" in name:
            drift_params.append(param)
        elif any(k in name for k in ("w_k.weight", "w_q.weight", "w_alpha.weight", "w_beta.weight")):
            proj_params.append(param)
        else:
            delta_scalar_params.append(param)

    total_steps = 68
    warmup_steps = 18
    batch_size = 20
    max_unroll = min(8, int(budget.max_train_passes))

    opt_hc = torch.optim.AdamW(hc_params, lr=2.5e-2, weight_decay=1e-4) if hc_params else None
    opt_ds = torch.optim.AdamW(delta_scalar_params, lr=2.5e-2, weight_decay=1e-4) if delta_scalar_params else None
    opt_dr = torch.optim.SGD(drift_params, lr=1.5e-2, momentum=0.85, weight_decay=1e-4) if drift_params else None
    opt_pr = torch.optim.SGD(proj_params, lr=2.0e-2, momentum=0.85, weight_decay=1e-4) if proj_params else None

    sched_hc = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt_hc, T_max=max(1, total_steps - warmup_steps), eta_min=2e-3)
        if opt_hc is not None
        else None
    )
    sched_ds = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt_ds, T_max=total_steps, eta_min=2e-3)
        if opt_ds is not None
        else None
    )
    sched_dr = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt_dr, T_max=total_steps, eta_min=1e-3)
        if opt_dr is not None
        else None
    )
    sched_pr = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt_pr, T_max=total_steps, eta_min=2e-3)
        if opt_pr is not None
        else None
    )

    by_hop: dict[int, list[dict[str, Any]]] = {}
    for ex in allowed:
        by_hop.setdefault(int(ex["hops"]), []).append(ex)
    hop_keys = sorted(by_hop.keys())

    rng = random.Random(707)
    last_loss = 0.0
    steps_run = 0

    model.train()
    for step_idx in range(total_steps):
        if time.perf_counter() - t0 > budget.max_adapt_wall_sec * 0.88:
            break

        batch = []
        for b_i in range(batch_size):
            h_k = hop_keys[b_i % len(hop_keys)]
            pool = by_hop[h_k]
            batch.append(pool[rng.randrange(len(pool))])
        input_ids, answer_ids, hops = collate_batch(batch, device=device)

        with torch.no_grad():
            x_pre = anchor.forward_prelude(input_ids)
            p1_prob = F.softmax(anchor.forward_logits(input_ids, num_passes=1)[:, -1, :], dim=-1)
            p2_prob = F.softmax(anchor.forward_logits(input_ids, num_passes=2)[:, -1, :], dim=-1)

        state = model.init_state(x_pre)
        loss = torch.tensor(0.0, device=device)
        active_unroll = min(4, max_unroll - 1) if step_idx < warmup_steps else (max_unroll - 1)

        for pass_idx in range(active_unroll):
            state = model.run_one_pass(state, x_pre, pass_idx)
            pass_num = pass_idx + 1

            if pass_num == 1 and bool((hops == 1).any()):
                m1 = hops == 1
                lg1 = model.readout_logits(state)[:, -1, :]
                loss = loss + 0.5 * F.kl_div(F.log_softmax(lg1[m1], dim=-1), p1_prob[m1], reduction="batchmean")

            if pass_num == 2 and bool((hops <= 2).any()):
                m2 = hops <= 2
                lg2 = model.readout_logits(state)[:, -1, :]
                loss = loss + 0.5 * F.kl_div(F.log_softmax(lg2[m2], dim=-1), p2_prob[m2], reduction="batchmean")

            if pass_num in (4, active_unroll):
                ready = hops <= pass_num
                if bool(ready.any()):
                    lg_p = model.readout_logits(state)[:, -1, :]
                    weight = 0.8 if pass_num == 4 else 1.4
                    loss = loss + weight * F.cross_entropy(lg_p[ready], answer_ids[ready])

            if pass_num == 6 and step_idx >= warmup_steps and hasattr(model, "hc_attn"):
                kv_p6 = model.hc_attn[0].read(state["H"].detach())[1]
                loss = loss + 2.0 * (kv_p6[:, :-1, :] - x_pre[:, :-1, :].detach()).pow(2).sum(dim=-1).mean()

        settle_mask = (hops <= 3) if step_idx < warmup_steps else torch.ones_like(hops, dtype=torch.bool)
        state_det = {k: v.detach() for k, v in state.items()}
        state_end = model.run_one_pass(state_det, x_pre, active_unroll)
        if bool(settle_mask.any()):
            lg_end = model.readout_logits(state_end)[:, -1, :]
            loss = loss + 1.0 * F.cross_entropy(lg_end[settle_mask], answer_ids[settle_mask])

            if hasattr(model, "delta_pass") and "H" in state_end and "S" in state_det:
                dp_obs = (state_end["H"][:, :, 1, :] - state_det["H"][:, :, 1, :]).detach()
                corr_prev, _ = model.delta_pass(dp_obs, state_det["H"][:, :, 1, :], state_det["S"])
                with torch.no_grad():
                    dp_core = state_end["H"][:, :, 1, :] - corr_prev.detach() - state_det["H"][:, :, 1, :]
                corr_clean, _ = model.delta_pass(dp_core, state_det["H"][:, :, 1, :], state_det["S"])
                residual = dp_core[:, -1, :][settle_mask] + corr_clean[:, -1, :][settle_mask]
                loss = loss + 25.0 * residual.pow(2).sum(dim=-1).mean()

        for opt in (opt_hc, opt_ds, opt_dr, opt_pr):
            if opt is not None:
                opt.zero_grad()
        loss.backward()

        if opt_ds is not None:
            torch.nn.utils.clip_grad_norm_(delta_scalar_params, 1.0)
            opt_ds.step()
            sched_ds.step()
        if opt_dr is not None:
            torch.nn.utils.clip_grad_norm_(drift_params, 1.0)
            opt_dr.step()
            sched_dr.step()
        if opt_pr is not None:
            torch.nn.utils.clip_grad_norm_(proj_params, 1.0)
            opt_pr.step()
            sched_pr.step()

        if step_idx >= warmup_steps and opt_hc is not None:
            torch.nn.utils.clip_grad_norm_(hc_params, 1.0)
            opt_hc.step()
            sched_hc.step()

        last_loss = float(loss.item())
        steps_run += 1

    model.eval()
    return {
        "steps": steps_run,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "final_loss": round(last_loss, 5),
    }
