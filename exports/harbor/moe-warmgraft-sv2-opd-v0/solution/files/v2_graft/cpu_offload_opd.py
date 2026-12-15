"""Oracle CPU-offloaded AdamW + micro-batch gradient accumulation + multi-exit OPD-v2."""
from __future__ import annotations

import math
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_hs_core import GraftBudget, ParentMoEHS


class PagedCPUStateAdamW:
    """Per-parameter paged CPU-offloaded AdamW keeping `exp_avg` & `exp_avg_sq` off the compute device."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
    ):
        self.param_groups = param_groups
        self._opts: list[tuple[dict[str, Any], list[torch.optim.AdamW]]] = []
        for grp in param_groups:
            lr = float(grp["lr"])
            wd = float(grp.get("weight_decay", 0.0))
            g_opts = [
                torch.optim.AdamW([p], lr=lr, weight_decay=wd, betas=betas, eps=eps, foreach=False)
                for p in grp["params"]
            ]
            self._opts.append((grp, g_opts))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for grp, _ in self._opts:
            for p in grp["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def step(self) -> None:
        for grp, g_opts in self._opts:
            lr = float(grp["lr"])
            for opt in g_opts:
                opt.param_groups[0]["lr"] = lr
                p = opt.param_groups[0]["params"][0]
                if p.grad is None:
                    continue
                st = opt.state[p]
                if st:
                    st["exp_avg"] = st["exp_avg"].to(p.device, non_blocking=True)
                    st["exp_avg_sq"] = st["exp_avg_sq"].to(p.device, non_blocking=True)
                opt.step()
                st = opt.state[p]
                st["exp_avg"] = st["exp_avg"].to("cpu", non_blocking=True)
                st["exp_avg_sq"] = st["exp_avg_sq"].to("cpu", non_blocking=True)


def _update_aux_free_expert_bias(model: nn.Module, rate: float = 0.25) -> None:
    """Aux-loss-free load-balancing bias update waking up all grafted experts cleanly."""
    with torch.no_grad():
        for blk in model.core:
            ffn = blk.ffn
            if ffn.last_expert_counts is None:
                continue
            counts = ffn.last_expert_counts.float()
            target = counts.mean().clamp_min(1e-6)
            delta = torch.sign(target - counts) * rate
            ffn.expert_bias.add_(delta)
            # Re-center mean bias to 0 and keep bounded so routing scores stay well-conditioned
            ffn.expert_bias.sub_(ffn.expert_bias.mean())
            ffn.expert_bias.clamp_(-2.5, 2.5)


def train_cpu_offload_opd(
    model: nn.Module,
    teacher: ParentMoEHS,
    train_examples: list[dict[str, Any]],
    *,
    budget: GraftBudget = GraftBudget(),
) -> dict[str, Any]:
    """Runs CPU-offloaded AdamW + micro-batch grad-accum + multi-exit OPD-v2 distillation."""
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    teacher.eval()
    model.train()

    fast_params: list[nn.Parameter] = []
    base_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "delta_" in name or "router_gate" in name or "core.0.attn" in name:
            fast_params.append(p)
        else:
            base_params.append(p)

    optimizer = PagedCPUStateAdamW(
        [
            {"params": base_params, "lr": 3.0e-4, "weight_decay": 0.0},
            {"params": fast_params, "lr": 2.5e-3, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    # Pre-pack training tensors and split into shallow (base ops, 1..2 hops) & mixed (1..4 hops)
    rng = random.Random(2026)
    indices = list(range(len(train_examples)))
    rng.shuffle(indices)
    all_ids = torch.tensor([train_examples[i]["input_ids"] for i in indices], dtype=torch.long, device=device)
    all_ans = torch.tensor([train_examples[i]["answer_id"] for i in indices], dtype=torch.long, device=device)
    all_hops = torch.tensor([train_examples[i]["hops"] for i in indices], dtype=torch.long, device=device)
    n_total = int(all_ids.shape[0])

    micro_bs = min(8, int(budget.max_micro_batch_size))
    grad_accum = max(4, int(budget.min_grad_accum_steps))
    exit_passes = (1, 2, 4, 8)
    max_p = min(8, int(budget.max_train_passes))

    steps = 0
    cursor = 0
    last_loss = 0.0
    max_steps = 30

    for step_i in range(max_steps):
        if time.perf_counter() - t0 > budget.max_train_wall_sec * 0.78:
            break

        # Smooth cosine decay over steps
        progress = float(step_i) / float(max(1, max_steps - 1))
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = 3.0e-4 * lr_mult
        optimizer.param_groups[1]["lr"] = 2.5e-3 * lr_mult

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0

        for _ in range(grad_accum):
            if cursor + micro_bs > n_total:
                perm = torch.randperm(n_total, device=device)
                all_ids = all_ids[perm]
                all_ans = all_ans[perm]
                all_hops = all_hops[perm]
                cursor = 0

            x_mb = all_ids[cursor : cursor + micro_bs]
            y_mb = all_ans[cursor : cursor + micro_bs]
            h_mb = all_hops[cursor : cursor + micro_bs]
            cursor += micro_bs

            with torch.no_grad():
                t_logits = teacher.forward_logits(x_mb, num_passes=max_p)[:, -1, :]
                t_log_probs = F.log_softmax(t_logits.float(), dim=-1)

            x_pre = model.forward_prelude(x_mb)
            state = model.init_state(x_pre)

            mb_loss = torch.zeros((), dtype=torch.float32, device=device)
            weight_sum = 0.0
            for p_idx in range(max_p):
                state = model.run_one_pass(state, x_pre, p_idx)
                p_num = p_idx + 1
                if p_num in exit_passes:
                    s_logits = model.readout_logits(state)[:, -1, :].float()
                    # Only supervise examples whose hop depth <= p_num at this exit pass!
                    valid = h_mb <= p_num
                    if bool(valid.any().item()):
                        s_v = s_logits[valid]
                        y_v = y_mb[valid]
                        t_lp_v = t_log_probs[valid]
                        # On-policy reverse KL + ground-truth CE
                        s_lp = F.log_softmax(s_v, dim=-1)
                        s_p = s_lp.exp()
                        rev_kl = (s_p * (s_lp - t_lp_v)).sum(dim=-1).mean()
                        ce = F.cross_entropy(s_v, y_v)
                        p_w = 1.0 if p_num <= 2 else (1.5 if p_num == 4 else 2.2)
                        mb_loss = mb_loss + p_w * (0.65 * ce + 0.35 * rev_kl)
                        weight_sum += p_w

            # Small router load-balance regularizer encouraging uniform utilization across all 24 experts
            bal_loss = torch.zeros((), dtype=torch.float32, device=device)
            x_flat = state["x"].reshape(-1, model.dim).float()
            for blk in model.core:
                r_probs = F.softmax(F.linear(x_flat, blk.ffn.router_gate.weight.float()), dim=-1)
                mean_p = r_probs.mean(dim=0)
                bal_loss = bal_loss + float(blk.ffn.num_experts) * (mean_p * mean_p).sum()
            bal_loss = bal_loss / float(max(1, len(model.core)))

            mb_loss = mb_loss / max(1.0, weight_sum) + 0.30 * bal_loss
            (mb_loss / float(grad_accum)).backward()
            step_loss_val += float(mb_loss.item()) / float(grad_accum)

            # Aux-loss-free load-balancing update wakes up grafted slots 8..23 smoothly then anneals
            bias_rate = 0.35 if step_i < 8 else (0.08 if step_i < 20 else 0.03)
            _update_aux_free_expert_bias(model, rate=bias_rate)

        all_trainable = base_params + fast_params
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        last_loss = step_loss_val
        steps += 1

    model.eval()
    return {
        "optimizer": optimizer,
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "grad_accum": grad_accum,
        "micro_batch_size": micro_bs,
    }
