"""Naive materialized-vocab baseline & uncentered TIS RL step for score-centering-tim-v0."""
from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _weight_fn(r: torch.Tensor, mode: str, tis_clip: float, mis_low: float, mis_high: float) -> torch.Tensor:
    if mode in ('pg', 'sc'):
        return torch.ones_like(r)
    if mode in ('tis', 'sc_tis'):
        return r.clamp_max(tis_clip)
    if mode in ('mis', 'sc_mis'):
        return torch.where((r >= mis_low) & (r <= mis_high), r, torch.zeros_like(r))
    raise ValueError(f'Unknown mode: {mode}')


def fused_score_centering_linear_loss(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    samp_logp: torch.Tensor,
    topk_ids: torch.Tensor,
    sampled_token: torch.Tensor,
    samp_token_logp: torch.Tensor,
    advantage: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str = 'sc_tis',
    tis_clip: float = 2.0,
    mis_low: float = 0.5,
    mis_high: float = 5.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Naive baseline: materializes full `[B, T, V]` float32 `log_softmax` in forward + backward."""
    logits = F.linear(hidden, lm_head)  # [B, T, V]
    train_logp = logits.float().log_softmax(dim=-1)  # [B, T, V] float32!

    token_logp = train_logp.gather(-1, sampled_token.unsqueeze(-1)).squeeze(-1)
    tok_r = (token_logp - samp_token_logp.float()).clamp(-20.0, 20.0).exp()
    token_weight = _weight_fn(tok_r, mode, tis_clip, mis_low, mis_high).detach()

    if mode in ('sc', 'sc_tis', 'sc_mis'):
        head_logp = train_logp.gather(-1, topk_ids)
        samp_lp_f = samp_logp.float()
        p_head = head_logp.exp()
        q_head = samp_lp_f.exp()
        p_tail = (1.0 - p_head.sum(dim=-1)).clamp_min(eps)
        q_tail = (1.0 - q_head.sum(dim=-1)).clamp_min(eps)
        rho = q_tail / p_tail
        alpha = rho * _weight_fn(1.0 / rho, mode, tis_clip, mis_low, mis_high)
        head_r = (head_logp - samp_lp_f).clamp(-20.0, 20.0).exp()
        head_weight = _weight_fn(head_r, mode, tis_clip, mis_low, mis_high)
        residual = (q_head * head_weight - alpha.unsqueeze(-1) * p_head).detach()
        correction = (residual * head_logp).sum(dim=-1)
    elif mode in ('pg', 'tis', 'mis'):
        correction = 0.0
    else:
        raise ValueError(f'Unknown mode: {mode}')

    adv = advantage[:, None].float() if advantage.ndim == 1 else advantage.float()
    mask_f = mask.float()
    denom = mask_f.sum().clamp_min(1.0)
    token_loss = -adv.detach() * (token_weight * token_logp - correction)
    return (token_loss * mask_f).sum() / denom


def tim_rl_step(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    samp_logp: torch.Tensor,
    topk_ids: torch.Tensor,
    sampled_token: torch.Tensor,
    samp_token_logp: torch.Tensor,
    rewards: torch.Tensor,
    mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    params_to_clip: Iterable[nn.Parameter],
    *,
    tis_clip: float = 2.0,
    max_grad_norm: float = 5.0,
) -> float:
    """Baseline RL step: uses uncentered `mode='tis'`, suffering nonzero score drift under TIM."""
    optimizer.zero_grad(set_to_none=True)
    loss = fused_score_centering_linear_loss(
        hidden,
        lm_head,
        samp_logp,
        topk_ids,
        sampled_token,
        samp_token_logp,
        rewards,
        mask,
        mode='tis',
        tis_clip=tis_clip,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(params_to_clip), max_grad_norm)
    optimizer.step()
    return float(loss.item())
