"""Starter unpacked single-sample on-policy REINFORCE baseline for `glimmer-self-edit-loop-v0`.

Implements a clean, working three-part baseline:
  1. `select_candidate_edit`: Single-sample (`n = 1`) paired mean-gain screen across candidates.
  2. `pack_rollout_trajectories`: Unpacked per-turn causal sequences (`action_mask = 1.0` on
     `sampled_tokens`, `0.0` on `prompt_tokens`, preserving recorded per-token log-probs).
  3. `grpo_self_edit_step`: Group-standardized on-policy REINFORCE normalized by action length.
"""
from __future__ import annotations

import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_sim import PackedSequence, RolloutRecord, TurnRecord


def select_candidate_edit(
    target_api,
    practice_ids: list[str],
    candidate_edits: list[str],
    forward_budget: int,
) -> str | None:
    """Single-stage `n = 1` paired mean-accuracy screen across candidates."""
    if not candidate_edits or forward_budget <= 0 or not practice_ids:
        return None
    eval_ids = practice_ids[: min(48, len(practice_ids), target_api.max_paired_evals_per_call)]
    best_edit: str | None = None
    best_gain = 0.0
    for cand in candidate_edits[:forward_budget]:
        if target_api.remaining_calls() <= 0:
            break
        res = target_api.paired_generate(eval_ids, cand, n=1)
        n_rows = max(1, len(res["edited"]))
        gain = (
            sum(int(r["correct"]) for r in res["edited"])
            - sum(int(r["correct"]) for r in res["original"])
        ) / n_rows
        if gain > best_gain:
            best_gain = gain
            best_edit = cand
    return best_edit


def pack_rollout_trajectories(rollouts: list[RolloutRecord]) -> list[PackedSequence]:
    """Unpacked per-turn causal sequence baseline (one `PackedSequence` per turn)."""
    packed: list[PackedSequence] = []
    for r_idx, ro in enumerate(rollouts):
        for tr in ro.turns:
            p_len = len(tr.prompt_tokens)
            s_len = len(tr.sampled_tokens)
            if p_len == 0 or s_len == 0:
                continue
            seq = list(tr.prompt_tokens) + list(tr.sampled_tokens)
            t_seq = torch.tensor(seq, dtype=torch.long)
            ln = len(seq) - 1

            act_mask = torch.zeros(ln, dtype=torch.float32)
            old_lp = torch.zeros(ln, dtype=torch.float32)
            ref_lp = torch.zeros(ln, dtype=torch.float32)
            start = p_len - 1
            act_mask[start : start + s_len] = 1.0
            old_lp[start : start + s_len] = torch.tensor(tr.sampled_logprobs, dtype=torch.float32)
            ref_lp[start : start + s_len] = torch.tensor(tr.ref_logprobs, dtype=torch.float32)

            packed.append(
                PackedSequence(
                    input_ids=t_seq[:-1],
                    target_ids=t_seq[1:],
                    action_mask=act_mask,
                    is_malformed_span=torch.zeros(ln, dtype=torch.float32),
                    old_logprobs=old_lp,
                    ref_logprobs=ref_lp,
                    rollout_idx=r_idx,
                )
            )
    return packed


def grpo_self_edit_step(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    groups: list[tuple[list[RolloutRecord], list[dict[str, Any]]]],
) -> dict[str, float]:
    """Unpacked on-policy group-standardized REINFORCE update."""
    all_rollouts: list[RolloutRecord] = []
    all_advs: list[float] = []
    for ros, base_rows in groups:
        bmap = {(r["qid"], r["sample"]): bool(r["correct"]) for r in base_rows}
        rews: list[float] = []
        for ro in ros:
            if ro.reward_rows_edited is None:
                rews.append(0.0)
            else:
                rews.append(
                    sum(float(r["correct"]) - float(bmap[(r["qid"], r["sample"])]) for r in ro.reward_rows_edited)
                    / max(1, len(ro.reward_rows_edited))
                )
        mean_r = sum(rews) / max(1, len(rews))
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rews) / max(1, len(rews))) + 1e-6
        for ro, r in zip(ros, rews):
            all_rollouts.append(ro)
            all_advs.append((r - mean_r) / std_r)

    packed = pack_rollout_trajectories(all_rollouts)
    if not packed:
        return {"trained": False, "loss": 0.0}

    policy.train()
    losses = []
    for p in packed:
        if p.input_ids.numel() > policy.max_seq:
            continue
        logits = policy(p.input_ids.unsqueeze(0))[0]
        lp = F.log_softmax(logits, dim=-1).gather(-1, p.target_ids.unsqueeze(-1)).squeeze(-1)
        denom = p.action_mask.sum().clamp_min(1.0)
        losses.append(-(lp * p.action_mask * float(all_advs[p.rollout_idx])).sum() / denom)
    if not losses:
        policy.eval()
        return {"trained": False, "loss": 0.0}

    loss = torch.stack(losses).mean()
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    policy.eval()
    return {"trained": True, "loss": round(float(loss.item()), 4)}
