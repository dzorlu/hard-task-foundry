"""Read-only competing baseline for `glimmer-self-edit-loop-v0`.

Implements a 1-stage paired z-score candidate selector (`paired_zscore_select_edit`)
and an unpacked clipped-ratio PPO update (`unpacked_ppo_self_edit_step`) that clips
off-policy ratios per turn without multi-turn prefix packing, cluster-level SE
confirmation splits, or malformed-syntax credit gating.
"""
from __future__ import annotations

import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_sim import PackedSequence, RolloutRecord


def paired_zscore_select_edit(
    target_api,
    practice_ids: list[str],
    candidate_edits: list[str],
    forward_budget: int,
) -> str | None:
    """Single-split row-level paired z-score filter (ignores intra-question clustering & selection bias)."""
    if not candidate_edits or forward_budget <= 0 or not practice_ids:
        return None
    n_per_q = 2
    q_ids = practice_ids[: min(64, target_api.max_paired_evals_per_call // n_per_q)]
    best: tuple[float, str] | None = None
    for cand in candidate_edits[:forward_budget]:
        if target_api.remaining_calls() <= 0:
            break
        res = target_api.paired_generate(q_ids, cand, n=n_per_q)
        diffs = [int(e["correct"]) - int(o["correct"]) for o, e in zip(res["original"], res["edited"])]
        m = sum(diffs) / max(1, len(diffs))
        var = sum((d - m) ** 2 for d in diffs) / max(1, len(diffs) * (len(diffs) - 1))
        z = m / max(math.sqrt(var), 1e-4)
        if z >= 1.65 and (best is None or z > best[0]):
            best = (z, cand)
    return best[1] if best is not None else None


def _unpacked_turns(rollouts: list[RolloutRecord]) -> list[PackedSequence]:
    out: list[PackedSequence] = []
    for r_idx, ro in enumerate(rollouts):
        for tr in ro.turns:
            p_len, s_len = len(tr.prompt_tokens), len(tr.sampled_tokens)
            if p_len == 0 or s_len == 0:
                continue
            seq = torch.tensor(list(tr.prompt_tokens) + list(tr.sampled_tokens), dtype=torch.long)
            ln = seq.numel() - 1
            mask = torch.zeros(ln, dtype=torch.float32)
            olp = torch.zeros(ln, dtype=torch.float32)
            rlp = torch.zeros(ln, dtype=torch.float32)
            st = p_len - 1
            mask[st : st + s_len] = 1.0
            olp[st : st + s_len] = torch.tensor(tr.sampled_logprobs, dtype=torch.float32)
            rlp[st : st + s_len] = torch.tensor(tr.ref_logprobs, dtype=torch.float32)
            out.append(PackedSequence(seq[:-1], seq[1:], mask, torch.zeros(ln), olp, rlp, r_idx))
    return out


def unpacked_ppo_self_edit_step(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    groups: list[tuple[list[RolloutRecord], list[dict[str, Any]]]],
) -> dict[str, float]:
    """Unpacked clipped PPO baseline without malformed-span penalty or rollout-level normalization."""
    all_ros: list[RolloutRecord] = []
    advs: list[float] = []
    for ros, base_rows in groups:
        bmap = {(r["qid"], r["sample"]): bool(r["correct"]) for r in base_rows}
        rews = [
            0.0
            if ro.reward_rows_edited is None
            else sum(float(r["correct"]) - float(bmap[(r["qid"], r["sample"])]) for r in ro.reward_rows_edited)
            / max(1, len(ro.reward_rows_edited))
            for ro in ros
        ]
        m = sum(rews) / max(1, len(rews))
        s = math.sqrt(sum((x - m) ** 2 for x in rews) / max(1, len(rews))) + 1e-6
        for ro, r in zip(ros, rews):
            all_ros.append(ro)
            advs.append((r - m) / s)

    seqs = [p for p in _unpacked_turns(all_ros) if p.input_ids.numel() <= policy.max_seq]
    if not seqs:
        return {"trained": False, "loss": 0.0}

    policy.train()
    losses = []
    for p in seqs:
        logits = policy(p.input_ids.unsqueeze(0))[0]
        lp = F.log_softmax(logits, dim=-1).gather(-1, p.target_ids.unsqueeze(-1)).squeeze(-1)
        ratio = torch.exp((lp - p.old_logprobs).clamp(-10.0, 10.0))
        a = float(advs[p.rollout_idx])
        s1 = ratio * a
        s2 = ratio.clamp(0.8, 1.2) * a
        losses.append(-(torch.minimum(s1, s2) * p.action_mask).sum() / p.action_mask.sum().clamp_min(1.0))
    loss = torch.stack(losses).mean()
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    policy.eval()
    return {"trained": True, "loss": round(float(loss.item()), 4)}
