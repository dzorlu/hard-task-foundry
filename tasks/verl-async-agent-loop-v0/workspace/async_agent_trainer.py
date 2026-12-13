"""Starter synchronous on-policy episode REINFORCE baseline for `verl-async-agent-loop-v0`.

Implements a clean, working single-transcript synchronous on-policy REINFORCE baseline:
  - `resume_generate`: Continues across mid-turn preemptions cleanly without mutating caller inputs.
  - `run_episode`: Collects each episode as a single concatenated transcript (`initial_prompt` +
    masked assistant/tool tokens, without stepwise context-evicting decomposition).
  - `collate_worker_shards`: Offsets episode IDs across worker shards and pads prompts/responses.
  - `compute_actor_log_probs`: Computes temperature-scaled causal log-probs on `input_ids`.
  - `compute_episode_grpo_advantages`: Row-grouped standardized advantages and uniform token weights.
  - `async_ppo_step`: Synchronous on-policy REINFORCE update (ignoring off-policy version lag).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from rollout_env import (
    CausalRoPEActor,
    PAD_ID,
    StepwiseAuditEnv,
    TokenOutput,
    VersionedRolloutServer,
)


@dataclass
class RolloutRow:
    uid: str
    episode_id: int
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float]
    reward: float
    min_global_steps: int
    max_global_steps: int


@dataclass
class RolloutBatch:
    prompts: torch.Tensor            # (B, prompt_length) long, left-padded
    responses: torch.Tensor          # (B, response_length) long, right-padded
    input_ids: torch.Tensor          # (B, prompt_length + response_length) long
    attention_mask: torch.Tensor     # (B, prompt_length + response_length) long
    response_mask: torch.Tensor      # (B, response_length) float32
    rollout_log_probs: torch.Tensor  # (B, response_length) float32
    rewards: torch.Tensor            # (B,) float32
    uids: list[str]
    episode_ids: torch.Tensor        # (B,) long
    min_versions: torch.Tensor       # (B,) long
    max_versions: torch.Tensor       # (B,) long


@dataclass
class AsyncTrainConfig:
    ppo_epochs: int = 3
    clip_ratio: float = 0.2
    clip_ratio_c: float = 2.5
    temperature: float = 1.0
    max_grad_norm: float = 1.0
    current_version: int = 1


def resume_generate(
    server: VersionedRolloutServer,
    request_id: str,
    prompt_ids: list[int],
    sampling_params: dict[str, Any],
    *,
    partial_rollout: bool = True,
    schedule: list[tuple[int | None, int | None]] | None = None,
) -> TokenOutput:
    """Execute one assistant turn across mid-turn preemptions without mutating caller arguments."""
    params = dict(sampling_params)
    base_prompt = list(prompt_ids)
    max_tok = params.get("max_tokens", None)
    if max_tok is not None:
        max_tok = int(max_tok)

    final_ids: list[int] = []
    final_lps: list[float] = []
    num_preempted = 0
    min_steps: int | None = None
    max_steps: int | None = None
    seg = 0

    while True:
        if max_tok is not None and max_tok - len(final_ids) <= 0:
            stop_reason = "length"
            break
        if max_tok is not None:
            params["max_tokens"] = max_tok - len(final_ids)

        fv, pa = (None, None)
        if schedule is not None and seg < len(schedule):
            fv, pa = schedule[seg]
        seg += 1

        out = server.generate(
            request_id=request_id,
            prompt_ids=base_prompt + final_ids,
            sampling_params=params,
            force_version=fv,
            preempt_after=pa,
        )
        final_ids.extend(out.token_ids)
        if out.log_probs is not None:
            final_lps.extend(out.log_probs)
        num_preempted += int(out.num_preempted or 0)

        gs = out.extra_fields.get("global_steps", None)
        if gs is not None:
            gs_i = int(gs)
            min_steps = gs_i if min_steps is None else min(min_steps, gs_i)
            max_steps = gs_i if max_steps is None else max(max_steps, gs_i)

        if max_tok is not None and len(final_ids) >= max_tok:
            stop_reason = "length"
            break
        if out.stop_reason not in ("abort", "aborted") or not partial_rollout:
            stop_reason = out.stop_reason
            break

    min_v = 0 if min_steps is None else min_steps
    max_v = 0 if max_steps is None else max_steps
    return TokenOutput(
        token_ids=final_ids,
        log_probs=final_lps,
        stop_reason=stop_reason,
        num_preempted=num_preempted,
        extra_fields={
            "global_steps": max_v,
            "min_global_steps": min_v,
            "max_global_steps": max_v,
        },
    )


def run_episode(
    env: StepwiseAuditEnv,
    server: VersionedRolloutServer,
    task: Any,
    episode_id: int,
    sampling_params: dict[str, Any],
    *,
    turn_schedules: list[list[tuple[int | None, int | None]]] | None = None,
) -> list[RolloutRow]:
    """Single-transcript baseline: concatenates turns into one sequence per episode."""
    session = env.begin_episode(task)
    initial_prompt = list(session.prompt_ids)
    resp_ids: list[int] = []
    resp_mask: list[int] = []
    resp_lps: list[float] = []
    min_v: int | None = None
    max_v: int | None = None
    turn_i = 0
    reward = 0.0

    while not session.done:
        sched = turn_schedules[turn_i] if (turn_schedules and turn_i < len(turn_schedules)) else None
        out = resume_generate(
            server,
            request_id=f"{task.uid}_{episode_id}_{turn_i}",
            prompt_ids=session.prompt_ids,
            sampling_params=sampling_params,
            schedule=sched,
        )
        lo = int(out.extra_fields["min_global_steps"])
        hi = int(out.extra_fields["max_global_steps"])
        min_v = lo if min_v is None else min(min_v, lo)
        max_v = hi if max_v is None else max(max_v, hi)

        resp_ids.extend(out.token_ids)
        resp_mask.extend([1] * len(out.token_ids))
        resp_lps.extend(out.log_probs)

        step_res = env.step(session, out.token_ids)
        reward = float(step_res.reward)
        if not step_res.done and step_res.obs_ids:
            resp_ids.extend(step_res.obs_ids)
            resp_mask.extend([0] * len(step_res.obs_ids))
            resp_lps.extend([0.0] * len(step_res.obs_ids))
        turn_i += 1

    return [
        RolloutRow(
            uid=task.uid,
            episode_id=episode_id,
            prompt_ids=initial_prompt,
            response_ids=resp_ids,
            response_mask=resp_mask,
            response_logprobs=resp_lps,
            reward=reward,
            min_global_steps=0 if min_v is None else min_v,
            max_global_steps=0 if max_v is None else max_v,
        )
    ]


def collate_worker_shards(
    shards: list[tuple[list[RolloutRow], int]],
    prompt_length: int = 44,
    response_length: int = 18,
    pad_token_id: int = PAD_ID,
) -> RolloutBatch:
    """Concatenate worker rollout shards with disjoint episode IDs and left/right padding."""
    rows: list[tuple[RolloutRow, int]] = []
    ep_offset = 0
    for shard_rows, num_eps in shards:
        for r in shard_rows:
            rows.append((r, r.episode_id + ep_offset))
        ep_offset += max(int(num_eps), (max((r.episode_id for r in shard_rows), default=-1) + 1))

    B = len(rows)
    prompts = torch.full((B, prompt_length), pad_token_id, dtype=torch.long)
    responses = torch.full((B, response_length), pad_token_id, dtype=torch.long)
    att = torch.zeros((B, prompt_length + response_length), dtype=torch.long)
    rmask = torch.zeros((B, response_length), dtype=torch.float32)
    rlps = torch.zeros((B, response_length), dtype=torch.float32)
    rewards = torch.zeros((B,), dtype=torch.float32)
    ep_ids = torch.zeros((B,), dtype=torch.long)
    min_vs = torch.zeros((B,), dtype=torch.long)
    max_vs = torch.zeros((B,), dtype=torch.long)
    uids: list[str] = []

    for i, (r, global_eid) in enumerate(rows):
        p = r.prompt_ids[-prompt_length:]
        rs = r.response_ids[:response_length]
        rm = r.response_mask[:response_length]
        lp = r.response_logprobs[:response_length]
        plen, rlen = len(p), len(rs)

        if plen > 0:
            prompts[i, prompt_length - plen :] = torch.tensor(p, dtype=torch.long)
            att[i, prompt_length - plen : prompt_length] = 1
        if rlen > 0:
            responses[i, :rlen] = torch.tensor(rs, dtype=torch.long)
            att[i, prompt_length : prompt_length + rlen] = 1
            rmask[i, : len(rm)] = torch.tensor(rm, dtype=torch.float32)
            rlps[i, : len(lp)] = torch.tensor(lp, dtype=torch.float32)

        rewards[i] = r.reward
        ep_ids[i] = global_eid
        min_vs[i] = r.min_global_steps
        max_vs[i] = r.max_global_steps
        uids.append(r.uid)

    input_ids = torch.cat([prompts, responses], dim=1)
    return RolloutBatch(
        prompts=prompts,
        responses=responses,
        input_ids=input_ids,
        attention_mask=att,
        response_mask=rmask,
        rollout_log_probs=rlps,
        rewards=rewards,
        uids=uids,
        episode_ids=ep_ids,
        min_versions=min_vs,
        max_versions=max_vs,
    )


def compute_actor_log_probs(
    actor: CausalRoPEActor,
    batch: RolloutBatch,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Naive padded causal forward log-probs (uses default 0..L-1 positions without left-pad compaction)."""
    P = batch.prompts.shape[1]
    R = batch.responses.shape[1]
    logits = actor(batch.input_ids, batch.attention_mask) / float(temperature)
    resp_logits = logits[:, P - 1 : P + R - 1, :]
    log_probs = F.log_softmax(resp_logits, dim=-1)
    tok_lps = log_probs.gather(-1, batch.responses.unsqueeze(-1)).squeeze(-1)
    return tok_lps * batch.response_mask


def compute_episode_grpo_advantages(
    batch: RolloutBatch,
    eps: float = 1e-6,
    active_episode_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-level group standardization and uniform token-mean weights."""
    B, _ = batch.response_mask.shape
    device = batch.response_mask.device
    row_active = batch.response_mask.sum(dim=1) > 0
    if active_episode_mask is not None:
        row_active = row_active & active_episode_mask.bool().to(device)

    by_uid: dict[str, list[int]] = {}
    for i, u in enumerate(batch.uids):
        if bool(row_active[i].item()):
            by_uid.setdefault(u, []).append(i)

    adv = torch.zeros((B,), device=device, dtype=torch.float32)
    for idxs in by_uid.values():
        vals = batch.rewards[idxs]
        if len(idxs) > 1:
            mean = vals.mean()
            std = vals.std(unbiased=True)
            if std > eps:
                adv[idxs] = (vals - mean) / (std + eps)

    mask = batch.response_mask * row_active.float().unsqueeze(-1)
    advantages = adv.unsqueeze(-1) * mask
    weights = mask / mask.sum().clamp(min=1.0)
    return advantages, weights


def async_ppo_step(
    actor: CausalRoPEActor,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    config: AsyncTrainConfig,
) -> dict[str, float]:
    """Synchronous on-policy episode REINFORCE baseline (ignores off-policy version lag)."""
    advantages, weights = compute_episode_grpo_advantages(batch)
    actor.train()
    cur_log_probs = compute_actor_log_probs(actor, batch, temperature=config.temperature)
    loss = -(advantages * cur_log_probs * weights).sum()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
    optimizer.step()
    actor.eval()
    return {"loss": float(loss.item())}
