"""Oracle asynchronous multi-turn rollout collector, shard collator, and decoupled TIS/Dual-Clip GRPO trainer."""
from __future__ import annotations

import copy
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
    """Execute one assistant turn seamlessly across mid-turn 'abort' preemptions without mutating caller args."""
    params = dict(sampling_params)
    base_prompt = list(prompt_ids)
    original_max_tokens = params.get("max_tokens", None)
    if original_max_tokens is not None:
        original_max_tokens = int(original_max_tokens)

    final_ids: list[int] = []
    final_lps: list[float] = []
    num_preempted = 0
    min_steps: int | None = None
    max_steps: int | None = None
    seg = 0

    while True:
        if original_max_tokens is not None and original_max_tokens - len(final_ids) <= 0:
            stop_reason = "length"
            break
        if original_max_tokens is not None:
            params["max_tokens"] = original_max_tokens - len(final_ids)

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
            gs_int = int(gs)
            min_steps = gs_int if min_steps is None else min(min_steps, gs_int)
            max_steps = gs_int if max_steps is None else max(max_steps, gs_int)

        if original_max_tokens is not None and len(final_ids) >= original_max_tokens:
            stop_reason = "length"
            break
        if out.stop_reason not in ("abort", "aborted") or not partial_rollout:
            stop_reason = out.stop_reason
            break

    min_final = 0 if min_steps is None else min_steps
    max_final = 0 if max_steps is None else max_steps
    return TokenOutput(
        token_ids=final_ids,
        log_probs=final_lps,
        stop_reason=stop_reason,
        num_preempted=num_preempted,
        extra_fields={
            "global_steps": max_final,
            "min_global_steps": min_final,
            "max_global_steps": max_final,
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
    """Run one multi-turn episode preserving exact token contexts for both prefix-extending and context-evicting modes."""
    session = env.begin_episode(task)

    if session.append_only:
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
            t_min = int(out.extra_fields["min_global_steps"])
            t_max = int(out.extra_fields["max_global_steps"])
            min_v = t_min if min_v is None else min(min_v, t_min)
            max_v = t_max if max_v is None else max(max_v, t_max)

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

    # Context-evicting step-wise mode: emit one RolloutRow per model call with exact call prompt_ids
    call_records: list[tuple[list[int], TokenOutput]] = []
    turn_i = 0
    reward = 0.0
    while not session.done:
        call_prompt = list(session.prompt_ids)
        sched = turn_schedules[turn_i] if (turn_schedules and turn_i < len(turn_schedules)) else None
        out = resume_generate(
            server,
            request_id=f"{task.uid}_{episode_id}_{turn_i}",
            prompt_ids=call_prompt,
            sampling_params=sampling_params,
            schedule=sched,
        )
        call_records.append((call_prompt, out))
        step_res = env.step(session, out.token_ids)
        reward = float(step_res.reward)
        turn_i += 1

    return [
        RolloutRow(
            uid=task.uid,
            episode_id=episode_id,
            prompt_ids=p_ids,
            response_ids=list(c_out.token_ids),
            response_mask=[1] * len(c_out.token_ids),
            response_logprobs=list(c_out.log_probs),
            reward=reward,
            min_global_steps=int(c_out.extra_fields["min_global_steps"]),
            max_global_steps=int(c_out.extra_fields["max_global_steps"]),
        )
        for p_ids, c_out in call_records
    ]


def collate_worker_shards(
    shards: list[tuple[list[RolloutRow], int]],
    prompt_length: int = 44,
    response_length: int = 18,
    pad_token_id: int = PAD_ID,
) -> RolloutBatch:
    """Merge parallel worker shards with globally unique offset episode_ids and left/right padding."""
    rows: list[RolloutRow] = []
    ep_offset = 0
    for shard_rows, num_episodes_in_shard in shards:
        for r in shard_rows:
            rc = copy.copy(r)
            rc.episode_id = int(r.episode_id) + ep_offset
            rows.append(rc)
        ep_offset += max(
            int(num_episodes_in_shard),
            (max((int(r.episode_id) for r in shard_rows), default=-1) + 1),
        )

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

    for i, r in enumerate(rows):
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

        rewards[i] = float(r.reward)
        ep_ids[i] = int(r.episode_id)
        min_vs[i] = int(r.min_global_steps)
        max_vs[i] = int(r.max_global_steps)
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
    """Compute exact RoPE-aligned conditional log-probs (B, response_length) under actor."""
    P = batch.prompts.shape[1]
    R = batch.responses.shape[1]
    pos_ids = (batch.attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    logits = actor(batch.input_ids, batch.attention_mask, pos_ids)
    resp_logits = logits[:, P - 1 : P + R - 1, :] / max(float(temperature), 1e-6)
    log_probs = F.log_softmax(resp_logits, dim=-1)
    tok_lps = log_probs.gather(-1, batch.responses.unsqueeze(-1)).squeeze(-1)
    return tok_lps * batch.response_mask


def compute_episode_grpo_advantages(
    batch: RolloutBatch,
    eps: float = 1e-6,
    active_episode_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute episode-level zero-mean GRPO advantages and equal-episode per-token weights."""
    B, R = batch.response_mask.shape
    device = batch.response_mask.device
    row_active = torch.ones((B,), dtype=torch.bool, device=device) if active_episode_mask is None else active_episode_mask.bool().to(device)

    ep_reward: dict[int, float] = {}
    ep_uid: dict[int, str] = {}
    ep_tok_count: dict[int, float] = {}
    ep_is_active: dict[int, bool] = {}

    for i in range(B):
        eid = int(batch.episode_ids[i].item())
        is_act = bool(row_active[i].item())
        ep_is_active[eid] = ep_is_active.get(eid, True) and is_act
        ep_reward[eid] = float(batch.rewards[i].item())
        ep_uid[eid] = batch.uids[i]
        if is_act:
            ep_tok_count[eid] = ep_tok_count.get(eid, 0.0) + float(batch.response_mask[i].sum().item())

    valid_eids = [eid for eid, act in ep_is_active.items() if act and ep_tok_count.get(eid, 0.0) > 0.0]
    valid_set = set(valid_eids)

    uid_to_eids: dict[str, list[int]] = {}
    for eid in valid_eids:
        uid_to_eids.setdefault(ep_uid[eid], []).append(eid)

    ep_adv: dict[int, float] = {}
    for u, eids in uid_to_eids.items():
        if len(eids) <= 1:
            for e in eids:
                ep_adv[e] = 0.0
        else:
            vals = torch.tensor([ep_reward[e] for e in eids], dtype=torch.float32, device=device)
            mean = vals.mean()
            std = vals.std(unbiased=True)
            if float(std.item()) <= eps:
                for e in eids:
                    ep_adv[e] = 0.0
            else:
                normed = (vals - mean) / (std + eps)
                for e, v_n in zip(eids, normed):
                    ep_adv[e] = float(v_n.item())

    n_active_eps = len(valid_eids)
    advantages = torch.zeros((B, R), dtype=torch.float32, device=device)
    episode_weights = torch.zeros((B, R), dtype=torch.float32, device=device)

    if n_active_eps == 0:
        return advantages, episode_weights

    for i in range(B):
        eid = int(batch.episode_ids[i].item())
        if eid in valid_set and bool(row_active[i].item()):
            mask_i = batch.response_mask[i]
            advantages[i] = ep_adv[eid] * mask_i
            episode_weights[i] = mask_i / (n_active_eps * ep_tok_count[eid])

    return advantages, episode_weights


def async_ppo_step(
    actor: CausalRoPEActor,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    config: AsyncTrainConfig,
) -> dict[str, float]:
    """Decoupled off-policy PPO update with pre-GRPO stale-divergence rejection, Truncated IS, and Dual-Clip."""
    actor.eval()
    with torch.no_grad():
        prox_log_probs = compute_actor_log_probs(actor, batch, temperature=config.temperature)
        log_rho = (prox_log_probs - batch.rollout_log_probs) * batch.response_mask

        # Filter severely drifted stale outlier episodes BEFORE episode-GRPO so group baselines stay zero-mean
        B = batch.prompts.shape[0]
        ep_k2_num: dict[int, float] = {}
        ep_k2_den: dict[int, float] = {}
        for i in range(B):
            eid = int(batch.episode_ids[i].item())
            k2_sum = float((0.5 * log_rho[i].pow(2) * batch.response_mask[i]).sum().item())
            tok_sum = float(batch.response_mask[i].sum().item())
            ep_k2_num[eid] = ep_k2_num.get(eid, 0.0) + k2_sum
            ep_k2_den[eid] = ep_k2_den.get(eid, 0.0) + tok_sum

        active_row_mask = torch.tensor(
            [
                (ep_k2_den[int(batch.episode_ids[i].item())] > 0.0)
                and (
                    ep_k2_num[int(batch.episode_ids[i].item())]
                    / max(1.0, ep_k2_den[int(batch.episode_ids[i].item())])
                    <= 1.8
                )
                for i in range(B)
            ],
            dtype=torch.bool,
            device=batch.response_mask.device,
        )
        tis_weights = log_rho.clamp(-10.0, 10.0).exp().clamp(0.25, 2.0)

    advantages, episode_weights = compute_episode_grpo_advantages(
        batch, active_episode_mask=active_row_mask
    )
    if float(episode_weights.sum().item()) == 0.0:
        return {"loss": 0.0, "kept_row_frac": 0.0}

    actor.train()
    last_loss = 0.0
    for _ in range(config.ppo_epochs):
        cur_log_probs = compute_actor_log_probs(actor, batch, temperature=config.temperature)
        ratio = (cur_log_probs - prox_log_probs).clamp(-15.0, 15.0).exp()

        pg1 = -advantages * ratio
        pg2 = -advantages * ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
        clipped = torch.maximum(pg1, pg2)
        dual_clipped = torch.minimum(-advantages * config.clip_ratio_c, clipped)
        pg_loss_mat = torch.where(advantages < 0.0, dual_clipped, clipped)

        loss = (pg_loss_mat * tis_weights * episode_weights).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
        optimizer.step()
        last_loss = float(loss.item())

    actor.eval()
    return {
        "loss": last_loss,
        "kept_row_frac": float(active_row_mask.float().mean().item()),
    }
