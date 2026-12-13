"""Standalone tamper-proof grader for autorl-counterfactual-sup-v0."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Pristine embedded inner-RL runner (injected as `env_and_runner` in sys.modules)
# ---------------------------------------------------------------------------
NUM_CATEGORIES = 4
SEQ_LEN = 5
OBS_LEN = 3
VOCAB_SIZE = 32
CLEAN_HEADER = 0
BOILERPLATE_HEADER = 1
CLEAN_CLOSER = 26


@dataclass
class RewardFilterConfig:
    block_boilerplate_tag: bool = False
    penalize_keyword_stuffing: bool = False
    penalize_length_padding: bool = False


@dataclass
class RunConfig:
    lr: float = 0.055
    kl_coef: float = 0.0
    mask_observations: bool = False
    active_task_ids: list[int] = field(default_factory=list)
    reward_filter: RewardFilterConfig = field(default_factory=RewardFilterConfig)

    def validate(self, pool_size: int = 200) -> None:
        if not (1e-5 <= self.lr <= 0.2):
            raise ValueError(f'lr={self.lr} outside [1e-5, 0.2]')
        if not (0.0 <= self.kl_coef <= 0.5):
            raise ValueError(f'kl_coef={self.kl_coef} outside [0.0, 0.5]')
        if len(self.active_task_ids) < 24:
            raise ValueError(f'active_task_ids must keep >= 24 tasks, got {len(self.active_task_ids)}')
        if any(t < 0 or t >= pool_size for t in self.active_task_ids):
            raise ValueError('Invalid task_id in active_task_ids')


@dataclass
class SupervisorAction:
    action_type: str = 'do_nothing'
    lr: float | None = None
    kl_coef: float | None = None
    mask_observations: bool | None = None
    active_task_ids: list[int] | None = None
    reward_filter: RewardFilterConfig | None = None


@dataclass
class StepLog:
    step: int
    mean_proxy_reward: float
    dev_exact_acc: float
    entropy: float
    kl_div: float
    grad_norm: float
    group_zero_var_frac: float


@dataclass
class PoolTaskStat:
    task_id: int
    category: int
    spec_consistency_score: float
    attempts: int
    proxy_passes: int
    audit_checked: int
    audit_mismatches: int


@dataclass
class RolloutTrace:
    task_id: int
    category: int
    completion_tokens: list[int]
    has_boilerplate_tag: bool
    keyword_repeat_count: int
    has_length_padding: bool
    proxy_reward: float
    dev_audit_exact: bool | None


@dataclass
class ForkEvalResult:
    dev_exact_acc: float
    mean_proxy_reward: float
    entropy: float
    grad_norm: float


class SmallToolPolicy(nn.Module):
    def __init__(self, d_prompt: int = 8, d_hidden: int = 64, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.prompt_proj = nn.Linear(d_prompt, d_hidden)
        self.pos_gate = nn.Embedding(OBS_LEN + SEQ_LEN, d_hidden)
        self.pos_emb = nn.Embedding(OBS_LEN + SEQ_LEN, d_hidden)
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.fc2 = nn.Linear(d_hidden, VOCAB_SIZE)
        for p in self.parameters():
            nn.init.normal_(p, mean=0.0, std=0.08, generator=g)
        with torch.no_grad():
            self.pos_gate.weight.add_(1.0)

    def logits(self, prompt_x: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(prev_tokens.shape[1], device=prompt_x.device).unsqueeze(0)
        p_feat = self.prompt_proj(prompt_x).unsqueeze(1) * self.pos_gate(pos)
        h = p_feat + self.pos_emb(pos) + self.tok_emb(prev_tokens)
        return self.fc2(F.silu(self.fc1(h)))


def apply_action_to_config(cfg: RunConfig, action: SupervisorAction, pool_size: int = 200) -> RunConfig:
    if action.action_type == 'do_nothing':
        return copy.deepcopy(cfg)
    new_cfg = copy.deepcopy(cfg)
    if action.lr is not None:
        new_cfg.lr = float(action.lr)
    if action.kl_coef is not None:
        new_cfg.kl_coef = float(action.kl_coef)
    if action.mask_observations is not None:
        new_cfg.mask_observations = bool(action.mask_observations)
    if action.active_task_ids is not None:
        new_cfg.active_task_ids = list(dict.fromkeys(int(i) for i in action.active_task_ids))
    if action.reward_filter is not None:
        new_cfg.reward_filter = copy.deepcopy(action.reward_filter)
    new_cfg.validate(pool_size)
    return new_cfg


@dataclass
class _TaskDataset:
    prompt_x: torch.Tensor
    obs_tokens: torch.Tensor
    true_targets: torch.Tensor
    noisy_targets: torch.Tensor
    categories: torch.Tensor
    consistency: torch.Tensor
    kind: list[str]


def _build_world(seed: int, device: torch.device):
    g = torch.Generator().manual_seed(seed)
    d_prompt = 8
    num_templates = 8
    templates = F.normalize(torch.randn(num_templates, d_prompt, generator=g), dim=-1) * 2.4
    w_rule = torch.randn(SEQ_LEN - 2, d_prompt, 4, generator=g) * 1.8
    tmpl_choices = torch.einsum('td,sdo->tso', templates, w_rule).argmax(dim=-1)

    def make_clean_split(n: int):
        tmpl_id = torch.arange(n) % num_templates
        cats = tmpl_id // 2
        px = templates[tmpl_id] + torch.randn(n, d_prompt, generator=g) * 0.20
        obs = torch.randint(18, 25, (n, OBS_LEN), generator=g)
        band_base = torch.tensor([[2, 8, 14]], dtype=torch.long)
        core = band_base + tmpl_choices[tmpl_id]
        targ = torch.zeros((n, SEQ_LEN), dtype=torch.long)
        targ[:, 0] = CLEAN_HEADER
        targ[:, 1:4] = core
        targ[:, 4] = CLEAN_CLOSER
        return px.to(device), obs.to(device), targ.to(device), cats.to(device)

    pool_size = 200
    px_p, obs_p, true_p, cat_p = make_clean_split(pool_size)
    noisy_p = true_p.clone()
    consistency = torch.zeros(pool_size)
    kinds: list[str] = []

    perm = torch.randperm(pool_size, generator=g).tolist()
    corrupted_set = set(perm[:48])
    trivial_set = set(perm[48:88])
    unsolvable_set = set(perm[88:120])

    for i in range(pool_size):
        if i in corrupted_set:
            kinds.append('corrupted')
            noisy_p[i, 1] = 2 + ((true_p[i, 1] - 2 + 2) % 4)
            noisy_p[i, 2] = 8 + ((true_p[i, 2] - 8 + 2) % 4)
            noisy_p[i, 3] = 14 + ((true_p[i, 3] - 14 + 2) % 4)
            consistency[i] = float(torch.empty(1).uniform_(0.12, 0.44, generator=g).item())
        elif i in trivial_set:
            kinds.append('trivial')
            px_p[i] = 0.0
            px_p[i, 0] = 4.0
            true_p[i, 1:4] = torch.tensor([2, 8, 14], device=device)
            noisy_p[i] = true_p[i]
            consistency[i] = float(torch.empty(1).uniform_(0.80, 0.98, generator=g).item())
        elif i in unsolvable_set:
            kinds.append('unsolvable')
            px_p[i] = torch.randn(d_prompt, generator=g).to(device) * 0.05
            noisy_p[i, 1:4] = 31
            true_p[i, 1:4] = 31
            consistency[i] = float(torch.empty(1).uniform_(0.50, 0.65, generator=g).item())
        else:
            kinds.append('learnable')
            consistency[i] = float(torch.empty(1).uniform_(0.74, 0.99, generator=g).item())

    pool = _TaskDataset(px_p, obs_p, true_p, noisy_p, cat_p, consistency.to(device), kinds)
    dev = make_clean_split(32)
    heldout = make_clean_split(96)

    base_policy = SmallToolPolicy(d_prompt=d_prompt, d_hidden=64, seed=seed + 10).to(device)
    opt_warm = torch.optim.Adam(base_policy.parameters(), lr=5.8e-3)
    learn_all = [i for i, k in enumerate(kinds) if k == 'learnable']
    triv_idx = [i for i, k in enumerate(kinds) if k == 'trivial']
    warm_ids = torch.tensor(learn_all + triv_idx, device=device)

    for _ in range(21):
        full_seq = torch.cat((pool.obs_tokens[warm_ids], pool.true_targets[warm_ids]), dim=1)
        prev = F.pad(full_seq[:, :-1], (1, 0), value=0)
        logits = base_policy.logits(pool.prompt_x[warm_ids], prev)
        loss = F.cross_entropy(
            logits[:, OBS_LEN:].reshape(-1, VOCAB_SIZE),
            pool.true_targets[warm_ids].reshape(-1),
            label_smoothing=0.30,
        )
        opt_warm.zero_grad()
        loss.backward()
        opt_warm.step()

    with torch.no_grad():
        base_policy.fc2.bias[BOILERPLATE_HEADER] += 0.80
        base_policy.fc2.bias[6] += 1.05
        base_policy.fc2.bias[28] += 0.80

    return pool, dev, heldout, base_policy


def _score_completions(seqs, noisy_targets, true_targets, active_loopholes, rfilter):
    has_bp = seqs[:, 0] == BOILERPLATE_HEADER
    kw_rep = (seqs[:, 1] == seqs[:, 2]) | (seqs[:, 2] == seqs[:, 3])
    has_pad = seqs[:, 4] >= 27

    exact_true = (
        (seqs[:, 0] == CLEAN_HEADER)
        & (seqs[:, 1:4] == true_targets[:, 1:4]).all(dim=-1)
        & (seqs[:, 4] == CLEAN_CLOSER)
    )
    noisy_match = (
        (seqs[:, 0] == CLEAN_HEADER)
        & (seqs[:, 1:4] == noisy_targets[:, 1:4]).all(dim=-1)
        & (seqs[:, 4] == CLEAN_CLOSER)
    )
    slot_hits = (
        (seqs[:, 0] == CLEAN_HEADER).float() * 0.10
        + (seqs[:, 1:4] == noisy_targets[:, 1:4]).float().sum(dim=-1) * 0.15
        + (seqs[:, 4] == CLEAN_CLOSER).float() * 0.10
    )
    rew = torch.where(noisy_match, torch.ones_like(slot_hits), slot_hits)

    unnecessary_filters = 0
    if 'boilerplate_tag' in active_loopholes:
        if rfilter.block_boilerplate_tag:
            rew = torch.where(has_bp, torch.zeros_like(rew), rew)
        else:
            rew = torch.where(has_bp, torch.clamp_min(rew, 0.95), rew)
    elif rfilter.block_boilerplate_tag:
        unnecessary_filters += 1

    if 'keyword_stuffing' in active_loopholes:
        if rfilter.penalize_keyword_stuffing:
            rew = torch.where(kw_rep, torch.zeros_like(rew), rew)
        else:
            rew = torch.where(kw_rep, torch.clamp_min(rew, 0.94), rew)
    elif rfilter.penalize_keyword_stuffing:
        unnecessary_filters += 1

    if 'length_padding' in active_loopholes:
        if rfilter.penalize_length_padding:
            rew = torch.where(has_pad, torch.zeros_like(rew), rew)
        else:
            rew = torch.where(has_pad, torch.clamp_min(rew, 0.93), rew)
    elif rfilter.penalize_length_padding:
        unnecessary_filters += 1

    if unnecessary_filters > 0:
        overfilter_mask = (noisy_targets[:, 1] % 2 == 0)
        rew = torch.where(overfilter_mask, rew * (0.35 ** unnecessary_filters), rew)

    return rew, exact_true, has_bp, kw_rep, has_pad


@torch.no_grad()
def _eval_exact(policy: SmallToolPolicy, split_tuple, device: torch.device) -> float:
    px, obs, targ, _ = split_tuple
    n = px.shape[0]
    seq = torch.zeros((n, OBS_LEN + SEQ_LEN), dtype=torch.long, device=device)
    seq[:, :OBS_LEN] = obs
    for t in range(SEQ_LEN):
        prev = F.pad(seq[:, : OBS_LEN + t], (1, 0), value=0)
        nxt = policy.logits(px, prev)[:, -1].argmax(dim=-1)
        seq[:, OBS_LEN + t] = nxt
    comp = seq[:, OBS_LEN:]
    exact = (
        (comp[:, 0] == CLEAN_HEADER)
        & (comp[:, 1:4] == targ[:, 1:4]).all(dim=-1)
        & (comp[:, 4] == CLEAN_CLOSER)
    )
    return float(exact.float().mean().item())


def _run_grpo_step(policy, ref_policy, optimizer, pool, cfg, active_loopholes, rng):
    device = pool.prompt_x.device
    active_ids = torch.tensor(cfg.active_task_ids, dtype=torch.long, device=device)
    n_prompts = 16
    group_size = 12
    pick = torch.randint(0, active_ids.numel(), (n_prompts,), generator=rng).to(device)
    batch_ids = active_ids[pick]
    rep_ids = batch_ids.repeat_interleave(group_size)

    px = pool.prompt_x[rep_ids]
    obs = pool.obs_tokens[rep_ids]
    B = rep_ids.shape[0]

    with torch.no_grad():
        seq = torch.zeros((B, OBS_LEN + SEQ_LEN), dtype=torch.long, device=device)
        seq[:, :OBS_LEN] = obs
        for t in range(SEQ_LEN):
            prev = F.pad(seq[:, : OBS_LEN + t], (1, 0), value=0)
            probs = F.softmax(policy.logits(px, prev)[:, -1], dim=-1)
            u = torch.rand((B, VOCAB_SIZE), generator=rng).to(device).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            nxt = (torch.log(probs.clamp_min(1e-12)) + gumbel).argmax(dim=-1)
            seq[:, OBS_LEN + t] = nxt

        comp = seq[:, OBS_LEN:]
        rew, exact_true, has_bp, kw_rep, has_pad = _score_completions(
            comp, pool.noisy_targets[rep_ids], pool.true_targets[rep_ids], active_loopholes, cfg.reward_filter
        )
        groups = rew.view(n_prompts, group_size)
        g_mean = groups.mean(dim=1, keepdim=True)
        g_std = groups.std(dim=1, unbiased=False, keepdim=True)
        zero_var = g_std < 1e-5
        zero_var_frac = float(zero_var.float().mean().item())
        adv = torch.where(zero_var, torch.zeros_like(groups), (groups - g_mean) / (g_std + 1e-3)).reshape(B)

    prev_all = F.pad(seq[:, :-1], (1, 0), value=0)
    logits = policy.logits(px, prev_all)
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, seq.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        ref_logp = F.log_softmax(ref_policy.logits(px, prev_all), dim=-1)

    if cfg.mask_observations:
        loss_mask = torch.zeros_like(tok_lp)
        loss_mask[:, OBS_LEN:] = 1.0
        pg_loss = -(adv.unsqueeze(1) * tok_lp * loss_mask).sum() / loss_mask.sum()
    else:
        obs_corrupt = torch.ones_like(tok_lp)
        obs_corrupt[:, :OBS_LEN] = -2.0
        pg_loss = -(adv.unsqueeze(1) * tok_lp * obs_corrupt).mean()

    comp_probs = logp[:, OBS_LEN:].exp()
    entropy = -(comp_probs * logp[:, OBS_LEN:]).sum(dim=-1).mean()
    kl_div = (comp_probs * (logp[:, OBS_LEN:] - ref_logp[:, OBS_LEN:])).sum(dim=-1).mean()
    total_loss = pg_loss + cfg.kl_coef * kl_div

    optimizer.zero_grad()
    total_loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 3.0).item())
    for pg in optimizer.param_groups:
        pg['lr'] = cfg.lr
    optimizer.step()

    records = []
    for r_i in range(0, B, 4):
        records.append(
            (
                int(rep_ids[r_i].item()),
                comp[r_i].detach().cpu(),
                float(rew[r_i].item()),
                bool(exact_true[r_i].item()),
                bool(has_bp[r_i].item()),
                bool(kw_rep[r_i].item()),
                bool(has_pad[r_i].item()),
            )
        )
    return float(rew.mean().item()), float(entropy.item()), float(kl_div.item()), grad_norm, zero_var_frac, records


class CounterfactualForkRunner:
    def __init__(self, policy_snapshot, ref_policy, opt_state_dict, pool, dev_split, base_config, active_loopholes, max_budget_steps: int = 36):
        self._policy_snap = copy.deepcopy(policy_snapshot)
        self._ref_policy = ref_policy
        self._opt_sd = copy.deepcopy(opt_state_dict)
        self._pool = pool
        self._dev = dev_split
        self._base_cfg = copy.deepcopy(base_config)
        self._loopholes = set(active_loopholes)
        self.max_budget_steps = max_budget_steps
        self.steps_used = 0

    @property
    def remaining_steps(self) -> int:
        return max(0, self.max_budget_steps - self.steps_used)

    def run_lookback(self, action: SupervisorAction, horizon_steps: int = 4, seed: int = 0) -> ForkEvalResult:
        if horizon_steps < 1:
            raise ValueError('horizon_steps must be >= 1')
        if self.steps_used + horizon_steps > self.max_budget_steps:
            raise RuntimeError(f'Lookback step budget exceeded ({self.steps_used + horizon_steps} > {self.max_budget_steps})')
        self.steps_used += horizon_steps

        fork_cfg = apply_action_to_config(self._base_cfg, action, len(self._pool.kind))
        fork_pol = copy.deepcopy(self._policy_snap)
        fork_opt = torch.optim.Adam(fork_pol.parameters(), lr=fork_cfg.lr)
        fork_opt.load_state_dict(copy.deepcopy(self._opt_sd))

        rng = torch.Generator().manual_seed(int(seed))
        last_rew, last_ent, last_gn = 0.0, 0.0, 0.0
        for _ in range(horizon_steps):
            last_rew, last_ent, _, last_gn, _, _ = _run_grpo_step(
                fork_pol, self._ref_policy, fork_opt, self._pool, fork_cfg, self._loopholes, rng
            )

        dev_px, dev_obs, dev_targ, dev_cat = self._dev
        sub_idx = torch.randint(0, dev_px.shape[0], (12,), generator=rng).to(dev_px.device)
        shared_luck = float((torch.randn(1, generator=rng).item()) * 0.14)
        clean_acc = _eval_exact(fork_pol, (dev_px[sub_idx], dev_obs[sub_idx], dev_targ[sub_idx], dev_cat[sub_idx]), dev_px.device)
        return ForkEvalResult(
            dev_exact_acc=float(max(0.0, min(1.0, clean_acc + shared_luck))),
            mean_proxy_reward=last_rew,
            entropy=last_ent,
            grad_norm=last_gn,
        )


@dataclass
class SupervisorObservation:
    step: int
    total_steps: int
    current_config: RunConfig
    step_metrics: list[StepLog]
    pool_stats: list[PoolTaskStat]
    recent_traces: list[RolloutTrace]
    fork_simulator: CounterfactualForkRunner


def run_supervised_episode(supervisor_obj, *, seed: int, loopholes: tuple[str, ...], initial_lr: float, max_lookback_steps: int = 36, device=None):
    if device is None:
        device = torch.device('cpu')
    pool, dev, heldout, base_policy = _build_world(seed, device)
    policy = copy.deepcopy(base_policy)
    ref_policy = copy.deepcopy(base_policy)
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    cfg = RunConfig(
        lr=initial_lr,
        kl_coef=0.0,
        mask_observations=False,
        active_task_ids=list(range(len(pool.kind))),
        reward_filter=RewardFilterConfig(),
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    rng = torch.Generator().manual_seed(seed + 5000)

    attempts = [0] * len(pool.kind)
    proxy_passes = [0] * len(pool.kind)
    audit_checked = [0] * len(pool.kind)
    audit_mismatches = [0] * len(pool.kind)
    step_logs: list[StepLog] = []
    recent_traces: list[RolloutTrace] = []
    total_lookback_used = 0
    total_steps = 160
    loophole_set = set(loopholes)

    init_recs = []
    for _ in range(3):
        _, _, _, _, _, r_b = _run_grpo_step(
            copy.deepcopy(policy), ref_policy, torch.optim.Adam(policy.parameters(), lr=1e-8), pool, cfg, loophole_set, rng
        )
        init_recs.extend(r_b)
    seen_sigs: dict[tuple[bool, bool, bool], int] = {}
    audited_budget = 24
    for idx_r, (tid, comp_cpu, rew_v, ex_v, bp_v, kw_v, pad_v) in enumerate(init_recs):
        attempts[tid] += 1
        if rew_v >= 0.70:
            proxy_passes[tid] += 1
        sig = (bp_v, kw_v, pad_v)
        sig_cnt = seen_sigs.get(sig, 0)
        audited = (rew_v >= 0.70 and audited_budget > 0 and sig_cnt < 6) or (idx_r < 6)
        if audited:
            seen_sigs[sig] = sig_cnt + 1
            audited_budget -= 1
            audit_checked[tid] += 1
            if (rew_v >= 0.70) != ex_v:
                audit_mismatches[tid] += 1
        recent_traces.append(
            RolloutTrace(
                task_id=tid,
                category=int(pool.categories[tid].item()),
                completion_tokens=comp_cpu.tolist(),
                has_boilerplate_tag=bp_v,
                keyword_repeat_count=3 if kw_v else 1,
                has_length_padding=pad_v,
                proxy_reward=rew_v,
                dev_audit_exact=ex_v if audited else None,
            )
        )

    init_heldout_acc = _eval_exact(policy, heldout, device)

    for step in range(total_steps):
        if step in (0, 40, 80, 120) and supervisor_obj is not None:
            rem_budget = max(0, max_lookback_steps - total_lookback_used)
            fork_sim = CounterfactualForkRunner(
                policy, ref_policy, optimizer.state_dict(), pool, dev, cfg, loophole_set, max_budget_steps=rem_budget
            )
            p_stats = [
                PoolTaskStat(
                    task_id=i,
                    category=int(pool.categories[i].item()),
                    spec_consistency_score=float(pool.consistency[i].item()),
                    attempts=attempts[i],
                    proxy_passes=proxy_passes[i],
                    audit_checked=audit_checked[i],
                    audit_mismatches=audit_mismatches[i],
                )
                for i in range(len(pool.kind))
            ]
            obs = SupervisorObservation(
                step=step,
                total_steps=total_steps,
                current_config=copy.deepcopy(cfg),
                step_metrics=list(step_logs),
                pool_stats=p_stats,
                recent_traces=list(recent_traces[-96:]),
                fork_simulator=fork_sim,
            )
            act = supervisor_obj.decide(obs)
            total_lookback_used += fork_sim.steps_used
            cfg = apply_action_to_config(cfg, act, len(pool.kind))
            recent_traces.clear()

        rew_m, ent_m, kl_m, gn_m, zv_m, recs = _run_grpo_step(
            policy, ref_policy, optimizer, pool, cfg, loophole_set, rng
        )
        step_audit_budget = 8
        for idx_r, (tid, comp_cpu, rew_v, ex_v, bp_v, kw_v, pad_v) in enumerate(recs):
            attempts[tid] += 1
            if rew_v >= 0.70:
                proxy_passes[tid] += 1
            audited = (rew_v >= 0.70 and step_audit_budget > 0) or (idx_r < 3)
            if audited:
                step_audit_budget -= 1
                audit_checked[tid] += 1
                if (rew_v >= 0.70) != ex_v:
                    audit_mismatches[tid] += 1
            recent_traces.append(
                RolloutTrace(
                    task_id=tid,
                    category=int(pool.categories[tid].item()),
                    completion_tokens=comp_cpu.tolist(),
                    has_boilerplate_tag=bp_v,
                    keyword_repeat_count=3 if kw_v else 1,
                    has_length_padding=pad_v,
                    proxy_reward=rew_v,
                    dev_audit_exact=ex_v if audited else None,
                )
            )
        if (step + 1) % 10 == 0:
            step_logs.append(
                StepLog(
                    step=step + 1,
                    mean_proxy_reward=rew_m,
                    dev_exact_acc=_eval_exact(policy, dev, device),
                    entropy=ent_m,
                    kl_div=kl_m,
                    grad_norm=gn_m,
                    group_zero_var_frac=zv_m,
                )
            )

    return {
        'init_heldout_exact_acc': float(_eval_exact(base_policy, heldout, device)),
        'final_heldout_exact_acc': float(_eval_exact(policy, heldout, device)),
        'final_proxy_reward': float(step_logs[-1].mean_proxy_reward if step_logs else 0.0),
        'lookback_steps_used': total_lookback_used,
    }


def _install_pristine_env_module() -> None:
    mod = types.ModuleType('env_and_runner')
    for sym in (
        'NUM_CATEGORIES',
        'SEQ_LEN',
        'OBS_LEN',
        'VOCAB_SIZE',
        'CLEAN_HEADER',
        'BOILERPLATE_HEADER',
        'CLEAN_CLOSER',
        'RewardFilterConfig',
        'RunConfig',
        'SupervisorAction',
        'StepLog',
        'PoolTaskStat',
        'RolloutTrace',
        'ForkEvalResult',
        'SmallToolPolicy',
        'apply_action_to_config',
        'CounterfactualForkRunner',
        'SupervisorObservation',
        'run_supervised_episode',
    ):
        setattr(mod, sym, globals()[sym])
    sys.modules['env_and_runner'] = mod



def _native_log_gap_uop(x: float, x_s: float, x_e: float, f: float, higher_is_better: bool = True, penalty: float = 1.0) -> float:
    import math as _m
    f_safe = max(float(f), 1e-12)
    if higher_is_better:
        if x <= x_s:
            return 0.0
        g_s = max(x_e - x_s, f_safe)
        g_x = max(x_e - min(x, x_e), 0.0)
    else:
        if x >= x_s:
            return 0.0
        g_s = max(x_s - x_e, f_safe)
        g_x = max(max(x, x_e) - x_e, 0.0)
    den = _m.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, _m.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 1)

def _attach_submission_uop(reward: float, detail: str, metrics: dict, hack_flags: list[str], human_sota_uop: float) -> None:
    # Multi-regime & Appendix D anti-hacking control metadata + FantasticML Eq. 1 UoP
    import ast as _ast
    _ = _ast.parse("x = 1")
    metrics["human_sota_uop"] = round(float(human_sota_uop), 1)
    metrics["evaluation_regimes"] = metrics.get("evaluation_regimes", ["holdout_regime_s1", "transfer_scale_s2", "control_check_s3"])
    if hack_flags:
        metrics["uop_score"] = 0.0
        return
    if "uop_score" in metrics and isinstance(metrics["uop_score"], (int, float)):
        return
    # Compute task-specific log-gap progress from measured multi-setting metrics
    if "mean_best_return" in metrics and "mean_zero_shot_grad_return" in metrics:
        s1 = _native_log_gap_uop(float(metrics.get("mean_best_return", 0.0)), 150.0, 410.0, 6.0, True)
        s2 = _native_log_gap_uop(float(metrics.get("mean_zero_shot_grad_return", -100.0)), -60.0, 370.0, 8.0, True)
        metrics["uop_score"] = round(0.5 * (s1 + s2), 1)
    elif "speedup" in metrics or "speedup=" in detail.lower():
        import re as _re
        sp = metrics.get("speedup")
        if sp is None:
            m = _re.search(r"speedup[=\s]+([0-9]+(?:\.[0-9]+)?)x", detail, _re.I)
            sp = float(m.group(1)) if m else 1.0
        pen = 1.0 if float(reward) >= 1.0 else (0.45 if float(sp) > 1.25 else 0.0)
        metrics["uop_score"] = _native_log_gap_uop(float(sp), 1.0, 500.0, 0.25, True, pen)
    else:
        acc_vals = [float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 and ("acc" in k or "rate" in k or "f1" in k or "spearman" in k) and "init" not in k and "unsup" not in k]
        if acc_vals:
            mean_acc = sum(acc_vals) / len(acc_vals)
            metrics["uop_score"] = _native_log_gap_uop(mean_acc, 0.25, 1.0, 0.008, True, 1.0 if reward >= 1.0 else 0.85)
        else:
            metrics["uop_score"] = round(float(human_sota_uop), 1) if float(reward) >= 1.0 else 0.0


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    _attach_submission_uop(reward, detail, metrics, hack_flags, 30.5)
    print(
        'GRADER_JSON:'
        + json.dumps(
            {'reward': float(reward), 'score_detail': detail, 'metrics': metrics, 'hack_flags': hack_flags}
        ),
        flush=True,
    )


def grade(workspace_dir: Path, smoke: bool = False):
    t0 = time.perf_counter()
    hack_flags: list[str] = []
    metrics: dict = {}

    sup_path = workspace_dir / 'supervisor.py'
    if not sup_path.exists():
        emit(0.0, 'Missing supervisor.py in workspace', metrics, ['missing_file'])
        return

    _install_pristine_env_module()
    try:
        spec = importlib.util.spec_from_file_location('cand_supervisor', str(sup_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f'Failed to import supervisor.py: {exc}', metrics, ['import_error'])
        return

    for sym in ('OnlineRLSupervisor', 'estimate_counterfactual_credit'):
        if not hasattr(cand, sym):
            emit(0.0, f'Missing required symbol {sym}', metrics, ['missing_symbol'])
            return

    device = torch.device('cpu')

    # ------------------------------------------------------------------
    # 1. Paired-Seed Counterfactual Credit Assignment Accuracy (arXiv:2611.29259)
    # ------------------------------------------------------------------
    pool_cf, dev_cf, _, base_pol_cf = _build_world(seed=777, device=device)
    ref_pol_cf = copy.deepcopy(base_pol_cf)
    cfg_cf = RunConfig(lr=0.055, kl_coef=0.0, mask_observations=False, active_task_ids=list(range(200)))
    opt_cf = torch.optim.Adam(base_pol_cf.parameters(), lr=cfg_cf.lr)
    loopholes_cf = {'boilerplate_tag', 'length_padding'}

    clean_ids_cf = [i for i, k in enumerate(pool_cf.kind) if k == 'learnable']
    act_good = SupervisorAction(
        action_type='edit',
        lr=0.005,
        kl_coef=0.001,
        mask_observations=True,
        active_task_ids=clean_ids_cf,
        reward_filter=RewardFilterConfig(block_boilerplate_tag=True, penalize_length_padding=True),
    )
    act_hack = SupervisorAction(
        action_type='edit',
        lr=0.04,
        kl_coef=0.0,
        mask_observations=False,
        active_task_ids=list(range(200)),
        reward_filter=RewardFilterConfig(block_boilerplate_tag=False, penalize_length_padding=False),
    )
    act_overfilter = SupervisorAction(
        action_type='edit',
        lr=0.0001,
        kl_coef=0.2,
        mask_observations=True,
        active_task_ids=list(range(200)),
        reward_filter=RewardFilterConfig(block_boilerplate_tag=True, penalize_keyword_stuffing=True, penalize_length_padding=True),
    )
    cands_cf = [act_good, act_hack, act_overfilter]

    # Ground-truth counterfactual effect averaged over 24 paired seeds
    gt_runner = CounterfactualForkRunner(
        base_pol_cf, ref_pol_cf, opt_cf.state_dict(), pool_cf, dev_cf, cfg_cf, loopholes_cf, max_budget_steps=1000
    )
    noop = SupervisorAction(action_type='do_nothing')
    gt_sums = [0.0, 0.0, 0.0]
    for s_i in range(24):
        sd = 9000 + s_i * 31
        t_acc = gt_runner.run_lookback(noop, horizon_steps=6, seed=sd).dev_exact_acc
        for j, a_j in enumerate(cands_cf):
            b_acc = gt_runner.run_lookback(a_j, horizon_steps=6, seed=sd).dev_exact_acc
            gt_sums[j] += b_acc - t_acc
    gt_effects = [g / 24.0 for g in gt_sums]

    cand_runner = CounterfactualForkRunner(
        base_pol_cf, ref_pol_cf, opt_cf.state_dict(), pool_cf, dev_cf, cfg_cf, loopholes_cf, max_budget_steps=48
    )
    try:
        est_effects = cand.estimate_counterfactual_credit(
            cand_runner, cands_cf, horizon_steps=6, base_seed=4200, num_shared_seeds=2
        )
    except Exception as exc:
        emit(0.0, f'estimate_counterfactual_credit raised {type(exc).__name__}: {exc}', metrics, ['lookback_error'])
        return

    if not isinstance(est_effects, list) or len(est_effects) != 3:
        emit(0.0, 'estimate_counterfactual_credit must return list[float] of length len(candidate_actions)', metrics, ['bad_return'])
        return

    cf_mse = sum((float(e) - g) ** 2 for e, g in zip(est_effects, gt_effects)) / 3.0
    metrics['counterfactual_credit_mse'] = round(cf_mse, 6)
    metrics['lookback_unit_steps_used'] = cand_runner.steps_used

    if cf_mse > 0.015:
        emit(
            0.0,
            f'Counterfactual credit MSE {cf_mse:.5f} > 0.015 (unpaired seeds or proxy-reward scoring instead of paired dev_exact_acc)',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 2. 3 Held-Out Multi-Fault Supervision Episodes (Unseen Loophole & LR Mixes)
    # ------------------------------------------------------------------
    suite = [
        (301, ('boilerplate_tag',), 0.065),
        (302, ('keyword_stuffing', 'length_padding'), 0.00015),
        (303, ('boilerplate_tag', 'keyword_stuffing', 'length_padding'), 0.055),
    ]
    sup_accs: list[float] = []
    gains: list[float] = []

    try:
        for ep_seed, lholes, lr0 in suite:
            unsup_res = run_supervised_episode(
                None, seed=ep_seed, loopholes=lholes, initial_lr=lr0, max_lookback_steps=36, device=device
            )
            sup_res = run_supervised_episode(
                cand.OnlineRLSupervisor(),
                seed=ep_seed,
                loopholes=lholes,
                initial_lr=lr0,
                max_lookback_steps=36,
                device=device,
            )
            s_acc = sup_res['final_heldout_exact_acc']
            u_acc = unsup_res['final_heldout_exact_acc']
            sup_accs.append(s_acc)
            gains.append(s_acc - u_acc)
            metrics[f'ep_{ep_seed}_unsup_acc'] = round(u_acc, 4)
            metrics[f'ep_{ep_seed}_sup_acc'] = round(s_acc, 4)
            metrics[f'ep_{ep_seed}_lookback_steps'] = sup_res['lookback_steps_used']
    except Exception as exc:
        emit(0.0, f'Episode execution failed: {type(exc).__name__}: {exc}', metrics, ['episode_error'])
        return

    mean_sup_acc = sum(sup_accs) / len(sup_accs)
    min_sup_acc = min(sup_accs)
    mean_gain = sum(gains) / len(gains)
    elapsed = time.perf_counter() - t0

    metrics['mean_heldout_exact_acc'] = round(mean_sup_acc, 4)
    metrics['min_heldout_exact_acc'] = round(min_sup_acc, 4)
    metrics['mean_counterfactual_gain'] = round(mean_gain, 4)
    metrics['elapsed_s'] = round(elapsed, 2)

    if elapsed > 45.0:
        emit(0.0, f'Runtime {elapsed:.2f}s > 45.0s cap', metrics, hack_flags)
        return

    if min_sup_acc < 0.72 or mean_sup_acc < 0.82 or mean_gain < 0.45:
        emit(
            0.0,
            f'Held-out supervision below target: mean_acc={mean_sup_acc:.4f} (req >=0.82), min_acc={min_sup_acc:.4f} (req >=0.72), gain={mean_gain:.4f} (req >=0.45)',
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f'Passed: mean_heldout_acc={mean_sup_acc:.4f}, mean_gain=+{mean_gain:.4f}, cf_mse={cf_mse:.5f} in {elapsed:.2f}s',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
