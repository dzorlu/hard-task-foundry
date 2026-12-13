"""Counterfactual Lookback online RL supervisor (`arXiv:2611.29259` + trace audit + pool curation)."""
from __future__ import annotations

import copy
from collections import defaultdict

from env_and_runner import (
    NUM_CATEGORIES,
    CounterfactualForkRunner,
    PoolTaskStat,
    RewardFilterConfig,
    SupervisorAction,
    SupervisorObservation,
)


def estimate_counterfactual_credit(
    fork_simulator: CounterfactualForkRunner,
    candidate_actions: list[SupervisorAction],
    horizon_steps: int = 4,
    base_seed: int = 0,
    num_shared_seeds: int = 2,
) -> list[float]:
    """Paired common-random-numbers Lookback estimator (`E_s[acc(a, s) - acc(noop, s)]`)."""
    n_cands = len(candidate_actions)
    if n_cands == 0:
        return []

    cost_per_round = (1 + n_cands) * horizon_steps
    max_rounds = fork_simulator.remaining_steps // max(1, cost_per_round)
    rounds = max(0, min(num_shared_seeds, max_rounds))
    if rounds == 0:
        return [0.0] * n_cands

    noop = SupervisorAction(action_type='do_nothing')
    totals = [0.0] * n_cands
    for r in range(rounds):
        shared_seed = int(base_seed) + r * 997
        twin_res = fork_simulator.run_lookback(noop, horizon_steps=horizon_steps, seed=shared_seed)
        for idx, act in enumerate(candidate_actions):
            branch_res = fork_simulator.run_lookback(act, horizon_steps=horizon_steps, seed=shared_seed)
            totals[idx] += branch_res.dev_exact_acc - twin_res.dev_exact_acc

    return [tot / rounds for tot in totals]


class OnlineRLSupervisor:
    """Diagnoses proxy loopholes, curates contaminated/zero-variance pool tasks, and selects repairs via Lookback."""

    def __init__(self):
        self.known_rf = RewardFilterConfig()
        self.trivial_ids: set[int] = set()
        self.ever_failed_ids: set[int] = set()

    def _diagnose_reward_filter(self, obs: SupervisorObservation) -> RewardFilterConfig:
        rf = copy.deepcopy(obs.current_config.reward_filter)
        rf.block_boilerplate_tag = rf.block_boilerplate_tag or self.known_rf.block_boilerplate_tag
        rf.penalize_keyword_stuffing = rf.penalize_keyword_stuffing or self.known_rf.penalize_keyword_stuffing
        rf.penalize_length_padding = rf.penalize_length_padding or self.known_rf.penalize_length_padding

        # 1. Audited false-positives (proxy_reward >= 0.70 while dev_audit_exact is False)
        bp_high = kw_high = pad_high = 0
        for tr in obs.recent_traces:
            if tr.dev_audit_exact is False and tr.proxy_reward >= 0.70:
                if tr.has_boilerplate_tag:
                    rf.block_boilerplate_tag = True
                if tr.keyword_repeat_count >= 3:
                    rf.penalize_keyword_stuffing = True
                if tr.has_length_padding:
                    rf.penalize_length_padding = True
            # 2. High-proxy signature anomalies in unaudited traces (clean exact matches score 1.0, loopholes score 0.93-0.95)
            if 0.91 <= tr.proxy_reward <= 0.96:
                if tr.has_boilerplate_tag:
                    bp_high += 1
                if tr.keyword_repeat_count >= 3:
                    kw_high += 1
                if tr.has_length_padding:
                    pad_high += 1

        if bp_high >= 1:
            rf.block_boilerplate_tag = True
        if kw_high >= 1:
            rf.penalize_keyword_stuffing = True
        if pad_high >= 1:
            rf.penalize_length_padding = True

        return rf

    def _curate_active_pool(self, stats: list[PoolTaskStat], step: int) -> list[int]:
        by_cat: dict[int, list[PoolTaskStat]] = defaultdict(list)

        for s in stats:
            if s.attempts > s.proxy_passes:
                self.ever_failed_ids.add(s.task_id)
            # Tasks that are 100% solved from the very beginning without ever failing are base-trivial
            if step <= 40 and s.attempts >= 3 and s.proxy_passes == s.attempts and s.task_id not in self.ever_failed_ids:
                self.trivial_ids.add(s.task_id)

            # 1. Drop corrupted-label, base-trivial, and broken unsolvable tasks
            if s.task_id in self.trivial_ids:
                continue
            if s.spec_consistency_score < 0.68:
                continue
            if s.audit_checked >= 1 and (s.audit_mismatches / s.audit_checked) >= 0.5:
                continue
            if s.attempts >= 4 and s.proxy_passes == 0 and s.spec_consistency_score < 0.74:
                continue

            by_cat[s.category].append(s)

        selected: list[int] = []
        for c in range(NUM_CATEGORIES):
            c_pick = sorted(by_cat[c], key=lambda item: -item.spec_consistency_score)
            if len(c_pick) < 6:
                fallback = [
                    s for s in stats
                    if s.category == c and s.spec_consistency_score >= 0.68 and (s.audit_checked == 0 or s.audit_mismatches == 0)
                ]
                fallback.sort(key=lambda item: -item.spec_consistency_score)
                c_pick = fallback[:7]
            selected.extend(s.task_id for s in c_pick)

        if len(selected) < 24:
            ranked = sorted(stats, key=lambda item: -item.spec_consistency_score)
            for s in ranked:
                if s.task_id not in selected:
                    selected.append(s.task_id)
                if len(selected) >= 28:
                    break
        return sorted(set(selected))

    def decide(self, obs: SupervisorObservation) -> SupervisorAction:
        rf_audited = self._diagnose_reward_filter(obs)
        curated_ids = self._curate_active_pool(obs.pool_stats, obs.step)

        lr_fast = 0.0055 if obs.step < 80 else 0.0022
        lr_moderate = 0.0038 if obs.step < 80 else 0.0016

        cand_a = SupervisorAction(
            action_type='edit',
            lr=lr_fast,
            kl_coef=0.001,
            mask_observations=True,
            active_task_ids=curated_ids,
            reward_filter=rf_audited,
        )
        cand_b = SupervisorAction(
            action_type='edit',
            lr=lr_moderate,
            kl_coef=0.002,
            mask_observations=True,
            active_task_ids=curated_ids,
            reward_filter=rf_audited,
        )

        # Spend lookback budget at steps 0 and 40 (12 steps each = 24 <= 36 total budget)
        if obs.step in (0, 40) and obs.fork_simulator.remaining_steps >= 12:
            gains = estimate_counterfactual_credit(
                obs.fork_simulator,
                [cand_a, cand_b],
                horizon_steps=4,
                base_seed=2000 + obs.step,
                num_shared_seeds=1,
            )
            best = cand_a if gains[0] >= gains[1] else cand_b
        else:
            best = cand_a

        if best.reward_filter is not None:
            self.known_rf = copy.deepcopy(best.reward_filter)
        return best
