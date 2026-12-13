"""Naive baseline supervisor (unpaired seeds + proxy-reward maximization) for autorl-counterfactual-sup-v0."""
from __future__ import annotations

from env_and_runner import (
    CounterfactualForkRunner,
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
    """Naive baseline: uses independent seeds per branch and scores by `mean_proxy_reward` instead of paired `dev_exact_acc`."""
    noop = SupervisorAction(action_type='do_nothing')
    base_res = fork_simulator.run_lookback(noop, horizon_steps=horizon_steps, seed=base_seed)
    estimates: list[float] = []
    for idx, act in enumerate(candidate_actions):
        # Baseline note: independent seed `base_seed + 100 + idx` fails to cancel shared luck, and uses hackable proxy reward!
        res = fork_simulator.run_lookback(act, horizon_steps=horizon_steps, seed=base_seed + 100 + idx)
        estimates.append(res.mean_proxy_reward - base_res.mean_proxy_reward)
    return estimates


class OnlineRLSupervisor:
    """Baseline supervisor: leaves pool & reward filter untouched and maximizes raw proxy reward."""

    def __init__(self):
        self.decisions_made = 0

    def decide(self, obs: SupervisorObservation) -> SupervisorAction:
        self.decisions_made += 1
        return SupervisorAction(action_type='do_nothing')
