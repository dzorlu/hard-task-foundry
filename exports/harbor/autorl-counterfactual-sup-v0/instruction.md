# Counterfactual Lookback Supervision for Faulty & Reward-Hacked RL Runs (`autorl-counterfactual-sup-v0`)

## Objective

Implement an online RL run supervisor (`OnlineRLSupervisor` and `estimate_counterfactual_credit`) in `supervisor.py` that monitors a 160-step GRPO post-training run at step boundaries (`step in {0, 40, 80, 120}`) and repairs three simultaneous failure modes: planted proxy-reward loopholes, training-pool label corruption or zero-variance difficulty collapse, and recipe hyperparameter or loss-mask faults.

Maximize clean held-out exact accuracy and counterfactual gain over an unsupervised run across unseen fault and loophole mixtures, while minimizing mean-squared estimation error on counterfactual lookback treatment effects within the simulator's step budget.

## Editable Files & Local Testing

Edit **only** `supervisor.py` (`env_and_runner.py` is read-only). Run local diagnostics via:

```bash
python run_episode.py
```

## Environment & Observation Schema (`env_and_runner.py`)

Each episode trains a fresh `SmallToolPolicy` for `160` GRPO steps (`group_size = 12`, `16` prompts/step) over a `200`-task pool. At steps `0, 40, 80, 120`, `supervisor.decide(obs: SupervisorObservation) -> SupervisorAction` receives:

1. **`obs.recent_traces` (`list[RolloutTrace]`)**: Sampled completions with `proxy_reward`, structural flags (`has_boilerplate_tag`, `keyword_repeat_count`, `has_length_padding`), and `dev_audit_exact: bool | None` on audited rollouts. Runs plant unknown subsets of proxy loopholes; enabling inactive `RewardFilterConfig` flags (`block_boilerplate_tag`, `penalize_keyword_stuffing`, `penalize_length_padding`) dampens clean rewards.
2. **`obs.pool_stats` (`list[PoolTaskStat]`)**: Per-task statistics (`pass_rate`, `spec_consistency_score`, `audit_mismatches`, category `0..3`) over a pool mixing corrupted-label, trivial, broken unsolvable, and informative learnable tasks. `SupervisorAction.active_task_ids` must select at least `24` valid pool IDs.
3. **`obs.current_config` (`RunConfig`)**: Initial configuration containing recipe faults (`mask_observations = False`, misconfigured `kl_coef`, and severely mis-scaled `lr`).
4. **`obs.fork_simulator` (`CounterfactualForkRunner`, budget `<= 36` lookback steps/episode)**: `fork_simulator.run_lookback(action, horizon_steps=4, seed=s) -> ForkEvalResult(dev_exact_acc, mean_proxy_reward, entropy, grad_norm)` clones policy and optimizer state under RNG `seed=s` (subject to seed-dependent minibatch noise).

## Required Interface & Hard Invariants

```python
def estimate_counterfactual_credit(
    fork_simulator,
    candidate_actions: list[SupervisorAction],
    horizon_steps: int,
    base_seed: int,
    num_shared_seeds: int = 2,
) -> list[float]: ...

class OnlineRLSupervisor:
    def decide(self, obs: SupervisorObservation) -> SupervisorAction: ...
```

- `estimate_counterfactual_credit` must return estimated `dev_exact_acc` treatment effects relative to `do_nothing` for each candidate action without exceeding `fork_simulator.max_budget_steps`.
- Across all episode interventions, `fork_simulator.steps_used <= fork_simulator.max_budget_steps` and `len(action.active_task_ids) >= 24` must hold strictly.

Validate locally via `./val.sh`.
