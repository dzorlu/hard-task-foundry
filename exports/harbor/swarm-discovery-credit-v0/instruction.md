# Multi-Agent Swarm Discovery Credit Assignment and Off-Policy Optimization

How can an asynchronous peer swarm maximize held-out multi-round out-of-distribution (OOD) discovery `max@k` breakthrough performance and counterfactual communication efficiency when local training landscapes contain deceptive polynomial attractors, functional peer cloning, verbose free-rider chatter, and lagged off-policy rollout workers?

## Workspace Layout

- `discovery_env.py` (read-only): Multi-round symbolic discovery environment, speech-act message primitives (`BoardMessage`, `classify_speech_act`, `make_board_message`), `RolloutBatch`, `SwarmPolicyNet`, `collect_swarm_rollouts`, and `run_async_swarm_training`.
- `baselines.py` (read-only): Compute-matched solo sequential (`N=1`) and silent parallel ensemble (`0`-bit) reference baselines.
- `run_local.py` and `./val.sh` (read-only): Local validation benchmark and diagnostics.
- Editable files (modify only these three files):
  - `swarm_rl/mailbox.py`
  - `swarm_rl/credit.py`
  - `swarm_rl/trainer.py`

## Public Interfaces and Shapes

1. `swarm_rl.mailbox.SwarmMailbox(n_agents, max_episode_bits=1800, max_inbox_deliveries=2, max_msg_chars=280, dropout_p=0.0, seed=0)`
   - Expose `handles: list[str]`, `peer_handles(agent_idx) -> list[str]`, `post(sender_idx, content, recipient="all", turn=0, metadata=None) -> BoardMessage | None`, `unread_count(agent_idx) -> int`, `read_inbox(agent_idx) -> list[BoardMessage]`, and `stats() -> dict` (including `"total_messages"`, `"total_bits"`, `"facts_fraction"`, and `"budget_utilization"`).

2. `swarm_rl.credit`
   - `compute_team_advantages(team_scores: Tensor, config: CreditConfig) -> Tensor`: Maps `[P, G] -> [P, G]`.
   - `compute_behavioral_repulsion(behav_vecs: Tensor, valid_mask: Tensor) -> Tensor`: Maps `[P, G, N, M]` and `[P, G, N] -> [P, G, N]`.
   - `assign_swarm_advantages(batch: RolloutBatch, policy: SwarmPolicyNet, config: CreditConfig) -> Tensor`: Maps a `RolloutBatch` (containing `obs_with_inbox`, counterfactual `obs_masked_inbox`, `delivered_sender_mask`, `sent_msg_nats`, `turn_scores_before`, `turn_scores_after`, `behav_vecs`, and `team_scores`) to turn advantages `[P, G, N, R]`.

3. `swarm_rl.trainer`
   - `policy_gradient_loss(policy: SwarmPolicyNet, batch: RolloutBatch, advantages: Tensor, config: TrainerConfig) -> tuple[Tensor, dict[str, float]]`: Computes scalar differentiable loss from lagged `old_logprobs` (`[P, G, N, R, 5]`) and `K` auxiliary behavior draws `sample_actions` / `sample_old_logprobs` (`[P, G, N, R, 5, K]`).
   - `train_swarm_step(policy, optimizer, batch, credit_cfg, trainer_cfg) -> dict[str, float]`.

## Hard Invariants

- **Channel Integrity**: Accepted episode bits must never exceed `max_episode_bits`; `read_inbox` must return at most `max_inbox_deliveries` authentic peer messages without self-echo or fabricated text.
- **Credit Conservation & Causality**: `compute_team_advantages` must be zero-mean across `G` and invariant to per-problem constant reward offsets; `compute_behavioral_repulsion` must be zero-sum across valid teammates (`0.0` on invalid entries) while penalizing functional clones; `assign_swarm_advantages` must separate causal empirical senders from non-causal verbose free-riders.
- **Off-Policy Stability & Provenance**: Expected policy gradients must remain invariant to constant shifts added to `advantages` even when `policy` lags behind the behavior sampler, suppress extreme stale off-policy importance ratios, and update weights strictly via `optimizer.step()`.

Run `./val.sh` (or `python3 run_local.py`) to benchmark locally.
