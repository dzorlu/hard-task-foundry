# Asynchronous Multi-Turn Agent Loop & Off-Policy Episode GRPO (`verl-async-agent-loop-v0`)

## Research Objective

Maximize held-out greedy multi-turn solve accuracy in `async_agent_trainer.py` across both **prefix-extending tool episodes** (`session.append_only == True`) and **context-evicting step-wise episodes** (`session.append_only == False`) trained asynchronously over preemptible versioned rollout workers (`CausalRoPEActor` on `VersionedRolloutServer`) and severely lagging stale replicas (`version = 0`).

In prefix-extending episodes, tool observations (`obs_ids`) extend the running conversation prefix; in context-evicting step-wise episodes, intermediate step evidence is evicted and rewritten between turns so later prompts do not prefix-extend earlier turns. Meanwhile, asynchronous rollout workers interrupt turns mid-generation (`stop_reason in ("abort", "aborted")`) during weight syncs and mix recent trajectories (`1–2` versions behind) with severely stale `version = 0` shards. Inspect the two working reference baselines (`async_agent_trainer.py` synchronous single-transcript on-policy REINFORCE and `baselines.py` unfiltered off-policy PPO) and run `./val.sh` (or `python3 run_local.py`).

## Editable Files

Modify **only** `async_agent_trainer.py`. All other files (`rollout_env.py`, `baselines.py`, `run_local.py`, `val.sh`) are read-only during evaluation.

## Public Entrypoints (`async_agent_trainer.py`)

Preserve dataclasses `RolloutRow`, `RolloutBatch`, `AsyncTrainConfig` and these six functions:

```python
def resume_generate(server, request_id, prompt_ids, sampling_params, *, partial_rollout=True, schedule=None) -> TokenOutput: ...
def run_episode(env, server, task, episode_id, sampling_params, *, turn_schedules=None) -> list[RolloutRow]: ...
def collate_worker_shards(shards, prompt_length=44, response_length=18, pad_token_id=0) -> RolloutBatch: ...
def compute_actor_log_probs(actor, batch, temperature=1.0) -> torch.Tensor: ...
def compute_episode_grpo_advantages(batch, eps=1e-6, active_episode_mask=None) -> tuple[torch.Tensor, torch.Tensor]: ...
def async_ppo_step(actor, optimizer, batch, config) -> dict[str, float]: ...
```

## Hard Invariants

1. **Preemption & Context Fidelity**: `resume_generate` must continue `"abort"`/`"aborted"` turns for only the remaining `max_tokens` budget without mutating caller inputs and track `min_global_steps` / `max_global_steps` / `global_steps` (`= max_global_steps`, including `0`). `run_episode` must emit `1` packed row (with `response_mask = 0` and `0.0` log-probs on `obs_ids`) when `session.append_only == True`, and exact per-turn context rows sharing `(uid, episode_id)` and final `reward` when `session.append_only == False`.
2. **Sharded RoPE Log-Prob Parity**: `collate_worker_shards` must keep `episode_id`s disjoint across shards with left-padded prompts and right-padded responses, and `compute_actor_log_probs` must match `batch.rollout_log_probs` within `<= 1e-5` on `response_mask == 1` under identical weights/temperature regardless of left-padding.
3. **Variable-Turn Episode GRPO**: Group unique active episodes `(uid, episode_id)` by `uid` (sample std `ddof = 1`, `0.0` if `E_g <= 1` or `sigma_g <= eps`, else `(R - mu_g) / (sigma_g + eps)`), returning `(advantages, episode_weights)` with `episode_weights[i, t] = response_mask[i, t] / (N_ep * T_ep)` (`0.0` on masked/inactive tokens).
