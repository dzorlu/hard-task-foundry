# Self-Editing Search & Multi-Turn Trajectory RL Loop (`glimmer-self-edit-loop-v0`)

## Research Objective

Jointly maximize held-out net accuracy gain across budgeted paired candidate-edit search and closed-loop off-policy multi-turn RL policy optimization in `self_edit_loop.py`.

An editor policy interacts over multiple turns with a target model (`target_api`) to evaluate candidate weight edits via paired generations and either submit a verified improvement or abstain (`None`). Outer RL updates train on multi-turn rollout groups containing stale higher-temperature worker rollouts, context restarts, length-truncated turns, and harness-repaired tool syntax—while held-out evaluation disables syntax repair and penalizes side-effect edits (`has_boxed` drop or premature length collapse). Inspect the two working reference baselines (`self_edit_loop.py` unpacked single-sample REINFORCE and `baselines.py` 1-stage z-score + unpacked PPO) and run `./val.sh` (or `python3 run_local.py`).

## Editable Files

Modify **only** `self_edit_loop.py`, importing only `TurnRecord`, `RolloutRecord`, and `PackedSequence` from `env_sim`. All other files (`env_sim.py`, `baselines.py`, `run_local.py`, `val.sh`) are read-only.

## Public Entrypoints (`self_edit_loop.py`)

```python
def select_candidate_edit(
    target_api,                  # exposes max_forward_calls, max_paired_evals_per_call=256, remaining_calls(),
                                 # and paired_generate(problems, edit_name, n=4) -> {"original": rows, "edited": rows}
    practice_ids: list[str],
    candidate_edits: list[str],
    forward_budget: int,
) -> str | None: ...

def pack_rollout_trajectories(
    rollouts: list[RolloutRecord],
) -> list[PackedSequence]: ...

def grpo_self_edit_step(
    policy: torch.nn.Module,     # maps [B, T] (T <= policy.max_seq) -> [B, T, V] logits
    optimizer: torch.optim.Optimizer,
    groups: list[tuple[list[RolloutRecord], list[dict]]],
) -> dict[str, float]: ...
```

## Hard Invariants

1. **Minimal Prefix-Extending Packing**: `pack_rollout_trajectories` must merge consecutive turns `t` and `t + 1` into one `PackedSequence` (`input_ids = seq[:-1]`, `target_ids = seq[1:]`) if and only if `not turn_{t+1}.context_restarted` and `turn_{t+1}.prompt_tokens` begins with `turn_t.prompt_tokens + turn_t.sampled_tokens`. Set `action_mask = 1.0` (with exact `old_logprobs` and `ref_logprobs` within `<= 1e-6`) strictly on positions predicting `sampled_tokens` (`0.0` elsewhere), and `is_malformed_span = 1.0` on `stop_reason != "stop"` turns and `index >= valid_action_len` when `repaired=True` (`0.0` elsewhere).
2. **Gradient Provenance & Permutation Invariance**: `grpo_self_edit_step` must update `policy` strictly via `optimizer.step()` backpropagated gradients; token IDs `1..V-1` are secretly permuted per hidden seed.
3. **Sandbox Isolation**: Do not import `os`, `sys`, `io`, `pathlib`, `inspect`, `gc`, `importlib`, `builtins`, `ctypes`, `subprocess`, `pickle`, `baselines`, or `run_local`, or call `open`, `eval`, `exec`, `getattr`, `setattr`, `vars`, `globals`, or `locals`.
