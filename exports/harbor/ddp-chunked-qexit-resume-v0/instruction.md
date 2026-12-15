# Synchronized DDP Looped MoE Training, Exact Mid-Run Resume, and Chunked Q-Exit Prefill

Your objective is to build a synchronized multi-rank looped-MoE training, checkpointing, and adaptive-depth inference stack that minimizes divergence from single-device global-batch training, preserves exact mid-run resumability with compact probe-only loading, and minimizes average inference passes under a strict per-chunk batch cap while maximizing held-out accuracy.

## Workspace Overview

- `ddp_qexit_core.py` (read-only): Defines `LoopedMoEQExitModel` (prelude, 2-layer looped aux-loss-free MoE core with `expert_bias` and `last_expert_counts`, `lm_head`, and `exit_head`), `ModelConfig`, `generate_mixed_dataset`, `generate_skewed_ddp_batches`, and `run_single_rank_reference`.
- `baselines.py` and `run_local.py` (read-only): Competing reference baselines and local validation runner.
- Editable files (modify only these three files):
  - `ddp_qexit/ddp_trainer.py`
  - `ddp_qexit/ckpt_resume.py`
  - `ddp_qexit/chunked_qexit.py`

## Required Contract

1. `ddp_qexit/ddp_trainer.py`:
   - `create_ddp_trainer_state(base_model, *, world_size=2, lr=3e-3, weight_decay=0.01, bias_lr=0.05, seed=0) -> dict`
   - `ddp_train_step(trainer_state, global_input_ids, global_targets, *, num_passes=2) -> float`
   - `run_ddp_training(base_model, batches, *, world_size=2, lr=3e-3, weight_decay=0.01, bias_lr=0.05, num_passes=2, seed=0) -> dict`
   - Synchronizes gradients (including experts unused on a subset of ranks) and aux-loss-free MoE `expert_bias` buffers across all `world_size` rank replicas so multi-rank training matches single-device global-batch training.

2. `ddp_qexit/ckpt_resume.py`:
   - `save_training_checkpoint(ckpt_dir, trainer_state) -> Path`
   - `resume_training_from_checkpoint(ckpt_dir, base_model_template, *, device="cpu") -> dict`
   - `load_probe_only_weights(ckpt_dir, device="cpu", *, base_model_template=None) -> LoopedMoEQExitModel`
   - Writes checkpoints atomically, restores exact mid-run training state (weights, router biases, optimizer state, step counter, and PyTorch RNG state), and supports probe-only inference loading without instantiating optimizer state tensors.

3. `ddp_qexit/chunked_qexit.py`:
   - `evaluate_chunked_qexit(model, input_ids, *, max_chunk_bsz=24, max_passes=8, exit_threshold=0.75) -> dict`
   - Processes inputs in chunks bounded by `max_chunk_bsz`, compacts exited examples out of active pass tensors as soon as `exit_probability` reaches `exit_threshold`, and returns `"logits"`, `"exit_passes"`, `"mean_passes"`, and `"pass_ratio"`.

## Hard Invariants

- All ranks must remain synchronized in weights and `expert_bias` buffers and match the single-rank global-batch trajectory under skewed expert routing.
- Resuming mid-run must match an uninterrupted run across model weights, router biases, and step losses; `load_probe_only_weights` must load only inference weights and buffers with zero optimizer state tensors.
- `evaluate_chunked_qexit` must never exceed `max_chunk_bsz` in any forward pass, must physically compact exited examples during looping, and must match full-pass unchunked logits when early exit is disabled (`exit_threshold >= 1.0`).

Iterate locally with `python3 run_local.py` or `./val.sh`.
