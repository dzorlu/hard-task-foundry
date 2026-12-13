# Colocated FSDP2/EP Async Offload, Uneven Shard Padding & Adapter Weight Sync (`fsdp-offload-shard-sync-v0`)

## Objective

Debug and fix all silent numerical corruption, CUDA multi-stream offload/reload race conditions, uneven FSDP2 shard padding/unsharding bugs, Expert-Parallel (EP) shared-outer LoRA divergence, and lossy/broken weight synchronization in `colocated_sync.py` so that a multi-rank (`world_size in {2, 4}`) colocated RL trainer and `RolloutEngine` match an unsharded single-rank ground truth to **`max_abs_diff <= 1e-4`** across multiple `train_step -> sleep -> sync -> wake` cycles.

## Editable Files

- **Only `colocated_sync.py` may be modified.** Run `python repro_check.py` (and `python repro_check.py --world-size 4`) to diagnose issues locally.

## System Overview

`colocated_sync.py` implements a colocated RL loop where `ColocatedTrainer` and `RolloutEngine` share a single GPU:

1. **`FSDPShardedParam`:** Splits parameters along `dim 0` across `world_size` ranks via `torch.tensor_split`, storing uniform `padded_rows`-row shards per rank. Note that parameters such as `attn.res_q` `(3, d_model)` and `attn.aux_bank` `(5, d_model)` do **not** divide evenly across `world_size = 2` or `world_size = 4` (including `0`-row shards when `world_size > rows`).
2. **`ColocatedTrainer.sleep()` / `wake()`:** Offloads all FSDP shards, EP modules, and AdamW optimizer state tensors to CPU memory (using `PinnedHostPool` and `offload_stream`) while `compute_stream` may still have pending backward/optimizer kernels in flight, then reloads them on `wake()`.
3. **`EPRankMoELoRA`:** Splits `num_experts` across `world_size` EP ranks. Each EP rank holds local per-expert factors (`gate_up_lora_b`, `down_lora_a`) **and** shared outer factors (`gate_up_lora_a`, `down_lora_b` — where EP rank 0's initial copy defines the canonical shared factor across the EP group).
4. **`RolloutEngine` & `sync_trainer_to_rollout`:** `bootstrap_rollout_base` performs a single initial load (`is_initial=True`) of all frozen `bfloat16` base weights. After each RL step, `sync_trainer_to_rollout` streams updated weights into `RolloutEngine` via `load_weights(bucket)` subject to `max_online_bucket_bytes = 196,608` (`192 KiB` per call).

## Graded Invariants & Requirements

To earn `reward = 1.0`, your `colocated_sync.py` must satisfy **all** of the following across both `world_size = 2` and `world_size = 4` over 3 RL update + `sleep/sync/wake` cycles (`< 90s` total runtime):

1. **Initial Completeness Guard + Bucketed Online Updates:**
   - Calling `RolloutEngine.load_weights(incomplete_items, is_initial=True)` before a full base checkpoint has been loaded **must still raise `ValueError`** containing `"Missing checkpoint tensors"`.
   - Once the initial full base checkpoint is loaded, subsequent `load_weights(bucket)` calls (`is_initial=False`) must accept partial/adapter buckets without raising `Missing checkpoint tensors`, and every online call must obey `payload_bytes <= engine.max_online_bucket_bytes` (`196,608` B).

2. **Adapter-Preserving Online Sync (Frozen Base Weights):**
   - `RolloutEngine.base_weights` must remain **unmodified** (bit-identical to `bootstrap_rollout_base`) across online syncs; sync the `float32` LoRA adapter weights (`lora.attn.res_q.{a,b}`, `lora.attn.proj.{a,b}`, `lora.moe.{gate_up_a,gate_up_b,down_a,down_b}`) in buckets rather than merging updates into `bfloat16` base weights (which rounds away small early LoRA updates).

3. **Genuine CPU Offload & CUDA Stream Safety:**
   - While `trainer.is_sleeping` is `True`, **every** tensor in `fsdp_base`, `fsdp_lora`, `ep_modules` (parameters and buffers), and `optimizer.state` must reside on `cpu` (`device.type == 'cpu'`), freeing **`>= 80%`** of the trainer's active GPU memory footprint on CUDA.
   - Offloading and reloading across `compute_stream`, `offload_stream`, and recycled dirty `PinnedHostPool` buffers must be race-free (zero stale `64.0` staging reads or uneven row-padding corruption).

4. **Multi-Rank Trainer & Rollout Log-Prob Parity (`<= 1e-4`):**
   - Across step 0 (post-initial `sleep -> sync -> wake`) and steps 1, 2, and 3, both `trainer.score_logprobs(...)` and `engine.score_logprobs(...)` at `world_size = 2` and `world_size = 4` must match an unsharded `world_size = 1` ground-truth trainer to **`max_abs_diff <= 1e-4`**.

Validate locally via `./val.sh`.
