# 2D `(FSDP2 x Selective TP)` Sharding & Gradient Reduction for Inkling-2 (`inkling2-tp-fsdp2-shard-v0`)

## Objective

Fix all Tensor Parallelism (`TP`) + `FSDP2` data-parallel sharding, forward collective, 2D gradient reduction, and cross-topology checkpoint resharding bugs in `ShardedInkling2Trainer` (`tp_fsdp2_inkling.py`) so that an Inkling-2 decoder block (`Inkling2LayerConfig`: asymmetric `24` Q / `8` KV GQA, per-head 4-tap `ShortConv`, shared-Q & per-KV `QKL2Clip`, per-Q-head `RelativePositionBias` + `sink` attention, `BlockAttentionResidual`, and `MessageGate`) matches the single-device `Inkling2ReferenceLayer` (`inkling2_reference_layer.py`) to **`max_abs_diff <= 1e-5`** across `(dp=1, tp=2)`, `(dp=2, tp=2)`, and `(dp=2, tp=4)` meshes while keeping per-rank parameter storage **`<= (1 / world_size) * 1.08`** of the full model.

## Editable Files

- **Only `tp_fsdp2_inkling.py` may be modified.** `inkling2_reference_layer.py` is read-only (restored during grading). Run `python run_checks.py` for local verification across 2D meshes.

## Architecture & 2D `(dp_size, tp_size)` Sharding Contract

Inspect `inkling2_reference_layer.py` for the single-device (`world_size = 1`) forward semantics and `state_dict()` parameter shapes (`d_model = 192, num_q_heads = 24, num_kv_heads = 8, head_dim = 8, max_rel_dist = 12, num_blocks = 3`), and inspect `tp_fsdp2_inkling.py` for the `ShardedInkling2Trainer` interface across `world_size = dp_size * tp_size` ranks (`rank = dp_rank * tp_size + tp_rank`):

1. **Per-Rank Parameter Sharding (`<= (1 / world_size) * 1.08` bytes per rank, disjoint storages):**
   - Each rank `0 .. world_size - 1` (`trainer.workers[rank]`) must be an independent `nn.Module` owning only its local `nn.Parameter` shards (zero shared storage pointers across workers).
   - Attention head projections and per-head parameters (`q/k/v/rel/gate`, `k_sconv`, `v_sconv`, `k_clip_scale`, `rel_proj`, `sink`) shard along their head dimension (`dim=0`) across `tp_size`, `o_proj.weight` shards rowwise (`dim=1`) across `tp_size`, and each TP slice is FSDP2-sharded across `dp_size`.
   - Non-head-partitioned parameters (`input_norm.weight`, shared `q_clip_scale` `[head_dim]`, `o_proj.bias`, `post_attn_sconv`, `block_queries`, `block_prior`, and `MessageGate` weights/biases) are FSDP2-sharded across all `world_size = dp_size * tp_size` ranks (handling uneven `numel` when `numel % world_size != 0`).
   - Given a global batch of size `B` (`B % dp_size == 0`), DP group `dp_rank` processes microbatch slice `x[dp_rank * (B // dp_size) : (dp_rank + 1) * (B // dp_size)]` so the 2D mesh is mathematically equivalent to minimizing `F.mse_loss(ref_layer(x_full), target_full)` on `world_size = 1`.

## Graded Requirements (`< 30s` total runtime)

1. **Per-Rank Sharding & Storage Isolation:** Across `(dp=1, tp=2)`, `(dp=2, tp=2)`, and `(dp=2, tp=4)`, every worker's parameter + buffer bytes must be **`<= (1 / world_size) * 1.08`** of the full reference model, with zero shared storage pointers across workers.
2. **Forward, Unsharded Gradient, & 5-Step `AdamW` Trajectory Parity (`fp32`):**
   - Forward output `max_abs_diff <= 1e-5` on every rank against `Inkling2ReferenceLayer`.
   - Full unsharded gradient `max_abs_diff <= 1e-5` across all 22 parameters after step 1.
   - After 5 `AdamW(lr=3e-3, weight_decay=0.02, eps=1e-5)` steps, `export_full_state_dict()` must match a 5-step `world_size = 1` reference run to **`max_abs_diff <= 1e-5`** on every parameter!
3. **Lossless Cross-Topology Checkpoint Resharding:**
   - Training 3 steps on `(dp=2, tp=2)` -> `sd = export_full_state_dict()` -> loading into a fresh `(dp=1, tp=4)` trainer via `load_full_state_dict(sd)` must match `Inkling2ReferenceLayer` loaded with `sd` on immediate forward (`<= 1e-5`), round-trip `export_full_state_dict()` (`<= 1e-6`), and 2 resumed `AdamW` steps (`<= 1e-5`).
