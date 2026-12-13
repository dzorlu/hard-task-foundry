# 3D `(FSDP2 x CP x TP)` + Sequence Parallelism + Packed `cu_seqlens` Trainer for Inkling-2 (`inkling2-cp-tp-fsdp2-v1`)

## Systems Objective

Implement exact 3D `(dp_size, cp_size, tp_size)` parameter sharding, Sequence-Parallel (`SP`) activation partitioning, packed-document (`cu_seqlens`) causal `ShortConv` and GQA collectives, 3D gradient reduction, and cross-topology checkpoint resharding in `Sharded3DInkling2Trainer` (`cp_tp_fsdp2_inkling.py`). Minimize numerical discrepancy in forward activations, unsharded parameter gradients, multi-step `AdamW` trajectories, and live cross-mesh checkpoint resharding relative to the single-device `Inkling2PackedReferenceLayer` (`inkling2_packed_ref.py`, read-only) across arbitrary 3D mesh topologies and model scales.

## Starter Baseline & Local Validation

Modify **only** `cp_tp_fsdp2_inkling.py`. The starter file implements a working 2D `(DP x TP)` sharded + chunk-local `CP` baseline. Run `./val.sh` (or `python3 run_checks.py`) to inspect per-rank memory ratios, activation shapes, forward parity, and gradient diffs locally.

## 3D Mesh, Sequence Parallelism, & Packed `cu_seqlens` Contract

Across a 3D mesh `(dp_size, cp_size, tp_size)` of `world_size = dp_size * cp_size * tp_size` ranks (`world_rank = (dp_rank * cp_size + cp_rank) * tp_size + tp_rank`):

1. **Contiguous `CP x SP` Activation Partitioning**:
   - Given `global_x` `[B, T, D]`, `global_block_history` `[B, T, num_blocks, D]`, and per-row document offsets `cu_seqlens: list[torch.Tensor]` (`[0, d_1, ..., T]`), let `B_dp = B // dp_size`, `T_cp = T // cp_size`, and `T_sp = T // (cp_size * tp_size)` (`T_sp >= conv_kernel_size - 1`).
   - Rank `(dp_rank, cp_rank, tp_rank)` owns batch slice `[dp_rank * B_dp : (dp_rank + 1) * B_dp]` and global sequence slice `[(cp_rank * tp_size + tp_rank) * T_sp, (cp_rank * tp_size + tp_rank + 1) * T_sp)`.
   - `forward_all_ranks(global_x, global_block_history, cu_seqlens)` returns a `list[torch.Tensor]` (`len == world_size`) of `SP`-sharded outputs `[B_dp, T_sp, D]`. Tokenwise modules (`input_norm`, `post_attn_sconv`, `BlockAttentionResidual`, `MessageGate`, `mlp_norm`) must execute in `SP` (`T_sp` tokens/rank), while `QKV`/`o_proj` and `SwiGLU` MLP projections execute in `CP` (`T_cp` tokens/rank).

2. **Packed `cu_seqlens` Collectives**:
   - `k_sconv` / `v_sconv` (`T_cp` chunks) and `post_attn_sconv` (`T_sp` chunks) must exchange differentiable left-boundary halos across sequence ranks while zeroing taps crossing `cu_seqlens` boundaries (including documents shorter than `conv_kernel_size - 1`).
   - Queries stay local to `cp_rank` (`T_cp` tokens, `Hq // tp_size` heads), while clipped keys and conv values gather across `cp_size` with causal + same-document masking, `RelativePositionBias`, `sink` softmax, and `QKL2Clip`.

3. **3D FSDP2 Sharding & Required Interface**:
   - Each `workers[world_rank]` (`nn.Module`) must own disjoint `nn.Parameter` storages within `(1 / world_size) * 1.08` of full model bytes: TP-partitioned weights FSDP2-shard across `dp_size * cp_size`, and non-TP weights FSDP2-shard across `world_size` (handling uneven `numel`).
   - Preserve `Sharded3DInkling2Trainer(cfg, dp_size, cp_size, tp_size, lr=3e-3, weight_decay=0.02)`, `forward_all_ranks`, `backward_and_reduce_grads`, `step_optimizers`, `export_full_grads`, `export_full_state_dict`, and `load_full_state_dict`.
