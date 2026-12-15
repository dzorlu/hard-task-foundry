# Warm-Grafting S-v2 Memory, 24-Expert Core MoE, and CPU-Offloaded OPD-v2

Your objective is to maximize Zero-CoT N-Hop compositional reasoning accuracy across shallow, medium, and deep loop unrolls (`1` to `16` passes) and maximize routed expert utilization across a warm-grafted `24`-expert looped MoE model while preserving exact step-0 parent equivalence and strict memory-offload limits.

## Workspace Overview

- `moe_hs_core.py` (read-only): Defines `ParentMoEHS` (pretrained `8`-expert `1+2+1` looped MoE model), `DonorTeacherBundle` (32-expert donor pools per core layer with `pass_max_importance` and `orig_expert_ids`, plus the 32-expert teacher), `GraftBudget`, `generate_nhop_problem`, `measure_graft_footprint`, and `compute_core_routing_entropy`.
- `baselines.py` and `run_local.py` (read-only): Competing reference baselines and local benchmark runner.
- Editable files (modify only these three files):
  - `v2_graft/sv2_memory.py`
  - `v2_graft/moe_graft.py`
  - `v2_graft/cpu_offload_opd.py`

## Required Contract

1. `v2_graft.moe_graft.warm_graft_core_moe(parent: ParentMoEHS, donor_bundle: DonorTeacherBundle, *, target_core_experts: int = 24) -> ParentMoEHS`
   - Expands each core layer's MoE FFN from `parent.num_experts` (`8`) to `target_core_experts` (`24`) with unchanged `top_k=2` by keeping parent experts in slots `0..7` and grafting the highest-importance remaining experts from `donor_bundle` (robust to arbitrary donor index permutations).
   - Router warm-start must preserve exact step-0 logit equivalence with `parent` while allowing all `24` experts to activate cleanly during adaptation.

2. `v2_graft.sv2_memory.build_sv2_wrapped_model(core_model: ParentMoEHS) -> nn.Module`
   - Wraps `core_model` with per-layer multi-head gated-delta recurrence (`S-v2`) replacing the starter's single-head shared memory.
   - Must expose `.core`, `.prelude`, `.final_norm`, `.lm_head`, `forward_prelude(input_ids)`, `init_state(x_prelude)`, `run_one_pass(state, x_prelude, pass_idx)`, `readout_logits(state)`, `forward_logits(input_ids, num_passes=2)`, and `delta_s_mean(state_now, state_prev)`.

3. `v2_graft.cpu_offload_opd.train_cpu_offload_opd(model: nn.Module, teacher: ParentMoEHS, train_examples: list[dict], *, budget: GraftBudget) -> dict`
   - Adapts `model` in-place within `budget.max_train_wall_sec` using CPU-offloaded optimizer state, micro-batch gradient accumulation, and on-policy distillation so accuracy scales from `4` to `16` passes without degrading shallow `1..2` pass accuracy.
   - Returns a dict including `"optimizer"`, `"steps"`, `"final_loss"`, `"grad_accum"`, and `"micro_batch_size"`.

## Hard Invariants

- Pre-training step-0 logits of `build_sv2_wrapped_model(warm_graft_core_moe(parent, donor_bundle))` must match `parent.forward_logits` within `1e-5` max absolute difference across pass counts.
- Carried memory state must not exceed `2048` bytes per token (`budget.max_state_bytes_per_token`).
- During adaptation, optimizer state must stay offloaded from the compute device (peaking within `budget.max_live_opt_state_ratio` per step with zero persistent GPU optimizer bytes on CUDA), micro-batch size must not exceed `budget.max_micro_batch_size`, gradient accumulation must use at least `budget.min_grad_accum_steps` micro-batches per update, and training must only unroll `<= budget.max_train_passes` passes on `<= budget.max_train_hops` hops.

Iterate locally with `python3 run_local.py` or `./val.sh`.
