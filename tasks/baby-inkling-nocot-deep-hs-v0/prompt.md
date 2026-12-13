# Zero-CoT Deep-Pass Looped Reasoning and Streamed Adaptive Exit

Your objective is to maximize single-forward Zero-CoT multi-hop compositional deduction accuracy across both shallow and deep loop unrolls while minimizing mean per-item core-pass compute on top of a frozen pretrained `2+6+2` looped language model (`AnchorLoopLM`).

## Workspace Overview

- `anchor_core.py` (read-only): Defines the frozen `2+6+2` (`prelude + weight-tied 6-block core + coda`) `AnchorLoopLM`, `AdaptationBudget`, `build_pretrained_anchor_model`, and `measure_retrofit_footprint`.
- `bbh_micro.py` (read-only): Procedural generator for three non-commutative Zero-CoT deduction tasks (`shuffled_objects`, `web_of_lies`, `navigate_2d`) where answers are read out directly from the terminal `<box>` token with zero autoregressive chain-of-thought tokens.
- `baselines.py` and `run_local.py` (read-only): Reference baselines and local benchmark harness.
- Editable files (modify only these three files):
  - `nocot_hs/highway_delta.py`
  - `nocot_hs/deep_adapt.py`
  - `nocot_hs/stream_exit.py`

## Required Contract

1. `nocot_hs.highway_delta.build_retrofitted_model(anchor: AnchorLoopLM) -> nn.Module`
   - Wraps `anchor` with lightweight cross-pass recurrence/memory modules while keeping all base `anchor` parameters frozen.
   - Must expose `forward_prelude(input_ids)`, `init_state(x_prelude)`, `run_one_pass(state, x_prelude, pass_idx)`, `readout_logits(state)`, and `forward_logits(input_ids, num_passes=3)`.

2. `nocot_hs.deep_adapt.adapt_deep_passes(model, anchor, train_examples, *, budget: AdaptationBudget) -> dict`
   - Adapts `model` in-place within `budget.max_adapt_wall_sec` using only shallow-to-medium training horizons (`hops <= budget.max_train_hops` and `num_passes <= budget.max_train_passes`), so accuracy scales cleanly from shallow single-hop passes to deeper unseen multi-hop compositions without latent overthinking collapse.

3. `nocot_hs.stream_exit.streamed_adaptive_predict(model, input_ids, *, max_passes: int = 16) -> dict`
   - Runs a single streamed multi-pass sweep with per-item early halting and physical active-batch compaction, slicing settled items out of carried state tensors so deeper `anchor.core` passes execute on shrinking active sub-batches.
   - Returns `{"pred_ids": LongTensor[B], "exit_passes": LongTensor[B], "active_batch_trace": list[int]}`.

## Hard Invariants

- Base `AnchorLoopLM` weights must remain frozen; total added parameters and buffers must stay within `+10%` of `anchor` (`budget.max_added_param_ratio`), and carried cross-pass state must not exceed `512` floats per token (`budget.max_state_floats_per_token`).
- Prior to adaptation, `build_retrofitted_model(anchor)` must preserve step-0 functional equivalence with `anchor.forward_logits` within `1e-5` max absolute difference across pass counts.
- All predictions must come from single-forward Zero-CoT `<box>` readouts through `anchor` neural blocks with zero autoregressive token generation, symbolic prompt parsing, or external state stashing.

Iterate locally with `python3 run_local.py` or `./val.sh`.
