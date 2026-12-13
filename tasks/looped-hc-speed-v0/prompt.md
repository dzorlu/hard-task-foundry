# Looped Hyper-Connection Transformer CUDA Training Acceleration (`looped-hc-speed-v0`)

## Objective

Optimize `model.py` (run `python bench.py` for local timing and parity checks) to minimize median CUDA training-step wall-clock latency (`forward + loss_function + backward`) as far as possible for the looped Hyper-Connection Transformer `InfiLoop`, while preserving exact weight compatibility and numerical/gradient equivalence.

## Benchmark Workload

Timing runs on CUDA under `bfloat16` autocast via `compile_model(InfiLoop(cfg, dtype=torch.bfloat16).to("cuda").train(), torch.device("cuda"))` at `batch_size = 96`, `grid_size = 9` (`97` tokens), `vocab_size = 11`, `hidden_size = 512`, `num_heads = 8`, `layers = 2`, `kda_slots = 8`, `h_cycles = 3`, `l_cycles = 6`.

## Hard Invariants

1. **Editable File & Interface**: Modify **only** `model.py`. Expose `Config`, `InfiLoop`, `compile_model`, and `loss_function`.
2. **Exact Parameter & Checkpoint Compatibility**: Parameter count must remain exactly `6,910,104` with strict `load_state_dict(..., strict=True)` compatibility against reference checkpoints. `InfiLoop.forward` must support arbitrary `(h_cycles, l_cycles)` values and non-`None` recurrent `state` inputs.
3. **Numerical & Gradient Parity**:
   - **FP32 2-segment parity**: Logit `max_abs_diff <= 1e-3` and parameter gradient `cosine_similarity >= 0.998` vs. reference.
   - **Compiled BF16 parity**: Logit `cosine_similarity >= 0.998` and matrix gradient `cosine_similarity >= 0.985` vs. reference.
   - **Multi-step training parity**: 12-step AdamW loss trajectory within `0.02` of the reference implementation.
