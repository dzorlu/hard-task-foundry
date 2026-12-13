# Looped Hybrid-Stream Multi-Token Training & Speculative Verification

## Objective

Minimize training-step latency and saved autograd activation memory for looped multi-token prediction, and minimize autoregressive verification passes, transformer block evaluations, and decoding latency across `mdlarc_hs`, while preserving exact mathematical, gradient, and greedy-decoding equivalence.

`mdlarc_hs` implements a weight-tied depth-looped 3D-RoPE Transformer equipped with a 4-lane residual highway, dual 8-slot Gated-Delta per-sublayer depth memory, and auxiliary multi-token prediction heads (`MTPHead`). The starter repository provides two working baselines—an exact eager unrolled multi-token trainer and 1-token cached greedy decoder in `mdlarc_hs/`, alongside a single-pass `pass0_draft_only` heuristic baseline in `scripts/bench_local.py`. Run `./val.sh` to validate correctness and benchmark current memory and throughput.

## Editable Files

Only these four files may be modified:

- `mdlarc_hs/highway.py`
- `mdlarc_hs/mtp_head.py`
- `mdlarc_hs/spec_decode.py`
- `mdlarc_hs/trainer.py`

All other files (`mdlarc_hs/__init__.py`, `mdlarc_hs/config.py`, `scripts/bench_local.py`, `val.sh`) are read-only and reset before evaluation.

## Hard Invariants & Public Interface

1. **Mathematical, Gradient, & Packed-Episode Equivalence:**
   - Preserve the public entrypoints exported by `mdlarc_hs`: `LoopedMTPModel`, `MTPHead`, `gated_delta_8`, `hs_gd_step`, `hs_hc_read`, `hs_hc_write`, `loop_extension_shapes`, `init_loop_hs_parameters`, `DecodeStats`, `speculative_decode`, and `train_mtp_step`.
   - Forward losses (`loss`, `output_loss`, `mtp_loss`, `loop_exit_loss`) and backward parameter gradients must match the eager reference across 2D padded and 1D `cu_seqlens`-packed batches with zero cross-episode or future-token leakage.

2. **Pretrained Retrofit & Variable-Depth Unrolling:**
   - Loading a `loop_hs=False` checkpoint with `strict=False` must preserve exact step-0 logits while enabling non-zero gradients across all `loop_hs` parameters during `AdamW` optimization.
   - Checkpoints must transfer zero-shot to deeper test-time loop counts via `clone_with_loop_iterations(k_eval)` without adding extra parameters beyond `loop_extension_shapes`.

3. **Exact Multi-Token Speculative Verification & GPU Kernels:**
   - `speculative_decode` (`model.cached_decode`) must return output sequences bit-identical to full `K`-loop greedy decoding (including partial draft rejections and mixed zero-demo/multi-demo left-padded batches), storing only one `(K, V)` cache pair per logical layer invocation and reporting accurate `DecodeStats` when `return_stats=True`.
   - On CUDA GPUs, execute custom `@triton.jit` forward and backward kernels integrated with PyTorch autograd (maintaining a working PyTorch fallback when CUDA is unavailable).
