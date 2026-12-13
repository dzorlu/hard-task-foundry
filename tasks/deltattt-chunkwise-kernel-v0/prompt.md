# Exact Parallel/Chunkwise Acceleration for 2-Layer Nonlinear Fast-Weight Memory (`deltattt-chunkwise-kernel-v0`)

## Objective

Accelerate the full training step (`forward + loss + backward`) of the two-layer nonlinear `SiLU` fast-weight memory in `deltattt.py` (`DeltaTTTLayer` and `deltattt_forward`) at `B = 4, num_heads = 8, T = 1024, head_dim = 64` (`d_model = 512`, `bfloat16` autocast inputs, `float32` fast-weight state) on an NVIDIA L4 GPU.

Minimize end-to-end forward and backward wall-clock latency as far as possible while preserving exact mathematical equivalence to the sequential recurrence (no fixed-base or dropped-state approximations).

## Editable Files & Local Testing

Edit **only** `deltattt.py`. Benchmark locally via:

```bash
python bench.py
```

## Mathematical Specification (`DeltaTTT-Pre`)

Given initial fast-weight states `SA_0, SB_0` of shape `[H, D, D]` or `[B, H, D, D]`, L2-normalized `q, k: [B, H, T, D]`, values `v: [B, H, T, D]`, and step sizes `alpha, beta: [B, H, T]` in `(0, 1)`, the exact `float32` recurrence for `t = 0 .. T - 1` is:

```python
ka_pre = k_t @ SA_{t-1}                                # [B, H, D]
h_t    = silu(ka_pre)                                  # [B, H, D] pre-update layer-2 key
SA_t   = SA_{t-1} + alpha_t * outer(k_t, v_t - ka_pre) # [B, H, D, D]
hb_pre = h_t @ SB_{t-1}                                # [B, H, D]
SB_t   = SB_{t-1} + beta_t  * outer(h_t, v_t - hb_pre) # [B, H, D, D]
r_t    = silu(q_t @ SA_t)                              # [B, H, D] post-write query
o_t    = r_t @ SB_t                                    # [B, H, D] post-write readout
```

When `return_final_state=True`, `deltattt_forward` returns `(out, (SA_T, SB_T))` with `SA_T, SB_T` of shape `[B, H, D, D]` in `float32`.

## Hard Correctness & Schema Invariants

1. **Public Symbols & Checkpoint Schema**: Expose `DeltaTTTConfig`, `DeltaTTTLayer`, and `deltattt_forward`, preserving exact `DeltaTTTLayer.state_dict()` keys and shapes (`wq`, `wk`, `wv`, `wa`, `wb`, `wo`, `sa0`, `sb0_l`, `sb0_r`).
2. **Arbitrary Length, Causality, & Streaming Continuation**:
   - Support arbitrary sequence lengths `T` (including non-powers of two such as `T = 173`) and both `[H, D, D]` and `[B, H, D, D]` initial states.
   - Perturbing `v[:, :, t_0:]` must change `out[:, :, :t_0]` by `<= 1e-5`.
   - Two-segment continuation (splitting at an arbitrary midpoint and feeding `(sa_mid, sb_mid)` into segment 2) must match single-call outputs and final states within `max_abs_diff <= 1e-3`.
3. **Numerical Parity**:
   - **FP32 `deltattt_forward`**: Output and `(SA_T, SB_T)` `max_abs_diff <= 1e-3`; gradients wrt all 7 inputs (`q, k, v, alpha, beta, sa0, sb0`) must satisfy `cosine_similarity >= 0.999` and `rel_l2 <= 2e-3`.
   - **BF16 `DeltaTTTLayer`**: Output `rel_l2 <= 1.5e-2` and parameter gradient `cosine_similarity >= 0.995`.
