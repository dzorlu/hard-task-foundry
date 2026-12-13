# Fused Triton Forward & Backward Kernels for Decayed 2-Layer `SiLU` Fast-Weight Memory (`deltattt-triton-bwd-v1`)

## Objective

Minimize end-to-end training-step latency (`forward + loss + backward`), saved autograd activation bytes, and peak CUDA memory overhead for `DeltaTTTLayer` and `deltattt_forward` in `deltattt.py` using custom `@triton.jit` forward and backward GPU kernels wrapped in `torch.autograd.Function`.

Edit **only** `deltattt.py`. Run `./val.sh` for fast validation or `python3 bench.py` on GPU to compare against both the `1.0x` sequential tokenwise baseline and the competing blockwise PyTorch reference.

## Mathematical Specification

Given `SA_0, SB_0` (`[H, D, D]` or `[B, H, D, D]`), L2-normalized `q, k: [B, H, T, D]`, `v: [B, H, T, D]`, `alpha, beta: [B, H, T]` in `(0, 1)`, and log-decay gates `g_a, g_b: [B, H, T]` in `[-0.25, -0.001]`, the `float32` recurrence for `t = 0 .. T - 1` is:

```python
sa_dec = exp(g_a[t]) * SA_prev
ka_pre = k_t @ sa_dec
h_t    = silu(ka_pre)
SA_t   = sa_dec + alpha_t * outer(k_t, v_t - ka_pre)

sb_dec = exp(g_b[t]) * SB_prev
hb_pre = h_t @ sb_dec
SB_t   = sb_dec + beta_t * outer(h_t, v_t - hb_pre)

r_t    = silu(q_t @ SA_t)
o_t    = r_t @ SB_t
```

When `return_final_state=True`, return `(out, (SA_T, SB_T))` with `float32` states of shape `[B, H, D, D]`.

## Hard Invariants

1. **Public API**: Preserve `DeltaTTTConfig`, `DeltaTTTLayer`, `deltattt_forward`, and exact `state_dict()` keys (`wq`, `wk`, `wv`, `wa`, `wb`, `wga`, `wgb`, `wo`, `sa0`, `sb0_l`, `sb0_r`).
2. **Custom Triton Autograd & Memory**: Execute `@triton.jit` CUDA kernels in forward and backward inside `torch.autograd.Function` (with a CPU fallback for `./val.sh`, no `torch.compile`), keeping saved autograd state under `110 MB` at `B = 4, H = 8, T = 1024, D = 64`.
3. **Generalization, Causality, & Streaming**: Support arbitrary batch/head counts, `D <= 64`, and non-power-of-two lengths under strong cumulative decay without `NaN`/`Inf`. Perturbing `v[:, :, t_0:]` must change `out[:, :, :t_0]` by at most `1e-5`, and two-segment continuation via `(sa_mid, sb_mid)` must match within `max_abs_diff <= 1e-3`.
4. **Numerical Parity**:
   - **FP32 `deltattt_forward`**: Output/state `max_abs_diff <= 1e-3`; all 9 input gradients `cosine_similarity >= 0.999`, `rel_l2 <= 2e-3`.
   - **BF16 `DeltaTTTLayer`**: Output `rel_l2 <= 1.5e-2`; parameter gradient `cosine_similarity >= 0.995`.
