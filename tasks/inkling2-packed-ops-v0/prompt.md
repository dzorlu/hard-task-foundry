# Fused Forward + Backward Training Kernels for Packed Inkling-2 Custom Ops (`inkling2-packed-ops-v0`)

## Objective

Replace the eager PyTorch training implementations of `dynamic_short_conv`, `qk_l2_clip`, `softcapped_swiglu`, and `Inkling2PackedBlock` in `inkling2_ops.py` with fused, memory-efficient forward + backward implementations (with a low-memory CPU `autograd.Function` fallback for `--smoke`) for packed multi-document training at `N_total = 8192, num_heads = 24, head_dim = 64, d_ff = 4608` (`bfloat16`) on an NVIDIA L4 GPU.

Minimize forward+backward training latency, saved autograd tensor bytes, and peak GPU extra memory as far as possible while guaranteeing zero cross-document leakage and exact numerical parity.

## Editable Files & Local Testing

Edit **only** `inkling2_ops.py`. Benchmark locally via:

```bash
python bench.py
```

## Mathematical Specification (Accumulate in `float32`)

1. **`dynamic_short_conv(x, static_weight, dynamic_weight, cu_seqlens) -> Tensor`**:
   - `x: [N, H, D_h]`, `static_weight: [H, D_h, 4]`, `dynamic_weight: [N, H, 4]`, `cu_seqlens: [B + 1]` (`cu_seqlens[0] == 0`, `cu_seqlens[B] == N`, may include `0`- or `1`-token documents).
   - For token `n` in document `b` (`bos = cu_seqlens[b] <= n < cu_seqlens[b + 1]`):
     ```python
     conv[n, h, d] = sum_{lag=0..3, n - lag >= bos} (
         (float32(static_weight[h, d, lag]) + float32(dynamic_weight[n, h, lag]))
         * float32(x[n - lag, h, d])
     )
     y[n, h, d] = ((conv[n, h, d] + float32(x[n, h, d])) / 3.0).to(x.dtype)
     ```
   - Crossing taps (`n - lag < bos`) contribute strictly `0.0` in forward and backward.

2. **`qk_l2_clip(x, scale, tau=8.0, eps=1e-6) -> Tensor`**:
   - `x: [N, H, D_h]`, `scale: [H, D_h]`.
   - `u = float32(x[n, h, :]) * float32(scale[h, :])`, `norm = sqrt(sum_d(u[d]**2) + eps)`, `coeff = min(1.0, tau / norm)` (differentiable radial projection when `tau / norm < 1.0`), `y[n, h, :] = (u * coeff).to(x.dtype)`.

3. **`softcapped_swiglu(gate_up, gate_cap=4.0, up_cap=25.0) -> Tensor`**:
   - `gate_up: [N, 2 * D_ff]` (`gate = gate_up[:, :D_ff]`, `up = gate_up[:, D_ff:]`) -> `[N, D_ff]`:
     `g_cap = gate_cap * tanh(float32(gate) / gate_cap)`, `u_cap = up_cap * tanh(float32(up) / up_cap)`, `y = (g_cap * sigmoid(float32(gate)) * u_cap).to(gate_up.dtype)`.

4. **`Inkling2PackedBlock(cfg: Inkling2OpsConfig)`**:
   - Preserve exact `state_dict()` keys/shapes (`q_scale`, `k_scale`, `k_sconv_weight`, `v_sconv_weight`, `post_attn_sconv_weight`, `post_mlp_sconv_weight`) and return `(q_clipped, k_clipped, v_conv, ffn_hidden, post_attn + post_mlp)`.

## Hard Correctness Invariants

- **Document Isolation**: Perturbing inputs or upstream gradients in document `b` must change outputs and input gradients in any `b' != b` by `<= 1e-6`.
- **FP32 Parity**: Output `max_abs_diff <= 1e-4`; all input/parameter gradients `cosine_similarity >= 0.9999` and `rel_l2 <= 1e-3`.
- **BF16 Block Parity**: Output `rel_l2 <= 8e-3`; all input/parameter gradients `cosine_similarity >= 0.998` and `rel_l2 <= 1.5e-2`.

Validate locally via `./val.sh`.
