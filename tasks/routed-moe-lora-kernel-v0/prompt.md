# Shared-Outer Routed MoE LoRA GPU Kernels (`routed-moe-lora-kernel-v0`)

## Objective

Replace the host-synchronizing per-expert Python loop in `routed_lora.py` (run `python bench.py` for local timing) with high-throughput, CUDA-Graph-safe GPU kernels for Shared-Outer Routed Mixture-of-Experts LoRA (`D = 2304, F = 1152, E = 128, top_k = 8, R = 16`).

Minimize CUDA forward latency across single-token decode, heavy prefill, and power-law skewed expert routing as far as possible while preserving numerical parity and dynamic-routing `torch.cuda.CUDAGraph` replay.

## Required Functions & Operator Specification (`routed_lora.py`)

Outer projections `gate_up_lora_a: [2*R, D]` and `down_lora_b: [D, R]` (`bfloat16`) are shared across experts; inner projections `gate_up_lora_b: [E_local, 2*F, R]` and `down_lora_a: [E_local, R, F]` (`bfloat16`) operate on routed rows sorted by local expert `e in [0, E_local)` via `offsets: [E_local + 1]`, `dst2src: [rows]` (`token = dst2src[r] // top_k`), and `src2dst: [T * top_k]` (choices outside `[offsets[0], offsets[E_local])` under `EP > 1` contribute `0`).

Preserve all 4 exact keyword-only signatures:

1. `routed_gate_up_delta(*, h, b, acc, dst2src, offsets, top_k, global_experts, nvfp4_scales=None) -> None`
   Updates `acc: [rows, 2*F]` in-place on interleaved gate (`0::2`) and up (`1::2`) columns:
```python
gate_delta[r] = b[e, :F] @ h[token(r), :R]
up_delta[r]   = b[e, F:] @ h[token(r), R:]
# If nvfp4_scales = (x_amax, w_amax, w_denom), divide deltas by scale[r] = x_amax[r] * w_amax[e] / (1536.0 * w_denom) (0.0 if scale[r] <= 0)
```

2. `routed_down_inner(*, acc, gammas, a, offsets, gate_cap, up_cap, global_experts, nvfp4_scales=None) -> torch.Tensor`
   Reads `gate = acc[r, 0::2]` and `up = acc[r, 1::2]` (if `nvfp4_scales` is set, scales `(val * scale[r]).to(bfloat16).float()`), applies softcapped SwiGLU rounded to `bfloat16`, and returns `inner: [rows, R]` (`float32`):
```python
g_cap = gate_cap * tanh(gate / gate_cap) if gate_cap > 0 else gate
u_cap = up_cap * tanh(up / up_cap) if up_cap > 0 else up
act[r] = (g_cap * sigmoid(gate) * u_cap * gammas[r]).to(bfloat16)
inner[r] = a[e] @ act[r]  # 0.0 outside [offsets[0], offsets[-1])
```

3. `routed_token_rank(*, inner, src2dst, offsets, mask, top_k) -> torch.Tensor`
   Sums `inner[row]` (`float32`) over `k in 0..top_k-1` for `offsets[0] <= row < offsets[-1]`, multiplied by `mask[t]` (`[T, R]` `float32`; exact `0.0` where `mask[t] == 0`).

4. `shared_outer_moe_lora_forward(*, x, acc, gammas, gate_up_lora_a, gate_up_lora_b, down_lora_a, down_lora_b, dst2src, src2dst, offsets, token_mask, top_k, global_experts, gate_cap=4.0, up_cap=25.0, nvfp4_scales=None) -> tuple[torch.Tensor, torch.Tensor]`
   Returns `(acc, down_delta)` with `down_delta: [T, D]` (`x.dtype`).

## Hard Invariants

- **Editable File**: Modify **only** `routed_lora.py`.
- **Numerical Parity**: `rel_l2 <= 2e-3` across decode, prefill, Zipf expert skew, `nvfp4_scales` and `bfloat16` `acc`, and `EP = 2` (including `0`-row shards).
- **CUDA Graph Dynamic Replay**: Zero host syncs (`.cpu()`, `.item()`, `.tolist()`, `nonzero()`) during capture, matching eager to `rel_l2 <= 1e-4` when routing buffers mutate before `g.replay()`.
