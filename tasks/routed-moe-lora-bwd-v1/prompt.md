# Fused 4-Bit Frozen MoE + Variable-Rank Shared-Outer LoRA Forward & Backward (`routed-moe-lora-bwd-v1`)

## Objective

Minimize training-step (`forward + loss + backward`) GPU latency, saved autograd activation bytes, and peak extra CUDA memory for `routed_moe_lora_forward` in `routed_lora_bwd.py` using custom `@triton.jit` forward and backward kernels over 4-bit quantized frozen MoE experts and variable-rank multi-tenant Shared-Outer LoRA adapters, without materializing dequantized `[E_local, 2*F, D]` or `[E_local, D, F]` banks.

Edit **only** `routed_lora_bwd.py`. Run `./val.sh` for fast validation or `python3 bench.py` on GPU to compare against both the `1.0x` eager full-dequantization baseline and the competing device-sorted streaming PyTorch reference.

## Operator Specification

1. **Packed 4-Bit Experts (`group_size = 64`)**: For `[E_local, Out, In]` (`In % 64 == 0`), `w_q: [E_local, Out, In // 2]` (`uint8`) stores signed offset-8 nibbles (`(byte & 0x0F) - 8` at `2*j`, `(byte >> 4) - 8` at `2*j + 1`) scaled by `w_scales: [E_local, Out, In // 64]` (`bf16`), using `bf16` matmul operands (`fp32` accumulation) for `bfloat16` inputs or `fp32`-upcast weights for `float32` inputs.
2. **Variable-Rank Shared-Outer LoRA**: `ep_rank: [1]` (`int32` device tensor) owns experts `[ep_rank[0]*E_local, (ep_rank[0]+1)*E_local)`. `adapter_id[t] == -1` is base-only. For `a = adapter_id[t] >= 0` (`r = adapter_ranks[a] <= R_max`, `s = lora_scales[a]`), active slices in `gate_up_lora_a: [A, 2*R_max, D]` (`0:r`, `R_max:R_max+r`), `gate_up_lora_b: [A, E_local, 2*F, R_max]`, `down_lora_a: [A, E_local, R_max, F]`, and `down_lora_b: [A, D, R_max]` ignore padded indices `>= r`:

```python
gu_base  = x[t] @ dequant(w13_q[e], w13_scales[e]).T
gu_gate  = gu_base[:F] + (s * (x[t] @ gate_up_lora_a[a, :r].T) @ gate_up_lora_b[a, e, :F, :r].T if a >= 0 else 0)
gu_up    = gu_base[F:] + (s * (x[t] @ gate_up_lora_a[a, R_max:R_max+r].T) @ gate_up_lora_b[a, e, F:, :r].T if a >= 0 else 0)
act      = (gate_cap * tanh(gu_gate / gate_cap) * sigmoid(gu_gate) * up_cap * tanh(gu_up / up_cap) * topk_weights[t, k]).to(x.dtype)
y_base   = act @ dequant(w2_q[e], w2_scales[e]).T
inner_tk = act @ down_lora_a[a, e, :r].T  # summed over local k, projected by s * down_lora_b[a, :, :r].T
```

## Hard Invariants

- Execute `@triton.jit` kernels in forward and backward on CUDA (with a host-sync-free CPU fallback for `./val.sh`, no `torch.compile`), generalizing across `T >= 0`, `top_k`, `(D, F)` multiples of `64`, non-uniform active ranks, and `(gate_cap, up_cap)`.
- Keep padded ranks (`>= r`) isolated (`<= 1e-7` grad leak), matching FP32/BF16 forward `rel_l2 <= 8e-3` and backward grads (`cosine_similarity >= 0.998`, `rel_l2 <= 8e-3`).
- Forward must capture in `torch.cuda.CUDAGraph` (zero host syncs), matching eager (`rel_l2 <= 1e-4`) after mutating `ep_rank`, `adapter_id`, and `topk_ids` before `replay()`.
