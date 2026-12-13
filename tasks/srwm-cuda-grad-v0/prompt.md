# Stateful Self-Referential Weight Matrix (SRWM) CUDA Forward & Backward Optimization (`srwm-cuda-grad-v0`)

## Objective

Minimize end-to-end forward+backward GPU wall-clock latency for the stateful **Self-Referential Weight Matrix (`SRWMlayer`)** and its custom CUDA extension (`third_party/self_ref_v0/self_ref_v0.cu` and `srwm_layer.py`) while restoring exact IEEE `float32` forward, carried-state, and backward gradient equivalence across multi-chunk sequence lengths, head dimensions, and multi-episode rollouts.

Edit **only** `third_party/self_ref_v0/self_ref_v0.cu` and `srwm_layer.py` (`third_party/self_ref_v0/__init__.py` and `check_local.py` are read-only, so `self_ref_forward` and `self_ref_backward` C++ signatures must remain compatible). Run `./val.sh` for fast validation or `python3 check_local.py` on GPU to compare against both the `1.0x` eager `einsum` baseline and the competing TorchScript fused-`bmm` PyTorch reference.

## Recurrence & Stateful Episode Contract

Given `h: [L, B, H * E]`, reshape `x` to `[B, H, L, E]`. Initialize fast weights `W: [B, H, E, 3*E + 4]` from base parameters `W_base = cat([W_y, W_q, W_k, w_b], dim=-1)` (`[1, H, E, 3*E + 4]`) plus optional carried shift `state: [B, H, E, 3*E + 4]`. For `t = 0 .. L - 1`:

```python
y_t, q_raw, k_raw, b_raw = (x[:, :, t] @ W).split([E, E, E, 4], dim=-1)
q_t    = softmax(q_raw, dim=-1)
k_t    = softmax(k_raw, dim=-1)
beta_t = sigmoid(b_raw)                     # [B, H, 4]
diff_t = (q_t - k_t) @ W                    # [B, H, 3*E + 4]
ins_t  = cat([beta_t[..., 0:1] * diff_t[..., :E],
              beta_t[..., 1:2] * diff_t[..., E:2*E],
              beta_t[..., 2:3] * diff_t[..., 2*E:3*E],
              beta_t[..., 3:4] * diff_t[..., 3*E:]], dim=-1)
W      = W + outer(k_t, ins_t)
```

Stack `y_t` back to `[L, B, H * E]`, compute `out = layer_norm(h) + drop(out_linear(y))`, and return `(out, W - W_base)` with full autograd differentiation so multi-episode chaining (`layer(h1, None) -> layer(h2, state1) -> ...` with `dropout = 0.0`) matches single-call execution on `cat([h1, h2, ...], dim=0)` in outputs, final state, input gradients, and parameter gradients.

## Hard Invariants

1. **Compiled CUDA Kernel Execution**: `SRWMlayer(..., backend="kernel")` and `stateful_self_ref_v0` must execute compiled `self_ref_forward_kernel` and `self_ref_backward_kernel` CUDA kernels on GPU (host ATen/Python timestep GEMM loops are rejected via `torch.profiler`).
2. **Multi-Regime IEEE `float32` Parity & Immutability**: Under `allow_tf32 = False` and `dropout = 0.0`, match exact `float32` PyTorch autograd within `rel_l2 <= 2e-3` and `max_abs <= 5e-3` across single-chunk, multi-chunk (`L > T_shared`), and multi-subblock head dimensions (`E` up to `28`), non-contiguous/zero-strided upstream state gradients (e.g. `.sum()`), strict prefix causality, and zero in-place mutation of forward output/state tensors during `.backward()`.
