# Fused Triton Forward & Backward Kernels for Synchronized Ring-Stack SSA DeltaNet (`triton-ssa-deltanet-v0`)

## Objective

Minimize end-to-end forward+backward GPU latency and saved autograd activation memory for `ssa_sync_deltanet_triton` in `triton_ssa.py` using custom `@triton.jit` forward and backward kernels wrapped in `torch.autograd.Function`, matching the causal fast-weight recurrence with chunkwise Compression-Progress gating and synchronized ring-stack rollback in `ref_ssa.py`.

Edit **only** `triton_ssa.py` (`ref_ssa.py` and `bench_local.py` are read-only). Run `./val.sh` for fast validation or `python3 bench_local.py` on GPU to compare against both the `1.0x` sequential chunk-token baseline and the competing chunked WY PyTorch reference.

## Signature & Recurrence (`ref_ssa.py`)

`ssa_sync_deltanet_ref` in `ref_ssa.py` defines the exact recurrence over `float32` `q, k, v: (B, H, T, D)` and `beta: (B, H, T)`. Preserve the exact signature returning `(y, S_final, stack_S, top_survival, ring_top, stack_depth)`:

```python
def ssa_sync_deltanet_triton(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
    cp_tau: float = 0.04, cp_gamma: float = 25.0,
    ssa_margin: float = 0.03, ssa_gamma: float = 30.0,
    chunk_size: int = 16, m_stack: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
```

From zeroed `S`, `stack_S`, `top_survival`, and `int64` `(ring_top, stack_depth)`, each chunk `c = 0 .. T // chunk_size - 1`:
1. Rolls out the causal `beta_t` delta rule from `S_prev = S` to emit `y_t` and second-half progress gate `g_c`.
2. Audits `S_prev - S_under` (`under_slot = (ring_top - 1) % m_stack`) into `new_survival`, blends `S_base` via `rb_gate`, and pops when `(stack_depth > 0) & (rb_gate.detach() > 0.5)`.
3. Replays chunk `c` from `S_base`, commits `S = S_base + g_c * (S_rep - S_base)`, and pushes `S` onto `stack_S` (zeroing `top_survival`) when `g_c.detach() > 0.5`.

## Hard Invariants

1. **Custom Triton Autograd & Caps**: Execute `@triton.jit` kernels (`tl.load`/`tl.store`) in forward and backward on CUDA (with a CPU fallback for `./val.sh`, no `ref_ssa` import or `torch.compile`), using `<= 32` ATen matmul/solve calls and `<= 120` ATen compute dispatches at `T = 2048` while checkpointing per chunk rather than per token.
2. **Multi-Regime `float32` Parity & Causality**: Generalize across `(B, H, T)`, `D in {16, 32, 64}`, `chunk_size in {16, 32}`, `m_stack`, and divergent push/pop batches within `rel_l2 <= 3e-3` (`max_abs <= 1e-4` near zero norm) and `max_abs <= 2e-2` on outputs and `(dq, dk, dv, dbeta)`, with exact `(ring_top, stack_depth)`, strict prefix causality, and zero post-backward output mutation.
