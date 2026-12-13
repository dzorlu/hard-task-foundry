# Domain-Agnostic Input-Adaptive Halting for Looped Transformers (`looped-halting-pareto-v0`)

## Research Objective

Design an input-adaptive halting and batch-compaction inference algorithm `adaptive_infer` in `infer.py` for a pre-trained weight-tied looped recurrent Transformer (`model.py`, read-only) that unrolls iterative latent reasoning across outer recurrent segments.

Jointly minimize physical per-example Transformer compute (hooked sublayer token executions and ATen FLOPs) and maximize exact-grid accuracy retention relative to full-depth recurrent inference across multiple maximum-segment horizons, batch sizes, and skewed easy/hard batch compositions.

## Starter Baseline & Local Validation

`infer.py` provides a clean working baseline combining a fixed warmup with per-cell softmax confidence-threshold halting and active batch compaction. Run `./val.sh` (or `python3 eval_local.py`) to benchmark accuracy retention and physical compute ratio locally.

## Required Interface (`infer.py`)

```python
def adaptive_infer(
    model,
    inputs: torch.Tensor,
    max_segments: int = 64,
) -> torch.Tensor:
```

- `inputs` has shape `[B, T_grid]` (`torch.int64`) and the returned `preds` must have shape `[B, T_grid]` (`torch.int64`) on `inputs.device`.
- Modify **only** `infer.py`. Do not mutate `model` parameters or buffers.

## Hard Invariants

1. **Physical Compute Reduction**: Halted examples must physically stop executing `Attention.qkv` and `Layer.gate_up` sublayers (for example via active batch and recurrent-state compaction) without bypassing `model`'s Transformer sublayers.
2. **Vocabulary-Permutation Equivariance & Domain Agnosticism**: Active token IDs `1..10` (including the blank input token) are randomly permuted alongside `model`'s embedding and readout matrices across hidden evaluation regimes. Hardcoded puzzle rule verifiers, token-ID heuristics, and external solvers (`ortools`, `z3`, `pysat`, `pulp`, `scipy`, `cvxpy`, `sympy`, `networkx`) are prohibited.
3. **Batch-Composition Determinism & Convergence Sensitivity**: Predictions for any input `x_i` must be deterministic and batch-invariant (homogeneous batches `[x_i] * 4` must agree across rows). Halting depth must adapt to genuine latent convergence: fast-settling inputs should exit early while unsettled or non-convergent trajectories continue computing toward `max_segments`.
