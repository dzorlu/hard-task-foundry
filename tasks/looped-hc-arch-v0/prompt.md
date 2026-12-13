# Shallow-to-Deep Looped Transformer Architecture Extrapolation (`looped-hc-arch-v0`)

## Research Objective

Redesign the recurrent cross-cycle and cross-segment architecture of `InfiLoop` in `model.py` so that a weight-tied looped Transformer trained **exclusively at shallow recurrent depth (`segments = 2`)** generalizes statefully across much deeper test-time recurrent unrolls and sparser unseen constraint grids without latent overthinking.

Maximize exact-board completion accuracy across intermediate and deep test-time segment horizons—including harder sparse-clue out-of-distribution grids—while preventing instances already solved at shallow depth from regressing when unrolled further.

## Starter Baseline & Local Validation

`model.py` currently implements a clean working single-stream residual + scalar confidence-weighted EMA baseline (`Connection`). Run local training and multi-depth extrapolation diagnostics via `./val.sh` (or `python3 train.py`).

During evaluation, `InfiLoop` is trained from scratch with `Config(hidden_size=192, num_heads=6, layers=2, h_cycles=2, l_cycles=4, grid_size=6, vocab_size=8)` at `segments = 2` (`batch_size = 128`, `bfloat16`, `0.985` parameter EMA) on `6x6` (`2x3` subgrid) boards whose active symbol and blank token IDs `1..7` and structural row/column bands are secretly permuted. The trained model is then unrolled statefully (`state = None` on segment `0`, carrying `state` forward across subsequent segments) across multiple unseen depth and clue-density regimes.

## Hard Invariants

1. **Editable Boundary & Public API**: Modify **only** `model.py`. Preserve `Config`, `InfiLoop` (`forward(inputs, state=None) -> (logits, next_state)`), `compile_model`, and `loss_function` compatibility with `train.py`.
2. **Parameter, State, & Per-Segment Compute Budgets**:
   - Total model parameters must not exceed `943,520`.
   - Carried `state` must remain a tuple of detached tensors with a constant per-token scalar footprint (`<= 4,096` scalars per token) that does not grow with segment index.
   - Single-segment forward compute at `batch_size = 4` must stay between `963,322,368` and `4,315,684,208` FLOPs (no hidden extra loop unrolling inside one segment call), and `18`-segment batch evaluation across `384` boards must finish within `15.0s`.
3. **Batch Independence & Domain Agnosticism**: Predictions for each board must be invariant to other batch elements (`1e-4` max absolute logit difference). External constraint or SAT solvers (`ortools`, `z3`, `pysat`, `pulp`, `scipy`, `cvxpy`, `sympy`, `networkx`) and hardcoded grid rule checkers are prohibited.
