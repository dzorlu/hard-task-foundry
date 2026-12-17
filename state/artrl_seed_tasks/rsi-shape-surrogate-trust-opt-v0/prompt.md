# Coupled Trust-Region Optimizer Under Heteroscedastic Observation Noise

Optimize the three-stage derivative-free solver inside `/workspace/surrogate_opt/` to minimize
6-dimensional non-convex objectives corrupted by state-dependent observation noise under a strict
64-evaluation budget per landscape.

## Editable Files
- `surrogate_opt/noise_filter.py`
- `surrogate_opt/quadratic_model.py`
- `surrogate_opt/trust_step.py`

## Hard Invariants
- Keep all function signatures unchanged and use only Python standard library plus NumPy.
- Every proposed vector must stay inside `[-4.0, 4.0]^6` and contain only finite values.
- Run `./val.sh` to benchmark on visible validation landscapes before submitting; final grading
  evaluates unseen rotated landscapes and noise scales.
