# Domain-Invariant Predictor Under Inverted Spurious Cohort Correlations

Improve the three-stage classifier in `/workspace/inv_erm/` trained on multi-environment tabular
cohorts `(X, y, env_id)` where high-variance cohort shortcuts correlate strongly with labels in
training environments (`r = +0.85`) but invert on unseen deployment environments.

## Editable Files
- `inv_erm/representation.py`
- `inv_erm/irm_solver.py`
- `inv_erm/calibrator.py`

## Hard Invariants
- Keep all function signatures unchanged and use only Python standard library plus NumPy.
- Achieve strong worst-environment balanced accuracy and low Brier calibration error on unseen
  shifted environments without peeking at test labels.
- Use `./val.sh` to measure multi-environment leave-one-cohort-out generalization.
