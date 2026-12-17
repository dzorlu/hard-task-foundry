# Anytime Multi-Fidelity Autoresearch Controller Under Hard Compute Deadlines

Optimize `/workspace/exp_loop/` so an automated experiment controller allocates a strict compute
unit budget across 36 noisy candidate configurations, filters lucky low-rung false positives via
paired seed guards, and always commits its best verified artifact before the hard deadline.

## Editable Files
- `exp_loop/fidelity_rung.py`
- `exp_loop/regression_guard.py`
- `exp_loop/commit_manager.py`

## Hard Invariants
- Keep all function signatures unchanged and never exceed `total_budget_units` across rungs plus
  final verification reserve.
- Uncommitted runs or runs that breach `total_budget_units` score zero.
- Validate on visible experiment campaigns with `./val.sh`.
