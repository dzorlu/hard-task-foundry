# Causal Streaming Battery-Thermal Buffer Governor

Improve the causal three-module controller in `/workspace/causal_gov/` that receives one state
tuple `(load_kw, ambient_c, charge_soc, temp_c)` per step and outputs grid draw `u_kw` in `[0.0, 12.0]`.
Future load traces are never visible to the controller.

## Editable Files
- `causal_gov/observer.py`
- `causal_gov/cost_to_go.py`
- `causal_gov/actuator.py`

## Hard Invariants
- Keep class/function signatures unchanged and use only standard library plus NumPy.
- Minimize total quadratic peak-tariff cost plus terminal SOC deviation (`|soc_T - 0.55|`) and
  thermal excursion penalties (`temp_c > 42.0` or `soc not in [0.15, 0.90]`).
- Validate on visible traces via `./val.sh`; final grading streams unseen disturbance regimes.
