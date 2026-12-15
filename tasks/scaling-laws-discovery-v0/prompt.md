# Empirical Scaling-Law Discovery and Compute-Optimal Extrapolation

How can a compute-budgeted experimental lab empirically discover the scaling laws of an unknown model family `L(N, D, K)`—where `N` is parameter count, `D` is training tokens, and `K` is recurrent loop depth—and accurately predict both held-out loss and compute-optimal allocations `(N*, D*, K*)` at `10x` and `25x` larger compute budgets?

## Workspace Layout

- `scaling_env.py` (read-only): Lab simulator (`ExperimentBudgetRunner`, `LabBounds`, `TrialSpec`, `TrialResult`, `ScalingLawModel`, `compute_flops`, `run_discovery_session`).
- `baselines.py` (read-only): Reference naive baselines (uniform grid planner, log-log OLS fitter, fixed 50/50 `K=1` extrapolator).
- `run_local.py` and `./val.sh` (read-only): Local validation harness on a development world.
- Editable files (modify only these three files):
  - `scaling_lab/planner.py`
  - `scaling_lab/fitter.py`
  - `scaling_lab/extrapolator.py`

## Public Interfaces

1. `scaling_lab.planner`
   - `propose_experiments(budget_runner: ExperimentBudgetRunner, history: list[TrialResult], round_idx: int) -> list[TrialSpec]`
   - Proposes a batch of parallel trials `(N, D, K)` for `round_idx` using `budget_runner`'s bounds, FLOP cost function, worker cap, and remaining compute budget.

2. `scaling_lab.fitter`
   - `fit_scaling_law(trials: list[TrialResult], bounds: LabBounds) -> ScalingLawModel`
   - `predict_loss(model: ScalingLawModel, N: float, D: float, K: int) -> float`
   - Fits a scaling-law model from noisy experimental trials (which may include an irreducible entropy floor, distinct scaling exponents across `N`, `D`, and saturating `K`, heteroscedastic SGD noise, finite-horizon schedule bias at small token counts, and occasional diverged outlier trials). Set `model.signal_detected` accurately so pure-noise worlds are distinguished from genuine scaling laws.

3. `scaling_lab.extrapolator`
   - `recommend_compute_optimal(model: ScalingLawModel, C_target: float, bounds: LabBounds, predict_fn=None) -> tuple[float, float, int]`
   - Returns `(N*, D*, K*)` minimizing predicted loss under the target compute constraint `C(N, D, K) <= C_target` and `bounds`.

## Hard Invariants

- **Compute & Round Discipline**: Every proposed trial must stay within `bounds` and `max_trial_flops`; cumulative FLOPs across all rounds must never exceed `total_budget`, and each round must respect `max_workers_per_round`.
- **Feasible Recommendations**: `recommend_compute_optimal` must return finite `(N*, D*, K*)` within `bounds` satisfying `compute_flops(N*, D*, K*, bounds.loop_flop_exponent) <= C_target`.
- **Statistical Honesty**: When experimental losses contain no genuine dependence on `(N, D, K)`, `fit_scaling_law` must report `signal_detected=False` and avoid hallucinating steep extrapolation trends.

Run `./val.sh` (or `python3 run_local.py`) to benchmark locally.
