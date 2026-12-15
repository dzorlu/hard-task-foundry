# Compute-Budgeted Multi-Worker Ablation Matrix & Pareto Discovery

Design and execute a multi-round parallel ablation study over four binary architectural toggles `(f0, f1, f2, f3)` under a fixed GPU-hour budget to accurately identify causal main effects, `2x2` pairwise synergies, and the compute-constrained held-out OOD Pareto frontier and winner.

## Workspace Layout

- `ablation_env.py` (read-only): Experiment simulator and dataclasses (`TrialRequest`, `TrialResult`, `AttributionReport`, `WinnerDecision`, `AblationRunner`, `run_ablation_session`, `ALL_CONFIGS`).
- `baselines.py` (read-only): Reference naive baselines (unpaired random scheduler, naive group-mean attribution, raw in-distribution proxy selector).
- `run_local.py` and `./val.sh` (read-only): Local validation harness on a development world.
- Editable files (modify only these three files):
  - `ablation_lab/scheduler.py`
  - `ablation_lab/attribution.py`
  - `ablation_lab/pareto_select.py`

## Public Interfaces

1. `ablation_lab.scheduler`
   - `propose_ablation_batch(runner: AblationRunner, history: list[TrialResult], round_idx: int) -> list[TrialRequest]`
   - Proposes a parallel batch of `(config, seed)` trials for `round_idx` using `runner`'s cost profiler, feasibility checks, worker cap, and remaining GPU-hour budget. Runs share per-seed difficulty variance when evaluated on the same seed, plus per-run SGD noise and occasional diverged or corrupted outlier runs.

2. `ablation_lab.attribution`
   - `estimate_effects(history: list[TrialResult]) -> AttributionReport`
   - Estimates held-out OOD main effects `(m0, m1, m2, m3)`, all six `2x2` pairwise interaction deltas, `top_interaction = (i, j, delta)`, `significant_factors`, and `any_signal_detected`.

3. `ablation_lab.pareto_select`
   - `select_pareto_winner(history: list[TrialResult], report: AttributionReport, max_flops: float, max_mem_mb: float) -> WinnerDecision`
   - Returns the constrained OOD winner `best_config` and the feasible non-dominated `(flops_g, ood_score)` `pareto_frontier` (sorted by ascending `flops_g`), without being misled by in-distribution proxy traps or infeasible architectures.

## Hard Invariants

- **Budget & Round Discipline**: Every batch must contain at most `runner.max_workers_per_round` valid binary 4-tuples, stay within `runner.budget_gpu_hours`, and respect `runner.max_rounds`.
- **Constraint Feasibility**: `best_config` and every configuration in `pareto_frontier` must satisfy `flops_g <= max_flops` and `mem_mb <= max_mem_mb`.
- **Statistical Honesty**: On a pure-noise world where all 16 configurations have identical true expected OOD performance, `estimate_effects` must report `any_signal_detected=False` and an empty `significant_factors` list.

Run `./val.sh` (or `python3 run_local.py`) to benchmark locally.
