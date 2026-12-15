"""Local validation harness for `ablation-matrix-planner-v0` (read-only)."""
from __future__ import annotations

import json
import time

import numpy as np

from ablation_env import (
    ALL_PAIRS,
    build_local_dev_world,
    run_ablation_session,
)
from ablation_lab import (
    estimate_effects,
    propose_ablation_batch,
    select_pareto_winner,
)
from baselines import (
    baseline_proxy_selector,
    baseline_random_scheduler,
    baseline_unpaired_attribution,
)


def _frontier_f1(pred: list[tuple[int, int, int, int]], truth: list[tuple[int, int, int, int]]) -> float:
    p_set = set(pred)
    t_set = set(truth)
    if not p_set or not t_set:
        return 0.0
    inter = len(p_set & t_set)
    prec = inter / len(p_set)
    rec = inter / len(t_set)
    if prec + rec <= 0.0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def evaluate_pipeline(label: str, sched_fn, attr_fn, pareto_fn) -> dict:
    runner, true_ood_fn, cost_fn, meta = build_local_dev_world()
    history, report, decision = run_ablation_session(runner, sched_fn, attr_fn, pareto_fn)

    best_cfg = decision.best_config
    flops, mem, _ = cost_fn(best_cfg)
    feasible = flops <= runner.max_flops + 1e-9 and mem <= runner.max_mem_mb + 1e-9
    regret = (
        max(0.0, float(meta["true_best_ood"]) - float(true_ood_fn(best_cfg)))
        if feasible
        else 1.0
    )

    frontier_feasible = all(
        cost_fn(c)[0] <= runner.max_flops + 1e-9 and cost_fn(c)[1] <= runner.max_mem_mb + 1e-9
        for c in decision.pareto_frontier
    )
    f1 = _frontier_f1(decision.pareto_frontier, meta["true_frontier"]) if frontier_feasible else 0.0

    true_main = meta["main_ood"]
    main_mae = float(np.mean([abs(report.main_effects[i] - true_main[i]) for i in range(4)]))
    true_pair = meta["pair_ood"]
    pair_mae = float(
        np.mean([abs(report.pairwise_interactions.get(p, 0.0) - true_pair.get(p, 0.0)) for p in ALL_PAIRS])
    )
    top_i, top_j, top_delta = report.top_interaction

    return {
        "label": label,
        "n_trials": len(history),
        "budget_util": round(runner.spent_gpu_hours / runner.budget_gpu_hours, 4),
        "rejected_trials": runner.rejected_trials,
        "protocol_violations": runner.protocol_violations,
        "best_config": list(best_cfg),
        "true_best_config": list(meta["true_best_config"]),
        "feasible": feasible,
        "winner_ood_regret": round(regret, 5),
        "pareto_frontier_f1": round(f1, 4),
        "main_effect_mae": round(main_mae, 5),
        "pairwise_mae": round(pair_mae, 5),
        "top_interaction": [int(top_i), int(top_j), round(float(top_delta), 5)],
        "significant_factors": list(report.significant_factors),
        "any_signal_detected": bool(report.any_signal_detected),
    }


def main() -> None:
    t0 = time.perf_counter()
    base = evaluate_pipeline(
        "reference_baseline",
        baseline_random_scheduler,
        baseline_unpaired_attribution,
        baseline_proxy_selector,
    )
    cand = evaluate_pipeline(
        "candidate",
        propose_ablation_batch,
        estimate_effects,
        select_pareto_winner,
    )
    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "reference_baseline": base,
        "candidate": cand,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
