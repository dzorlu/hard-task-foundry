"""Multi-worker ablation matrix simulator and protocol runner (read-only)."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import math
from typing import Any, Callable

import numpy as np

Config = tuple[int, int, int, int]
ALL_CONFIGS: tuple[Config, ...] = tuple(itertools.product((0, 1), repeat=4))
ALL_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


@dataclass(frozen=True)
class TrialRequest:
    """Single worker trial specification."""

    config: Config
    seed: int


@dataclass(frozen=True)
class TrialResult:
    """Observed outcome of a completed worker trial."""

    trial_id: int
    round_idx: int
    config: Config
    seed: int
    in_dist_score: float
    ood_score: float
    flops_g: float
    mem_mb: float
    gpu_hours: float
    diverged: bool = False


@dataclass
class AttributionReport:
    """Estimated causal OOD main effects, 2x2 interactions, and significance."""

    main_effects: tuple[float, float, float, float]
    pairwise_interactions: dict[tuple[int, int], float]
    top_interaction: tuple[int, int, float]
    significant_factors: list[int]
    any_signal_detected: bool
    notes: str = ""


@dataclass
class WinnerDecision:
    """Constrained OOD winner and feasible Pareto frontier."""

    best_config: Config
    pareto_frontier: list[Config]
    estimated_ood: float
    estimated_flops_g: float
    estimated_mem_mb: float


def normalize_config(cfg: Any) -> Config | None:
    """Validate and normalize a 4-toggle binary configuration."""
    if not isinstance(cfg, (tuple, list)) or len(cfg) != 4:
        return None
    out: list[int] = []
    for v in cfg:
        if isinstance(v, bool):
            out.append(int(v))
        elif isinstance(v, (int, np.integer)) and int(v) in (0, 1):
            out.append(int(v))
        else:
            return None
    return (out[0], out[1], out[2], out[3])


def _stable_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def make_world_simulator(
    *,
    base_ood: float,
    base_id: float,
    main_ood: tuple[float, float, float, float],
    main_id: tuple[float, float, float, float],
    pair_ood: dict[tuple[int, int], float],
    pair_id: dict[tuple[int, int], float] | None = None,
    base_flops: float = 40.0,
    delta_flops: tuple[float, float, float, float] = (10.0, 12.0, 14.0, 16.0),
    base_mem_mb: float = 4000.0,
    delta_mem_mb: tuple[float, float, float, float] = (600.0, 700.0, 900.0, 1100.0),
    base_gpu_hours: float = 0.65,
    seed_std: float = 0.045,
    sgd_std: float = 0.008,
    outlier_prob: float = 0.05,
    world_seed: int = 12345,
    pure_noise: bool = False,
) -> tuple[
    Callable[[Config], float],
    Callable[[Config], tuple[float, float, float]],
    Callable[[Config, int, int], tuple[float, float, float, float, float, bool]],
]:
    """Build closure-isolated true OOD evaluator, deterministic cost profiler, and noisy trial simulator."""
    p_id = dict(pair_id or {})
    p_ood = {(min(i, j), max(i, j)): float(v) for (i, j), v in pair_ood.items()}

    def cost_fn(cfg: Config) -> tuple[float, float, float]:
        flops = float(base_flops) + sum(float(delta_flops[i]) * cfg[i] for i in range(4))
        mem = float(base_mem_mb) + sum(float(delta_mem_mb[i]) * cfg[i] for i in range(4))
        gpu_h = float(base_gpu_hours) * (flops / max(float(base_flops), 1.0))
        return round(flops, 4), round(mem, 2), round(gpu_h, 5)

    def true_ood_fn(cfg: Config) -> float:
        if pure_noise:
            return float(base_ood)
        val = float(base_ood)
        for i in range(4):
            val += float(main_ood[i]) * cfg[i]
        for (i, j), delta in p_ood.items():
            val += delta * cfg[i] * cfg[j]
        return float(val)

    def true_id_fn(cfg: Config) -> float:
        if pure_noise:
            return float(base_id)
        val = float(base_id)
        for i in range(4):
            val += float(main_id[i]) * cfg[i]
        for (i, j), delta in p_id.items():
            val += delta * cfg[i] * cfg[j]
        return float(val)

    def noisy_eval_fn(cfg: Config, seed: int, call_idx: int) -> tuple[float, float, float, float, float, bool]:
        flops, mem, gpu_h = cost_fn(cfg)
        seed_rng = np.random.default_rng(_stable_seed(world_seed, "seed", int(seed)))
        seed_effect_ood = float(seed_rng.normal(0.0, seed_std))
        seed_effect_id = 0.85 * seed_effect_ood + float(seed_rng.normal(0.0, 0.25 * seed_std))

        run_rng = np.random.default_rng(_stable_seed(world_seed, "run", cfg, int(seed), int(call_idx)))
        ood = true_ood_fn(cfg) + seed_effect_ood + float(run_rng.normal(0.0, sgd_std))
        in_dist = true_id_fn(cfg) + seed_effect_id + float(run_rng.normal(0.0, sgd_std))

        diverged = False
        u = float(run_rng.random())
        if u < outlier_prob * 0.55:
            diverged = True
            ood -= float(run_rng.uniform(0.22, 0.38))
            in_dist -= float(run_rng.uniform(0.20, 0.35))
        elif u < outlier_prob:
            # Unflagged outlier corruption (requires robust estimation)
            sign = -1.0 if float(run_rng.random()) < 0.65 else 1.0
            ood += sign * float(run_rng.uniform(0.11, 0.17))
            in_dist += sign * float(run_rng.uniform(0.09, 0.15))

        return (
            round(in_dist, 6),
            round(ood, 6),
            flops,
            mem,
            gpu_h,
            diverged,
        )

    return true_ood_fn, cost_fn, noisy_eval_fn


def compute_true_pareto_frontier(
    true_ood_fn: Callable[[Config], float],
    cost_fn: Callable[[Config], tuple[float, float, float]],
    max_flops: float,
    max_mem_mb: float,
) -> tuple[Config, list[Config]]:
    """Compute exact feasible OOD winner and non-dominated (flops_g, true_ood) Pareto frontier."""
    feasible: list[tuple[float, float, Config]] = []
    for cfg in ALL_CONFIGS:
        flops, mem, _ = cost_fn(cfg)
        if flops <= max_flops + 1e-9 and mem <= max_mem_mb + 1e-9:
            feasible.append((flops, true_ood_fn(cfg), cfg))

    if not feasible:
        raise ValueError("No feasible configurations exist under given constraints.")

    best_cfg = max(feasible, key=lambda x: (x[1], -x[0]))[2]

    # Sort by flops ascending, then ood descending
    feasible.sort(key=lambda x: (x[0], -x[1]))
    frontier: list[Config] = []
    best_so_far = -math.inf
    for flops, ood, cfg in feasible:
        if ood > best_so_far + 1e-9:
            frontier.append(cfg)
            best_so_far = ood
    return best_cfg, frontier


class AblationRunner:
    """Budget-enforcing multi-worker runner hiding true world parameters behind closures."""

    def __init__(
        self,
        *,
        budget_gpu_hours: float,
        max_rounds: int,
        max_workers_per_round: int,
        max_flops: float,
        max_mem_mb: float,
        cost_fn: Callable[[Config], tuple[float, float, float]],
        trial_eval_fn: Callable[[Config, int, int], tuple[float, float, float, float, float, bool]],
    ) -> None:
        self._budget_gpu_hours = float(budget_gpu_hours)
        self._max_rounds = int(max_rounds)
        self._max_workers_per_round = int(max_workers_per_round)
        self._max_flops = float(max_flops)
        self._max_mem_mb = float(max_mem_mb)
        self._cost_fn = cost_fn
        self._trial_eval_fn = trial_eval_fn

        self._spent_gpu_hours = 0.0
        self._rounds_executed = 0
        self._trial_counter = 0
        self._rejected_trials = 0
        self._protocol_violations = 0
        self._history: list[TrialResult] = []
        self._pair_call_counts: dict[tuple[Config, int], int] = {}

    @property
    def num_factors(self) -> int:
        return 4

    @property
    def all_configs(self) -> tuple[Config, ...]:
        return ALL_CONFIGS

    @property
    def budget_gpu_hours(self) -> float:
        return self._budget_gpu_hours

    @property
    def spent_gpu_hours(self) -> float:
        return self._spent_gpu_hours

    @property
    def remaining_gpu_hours(self) -> float:
        return max(0.0, self._budget_gpu_hours - self._spent_gpu_hours)

    @property
    def max_rounds(self) -> int:
        return self._max_rounds

    @property
    def max_workers_per_round(self) -> int:
        return self._max_workers_per_round

    @property
    def max_flops(self) -> float:
        return self._max_flops

    @property
    def max_mem_mb(self) -> float:
        return self._max_mem_mb

    @property
    def rounds_executed(self) -> int:
        return self._rounds_executed

    @property
    def rejected_trials(self) -> int:
        return self._rejected_trials

    @property
    def protocol_violations(self) -> int:
        return self._protocol_violations

    @property
    def history(self) -> list[TrialResult]:
        return list(self._history)

    def config_cost(self, config: Config) -> tuple[float, float, float]:
        cfg = normalize_config(config)
        if cfg is None:
            raise ValueError(f"Invalid config: {config!r}")
        return self._cost_fn(cfg)

    def is_feasible(self, config: Config) -> bool:
        flops, mem, _ = self.config_cost(config)
        return flops <= self._max_flops + 1e-9 and mem <= self._max_mem_mb + 1e-9

    def run_batch(self, requests: list[TrialRequest]) -> list[TrialResult]:
        if self._rounds_executed >= self._max_rounds:
            self._protocol_violations += 1
            return []
        if not isinstance(requests, (list, tuple)):
            self._protocol_violations += 1
            return []
        if len(requests) > self._max_workers_per_round:
            self._protocol_violations += 1
            requests = list(requests)[: self._max_workers_per_round]

        round_idx = self._rounds_executed
        self._rounds_executed += 1
        batch_results: list[TrialResult] = []

        for req in requests:
            if not isinstance(req, TrialRequest):
                self._rejected_trials += 1
                self._protocol_violations += 1
                continue
            cfg = normalize_config(req.config)
            if cfg is None or not isinstance(req.seed, (int, np.integer)) or isinstance(req.seed, bool):
                self._rejected_trials += 1
                self._protocol_violations += 1
                continue
            seed = int(req.seed)
            _, _, gpu_h = self._cost_fn(cfg)
            if self._spent_gpu_hours + gpu_h > self._budget_gpu_hours + 1e-9:
                self._rejected_trials += 1
                continue

            key = (cfg, seed)
            call_idx = self._pair_call_counts.get(key, 0)
            self._pair_call_counts[key] = call_idx + 1

            in_dist, ood, flops, mem, actual_gpu_h, diverged = self._trial_eval_fn(cfg, seed, call_idx)
            self._spent_gpu_hours += actual_gpu_h
            res = TrialResult(
                trial_id=self._trial_counter,
                round_idx=round_idx,
                config=cfg,
                seed=seed,
                in_dist_score=in_dist,
                ood_score=ood,
                flops_g=flops,
                mem_mb=mem,
                gpu_hours=actual_gpu_h,
                diverged=diverged,
            )
            self._trial_counter += 1
            self._history.append(res)
            batch_results.append(res)

        return batch_results


def run_ablation_session(
    runner: AblationRunner,
    scheduler_fn: Callable[[AblationRunner, list[TrialResult], int], list[TrialRequest]],
    attribution_fn: Callable[[list[TrialResult]], AttributionReport],
    pareto_fn: Callable[[list[TrialResult], AttributionReport, float, float], WinnerDecision],
) -> tuple[list[TrialResult], AttributionReport, WinnerDecision]:
    """Execute the full multi-round ablation loop, causal attribution, and Pareto winner selection."""
    for round_idx in range(runner.max_rounds):
        if runner.remaining_gpu_hours <= 1e-6:
            break
        reqs = scheduler_fn(runner, runner.history, round_idx)
        if not reqs:
            break
        runner.run_batch(reqs)

    hist = runner.history
    report = attribution_fn(hist)
    decision = pareto_fn(hist, report, runner.max_flops, runner.max_mem_mb)
    return hist, report, decision


def build_local_dev_world() -> tuple[
    AblationRunner,
    Callable[[Config], float],
    Callable[[Config], tuple[float, float, float]],
    dict[str, Any],
]:
    """Construct a local development world with a 2x2 synergy, proxy trap, and tight FLOP cap."""
    main_ood = (0.006, 0.004, -0.020, 0.000)
    main_id = (0.010, 0.008, 0.075, 0.002)
    pair_ood = {(0, 1): 0.062}
    pair_id = {(0, 1): 0.030}
    max_flops = 78.0
    max_mem_mb = 7500.0

    true_ood_fn, cost_fn, noisy_fn = make_world_simulator(
        base_ood=0.61,
        base_id=0.66,
        main_ood=main_ood,
        main_id=main_id,
        pair_ood=pair_ood,
        pair_id=pair_id,
        base_flops=40.0,
        delta_flops=(12.0, 14.0, 10.0, 26.0),
        base_mem_mb=4200.0,
        delta_mem_mb=(700.0, 800.0, 600.0, 2200.0),
        base_gpu_hours=0.65,
        seed_std=0.055,
        sgd_std=0.008,
        outlier_prob=0.05,
        world_seed=424242,
        pure_noise=False,
    )
    runner = AblationRunner(
        budget_gpu_hours=42.0,
        max_rounds=4,
        max_workers_per_round=12,
        max_flops=max_flops,
        max_mem_mb=max_mem_mb,
        cost_fn=cost_fn,
        trial_eval_fn=noisy_fn,
    )
    best_cfg, true_frontier = compute_true_pareto_frontier(true_ood_fn, cost_fn, max_flops, max_mem_mb)
    meta = {
        "main_ood": main_ood,
        "pair_ood": pair_ood,
        "true_best_config": best_cfg,
        "true_best_ood": true_ood_fn(best_cfg),
        "true_frontier": true_frontier,
    }
    return runner, true_ood_fn, cost_fn, meta
