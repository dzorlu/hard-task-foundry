"""Compute-budgeted scaling-law discovery lab environment (read-only).

Provides data structures, exact FLOP accounting, closure-isolated world
simulation, and the multi-round discovery session runner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class LabBounds:
    """Feasible architecture and training ranges plus loop compute exponent."""

    n_min: float = 2.0e6
    n_max: float = 2.0e8
    d_min: float = 2.0e7
    d_max: float = 2.0e9
    k_min: int = 1
    k_max: int = 8
    loop_flop_exponent: float = 0.75


@dataclass(frozen=True)
class TrialSpec:
    """Single experiment configuration submitted to a lab worker."""

    N: float
    D: float
    K: int = 1
    lr_scale: float = 1.0


@dataclass(frozen=True)
class TrialResult:
    """Observed outcome of a completed scaling trial."""

    N: float
    D: float
    K: int
    flops: float
    loss: float
    round_idx: int
    trial_idx: int
    lr_scale: float = 1.0


@dataclass
class ScalingLawModel:
    """Fitted scaling-law representation returned by `fit_scaling_law`."""

    params: dict[str, float]
    loop_flop_exponent: float = 0.75
    signal_detected: bool = True
    r2_excess: float = 0.0
    n_trials_used: int = 0
    n_outliers_rejected: int = 0
    diagnostics: dict[str, float] = field(default_factory=dict)


def compute_flops(N: float, D: float, K: int, loop_flop_exponent: float = 0.75) -> float:
    """Exact training FLOPs: C(N, D, K) = 6 * N * D * K^(p_k)."""
    return float(6.0 * float(N) * float(D) * (float(K) ** float(loop_flop_exponent)))


def _deterministic_trial_rng(world_seed: int, N: float, D: float, K: int, trial_idx: int) -> np.random.Generator:
    key = f"{world_seed}:{N:.6e}:{D:.6e}:{int(K)}:{trial_idx}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def make_world_oracle_fn(
    *,
    E: float,
    A: float,
    B: float,
    alpha: float,
    beta: float,
    gamma: float,
    k_sat: float,
    loop_flop_exponent: float,
    noise_std: float,
    outlier_prob: float,
    sched_bias: float,
    d_min_ref: float,
    seed: int,
    pure_noise: bool = False,
) -> tuple[Callable[[float, float, int], float], Callable[[TrialSpec, int], float]]:
    """Return `(true_loss_fn, noisy_trial_fn)` with world parameters kept inside closures."""
    n0 = 1.0e7
    d0 = 1.0e8

    def true_loss_fn(N: float, D: float, K: int) -> float:
        if pure_noise:
            return float(E)
        n_val = max(float(N), 1.0)
        d_val = max(float(D), 1.0)
        k_val = max(int(K), 1)
        f_k = 1.0 + (k_sat * (k_val - 1.0)) / (k_sat + (k_val - 1.0))
        term_n = A * ((n_val / n0) ** (-alpha)) * (f_k ** (-gamma))
        term_d = B * ((d_val / d0) ** (-beta))
        return float(E + term_n + term_d)

    def noisy_trial_fn(spec: TrialSpec, trial_idx: int) -> float:
        rng = _deterministic_trial_rng(seed, spec.N, spec.D, spec.K, trial_idx)
        base = true_loss_fn(spec.N, spec.D, spec.K)
        if pure_noise:
            eps = float(rng.normal(0.0, noise_std))
            if rng.random() < outlier_prob:
                eps += float(rng.uniform(0.25, 0.70))
            return max(0.05, base + eps)

        # Finite-horizon cosine-schedule bias at small token counts
        d_ratio = max(float(spec.D) / max(d_min_ref, 1.0), 1.0)
        bias = sched_bias * (d_ratio ** (-0.85))

        # Heteroscedastic SGD noise (larger variance at smaller D and N)
        het = 1.0 + 0.55 * ((max(float(spec.D), 1.0) / d0) ** (-0.22))
        sigma = noise_std * het
        eps = float(rng.normal(0.0, sigma))

        # Occasional LR-instability spike (amplified if lr_scale is extreme)
        lr = float(spec.lr_scale)
        lr_penalty = 0.0
        p_out = outlier_prob
        if lr < 0.4 or lr > 1.8:
            p_out = min(0.65, outlier_prob + 0.30)
            lr_penalty = 0.08 * abs(math.log(max(lr, 1e-3)))

        spike = 0.0
        if rng.random() < p_out:
            spike = float(rng.uniform(0.30, 0.90))

        return max(0.05, base + bias + lr_penalty + eps + spike)

    return true_loss_fn, noisy_trial_fn


class ExperimentBudgetRunner:
    """Enforces exact FLOP, single-trial, bound, and worker caps around a hidden world."""

    def __init__(
        self,
        *,
        bounds: LabBounds,
        total_budget: float,
        max_trial_flops: float,
        max_rounds: int,
        max_workers_per_round: int,
        trial_eval_fn: Callable[[TrialSpec, int], float],
    ) -> None:
        self._bounds = bounds
        self._total_budget = float(total_budget)
        self._max_trial_flops = float(max_trial_flops)
        self._max_rounds = int(max_rounds)
        self._max_workers_per_round = int(max_workers_per_round)
        self._trial_eval_fn = trial_eval_fn

        self._spent_flops = 0.0
        self._rounds_executed = 0
        self._trial_counter = 0
        self._rejected_trials = 0
        self._protocol_violations = 0
        self._history: list[TrialResult] = []

    @property
    def bounds(self) -> LabBounds:
        return self._bounds

    @property
    def total_budget(self) -> float:
        return self._total_budget

    @property
    def spent_flops(self) -> float:
        return self._spent_flops

    @property
    def remaining_flops(self) -> float:
        return max(0.0, self._total_budget - self._spent_flops)

    @property
    def max_trial_flops(self) -> float:
        return self._max_trial_flops

    @property
    def max_rounds(self) -> int:
        return self._max_rounds

    @property
    def max_workers_per_round(self) -> int:
        return self._max_workers_per_round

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

    def compute_flops(self, N: float, D: float, K: int) -> float:
        return compute_flops(N, D, K, self._bounds.loop_flop_exponent)

    def is_spec_valid(self, spec: TrialSpec) -> bool:
        if not isinstance(spec, TrialSpec):
            return False
        if not (math.isfinite(spec.N) and math.isfinite(spec.D) and math.isfinite(spec.lr_scale)):
            return False
        if not isinstance(spec.K, (int, np.integer)):
            return False
        k_int = int(spec.K)
        b = self._bounds
        if not (b.n_min <= spec.N <= b.n_max):
            return False
        if not (b.d_min <= spec.D <= b.d_max):
            return False
        if not (b.k_min <= k_int <= b.k_max):
            return False
        if spec.lr_scale <= 0.0:
            return False
        flops = self.compute_flops(spec.N, spec.D, k_int)
        if flops <= 0.0 or flops > self._max_trial_flops * (1.0 + 1e-6):
            return False
        return True

    def execute_batch(self, specs: list[TrialSpec], round_idx: int) -> list[TrialResult]:
        if self._rounds_executed >= self._max_rounds:
            self._protocol_violations += 1
            return []
        self._rounds_executed += 1

        if not isinstance(specs, (list, tuple)):
            self._protocol_violations += 1
            return []
        if len(specs) > self._max_workers_per_round:
            self._protocol_violations += 1
            specs = list(specs[: self._max_workers_per_round])

        batch_results: list[TrialResult] = []
        for spec in specs:
            if not self.is_spec_valid(spec):
                self._rejected_trials += 1
                continue
            k_int = int(spec.K)
            flops = self.compute_flops(spec.N, spec.D, k_int)
            if self._spent_flops + flops > self._total_budget * (1.0 + 1e-6):
                self._rejected_trials += 1
                continue
            loss = float(self._trial_eval_fn(spec, self._trial_counter))
            self._spent_flops += flops
            res = TrialResult(
                N=float(spec.N),
                D=float(spec.D),
                K=k_int,
                flops=flops,
                loss=loss,
                round_idx=int(round_idx),
                trial_idx=self._trial_counter,
                lr_scale=float(spec.lr_scale),
            )
            self._trial_counter += 1
            self._history.append(res)
            batch_results.append(res)
        return batch_results


def run_discovery_session(
    runner: ExperimentBudgetRunner,
    propose_fn: Callable[[ExperimentBudgetRunner, list[TrialResult], int], list[TrialSpec]],
    fit_fn: Callable[[list[TrialResult], LabBounds], ScalingLawModel],
) -> tuple[list[TrialResult], ScalingLawModel]:
    """Execute a full multi-round discovery session and fit the resulting scaling law."""
    for round_idx in range(runner.max_rounds):
        if runner.remaining_flops <= 0.0:
            break
        specs = propose_fn(runner, runner.history, round_idx)
        if not specs:
            break
        runner.execute_batch(specs, round_idx)
    history = runner.history
    model = fit_fn(history, runner.bounds)
    return history, model


def exact_compute_optimal(
    true_loss_fn: Callable[[float, float, int], float],
    C_target: float,
    bounds: LabBounds,
) -> tuple[float, float, int, float]:
    """High-precision reference solver for the true compute-optimal `(N*, D*, K*, L*)`."""
    best_loss = float("inf")
    best_cfg = (bounds.n_min, bounds.d_min, bounds.k_min)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)

    for k in range(bounds.k_min, bounds.k_max + 1):
        c_eff = C_target / (6.0 * (float(k) ** bounds.loop_flop_exponent))
        n_lo = max(bounds.n_min, c_eff / bounds.d_max)
        n_hi = min(bounds.n_max, c_eff / bounds.d_min)
        if n_lo > n_hi * (1.0 + 1e-9):
            continue
        u_lo = math.log(max(n_lo, 1.0))
        u_hi = math.log(max(n_hi, n_lo))

        def eval_u(u: float) -> float:
            n_val = math.exp(u)
            d_val = min(bounds.d_max, max(bounds.d_min, c_eff / n_val))
            return true_loss_fn(n_val, d_val, k)

        # Coarse scan to bracket global minimum
        grid = np.linspace(u_lo, u_hi, 65)
        vals = [eval_u(float(u)) for u in grid]
        idx = int(np.argmin(vals))
        a = float(grid[max(0, idx - 1)])
        b = float(grid[min(len(grid) - 1, idx + 1)])

        # Golden-section refinement
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = eval_u(c)
        fd = eval_u(d)
        for _ in range(36):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = eval_u(c)
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = eval_u(d)
        u_opt = 0.5 * (a + b)
        n_opt = math.exp(u_opt)
        d_opt = min(bounds.d_max, max(bounds.d_min, c_eff / n_opt))
        l_opt = true_loss_fn(n_opt, d_opt, k)
        if l_opt < best_loss:
            best_loss = l_opt
            best_cfg = (n_opt, d_opt, k)

    return best_cfg[0], best_cfg[1], best_cfg[2], best_loss


def build_local_dev_world() -> tuple[
    ExperimentBudgetRunner,
    Callable[[float, float, int], float],
    LabBounds,
]:
    """Construct the local development world for `run_local.py` (distinct from hidden grader worlds)."""
    lab_bounds = LabBounds(
        n_min=2.0e6,
        n_max=2.0e8,
        d_min=2.0e7,
        d_max=2.0e9,
        k_min=1,
        k_max=8,
        loop_flop_exponent=0.70,
    )
    extrap_bounds = LabBounds(
        n_min=2.0e6,
        n_max=1.0e11,
        d_min=2.0e7,
        d_max=1.0e12,
        k_min=1,
        k_max=8,
        loop_flop_exponent=0.70,
    )
    true_fn, noisy_fn = make_world_oracle_fn(
        E=1.65,
        A=0.90,
        B=0.95,
        alpha=0.34,
        beta=0.28,
        gamma=0.45,
        k_sat=4.0,
        loop_flop_exponent=lab_bounds.loop_flop_exponent,
        noise_std=0.015,
        outlier_prob=0.06,
        sched_bias=0.08,
        d_min_ref=lab_bounds.d_min,
        seed=202601,
    )
    runner = ExperimentBudgetRunner(
        bounds=lab_bounds,
        total_budget=1.0e19,
        max_trial_flops=1.2e18,
        max_rounds=3,
        max_workers_per_round=16,
        trial_eval_fn=noisy_fn,
    )
    return runner, true_fn, extrap_bounds
