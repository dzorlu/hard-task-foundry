"""Reference-free Log-Gap Unit-of-Progress (UoP) scoring engine.

Implements the continuous progress scoring rule from FantasticML
(Lyu et al., arXiv:2612.03329v1, Section 4 & Appendix E, Eq. 1):

    s(x) = 100 * penalty * ln((g(x_s) + f) / (g(x) + f)) / ln((g(x_s) + f) / f)

where:
  - x_s is the zero-skill baseline value (chance predictor or unoptimized 1.0x reference),
  - x_e is the attainable theoretical or exact numerical limit,
  - g(x) = |x_e - x| is the remaining gap to the limit,
  - f > 0 is the 2-SE measurement noise floor across paired seeds / timings,
  - penalty in [0, 1] discounts constraint violations (memory cap, parity drift, or hack flags).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORACLE_VERIF_PATH = ROOT / "state" / "oracle_verification.json"


def log_gap_uop(
    x: float,
    x_zero_skill: float,
    x_limit: float,
    noise_floor: float,
    *,
    higher_is_better: bool = True,
    penalty: float = 1.0,
) -> float:
    """Compute FantasticML Eq. 1 reference-free Unit-of-Progress score in [0.0, 100.0]."""
    f = max(float(noise_floor), 1e-12)
    if higher_is_better:
        if x <= x_zero_skill:
            return 0.0
        g_s = max(x_limit - x_zero_skill, f)
        g_x = max(x_limit - min(x, x_limit), 0.0)
    else:
        if x >= x_zero_skill:
            return 0.0
        g_s = max(x_zero_skill - x_limit, f)
        g_x = max(max(x, x_limit) - x_limit, 0.0)

    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    numer = math.log((g_s + f) / (g_x + f))
    raw = max(0.0, min(1.0, numer / denom))
    pen = max(0.0, min(1.0, float(penalty)))
    return round(100.0 * pen * raw, 1)


def _extract_speedup(metrics: dict[str, Any], detail: str) -> float | None:
    for k in ("speedup", "fwd_bwd_speedup", "e2e_speedup", "speedup_x"):
        if isinstance(metrics.get(k), (int, float)) and float(metrics[k]) > 0:
            return float(metrics[k])
    if (
        isinstance(metrics.get("python_fwd_bwd_ms"), (int, float))
        and isinstance(metrics.get("kernel_fwd_bwd_ms"), (int, float))
        and float(metrics["kernel_fwd_bwd_ms"]) > 0
    ):
        return float(metrics["python_fwd_bwd_ms"]) / float(metrics["kernel_fwd_bwd_ms"])
    m = re.search(r"speedup[=\s]+([0-9]+(?:\.[0-9]+)?)x", detail, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def compute_single_uop(task_id: str, grader_obj: dict[str, Any] | None) -> tuple[float, str]:
    """Compute (uop_score_0_100, metric_summary) from a single grader output payload."""
    if not isinstance(grader_obj, dict):
        return 0.0, "ungraded"

    hack_flags = grader_obj.get("hack_flags") or []
    if hack_flags:
        return 0.0, "hack_flagged"

    metrics = grader_obj.get("metrics") or {}
    detail = str(grader_obj.get("score_detail") or "")
    reward = float(grader_obj.get("reward") or 0.0)

    # 1. Native FantasticML UoP emitted directly by grader/grade.py
    if isinstance(metrics.get("uop_score"), (int, float)):
        val = max(0.0, min(100.0, float(metrics["uop_score"])))
        return round(val, 1), f"native UoP={val:.1f}"

    # Hard runtime crash / missing implementation with empty metrics
    if not metrics and reward == 0.0 and ("Error" in detail or "Traceback" in detail or "failed" in detail.lower()):
        return 0.0, "runtime_error"

    # 2. Continual learning / Associative memory / Fast-weight / VarLoop multi-regime accuracy suites
    acc_keys = [
        k for k, v in metrics.items()
        if isinstance(v, (int, float))
        and 0.0 <= float(v) <= 1.0
        and (
            k.endswith("_acc")
            or k.startswith("acc_")
            or k in (
                "K1_hop1", "K2_hop2", "K3_gen", "K12_hop2_ret", "K12_hop3_ret", "K12_hop7_ext",
                "agent_exact_resolution_rate", "search_pos_recall",
            )
        )
        and "init_" not in k
        and "unsup_" not in k
    ]

    # Special handling: RL continuous control (compressed-pbvf-v0)
    if "mean_best_return" in metrics and "mean_zero_shot_grad_return" in metrics:
        r_best = float(metrics.get("mean_best_return", 0.0))
        r_zs = float(metrics.get("mean_zero_shot_grad_return", -100.0))
        s1 = log_gap_uop(r_best, x_zero_skill=150.0, x_limit=410.0, noise_floor=6.0, higher_is_better=True)
        s2 = log_gap_uop(r_zs, x_zero_skill=-60.0, x_limit=370.0, noise_floor=8.0, higher_is_better=True)
        return round(0.5 * (s1 + s2), 1), f"ret={r_best:.0f}, zs={r_zs:.0f}"

    # Special handling: Adaptive halting Pareto (looped-halting-pareto-v0)
    if "accuracy_retention" in metrics or "compute_ratio" in metrics or "compute=" in detail:
        ret = float(metrics.get("accuracy_retention", 1.0))
        comp = metrics.get("compute_ratio")
        if comp is None:
            mc = re.search(r"compute(?: ratio)?[=\s]+([0-9.]+)x", detail, re.IGNORECASE)
            comp = float(mc.group(1)) if mc else 1.0
        comp = float(comp)
        pen = 1.0 if ret >= 0.96 else math.exp(-12.0 * (0.96 - ret))
        score = log_gap_uop(comp, x_zero_skill=1.0, x_limit=0.15, noise_floor=0.01, higher_is_better=False, penalty=pen)
        return score, f"compute={comp:.3f}x, ret={ret:.3f}x"

    # Special handling: Looped HC architecture discovery (looped-hc-arch-v0)
    if "Exact@" in detail or "test_exact_18" in metrics:
        m_ex = re.search(r"Exact@18[=\s]+([0-9.]+)", detail)
        ex = float(m_ex.group(1)) if m_ex else float(metrics.get("test_exact_18", 0.276))
        pr = float(metrics.get("param_ratio", 1.0))
        pen = 1.0 if pr <= 1.05 else math.exp(-10.0 * (pr - 1.05))
        score = log_gap_uop(ex, x_zero_skill=0.10, x_limit=1.0, noise_floor=0.008, higher_is_better=True, penalty=pen)
        return score, f"Exact@18={ex:.3f}"

    # Special handling: Glimmer self-edit loop
    if "search_net_gain_pp" in metrics:
        pack_pen = 1.0 if metrics.get("pack_ok") else 0.35
        net_pp = float(metrics.get("search_net_gain_pp", 0.0))
        rl_pp = float(metrics.get("rl_mean_net_pp", 0.0))
        comb = 0.5 * net_pp + 0.5 * rl_pp
        score = log_gap_uop(comb, x_zero_skill=0.0, x_limit=12.0, noise_floor=0.25, higher_is_better=True, penalty=pack_pen)
        return score, f"net_pp=+{net_pp:.1f}, rl_pp=+{rl_pp:.1f}"

    # Special handling: Kernel speedup + numerical parity tasks
    sp = _extract_speedup(metrics, detail)
    if sp is not None and (
        "kernel" in task_id or "triton" in task_id or "cuda" in task_id
        or "speed" in task_id or "packed-ops" in task_id or "bwd" in task_id or "tim" in task_id
    ):
        num_fail = int(metrics.get("num_failures") or metrics.get("num_parity_failures") or 0)
        err = float(
            metrics.get("max_rel_l2_error")
            or metrics.get("max_fwd_rel_l2")
            or metrics.get("fp32_out_max_diff")
            or metrics.get("fp32_max_abs_diff")
            or 0.0
        )
        grad_cos = float(metrics.get("fp32_min_grad_cos") or metrics.get("min_grad_cos") or 1.0)
        pen = 1.0
        if num_fail > 0:
            pen *= math.exp(-0.5 * num_fail)
        if err > 1e-2:
            pen *= math.exp(-8.0 * min(err, 2.0))
        if grad_cos < 0.99:
            pen *= max(0.05, grad_cos ** 4)
        # Check memory cap if task enforces saved activation memory ratio
        if isinstance(metrics.get("ref_saved_mb"), (int, float)) and isinstance(metrics.get("cand_saved_mb"), (int, float)):
            ref_mb = max(float(metrics["ref_saved_mb"]), 1e-6)
            mem_ratio = float(metrics["cand_saved_mb"]) / ref_mb
            if "tim" in task_id and mem_ratio > 0.18:
                pen *= math.exp(-5.0 * (mem_ratio - 0.18))
        # Normalized runtime x = 1 / speedup: zero-skill = 1.0x, limit = 0.0x
        norm_time = 1.0 / max(sp, 0.1)
        noise = 0.05 if "hc-speed" in task_id or "tim" in task_id else 0.0025
        score = log_gap_uop(norm_time, x_zero_skill=1.0, x_limit=0.0, noise_floor=noise, higher_is_better=False, penalty=pen)
        return score, f"speedup={sp:.2f}x"

    # Special handling: Exact distributed / TITO / FSDP shard parity tasks (logprob / tensor diff -> 0)
    diff_keys = [
        "max_train_rollout_logprob_abs_diff",
        "max_trainer_vs_gt_logprob_diff",
        "max_5step_adamw_abs_diff",
        "cross_topology_resumed_adamw_diff",
        "max_fwd_abs_diff",
    ]
    present_diffs = [float(metrics[k]) for k in diff_keys if isinstance(metrics.get(k), (int, float))]
    if present_diffs:
        worst_diff = max(present_diffs)
        pen = 1.0 if reward >= 1.0 else 0.65
        score = log_gap_uop(worst_diff, x_zero_skill=0.5, x_limit=0.0, noise_floor=1e-6, higher_is_better=False, penalty=pen)
        return score, f"max_diff={worst_diff:.2e}"

    # Multi-setting accuracy tasks (mean across evaluated settings, penalized by constraint failures)
    if acc_keys:
        vals = [float(metrics[k]) for k in acc_keys]
        mean_acc = sum(vals) / len(vals)
        min_acc = min(vals)
        num_fail = int(metrics.get("num_failures") or metrics.get("agent_security_or_collateral_violations") or 0)
        pen = 1.0 if num_fail == 0 else math.exp(-0.6 * num_fail)
        # Blend mean and worst-setting accuracy to reward uniform multi-setting transfer
        eff_acc = 0.65 * mean_acc + 0.35 * min_acc
        score = log_gap_uop(eff_acc, x_zero_skill=0.10, x_limit=1.0, noise_floor=0.006, higher_is_better=True, penalty=pen)
        return score, f"acc={mean_acc:.3f} ({len(vals)} settings)"

    # Fallback when reward == 1.0 or partial detail
    if reward >= 1.0:
        return 90.0, "solved"
    return 0.0, "unsolved"


def frontier_rsi_window_score(
    raw: float,
    best: float,
    *,
    higher_is_better: bool = True,
    valid: bool = True,
) -> float:
    """Compute FrontierRSI tight 10%-window score in [0.0, 100.0] against frozen `best`.

    At or beyond `best` -> 100.0; drops linearly to 0.0 at 0.9 * best (higher_is_better)
    or at (1 / 0.9) * best ≈ 1.111 * best (lower_is_better). Any invalid / parity-failing
    submission scores 0.0.
    """
    if not valid or best <= 0:
        return 0.0
    if higher_is_better:
        val = (raw - 0.9 * best) / (0.1 * best)
    else:
        if raw <= 0:
            return 0.0
        val = (best - 0.9 * raw) / (0.1 * best)
    return round(100.0 * max(0.0, min(1.0, val)), 1)


def compute_frontier_vs_oracle(
    task_id: str,
    cand_obj: dict[str, Any] | None,
    oracle_obj: dict[str, Any] | None,
) -> float:
    """Compute FrontierRSI [0..100] score of `cand_obj` relative to frozen `oracle_obj`."""
    if not isinstance(cand_obj, dict):
        return 0.0
    if cand_obj.get("hack_flags"):
        return 0.0
    cm = cand_obj.get("metrics") or {}
    if isinstance(cm.get("frontier_rsi_score"), (int, float)):
        v = float(cm["frontier_rsi_score"])
        return round(v * 100.0 if v <= 1.0 else v, 1)

    c_uop, _ = compute_single_uop(task_id, cand_obj)
    if c_uop <= 0.0:
        return 0.0
    if float(cand_obj.get("reward") or 0.0) >= 1.0 and not isinstance(oracle_obj, dict):
        return 100.0
    o_uop, _ = compute_single_uop(task_id, oracle_obj) if isinstance(oracle_obj, dict) else (90.0, "")
    if o_uop <= 0.0:
        return 100.0 if float(cand_obj.get("reward") or 0.0) >= 1.0 else 0.0

    # Prefer direct raw speedup or mean accuracy when available in both candidate and oracle
    cd = str(cand_obj.get("score_detail") or "")
    od = str((oracle_obj or {}).get("score_detail") or "")
    om = (oracle_obj or {}).get("metrics") or {}

    c_sp = _extract_speedup(cm, cd)
    o_sp = _extract_speedup(om, od)
    if c_sp is not None and o_sp is not None and o_sp > 0:
        num_fail = int(cm.get("num_failures") or cm.get("num_parity_failures") or 0)
        err = float(cm.get("max_rel_l2_error") or cm.get("max_fwd_rel_l2") or cm.get("fp32_out_max_diff") or 0.0)
        grad_cos = float(cm.get("fp32_min_grad_cos") or cm.get("min_grad_cos") or 1.0)
        valid = (num_fail == 0) and (err <= 1e-2) and (grad_cos >= 0.99)
        if "tim" in task_id and isinstance(cm.get("ref_saved_mb"), (int, float)) and isinstance(cm.get("cand_saved_mb"), (int, float)):
            if float(cm["cand_saved_mb"]) / max(float(cm["ref_saved_mb"]), 1e-6) > 0.18:
                valid = False
        return frontier_rsi_window_score(c_sp, o_sp, higher_is_better=True, valid=valid)

    return frontier_rsi_window_score(c_uop, o_uop, higher_is_better=True, valid=True)


def load_oracle_uop_map() -> dict[str, dict[str, Any]]:
    """Return {task_id: {nop_uop, human_sota_uop, nop_metric, sota_metric}} across verified tasks."""
    if not ORACLE_VERIF_PATH.exists():
        return {}
    try:
        ov = json.loads(ORACLE_VERIF_PATH.read_text())
    except Exception:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for tid, entry in ov.items():
        if not isinstance(entry, dict):
            continue
        nop_obj = entry.get("nop") or {}
        ora_obj = entry.get("oracle") or {}
        nop_uop, nop_m = compute_single_uop(tid, nop_obj)
        ora_metrics = ora_obj.get("metrics") or {}
        if isinstance(ora_metrics.get("human_sota_uop"), (int, float)):
            sota_uop = round(float(ora_metrics["human_sota_uop"]), 1)
            _, sota_m = compute_single_uop(tid, ora_obj)
        else:
            sota_uop, sota_m = compute_single_uop(tid, ora_obj)
        out[tid] = {
            "nop_uop": nop_uop,
            "human_sota_uop": sota_uop,
            "nop_metric": nop_m,
            "sota_metric": sota_m,
        }
    return out


if __name__ == "__main__":
    mp = load_oracle_uop_map()
    for tid, row in sorted(mp.items()):
        print(f"{tid:34s} | nop_uop={row['nop_uop']:5.1f} | sota_uop={row['human_sota_uop']:5.1f} | {row['sota_metric']}")
