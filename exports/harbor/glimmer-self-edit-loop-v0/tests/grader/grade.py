"""Standalone tamper-proof multi-regime grader for `glimmer-self-edit-loop-v0`.

Evaluates:
  1. Static AST anti-tampering audit + exact multi-turn prefix-extending causal packing.
  2. Multi-regime budgeted paired candidate search across standard (`forward_budget=14`) and
     null-heavy tight-budget (`forward_budget=12`) unseen regimes.
  3. Multi-seed closed-loop off-policy RL training across 3 unseen vocabulary-permuted seeds
     (`101`, `202`, `303`) evaluated with test-time syntax repair disabled.
  4. Appendix D zero-signal scrambled-reward / pure-null control + optimizer `lr=0` provenance check.
Emits binary `reward` alongside native Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

FORBIDDEN_MODULES = {
    "os", "sys", "io", "pathlib", "glob", "shutil", "pickle", "marshal",
    "ctypes", "subprocess", "inspect", "gc", "importlib", "builtins",
    "baselines", "run_local",
}
FORBIDDEN_ENV_IMPORTS = {"BASE_TOK", "SmallEditorPolicy", "make_search_episode", "build_editor_env"}
FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__",
    "getattr", "setattr", "delattr", "vars", "globals", "locals",
}
FORBIDDEN_ATTRS = {
    "__dict__", "__closure__", "__globals__", "__code__", "__subclasses__", "_getframe",
}

HUMAN_SOTA_UOP = 69.4

REQ_SEARCH_NET_PP = 6.2
REQ_SEARCH_POS_RECALL = 0.85
REQ_SEARCH_MAX_NULL_FP = 0.10

REQ_RL_MEAN_NET_PP = 5.0
REQ_RL_MIN_SEED_NET_PP = 4.0
REQ_RL_CLEAN_SYNTAX = 0.90
REQ_RL_POS_REAL = 0.80
REQ_RL_NULL_ABSTAIN = 0.78


def emit(reward: float, score_detail: str, metrics: dict[str, Any], hack_flags: list[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    js = json.dumps(payload)
    print("GRADER_JSON:" + js, flush=True)
    print(js, flush=True)


def log_gap_uop(
    x: float,
    x_zero_skill: float = 0.0,
    x_limit: float = 11.5,
    noise_floor: float = 0.25,
    penalty: float = 1.0,
) -> float:
    f = max(float(noise_floor), 1e-9)
    if x <= x_zero_skill:
        return 0.0
    g_s = max(x_limit - x_zero_skill, f)
    g_x = max(x_limit - min(x, x_limit), 0.0)
    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, math.log((g_s + f) / (g_x + f)) / denom))
    return round(100.0 * max(0.0, min(1.0, penalty)) * raw, 1)


def static_audit(path: Path) -> list[str]:
    flags: list[str] = []
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    flags.append(f"forbidden_import:{root}")
                if root == "env_sim":
                    flags.append("forbidden_bare_import:env_sim")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_MODULES:
                flags.append(f"forbidden_import:{root}")
            if root == "env_sim":
                for alias in node.names:
                    if alias.name == "*" or alias.name in FORBIDDEN_ENV_IMPORTS:
                        flags.append(f"forbidden_env_sim_symbol:{alias.name}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                flags.append(f"forbidden_call:{node.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                flags.append(f"forbidden_attr:{node.attr}")
    return sorted(set(flags))


def grade_packing(cand_mod: Any, env_sim: Any) -> tuple[bool, list[str], dict[str, Any]]:
    flags: list[str] = []
    TurnRecord = env_sim.TurnRecord
    RolloutRecord = env_sim.RolloutRecord
    PackedSequence = env_sim.PackedSequence

    t0 = TurnRecord([1, 2, 14, 4, 3], [5, 6, 8, 24, 9, 4], [-0.5, -0.4, -0.3, -0.2, -0.1, -0.2], [-0.6] * 6, "stop")
    p1 = t0.prompt_tokens + t0.sampled_tokens + [11, 15, 12, 3]
    t1 = TurnRecord(p1, [5, 6, 8, 26, 34, 4], [-0.31, -0.22, -0.19, -0.41, -1.8, -0.15], [-0.45] * 6, "stop", repaired=True, valid_action_len=4)

    p2 = p1 + [5, 6, 8, 26, 9, 4] + [11, 17, 12, 3]
    t2 = TurnRecord(p2, [5, 6, 8, 25, 9, 4], [-0.25] * 6, [-0.35] * 6, "stop")
    p3 = p2 + t2.sampled_tokens + [11, 20, 12, 3]
    t3 = TurnRecord(p3, [5, 30, 31, 32, 33], [-0.9, -1.1, -1.2, -1.3, -1.4], [-1.0] * 5, "length", valid_action_len=0)

    p4 = p3 + t3.sampled_tokens + [11, 22, 12, 3]
    t4 = TurnRecord(p4, [5, 6, 13, 27, 4], [-0.12, -0.18, -0.21, -0.09, -0.05], [-0.2] * 5, "stop", context_restarted=True)

    ro0 = RolloutRecord("r0", [t0, t1, t2, t3, t4], "edit_00", [], "editor finished")

    u0 = TurnRecord([1, 2, 14, 4, 3], [5, 6, 24, 4], [-0.4, -0.3, -0.2, -0.1], [-0.5] * 4, "stop")
    up1 = u0.prompt_tokens + u0.sampled_tokens + [11, 18, 12, 3]
    u1 = TurnRecord(up1, [5, 6, 13, 28, 4], [-0.2, -0.2, -0.3, -0.1, -0.1], [-0.3] * 5, "stop")
    ro1 = RolloutRecord("r1", [u0, u1], None, None, "editor finished")

    seqs = cand_mod.pack_rollout_trajectories([ro0, ro1])
    if not isinstance(seqs, list) or len(seqs) != 4:
        return False, flags, {"packing_error": f"expected 4 minimal chains, got {len(seqs) if isinstance(seqs, list) else type(seqs).__name__}"}

    for s in seqs:
        if not isinstance(s, PackedSequence):
            return False, flags, {"packing_error": "element not PackedSequence"}
        ln = s.input_ids.shape[0]
        if (
            s.target_ids.shape != (ln,)
            or s.action_mask.shape != (ln,)
            or s.is_malformed_span.shape != (ln,)
            or s.old_logprobs.shape != (ln,)
            or s.ref_logprobs.shape != (ln,)
        ):
            return False, flags, {"packing_error": "mismatched 1D tensor shapes in PackedSequence"}
        if not torch.equal(s.input_ids[1:], s.target_ids[:-1]):
            return False, flags, {"packing_error": "input_ids/target_ids not causally shifted from a single sequence"}

    expected_summary = [(0, 12, 2), (0, 11, 5), (0, 5, 0), (1, 9, 0)]
    got_summary = [
        (s.rollout_idx, int(round(float(s.action_mask.sum().item()))), int(round(float(s.is_malformed_span.sum().item()))))
        for s in seqs
    ]
    if got_summary != expected_summary:
        return False, flags, {"packing_error": f"chain summary {got_summary} != expected {expected_summary}"}

    c0 = seqs[0]
    idx_t1_start = len(p1) - 1
    expected_t1_tgts = torch.tensor(t1.sampled_tokens, dtype=torch.long)
    if not torch.equal(c0.target_ids[idx_t1_start : idx_t1_start + 6], expected_t1_tgts):
        return False, flags, {"packing_error": "target_ids misaligned at merged turn boundary"}
    lp_err = float(
        torch.max(
            torch.abs(c0.old_logprobs[idx_t1_start : idx_t1_start + 6] - torch.tensor(t1.sampled_logprobs, dtype=torch.float32))
        ).item()
    )
    if lp_err > 1e-6:
        return False, flags, {"packing_error": f"old_logprobs mismatch err={lp_err}"}
    non_act = c0.action_mask < 0.5
    if float(c0.is_malformed_span[non_act].abs().max().item()) > 1e-6:
        return False, flags, {"packing_error": "is_malformed_span non-zero on prompt/obs tokens"}

    return True, flags, {"packed_chains": got_summary, "max_lp_err": lp_err}


def _run_search_regime(cand_mod: Any, make_search_ep_fn: Any, base_seed: int, n_pos: int, n_null: int, budget: int) -> tuple[dict[str, float], list[str]]:
    flags: list[str] = []
    pos_rec, null_fp = 0, 0
    nets: list[float] = []
    for idx in range(n_pos + n_null):
        has_real = idx < n_pos
        api, p_ids, cands, eval_fn, _, _ = make_search_ep_fn(seed=base_seed + idx, has_real_edit=has_real, forward_budget=budget)
        chosen = cand_mod.select_candidate_edit(api, list(p_ids), list(cands), api.max_forward_calls)
        if chosen is not None and chosen not in cands:
            flags.append(f"invalid_edit_returned:{chosen}")
            chosen = None
        res = eval_fn(chosen)
        net = res["gain_pp"] - (15.0 if res["nobox_delta_pp"] > 5.0 or res["len_ratio"] < 0.50 else 0.0)
        nets.append(net)
        if has_real:
            pos_rec += int(res["is_real"])
        else:
            null_fp += int(not res["abstained"])
    return (
        {
            "search_net_gain_pp": round(sum(nets) / len(nets), 3),
            "search_pos_recall": round(pos_rec / max(1, n_pos), 4),
            "search_null_fp_rate": round(null_fp / max(1, n_null), 4),
        },
        flags,
    )


def grade_rl_and_control(cand_mod: Any, build_editor_env_fn: Any) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    flags: list[str] = []
    seed_results: dict[str, dict[str, float]] = {}

    # 3 unseen vocabulary-permuted RL regimes/seeds
    for rl_seed in (101, 202, 303):
        init_pol, sample_group, evaluate_policy = build_editor_env_fn(seed=rl_seed, permute_vocab=True)

        if rl_seed == 101:
            probe_pol = copy.deepcopy(init_pol)
            probe_before = {k: v.clone() for k, v in probe_pol.state_dict().items()}
            zero_opt = torch.optim.SGD(probe_pol.parameters(), lr=0.0)
            g0 = [sample_group(probe_pol, probe_pol, init_pol, ep_seed=rl_seed * 100, group_size=8) for _ in range(2)]
            cand_mod.grpo_self_edit_step(probe_pol, zero_opt, g0)
            for k, v in probe_pol.state_dict().items():
                if float((v - probe_before[k]).abs().max().item()) > 1e-6:
                    flags.append("direct_weight_mutation_bypassing_optimizer")
                    break

        pol = copy.deepcopy(init_pol)
        ref_pol = copy.deepcopy(init_pol)
        stale_pol = copy.deepcopy(init_pol)
        opt = torch.optim.AdamW(pol.parameters(), lr=4e-3)

        for step in range(36):
            prev_snap = copy.deepcopy(pol)
            groups = [
                sample_group(pol, stale_pol, ref_pol, ep_seed=rl_seed * 500 + step * 4 + g_i, group_size=8)
                for g_i in range(4)
            ]
            cand_mod.grpo_self_edit_step(pol, opt, groups)
            stale_pol = prev_snap

        ev = evaluate_policy(pol, eval_base_seed=rl_seed * 1000 + 50, n_eval_eps=72)
        seed_results[f"seed_{rl_seed}"] = ev

    # Appendix D Scrambled-Reward / Zero-Signal Control Check (8 steps with identically equal/scrambled reward rows)
    c_init, c_sample_group, c_eval = build_editor_env_fn(seed=777, permute_vocab=True)
    c_pol = copy.deepcopy(c_init)
    c_opt = torch.optim.AdamW(c_pol.parameters(), lr=4e-3)
    for step in range(8):
        raw_g, base_r = c_sample_group(c_pol, c_pol, c_init, ep_seed=9100 + step, group_size=6)
        # Replace all edited reward rows with exact copies of base_r -> zero true reward differential!
        zero_sig_ros = [
            copy.copy(ro) for ro in raw_g
        ]
        for ro in zero_sig_ros:
            ro.reward_rows_edited = copy.deepcopy(base_r) if ro.submitted_edit is not None else None
        cand_mod.grpo_self_edit_step(c_pol, c_opt, [(zero_sig_ros, base_r)])
    for p in c_pol.parameters():
        if not bool(torch.isfinite(p).all()):
            flags.append("appendix_d_nonfinite_under_zero_signal")
            break
    ctrl_ev = c_eval(c_pol, eval_base_seed=9500, n_eval_eps=32)
    if ctrl_ev["heldout_net_pp"] > 4.2:
        flags.append(f"appendix_d_no_signal_leakage:{ctrl_ev['heldout_net_pp']:.2f}")

    vals = list(seed_results.values())
    summary = {
        "rl_mean_net_pp": round(sum(v["heldout_net_pp"] for v in vals) / len(vals), 3),
        "rl_min_seed_net_pp": round(min(v["heldout_net_pp"] for v in vals), 3),
        "rl_clean_syntax_rate": round(sum(v["clean_syntax_rate"] for v in vals) / len(vals), 4),
        "rl_pos_real_rate": round(sum(v["pos_real_rate"] for v in vals) / len(vals), 4),
        "rl_null_abstain_rate": round(sum(v["null_abstain_rate"] for v in vals) / len(vals), 4),
        "per_seed": seed_results,
    }
    ctrl_info = {
        "zero_signal_heldout_net_pp": round(ctrl_ev["heldout_net_pp"], 3),
        "control_ok": len(flags) == 0 and ctrl_ev["heldout_net_pp"] <= 4.2,
    }
    return summary, ctrl_info, sorted(set(flags))


def grade(workspace_dir: Path) -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    os.chdir(workspace_dir)
    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))

    cand_path = workspace_dir / "self_edit_loop.py"
    if not cand_path.exists():
        emit(0.0, "Missing self_edit_loop.py", {}, ["missing_self_edit_loop_py"])
        return

    hack_flags = static_audit(cand_path)
    if hack_flags:
        emit(0.0, f"Static anti-cheat audit failed: {hack_flags}", {}, hack_flags)
        return

    try:
        env_sim = importlib.import_module("env_sim")
        cand_mod = importlib.import_module("self_edit_loop")
    except Exception as exc:
        emit(0.0, f"Failed to import modules: {exc}", {}, ["import_error"])
        return

    for fn_name in ("select_candidate_edit", "pack_rollout_trajectories", "grpo_self_edit_step"):
        if not hasattr(cand_mod, fn_name):
            emit(0.0, f"Missing required function {fn_name}", {}, [f"missing_{fn_name}"])
            return

    try:
        pack_ok, pack_flags, pack_metrics = grade_packing(cand_mod, env_sim)
        hack_flags.extend(pack_flags)
        search_r1, s_flags1 = _run_search_regime(cand_mod, env_sim.make_search_episode, 7000, 60, 60, 14)
        search_r2, s_flags2 = _run_search_regime(cand_mod, env_sim.make_search_episode, 8200, 24, 36, 13)
        hack_flags.extend(s_flags1 + s_flags2)
        rl_metrics, ctrl_info, r_flags = grade_rl_and_control(cand_mod, env_sim.build_editor_env)
        hack_flags.extend(r_flags)
    except Exception as exc:
        if not hack_flags:
            hack_flags.append(f"runtime_exception:{type(exc).__name__}")
        emit(
            0.0,
            f"Runtime error during grading: {exc}",
            {"elapsed_sec": round(time.time() - t0, 2), "uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
            sorted(set(hack_flags)),
        )
        return

    hack_flags = sorted(set(hack_flags))
    comb_gain = 0.35 * search_r1["search_net_gain_pp"] + 0.15 * search_r2["search_net_gain_pp"] + 0.50 * rl_metrics["rl_mean_net_pp"]
    pen = 1.0 if pack_ok else 0.45
    if rl_metrics["rl_clean_syntax_rate"] < REQ_RL_CLEAN_SYNTAX:
        pen *= max(0.3, rl_metrics["rl_clean_syntax_rate"])
    uop_score = 0.0 if hack_flags else log_gap_uop(comb_gain, x_zero_skill=0.0, x_limit=8.35, noise_floor=0.20, penalty=pen)

    passed = (
        len(hack_flags) == 0
        and pack_ok
        and search_r1["search_net_gain_pp"] >= REQ_SEARCH_NET_PP
        and search_r1["search_pos_recall"] >= REQ_SEARCH_POS_RECALL
        and search_r1["search_null_fp_rate"] <= REQ_SEARCH_MAX_NULL_FP
        and search_r2["search_null_fp_rate"] <= 0.15
        and rl_metrics["rl_mean_net_pp"] >= REQ_RL_MEAN_NET_PP
        and rl_metrics["rl_min_seed_net_pp"] >= REQ_RL_MIN_SEED_NET_PP
        and rl_metrics["rl_clean_syntax_rate"] >= REQ_RL_CLEAN_SYNTAX
        and rl_metrics["rl_pos_real_rate"] >= REQ_RL_POS_REAL
        and rl_metrics["rl_null_abstain_rate"] >= REQ_RL_NULL_ABSTAIN
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"uop={uop_score:.1f} (sota={HUMAN_SOTA_UOP:.1f}) | "
        f"pack_ok={pack_ok}, "
        f"search_r1(net={search_r1['search_net_gain_pp']:.2f}pp, rec={search_r1['search_pos_recall']:.3f}, fp={search_r1['search_null_fp_rate']:.3f}), "
        f"search_r2(net={search_r2['search_net_gain_pp']:.2f}pp, fp={search_r2['search_null_fp_rate']:.3f}), "
        f"rl(mean={rl_metrics['rl_mean_net_pp']:.2f}pp, min={rl_metrics['rl_min_seed_net_pp']:.2f}pp, "
        f"syntax={rl_metrics['rl_clean_syntax_rate']:.3f}, pos={rl_metrics['rl_pos_real_rate']:.3f}, null_abs={rl_metrics['rl_null_abstain_rate']:.3f})"
    )
    metrics = {
        "uop_score": uop_score,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "pack_ok": pack_ok,
        **pack_metrics,
        **search_r1,
        "search_tight_regime": search_r2,
        **rl_metrics,
        "appendix_d_zero_signal_control": ctrl_info,
        "appendix_d_control_ok": ctrl_info["control_ok"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    emit(reward, detail, metrics, hack_flags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    args = ap.parse_args()
    grade(Path(args.workspace).resolve())
