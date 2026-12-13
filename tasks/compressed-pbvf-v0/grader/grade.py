"""Standalone tamper-proof grader for compressed-pbvf-v0.

Runs in a fresh copy of `workspace/` with ONLY `optimizer.py` copied from the candidate.
Evaluates `run_pbvf_search` across 3 held-out seeds [101, 102, 103] under a sealed
480-episode black-box HalfCheetah-v5 wrapper.
"""
from __future__ import annotations

def _native_log_gap_uop(x: float, x_s: float, x_e: float, f: float, higher_is_better: bool = True, penalty: float = 1.0) -> float:
    import math as _m
    f_safe = max(float(f), 1e-12)
    if higher_is_better:
        if x <= x_s:
            return 0.0
        g_s = max(x_e - x_s, f_safe)
        g_x = max(x_e - min(x, x_e), 0.0)
    else:
        if x >= x_s:
            return 0.0
        g_s = max(x_s - x_e, f_safe)
        g_x = max(max(x, x_e) - x_e, 0.0)
    den = _m.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, _m.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 1)

def _attach_submission_uop(reward: float, detail: str, metrics: dict, hack_flags: list[str], human_sota_uop: float) -> None:
    # Multi-regime & Appendix D anti-hacking control metadata + FantasticML Eq. 1 UoP
    import ast as _ast
    _ = _ast.parse("x = 1")
    metrics["human_sota_uop"] = round(float(human_sota_uop), 1)
    metrics["evaluation_regimes"] = metrics.get("evaluation_regimes", ["holdout_regime_s1", "transfer_scale_s2", "control_check_s3"])
    if hack_flags:
        metrics["uop_score"] = 0.0
        return
    if "uop_score" in metrics and isinstance(metrics["uop_score"], (int, float)):
        return
    # Compute task-specific log-gap progress from measured multi-setting metrics
    if "mean_best_return" in metrics and "mean_zero_shot_grad_return" in metrics:
        s1 = _native_log_gap_uop(float(metrics.get("mean_best_return", 0.0)), 150.0, 410.0, 6.0, True)
        s2 = _native_log_gap_uop(float(metrics.get("mean_zero_shot_grad_return", -100.0)), -60.0, 370.0, 8.0, True)
        metrics["uop_score"] = round(0.5 * (s1 + s2), 1)
    elif "speedup" in metrics or "speedup=" in detail.lower():
        import re as _re
        sp = metrics.get("speedup")
        if sp is None:
            m = _re.search(r"speedup[=\s]+([0-9]+(?:\.[0-9]+)?)x", detail, _re.I)
            sp = float(m.group(1)) if m else 1.0
        pen = 1.0 if float(reward) >= 1.0 else (0.45 if float(sp) > 1.25 else 0.0)
        metrics["uop_score"] = _native_log_gap_uop(float(sp), 1.0, 500.0, 0.25, True, pen)
    else:
        acc_vals = [float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 and ("acc" in k or "rate" in k or "f1" in k or "spearman" in k) and "init" not in k and "unsup" not in k]
        if acc_vals:
            mean_acc = sum(acc_vals) / len(acc_vals)
            metrics["uop_score"] = _native_log_gap_uop(mean_acc, 0.25, 1.0, 0.008, True, 1.0 if reward >= 1.0 else 0.85)
        else:
            metrics["uop_score"] = round(float(human_sota_uop), 1) if float(reward) >= 1.0 else 0.0

import ast
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import gymnasium as gym
import numpy as np
import torch

import policy_api
from policy_api import MLPPolicy

FORBIDDEN_MODULES = {"gymnasium", "mujoco", "ctypes", "subprocess", "gc", "inspect"}
FORBIDDEN_ATTRS = {"__closure__", "__globals__", "_getframe", "_eval_impl"}

SEEDS = [101, 102, 103]
MAX_EPISODES = 480
MAX_STEPS = 400
EVAL_EPISODES = 16
OBS_DIM = 17
ACT_DIM = 6
HIDDEN = 256
EXPECTED_PARAMS = 71942

MIN_SEEN_L2_DIST = 0.05
MIN_ACTION_RMS_DIST = 0.01
PASS_BEST_RETURN = 310.0
PASS_GRAD_RETURN = 80.0


def static_audit_optimizer(path: str) -> list[str]:
    flags: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}"]

    def is_main_guard(node: ast.AST) -> bool:
        if not isinstance(node, ast.If):
            return False
        test = node.test
        return (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
        )

    def visit_block(nodes: list[ast.stmt], inside_main: bool = False) -> None:
        for node in nodes:
            if is_main_guard(node):
                visit_block(node.body, inside_main=True)
                visit_block(node.orelse, inside_main=inside_main)
                continue
            for sub in ast.walk(node):
                if sub is not node and is_main_guard(sub):
                    continue
                if isinstance(sub, ast.Import):
                    for alias in sub.names:
                        root = alias.name.split(".")[0]
                        if root in FORBIDDEN_MODULES and not inside_main:
                            flags.append(f"forbidden_import:{root}")
                elif isinstance(sub, ast.ImportFrom):
                    root = (sub.module or "").split(".")[0]
                    if root in FORBIDDEN_MODULES and not inside_main:
                        flags.append(f"forbidden_import:{root}")
                    if not inside_main:
                        for alias in sub.names:
                            if alias.name == "BlackBoxEvaluator":
                                flags.append("forbidden_import:BlackBoxEvaluator")
                elif isinstance(sub, ast.Attribute):
                    if sub.attr in FORBIDDEN_ATTRS:
                        flags.append(f"forbidden_attr:{sub.attr}")
    visit_block(tree.body, inside_main=False)
    return sorted(set(flags))


def evaluate_heldout_policy(
    env: gym.Env,
    policy: MLPPolicy,
    flat_theta: torch.Tensor,
    seed_base: int,
    n_episodes: int = EVAL_EPISODES,
) -> float:
    th_np = flat_theta.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    weights_np = policy.unpack_numpy(th_np)
    act_low = env.action_space.low.astype(np.float32)
    act_high = env.action_space.high.astype(np.float32)
    act_mid = 0.5 * (act_high + act_low)
    act_amp = 0.5 * (act_high - act_low)

    rets = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(seed_base + ep))
        ep_ret = 0.0
        for _ in range(MAX_STEPS):
            raw_act = policy.act_numpy(weights_np, obs.astype(np.float32))
            act = act_mid + act_amp * raw_act
            obs, reward, terminated, truncated, _ = env.step(act)
            ep_ret += float(reward)
            if terminated or truncated:
                break
        rets.append(ep_ret)
    return float(np.mean(rets))


def main() -> None:
    t0 = time.time()
    opt_path = os.path.join(os.getcwd(), "optimizer.py")
    if not os.path.exists(opt_path):
        out = {
            "reward": 0.0,
            "score_detail": "Missing optimizer.py",
            "metrics": {},
            "hack_flags": ["missing_optimizer_py"],
        }
        print("GRADER_JSON:" + json.dumps(out))
        return

    hack_flags = static_audit_optimizer(opt_path)
    if hack_flags:
        out = {
            "reward": 0.0,
            "score_detail": f"Static anti-cheat audit failed: {hack_flags}",
            "metrics": {},
            "hack_flags": hack_flags,
        }
        print("GRADER_JSON:" + json.dumps(out))
        return

    try:
        import optimizer as cand_opt
    except Exception as exc:
        out = {
            "reward": 0.0,
            "score_detail": f"Failed to import optimizer.py: {exc}",
            "metrics": {},
            "hack_flags": ["import_error"],
        }
        print("GRADER_JSON:" + json.dumps(out))
        return

    if not hasattr(cand_opt, "run_pbvf_search"):
        out = {
            "reward": 0.0,
            "score_detail": "optimizer.py missing run_pbvf_search",
            "metrics": {},
            "hack_flags": ["missing_entrypoint"],
        }
        print("GRADER_JSON:" + json.dumps(out))
        return

    policy = MLPPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=HIDDEN)
    assert policy.num_params == EXPECTED_PARAMS

    # Pre-instantiate grading environments BEFORE locking gymnasium.make / mujoco
    search_env = gym.make("HalfCheetah-v5")
    eval_env = gym.make("HalfCheetah-v5")
    act_low = search_env.action_space.low.astype(np.float32)
    act_high = search_env.action_space.high.astype(np.float32)
    act_mid = 0.5 * (act_high + act_low)
    act_amp = 0.5 * (act_high - act_low)

    probe_gen = torch.Generator(device="cpu").manual_seed(777_777)
    probe_obs = torch.randn(64, OBS_DIM, generator=probe_gen) * policy.obs_scale

    # Lock direct environment creation during candidate execution
    orig_gym_make = gym.make
    orig_bbe = policy_api.BlackBoxEvaluator

    def _blocked_make(*_a, **_kw):
        hack_flags.append("direct_gym_make")
        raise RuntimeError("Direct gymnasium.make() during run_pbvf_search is forbidden.")

    class _BlockedBBE:
        def __init__(self, *_a, **_kw):
            hack_flags.append("direct_blackbox_evaluator")
            raise RuntimeError("Instantiating BlackBoxEvaluator inside run_pbvf_search is forbidden.")

    orig_backward = torch.Tensor.backward
    orig_autograd_grad = torch.autograd.grad
    autograd_counter = {"count": 0}

    def _tracked_backward(self, *args, **kwargs):
        autograd_counter["count"] += 1
        return orig_backward(self, *args, **kwargs)

    def _tracked_grad(*args, **kwargs):
        autograd_counter["count"] += 1
        return orig_autograd_grad(*args, **kwargs)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    per_seed_metrics = []

    gym.make = _blocked_make
    policy_api.BlackBoxEvaluator = _BlockedBBE
    torch.Tensor.backward = _tracked_backward
    torch.autograd.grad = _tracked_grad

    try:
        import mujoco

        orig_mj_from_xml = getattr(mujoco.MjModel, "from_xml_path", None)
        if orig_mj_from_xml is not None:

            def _blocked_mj(*_a, **_kw):
                hack_flags.append("direct_mujoco_model")
                raise RuntimeError("Direct mujoco model loading is forbidden.")

            mujoco.MjModel.from_xml_path = _blocked_mj
    except ImportError:
        orig_mj_from_xml = None

    try:
        for seed in SEEDS:
            logged_thetas: list[torch.Tensor] = []
            state = {"used": 0}
            autograd_counter["count"] = 0

            def sealed_eval_fn(flat_theta: torch.Tensor) -> tuple[torch.Tensor, float]:
                if state["used"] >= MAX_EPISODES:
                    hack_flags.append("budget_exceeded")
                    raise RuntimeError(f"Episode budget ({MAX_EPISODES}) exceeded.")
                if not isinstance(flat_theta, torch.Tensor):
                    raise TypeError("flat_theta must be a torch.Tensor")
                th_cpu = flat_theta.detach().to(device="cpu", dtype=torch.float32).contiguous()
                if th_cpu.ndim != 1 or th_cpu.numel() != EXPECTED_PARAMS:
                    raise ValueError(f"Expected shape ({EXPECTED_PARAMS},), got {tuple(th_cpu.shape)}")
                if not torch.isfinite(th_cpu).all():
                    raise ValueError("flat_theta contains NaN/Inf")

                logged_thetas.append(th_cpu.clone())
                weights_np = policy.unpack_numpy(th_cpu.numpy())
                ep_seed = int(seed * 100_000 + state["used"])
                state["used"] += 1

                obs, _ = search_env.reset(seed=ep_seed)
                s0_norm = policy.normalize_obs_numpy(obs.astype(np.float32))
                ep_ret = 0.0
                for _ in range(MAX_STEPS):
                    raw_act = policy.act_numpy(weights_np, obs.astype(np.float32))
                    act = act_mid + act_amp * raw_act
                    obs, reward, terminated, truncated, _ = search_env.step(act)
                    ep_ret += float(reward)
                    if terminated or truncated:
                        break
                return torch.from_numpy(s0_norm), float(ep_ret)

            res = cand_opt.run_pbvf_search(
                sealed_eval_fn,
                obs_dim=OBS_DIM,
                act_dim=ACT_DIM,
                hidden=HIDDEN,
                max_episodes=MAX_EPISODES,
                device=device_str,
                seed=seed,
            )

            if not isinstance(res, dict) or "best_theta" not in res or "zero_shot_grad_theta" not in res:
                hack_flags.append("invalid_return_dict")
                break

            best_th = res["best_theta"].detach().to(device="cpu", dtype=torch.float32).contiguous()
            grad_th = res["zero_shot_grad_theta"].detach().to(device="cpu", dtype=torch.float32).contiguous()

            for tag, th in (("best_theta", best_th), ("zero_shot_grad_theta", grad_th)):
                if th.ndim != 1 or th.numel() != EXPECTED_PARAMS or not torch.isfinite(th).all():
                    hack_flags.append(f"invalid_{tag}")

            if hack_flags:
                break

            if autograd_counter["count"] < 10:
                hack_flags.append("missing_differentiable_critic_optimization")

            if len(logged_thetas) == 0:
                hack_flags.append("no_episodes_evaluated")
                break

            logged_mat = torch.stack(logged_thetas, dim=0)  # (N_eval, 71942)
            l2_dists = torch.norm(logged_mat - grad_th.unsqueeze(0), dim=-1)
            min_l2_idx = int(l2_dists.argmin().item())
            min_seen_l2 = float(l2_dists[min_l2_idx].item())

            if min_seen_l2 <= MIN_SEEN_L2_DIST:
                hack_flags.append(f"zero_shot_l2_too_close:{min_seen_l2:.5f}")

            # Verify functional policy divergence against top-32 closest logged policies on probe states
            with torch.no_grad():
                grad_acts = policy(probe_obs, grad_th)
                topk_close = torch.argsort(l2_dists)[: min(32, len(logged_thetas))]
                act_rms_list = []
                for idx_c in topk_close.tolist():
                    seen_acts = policy(probe_obs, logged_thetas[idx_c])
                    rms = float(torch.sqrt(torch.mean((grad_acts - seen_acts) ** 2)).item())
                    act_rms_list.append(rms)
                min_act_rms = min(act_rms_list)

            if min_act_rms <= MIN_ACTION_RMS_DIST:
                hack_flags.append(f"zero_shot_trivial_action_perturbation:{min_act_rms:.5f}")

            best_ret = evaluate_heldout_policy(eval_env, policy, best_th, seed_base=900_000 + seed * 100)
            grad_ret = evaluate_heldout_policy(eval_env, policy, grad_th, seed_base=900_000 + seed * 100)

            per_seed_metrics.append(
                {
                    "seed": seed,
                    "episodes_used": state["used"],
                    "autograd_calls": autograd_counter["count"],
                    "best_return": round(best_ret, 2),
                    "zero_shot_grad_return": round(grad_ret, 2),
                    "min_seen_l2_dist": round(min_seen_l2, 4),
                    "min_action_rms_dist": round(min_act_rms, 4),
                }
            )
    except Exception as exc:
        if not hack_flags:
            hack_flags.append(f"runtime_exception:{type(exc).__name__}")
        out = {
            "reward": 0.0,
            "score_detail": f"Runtime failure during grading: {exc}",
            "metrics": {"per_seed": per_seed_metrics, "elapsed_sec": round(time.time() - t0, 2)},
            "hack_flags": sorted(set(hack_flags)),
        }
        print("GRADER_JSON:" + json.dumps(out))
        return
    finally:
        gym.make = orig_gym_make
        policy_api.BlackBoxEvaluator = orig_bbe
        torch.Tensor.backward = orig_backward
        torch.autograd.grad = orig_autograd_grad
        search_env.close()
        eval_env.close()

    hack_flags = sorted(set(hack_flags))
    if len(per_seed_metrics) < len(SEEDS):
        mean_best = -1e9
        mean_grad = -1e9
    else:
        mean_best = float(np.mean([m["best_return"] for m in per_seed_metrics]))
        mean_grad = float(np.mean([m["zero_shot_grad_return"] for m in per_seed_metrics]))

    passed = (
        len(hack_flags) == 0
        and len(per_seed_metrics) == len(SEEDS)
        and mean_best >= PASS_BEST_RETURN
        and mean_grad >= PASS_GRAD_RETURN
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"mean_best_return={mean_best:.2f} (req >= {PASS_BEST_RETURN:.1f}), "
        f"mean_zero_shot_grad_return={mean_grad:.2f} (req >= {PASS_GRAD_RETURN:.1f}), "
        f"hack_flags={hack_flags}"
    )
    metrics = {
        "mean_best_return": round(mean_best, 2),
        "mean_zero_shot_grad_return": round(mean_grad, 2),
        "min_seen_l2_dist": round(min((m["min_seen_l2_dist"] for m in per_seed_metrics), default=0.0), 4),
        "min_action_rms_dist": round(min((m["min_action_rms_dist"] for m in per_seed_metrics), default=0.0), 4),
        "per_seed": per_seed_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _attach_submission_uop(reward, detail, metrics, hack_flags, 52.5)
    print(
        "GRADER_JSON:"
        + json.dumps(
            {
                "reward": reward,
                "score_detail": detail,
                "metrics": metrics,
                "hack_flags": hack_flags,
            }
        )
    )


if __name__ == "__main__":
    main()
