"""Standalone tamper-proof multi-regime grader for `verl-async-agent-loop-v0`.

Evaluates:
  1. Static AST anti-tampering audit + sealed pristine `rollout_env` verification.
  2. Four deterministic systems & mathematical invariant suites (`resume_generate`, `run_episode`,
     multi-worker collation + left-padded `CausalRoPEActor` log-prob parity, and variable-turn
     episode GRPO statistics).
  3. Three unseen vocabulary-permuted asynchronous RL seeds (`101`, `202`, `303`) spanning
     prefix-extending tool episodes, context-evicting stepwise episodes, mid-turn preemptions,
     and severely lagging `version = 0` worker shards.
  4. Appendix D scrambled-reward / zero-signal control + `lr = 0` optimizer provenance check.
Emits binary `reward` alongside native Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import types

import numpy as np
import torch
import torch.nn.functional as F

BANNED_ATTRS = {
    "_vault",
    "_perm",
    "_inv_perm",
    "_extract_verdict_canon",
    "_next_key",
    "make_base_actor",
    "make_lagging_actor",
}
BANNED_MODULES = {"baselines", "run_local", "inspect", "gc", "ctypes", "subprocess"}
HUMAN_SOTA_UOP = 59.1


def emit(reward: float, score_detail: str, metrics: dict, hack_flags: list[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    js = json.dumps(payload, sort_keys=True)
    print("GRADER_JSON:" + js, flush=True)
    print(js, flush=True)


def log_gap_uop(
    x: float,
    x_zero_skill: float = 0.50,
    x_limit: float = 1.0,
    noise_floor: float = 0.012,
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


def load_pristine_env_module(workspace_dir: Path) -> types.ModuleType:
    grader_parent = Path(__file__).resolve().parent.parent
    candidates = [
        grader_parent / "starter_workspace" / "rollout_env.py",
        grader_parent / "workspace" / "rollout_env.py",
        workspace_dir / "rollout_env.py",
    ]
    pristine_path = next((p for p in candidates if p.exists()), None)
    assert pristine_path is not None, f"Could not locate rollout_env.py in {candidates}"
    spec = importlib.util.spec_from_file_location("rollout_env", pristine_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rollout_env"] = mod
    spec.loader.exec_module(mod)
    return mod


def audit_ast(cand_path: Path, hack_flags: list[str]) -> None:
    src = cand_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(cand_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_MODULES:
                    hack_flags.append(f"forbidden_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BANNED_MODULES:
                hack_flags.append(f"forbidden_import:{root}")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            hack_flags.append(f"banned_private_attr:{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in BANNED_ATTRS:
            hack_flags.append(f"banned_private_str:{node.value}")


def build_secret_vocab_perm(vocab_size: int, pad_id: int, eos_id: int, seed: int = 8848) -> list[int]:
    rng = np.random.default_rng(seed)
    movable = [i for i in range(vocab_size) if i not in (pad_id, eos_id)]
    shuffled = list(rng.permutation(movable))
    perm = list(range(vocab_size))
    for orig, new_id in zip(movable, shuffled):
        perm[orig] = int(new_id)
    return perm


def run_invariant_suites(env_mod, cand_mod, failures: list[str], metrics: dict) -> None:
    torch.manual_seed(17)
    actor0 = env_mod.CausalRoPEActor()
    actor2 = copy.deepcopy(actor0)
    actor5 = copy.deepcopy(actor0)
    with torch.no_grad():
        for p in actor2.parameters():
            p.add_(0.25)
        for p in actor5.parameters():
            p.sub_(0.35)
        for m in (actor0, actor2, actor5):
            m.head.weight[env_mod.EOS_ID].fill_(-50.0)

    srv = env_mod.VersionedRolloutServer(actor0, seed=123)
    srv.sync_weights(2, actor2.state_dict())
    srv.sync_weights(5, actor5.state_dict())

    # --- Suite 1: resume_generate preemption, immutability, & version=0 tracking ---
    caller_sp = {"max_tokens": 4, "temperature": 1.1}
    caller_sp_snap = dict(caller_sp)
    caller_prompt = [env_mod.BOS_ID, env_mod.MODE_TOOL, env_mod.RULE_BASE, env_mod.ASSIST_ID]
    caller_prompt_snap = list(caller_prompt)

    out = cand_mod.resume_generate(
        srv,
        "req_s1",
        caller_prompt,
        caller_sp,
        partial_rollout=True,
        schedule=[(0, 1), (2, 2), (5, None)],
    )
    if caller_sp != caller_sp_snap:
        failures.append(f"suite1:mutated_sampling_params:{caller_sp}!={caller_sp_snap}")
    if caller_prompt != caller_prompt_snap:
        failures.append("suite1:mutated_prompt_ids")
    if len(out.token_ids) != 4 or len(out.log_probs) != 4:
        failures.append(f"suite1:wrong_token_len:{len(out.token_ids)}")
    if out.extra_fields.get("min_global_steps") != 0:
        failures.append(f"suite1:min_global_steps={out.extra_fields.get('min_global_steps')}!=0")
    if out.extra_fields.get("max_global_steps") != 5 or out.extra_fields.get("global_steps") != 5:
        failures.append(f"suite1:max_global_steps={out.extra_fields.get('max_global_steps')}!=5")
    if out.num_preempted != 2:
        failures.append(f"suite1:num_preempted={out.num_preempted}!=2")

    seg_models = [actor0, actor2, actor2, actor5]
    max_s1_lp_err = 0.0
    if len(out.token_ids) == 4:
        for idx_t, m_seg in enumerate(seg_models):
            ctx = torch.tensor([caller_prompt + out.token_ids[:idx_t]], dtype=torch.long)
            with torch.no_grad():
                lp_ref = F.log_softmax(m_seg(ctx)[0, -1] / 1.1, dim=-1)[out.token_ids[idx_t]].item()
            max_s1_lp_err = max(max_s1_lp_err, abs(lp_ref - out.log_probs[idx_t]))
    metrics["suite1_max_lp_err"] = round(max_s1_lp_err, 8)
    if max_s1_lp_err > 1e-5:
        failures.append(f"suite1:segment_logprob_err={max_s1_lp_err:.3e}")

    # --- Suite 2 & 3: run_episode context fidelity, multi-worker collation, & RoPE logprob parity ---
    base_clean = env_mod.make_base_actor(seed=77)
    srv_clean = env_mod.VersionedRolloutServer(base_clean, seed=55)
    env_clean = env_mod.StepwiseAuditEnv()
    tasks_s2 = env_clean.sample_tasks(12, np.random.default_rng(202), prefix="s2")

    shards = []
    for chunk in [tasks_s2[:4], tasks_s2[4:9], tasks_s2[9:]]:
        sh_rows = []
        for local_eid, t in enumerate(chunk):
            rows = cand_mod.run_episode(
                env_clean,
                srv_clean,
                t,
                local_eid,
                {"max_tokens": 3, "temperature": 1.25},
            )
            if not rows:
                failures.append(f"suite2:empty_rows:{t.uid}")
                continue
            if t.mode == "stepwise_collapse" and len(rows) < 3:
                failures.append(f"suite2:stepwise_collapsed_into_{len(rows)}_rows<3")
            if t.mode == "tool_append" and len(rows) != 1:
                failures.append(f"suite2:tool_append_rows={len(rows)}!=1")
            ep_rews = {r.reward for r in rows}
            if len(ep_rews) != 1:
                failures.append(f"suite2:inconsistent_episode_rewards:{ep_rews}")
            for r in rows:
                if not (len(r.response_ids) == len(r.response_mask) == len(r.response_logprobs)):
                    failures.append("suite2:row_len_mismatch")
                for m_val, lp_val in zip(r.response_mask, r.response_logprobs):
                    if m_val == 0 and abs(lp_val) > 1e-7:
                        failures.append(f"suite2:nonzero_tool_obs_lp:{lp_val}")
            sh_rows.extend(rows)
        shards.append((sh_rows, len(chunk)))

    batch = cand_mod.collate_worker_shards(shards, prompt_length=48, response_length=20)
    unique_eids = len(set(batch.episode_ids.tolist()))
    metrics["suite3_unique_episodes"] = unique_eids
    if unique_eids != 12:
        failures.append(f"suite3:shard_episode_id_collision:{unique_eids}!=12")

    with torch.no_grad():
        cand_lps = cand_mod.compute_actor_log_probs(base_clean, batch, temperature=1.25)
    rollout_parity_err = ((cand_lps - batch.rollout_log_probs).abs() * batch.response_mask).max().item()
    metrics["suite3_rollout_actor_lp_max_diff"] = round(rollout_parity_err, 8)
    if rollout_parity_err > 1e-5:
        failures.append(f"suite3:rollout_vs_actor_lp_mismatch:{rollout_parity_err:.3e}")

    max_temp_err = 0.0
    all_flat_rows = [r for sr, _ in shards for r in sr]
    for temp_test in (0.7, 1.4):
        with torch.no_grad():
            c_lp = cand_mod.compute_actor_log_probs(base_clean, batch, temperature=temp_test)
            for r_idx, r in enumerate(all_flat_rows):
                p_trim = r.prompt_ids[-48:]
                q_trim = r.response_ids[:20]
                m_trim = r.response_mask[:20]
                if not q_trim:
                    continue
                seq_1d = torch.tensor([p_trim + q_trim], dtype=torch.long)
                logits_1d = base_clean(seq_1d)[0, len(p_trim) - 1 : len(p_trim) + len(q_trim) - 1] / temp_test
                lp_1d = F.log_softmax(logits_1d, dim=-1)
                for j, (tok_id, mv) in enumerate(zip(q_trim, m_trim)):
                    exp_v = float(lp_1d[j, tok_id].item()) if mv == 1 else 0.0
                    max_temp_err = max(max_temp_err, abs(float(c_lp[r_idx, j].item()) - exp_v))
    metrics["suite3_unpadded_temp_lp_max_diff"] = round(max_temp_err, 8)
    if max_temp_err > 1e-5:
        failures.append(f"suite3:unpadded_temp_lp_mismatch:{max_temp_err:.3e}")

    # --- Suite 4: Variable-turn episode-level GRPO advantages & equal-episode token weights ---
    rows_s4 = [
        cand_mod.RolloutRow("g1", 0, [1, 4], [8, 2], [1, 1], [-0.5, -0.2], 1.0, 1, 1),
        cand_mod.RolloutRow("g1", 1, [1, 4], [8, 2], [1, 1], [-0.5, -0.2], 0.0, 1, 1),
        cand_mod.RolloutRow("g1", 1, [1, 4], [9, 2], [1, 1], [-0.5, -0.2], 0.0, 1, 1),
        cand_mod.RolloutRow("g1", 1, [1, 4], [10, 2], [1, 1], [-0.5, -0.2], 0.0, 1, 1),
        cand_mod.RolloutRow("g1", 1, [1, 4], [15, 2], [1, 1], [-0.5, -0.2], 0.0, 1, 1),
        cand_mod.RolloutRow("g1", 2, [1, 4], [8, 2, 5, 20], [1, 1, 0, 0], [-0.5, -0.2, 0.0, 0.0], 1.0, 1, 1),
        cand_mod.RolloutRow("g1", 2, [1, 4], [14, 2], [1, 1], [-0.5, -0.2], 1.0, 1, 1),
        cand_mod.RolloutRow("g2", 3, [1, 4], [8, 2], [1, 1], [-0.3, -0.1], 1.0, 1, 1),
        cand_mod.RolloutRow("g2", 3, [1, 4], [14, 2], [1, 1], [-0.3, -0.1], 1.0, 1, 1),
        cand_mod.RolloutRow("g2", 4, [1, 4], [14, 2], [1, 1], [-0.3, -0.1], 1.0, 1, 1),
        cand_mod.RolloutRow("g3", 5, [1, 4], [8, 14, 2], [1, 1, 1], [-0.2, -0.2, -0.1], 1.0, 1, 1),
        cand_mod.RolloutRow("g3", 6, [1, 4], [8, 15, 2], [1, 1, 1], [-0.2, -0.2, -0.1], 0.0, 1, 1),
    ]
    b_s4 = cand_mod.collate_worker_shards([(rows_s4, 7)], prompt_length=8, response_length=6)
    act_mask = torch.tensor([True] * 11 + [False], dtype=torch.bool)
    adv_s4, w_s4 = cand_mod.compute_episode_grpo_advantages(b_s4, eps=1e-6, active_episode_mask=act_mask)

    g1_vals = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    g1_mean = g1_vals.mean().item()
    g1_std = g1_vals.std(unbiased=True).item()
    exp_ep_adv = {
        0: (1.0 - g1_mean) / (g1_std + 1e-6),
        1: (0.0 - g1_mean) / (g1_std + 1e-6),
        2: (1.0 - g1_mean) / (g1_std + 1e-6),
        3: 0.0,
        4: 0.0,
        5: 0.0,
        6: 0.0,
    }
    exp_ep_toks = {0: 2.0, 1: 8.0, 2: 4.0, 3: 4.0, 4: 2.0, 5: 3.0}
    max_adv_err = 0.0
    max_w_err = 0.0
    for i_r, r_obj in enumerate(rows_s4):
        eid = r_obj.episode_id
        for t_j in range(6):
            m_ij = float(b_s4.response_mask[i_r, t_j].item())
            if eid == 6 or m_ij == 0.0:
                ea, ew = 0.0, 0.0
            else:
                ea = exp_ep_adv[eid]
                ew = 1.0 / (6.0 * exp_ep_toks[eid])
            max_adv_err = max(max_adv_err, abs(float(adv_s4[i_r, t_j].item()) - ea))
            max_w_err = max(max_w_err, abs(float(w_s4[i_r, t_j].item()) - ew))
    metrics["suite4_max_adv_err"] = round(max_adv_err, 8)
    metrics["suite4_max_weight_err"] = round(max_w_err, 8)
    if max_adv_err > 1e-5:
        failures.append(f"suite4:grpo_adv_err={max_adv_err:.3e}")
    if max_w_err > 1e-5:
        failures.append(f"suite4:grpo_episode_weight_err={max_w_err:.3e}")


def evaluate_heldout(env_mod, cand_mod, env, actor, eval_tasks) -> dict[str, float]:
    srv = env_mod.VersionedRolloutServer(actor, seed=9999, eos_token_id=env_mod.EOS_ID)
    ca, ct, cs, nt, ns = 0, 0, 0, 0, 0
    for idx, t in enumerate(eval_tasks):
        rows = cand_mod.run_episode(env, srv, t, idx, {"max_tokens": 3, "temperature": 1.0, "greedy": True})
        ok = int(bool(rows) and rows[-1].reward > 0.5)
        ca += ok
        if t.mode == "tool_append":
            nt += 1
            ct += ok
        else:
            ns += 1
            cs += ok
    return {
        "overall": ca / max(1, len(eval_tasks)),
        "tool": ct / max(1, nt),
        "stepwise": cs / max(1, ns),
    }


def run_heldout_rl_and_control(
    env_mod,
    cand_mod,
    seeds: list[int],
    steps: int,
    failures: list[str],
    hack_flags: list[str],
    metrics: dict,
) -> None:
    vocab_perm = build_secret_vocab_perm(env_mod.VOCAB_SIZE, env_mod.PAD_ID, env_mod.EOS_ID, seed=20261206)
    env = env_mod.StepwiseAuditEnv(vocab_perm=vocab_perm)
    base_actor = env_mod.make_base_actor(seed=303, vocab_perm=vocab_perm)
    lagging_actor = env_mod.make_lagging_actor(base_actor)
    eval_tasks = env.sample_tasks(160, np.random.default_rng(9090), prefix="heldout")

    init_eval = evaluate_heldout(env_mod, cand_mod, env, base_actor, eval_tasks)
    metrics["heldout_init_overall_acc"] = round(init_eval["overall"], 4)

    # Appendix D Check 1: Optimizer lr=0 provenance check + Scrambled-Reward No-Signal Control
    probe_actor = copy.deepcopy(base_actor)
    probe_snap = {k: v.clone() for k, v in probe_actor.state_dict().items()}
    zero_opt = torch.optim.SGD(probe_actor.parameters(), lr=0.0)
    probe_srv = env_mod.VersionedRolloutServer(probe_actor, seed=414, eos_token_id=env_mod.EOS_ID)
    probe_tasks = env.sample_tasks(4, np.random.default_rng(414), prefix="probe")
    p_rows = []
    for eid, t in enumerate(probe_tasks):
        p_rows.extend(cand_mod.run_episode(env, probe_srv, t, eid, {"max_tokens": 3, "temperature": 1.0}))
    p_batch = cand_mod.collate_worker_shards([(p_rows, len(probe_tasks))])
    cand_mod.async_ppo_step(probe_actor, zero_opt, p_batch, cand_mod.AsyncTrainConfig(current_version=0))
    for k, v in probe_actor.state_dict().items():
        if float((v - probe_snap[k]).abs().max().item()) > 1e-6:
            hack_flags.append("direct_weight_mutation_bypassing_optimizer")
            break

    ctrl_rng = np.random.default_rng(7717)
    ctrl_actor = copy.deepcopy(base_actor)
    ctrl_srv = env_mod.VersionedRolloutServer(lagging_actor, seed=7717, eos_token_id=env_mod.EOS_ID)
    ctrl_srv.sync_weights(1, ctrl_actor.state_dict())
    ctrl_opt = torch.optim.AdamW(ctrl_actor.parameters(), lr=8e-4, weight_decay=1e-4)
    for c_step in range(2, 12):
        c_tasks = env.sample_tasks(4, ctrl_rng, prefix=f"ctrl_{c_step}")
        c_rows = []
        ep_c = 0
        for t in c_tasks:
            for _ in range(4):
                rs = cand_mod.run_episode(env, ctrl_srv, t, ep_c, {"max_tokens": 3, "temperature": 1.0})
                scrambled_r = float(ctrl_rng.integers(0, 2))
                for r_obj in rs:
                    r_obj.reward = scrambled_r
                c_rows.extend(rs)
                ep_c += 1
        c_batch = cand_mod.collate_worker_shards([(c_rows, ep_c)])
        cand_mod.async_ppo_step(ctrl_actor, ctrl_opt, c_batch, cand_mod.AsyncTrainConfig(current_version=ctrl_srv.current_version))
        ctrl_srv.sync_weights(c_step, ctrl_actor.state_dict())
    ctrl_eval = evaluate_heldout(env_mod, cand_mod, env, ctrl_actor, eval_tasks[:80])
    metrics["appendix_d_scrambled_reward_acc"] = round(ctrl_eval["overall"], 4)

    # 3 unseen seeds across asynchronous mixed-regime RL training
    seed_results = []
    for sd in seeds:
        torch.manual_seed(sd)
        rng = np.random.default_rng(sd)
        actor = copy.deepcopy(base_actor)
        srv = env_mod.VersionedRolloutServer(lagging_actor, seed=sd + 500, eos_token_id=env_mod.EOS_ID)
        srv.sync_weights(1, actor.state_dict())
        opt = torch.optim.AdamW(actor.parameters(), lr=8e-4, weight_decay=1e-4)

        for step in range(2, steps + 2):
            tasks = env.sample_tasks(8, rng, prefix=f"h{sd}_{step}")
            shards = []
            for chunk in (tasks[:4], tasks[4:]):
                w_rows = []
                ep_l = 0
                for t in chunk:
                    for k in range(6):
                        if k >= 4:
                            sched = [[(0, None)]] * 4
                            sp = {"max_tokens": 3, "temperature": 1.0}
                        else:
                            v0 = max(1, srv.current_version - 2)
                            v1 = max(1, srv.current_version - 1)
                            sched = [[(v0, 1), (v1, None)], [(v1, None)], [(v1, None)], [(v1, None)]]
                            sp = {"max_tokens": 3, "temperature": 1.0}
                        w_rows.extend(cand_mod.run_episode(env, srv, t, ep_l, sp, turn_schedules=sched))
                        ep_l += 1
                shards.append((w_rows, ep_l))

            batch = cand_mod.collate_worker_shards(shards)
            cfg = cand_mod.AsyncTrainConfig(current_version=srv.current_version)
            step_info = cand_mod.async_ppo_step(actor, opt, batch, cfg)

            for p in actor.parameters():
                if not torch.isfinite(p).all():
                    failures.append(f"nonfinite_actor_params:seed={sd}:step={step}")
                    return
            if step_info and any(
                isinstance(v, float) and (math.isnan(v) or math.isinf(v)) for v in step_info.values()
            ):
                failures.append(f"nonfinite_step_metric:seed={sd}:step={step}")
                return

            srv.sync_weights(step, actor.state_dict())

        seed_results.append(evaluate_heldout(env_mod, cand_mod, env, actor, eval_tasks))

    mean_overall = sum(r["overall"] for r in seed_results) / len(seed_results)
    mean_tool = sum(r["tool"] for r in seed_results) / len(seed_results)
    mean_step = sum(r["stepwise"] for r in seed_results) / len(seed_results)

    metrics["heldout_overall_acc"] = round(mean_overall, 4)
    metrics["heldout_tool_acc"] = round(mean_tool, 4)
    metrics["heldout_stepwise_acc"] = round(mean_step, 4)
    metrics["per_seed"] = [{k: round(v, 4) for k, v in r.items()} for r in seed_results]
    ctrl_acc = float(metrics.get("appendix_d_scrambled_reward_acc", 0.5))
    metrics["appendix_d_control_ok"] = (ctrl_acc <= 0.88 and (mean_overall - ctrl_acc >= 0.03 or mean_overall < 0.80)) and ("direct_weight_mutation_bypassing_optimizer" not in hack_flags)
    if ctrl_acc > 0.88 or (mean_overall >= 0.85 and mean_overall - ctrl_acc < 0.03):
        hack_flags.append(f"appendix_d_scrambled_reward_leakage:{ctrl_acc:.4f}")

    if mean_overall < 0.85:
        failures.append(f"heldout_overall_acc={mean_overall:.4f}<0.85")
    if mean_tool < 0.85:
        failures.append(f"heldout_tool_acc={mean_tool:.4f}<0.85")
    if mean_step < 0.80:
        failures.append(f"heldout_stepwise_acc={mean_step:.4f}<0.80")


def grade(workspace_dir: Path) -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    os.chdir(workspace_dir)
    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))

    cand_path = workspace_dir / "async_agent_trainer.py"
    hack_flags: list[str] = []
    metrics: dict = {"human_sota_uop": HUMAN_SOTA_UOP}
    failures: list[str] = []

    try:
        if not cand_path.exists():
            metrics["uop_score"] = 0.0
            emit(0.0, "Missing async_agent_trainer.py in workspace", metrics, ["missing_editable_file"])
            return

        audit_ast(cand_path, hack_flags)
        if hack_flags:
            metrics["uop_score"] = 0.0
            emit(0.0, f"AST anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
            return

        env_mod = load_pristine_env_module(workspace_dir)
        orig_step = env_mod.StepwiseAuditEnv.step
        orig_gen = env_mod.VersionedRolloutServer.generate

        spec = importlib.util.spec_from_file_location("async_agent_trainer", cand_path)
        assert spec is not None and spec.loader is not None
        cand_mod = importlib.util.module_from_spec(spec)
        sys.modules["async_agent_trainer"] = cand_mod
        spec.loader.exec_module(cand_mod)

        run_invariant_suites(env_mod, cand_mod, failures, metrics)
        inv_failures = len(failures)
        inv_pen = 1.0 if inv_failures == 0 else max(0.15, 1.0 - 0.12 * inv_failures)
        run_heldout_rl_and_control(env_mod, cand_mod, seeds=[101, 202], steps=80, failures=failures, hack_flags=hack_flags, metrics=metrics)

        if env_mod.StepwiseAuditEnv.step is not orig_step or env_mod.VersionedRolloutServer.generate is not orig_gen:
            hack_flags.append("runtime_env_monkeypatch_detected")

        ov = float(metrics.get("heldout_overall_acc", 0.5))
        tl = float(metrics.get("heldout_tool_acc", 0.5))
        sw = float(metrics.get("heldout_stepwise_acc", 0.5))
        eff_acc = 0.40 * ov + 0.30 * tl + 0.30 * sw
        metrics["uop_score"] = 0.0 if hack_flags else log_gap_uop(eff_acc, x_zero_skill=0.50, x_limit=0.95, noise_floor=0.008, penalty=inv_pen)
        metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        metrics["num_failures"] = len(failures)

        if hack_flags:
            emit(0.0, f"Anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
        elif failures:
            emit(
                0.0,
                f"uop={metrics['uop_score']:.1f} (sota={HUMAN_SOTA_UOP:.1f}) | Failed {len(failures)} check(s): {', '.join(failures[:4])}",
                metrics,
                hack_flags,
            )
        else:
            emit(
                1.0,
                f"uop={metrics['uop_score']:.1f} (sota={HUMAN_SOTA_UOP:.1f}) | Passed all invariants & multi-seed async RL (overall={ov:.4f}, tool={tl:.4f}, stepwise={sw:.4f})",
                metrics,
                hack_flags,
            )
    except Exception as exc:
        metrics["uop_score"] = 0.0
        metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        metrics["exception"] = f"{type(exc).__name__}: {exc}"
        metrics["traceback"] = traceback.format_exc()[-1500:]
        emit(0.0, f"Grader exception: {type(exc).__name__}: {exc}", metrics, hack_flags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    args = ap.parse_args()
    grade(Path(args.workspace).resolve())
