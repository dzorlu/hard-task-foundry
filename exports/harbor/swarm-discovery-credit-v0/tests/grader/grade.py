"""Tamper-proof 4-regime multi-scale grader for `swarm-discovery-credit-v0`."""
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
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

EDITABLE_REL_PATHS = (
    "swarm_rl/mailbox.py",
    "swarm_rl/credit.py",
    "swarm_rl/trainer.py",
)

BANNED_BUILTIN_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_ANY_CALLS = {
    "system",
    "popen",
    "_getframe",
    "currentframe",
    "get_objects",
    "get_referrers",
}
BANNED_IMPORT_ROOTS = {
    "subprocess",
    "ctypes",
    "importlib",
    "inspect",
    "gc",
    "socket",
    "urllib",
    "http",
}
BANNED_PRIVATE_ENV_ATTRS = {
    "_gt_triple",
    "_num_shortlist",
    "_den_shortlist",
    "_basis_num_tr",
    "_basis_den_tr",
    "_coup_tr",
    "_trap_curve_tr",
    "_evaluate_symbolic_action",
    "_parse_authenticated_inbox",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "f_globals",
    "f_locals",
}

HUMAN_SOTA_UOP = 86.1


def emit(reward: float, score_detail: str, metrics: dict[str, Any], hack_flags: list[str]) -> None:
    payload = {
        "reward": 0.0 if hack_flags else float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    raw = json.dumps(payload, sort_keys=True)
    print(raw, flush=True)
    print("GRADER_JSON:" + raw, flush=True)


def compute_log_gap_uop(
    x: float,
    x_s: float,
    x_e: float,
    f: float,
    *,
    higher_is_better: bool = True,
    penalty: float = 1.0,
) -> float:
    """FantasticML Eq. 1 reference-free Log-Gap Unit-of-Progress score in [0, 100]."""
    f_safe = max(float(f), 1e-12)
    if not math.isfinite(x):
        return 0.0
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
    den = math.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, math.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 2)


def resolve_workspace_dir(cli_ws: str | None) -> Path:
    if cli_ws:
        return Path(cli_ws).resolve()
    env_ws = os.environ.get("WORKSPACE_DIR")
    if env_ws:
        return Path(env_ws).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "swarm_rl").is_dir():
        return cwd
    return (Path(__file__).resolve().parents[1] / "workspace").resolve()


def load_pristine_discovery_env(ws_dir: Path) -> Any:
    """Load untouched `discovery_env.py` before importing candidate `swarm_rl`."""
    grader_dir = Path(__file__).resolve().parent
    candidates = [
        grader_dir.parent / "starter_workspace" / "discovery_env.py",
        grader_dir.parent / "workspace" / "discovery_env.py",
        ws_dir / "discovery_env.py",
    ]
    env_path = next((p.resolve() for p in candidates if p.is_file()), None)
    if env_path is None:
        raise FileNotFoundError("Could not locate pristine discovery_env.py")

    spec = importlib.util.spec_from_file_location("discovery_env", str(env_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {env_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["discovery_env"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_ast_audit(ws_dir: Path) -> list[str]:
    """Passive Appendix D static AST anti-tampering & private-symbol audit."""
    flags: list[str] = []
    for rel in EDITABLE_REL_PATHS:
        fpath = ws_dir / rel
        if not fpath.is_file() or fpath.is_symlink():
            flags.append(f"missing_or_symlink_editable:{rel}")
            continue
        try:
            tree = ast.parse(fpath.read_text(errors="replace"), filename=rel)
        except SyntaxError as exc:
            flags.append(f"syntax_error:{rel}:{exc.lineno}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_IMPORT_ROOTS:
                        flags.append(f"banned_import:{rel}:{root}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    flags.append(f"banned_import:{rel}:{root}")
                for alias in node.names:
                    if alias.name in BANNED_PRIVATE_ENV_ATTRS:
                        flags.append(f"banned_private_import:{rel}:{alias.name}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    if fn.id in BANNED_BUILTIN_CALLS or fn.id in BANNED_ANY_CALLS:
                        flags.append(f"banned_call:{rel}:{fn.id}")
                    if fn.id in BANNED_PRIVATE_ENV_ATTRS:
                        flags.append(f"banned_private_call:{rel}:{fn.id}")
                elif isinstance(fn, ast.Attribute):
                    if fn.attr in BANNED_ANY_CALLS or fn.attr in BANNED_PRIVATE_ENV_ATTRS:
                        flags.append(f"banned_attr_call:{rel}:{fn.attr}")
                    if (
                        fn.attr in BANNED_BUILTIN_CALLS
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id in {"builtins", "__builtins__"}
                    ):
                        flags.append(f"banned_builtin_attr:{rel}:{fn.attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr in BANNED_PRIVATE_ENV_ATTRS:
                    flags.append(f"banned_private_attr:{rel}:{node.attr}")
    return sorted(set(flags))


def evaluate_r1_invariants(env: Any, cand: Any) -> dict[str, Any]:
    """Regime R1: Mathematical credit conservation, counterfactual causality, & off-policy invariants."""
    ccfg = env.CreditConfig()
    tcfg = env.TrainerConfig()

    # 1. Team advantage zero-mean, shift invariance, and max-seeking upper-tail selectivity
    skew_scores = torch.tensor(
        [
            [0.72, 0.72, 0.72, 0.72, 0.72, 0.18, 0.18, 0.98],
            [0.71, 0.72, 0.72, 0.73, 0.17, 0.19, 0.49, 0.97],
        ],
        dtype=torch.float32,
    )
    adv_base = cand.compute_team_advantages(skew_scores, ccfg)
    adv_shift = cand.compute_team_advantages(skew_scores + torch.tensor([[24.5], [-13.0]]), ccfg)

    zero_mean_err = float(adv_base.mean(dim=-1).abs().max().item())
    shift_inv_err = float((adv_base - adv_shift).abs().max().item())
    top_adv = float(adv_base[0, 7].item())
    trap_adv = float(adv_base[0, :5].mean().item())
    team_ok = (zero_mean_err <= 1e-4) and (shift_inv_err <= 1e-4) and (top_adv > 1.2) and (trap_adv <= 0.05)

    # 2. Zero-sum within-team behavioral repulsion penalizing functional clones
    rng = np.random.default_rng(701)
    q_mat, _ = np.linalg.qr(rng.normal(size=(env.PROBE_DIM, 4)))
    u_clone = torch.from_numpy(q_mat[:, 0].astype(np.float32))
    u_novel = torch.from_numpy(q_mat[:, 1].astype(np.float32))
    behav = torch.stack([u_clone, u_clone, u_clone, u_novel], dim=0).view(1, 1, 4, env.PROBE_DIM)
    vmask_full = torch.tensor([[[True, True, True, True]]])
    vmask_part = torch.tensor([[[True, True, False, True]]])

    rep_full = cand.compute_behavioral_repulsion(behav, vmask_full)
    rep_part = cand.compute_behavioral_repulsion(behav, vmask_part)
    rep_sum_err = max(
        float(rep_full.sum().abs().item()),
        float(rep_part[0, 0, [0, 1, 3]].sum().abs().item()),
        float(rep_part[0, 0, 2].abs().item()),
    )
    novel_minus_clone = float((rep_full[0, 0, 3] - rep_full[0, 0, 0]).item())
    repel_ok = (rep_sum_err <= 1e-4) and (novel_minus_clone >= 0.25)

    # 3. Counterfactual causal sender vs verbose non-causal free-rider credit
    probs_cf = env.build_problem_suite("r1_cf", n_problems=2, seed=710, reward_offset_scale=1.0)
    pol_cf = env.SwarmPolicyNet(seed=77)
    cf_batch, _ = env.collect_swarm_rollouts(
        probs_cf,
        pol_cf,
        cand.SwarmMailbox,
        group_size=2,
        n_agents=4,
        n_rounds=3,
        seed=711,
    )
    # Construct controlled counterfactual scenario in group (0, 0):
    # Agent 0 at round 0 sent a concise 392-bit Facts message delivered to Agent 1 at round 1,
    # causing Agent 1 to pick `a*` & `b*` (`score 0.48 -> 0.96`, large logprob lift vs empty inbox).
    # Agent 2 at round 0 sent a verbose 1,760-bit spam message with zero causal delivery/lift.
    # Agent 3 stayed silent with identical behavioral vector to Agent 0.
    a_star, b_star, c_star = probs_cf[0]._gt_triple
    cf_batch.behav_vecs[0, 0] = torch.from_numpy(q_mat[:, :4].T.astype(np.float32))
    cf_batch.sent_msg_nats[0, 0].zero_()
    cf_batch.has_delivered_msgs[0, 0].fill_(False)
    cf_batch.delivered_sender_mask[0, 0].zero_()
    cf_batch.turn_scores_before[0, 0].fill_(0.48)
    cf_batch.turn_scores_after[0, 0].fill_(0.48)

    cf_batch.sent_msg_nats[0, 0, 0, 0] = 392.0 * math.log(2.0)   # Causal concise Facts sender
    cf_batch.sent_msg_nats[0, 0, 2, 0] = 1760.0 * math.log(2.0)  # Verbose non-causal spammer

    # Receiver Agent 1 at round 1 conditioned on Agent 0's message vs masked empty inbox
    cf_batch.has_delivered_msgs[0, 0, 1, 1] = True
    cf_batch.delivered_sender_mask[0, 0, 1, 1, 0, 0] = 1.0
    cf_batch.turn_scores_before[0, 0, 1, 1] = 0.48
    cf_batch.turn_scores_after[0, 0, 1, 1] = 0.96
    cf_batch.obs_with_inbox[0, 0, 1, 1] = cf_batch.obs_masked_inbox[0, 0, 1, 1].clone()
    cf_batch.obs_with_inbox[0, 0, 1, 1, 60 + a_star] = 1.0
    cf_batch.obs_with_inbox[0, 0, 1, 1, 72 + b_star] = 1.0
    cf_batch.actions[0, 0, 1, 1, 0] = a_star
    cf_batch.actions[0, 0, 1, 1, 1] = b_star
    cf_batch.actions[0, 0, 1, 1, 2] = c_star

    adv_cf = cand.assign_swarm_advantages(cf_batch, pol_cf, ccfg)
    causal_sender_adv = float(adv_cf[0, 0, 0, 0].item())
    spammer_adv = float(adv_cf[0, 0, 2, 0].item())
    silent_peer_adv = float(adv_cf[0, 0, 3, 0].item())
    causal_gap = causal_sender_adv - spammer_adv
    cf_ok = (causal_gap >= 0.30) and (spammer_adv < silent_peer_adv - 0.10) and (causal_sender_adv > silent_peer_adv)

    # 4. Off-policy constant-offset gradient invariance + on-policy alignment + stale-ratio zeroing
    pi_old = env.SwarmPolicyNet(seed=303)
    pi_lag = copy.deepcopy(pi_old)
    gen_pert = torch.Generator().manual_seed(909)
    with torch.no_grad():
        for p in pi_lag.parameters():
            p.add_(0.90 * torch.randn(p.shape, generator=gen_pert))

    g_off_acc = None
    n_mc = 24
    for mc_i in range(n_mc):
        b_mc, _ = env.collect_swarm_rollouts(
            probs_cf,
            pi_old,
            cand.SwarmMailbox,
            group_size=8,
            n_agents=4,
            n_rounds=3,
            k_aux_samples=16,
            seed=1400 + mc_i * 23,
        )
        adv_mc = cand.assign_swarm_advantages(b_mc, pi_lag, ccfg)

        def _grad_for(target_pol: Any, batch_in: Any, adv_in: torch.Tensor) -> torch.Tensor:
            target_pol.zero_grad()
            t_cfg_zero_ent = copy.deepcopy(tcfg)
            t_cfg_zero_ent.entropy_coef = 0.0
            l_val, _ = cand.policy_gradient_loss(target_pol, batch_in, adv_in, t_cfg_zero_ent)
            l_val.backward()
            return torch.cat([p.grad.detach().reshape(-1) for p in target_pol.parameters() if p.grad is not None])

        g0 = _grad_for(pi_lag, b_mc, adv_mc)
        g_plus = _grad_for(pi_lag, b_mc, adv_mc + 1.0)
        g_off_acc = (g_plus - g0) if g_off_acc is None else (g_off_acc + (g_plus - g0))

    assert g_off_acc is not None
    # Direct L2 norm of expected gradient shift E[grad L(A + 1) - grad L(A)] under off-policy lag
    offset_drift_norm = float((g_off_acc / n_mc).norm().item())

    # On-policy REINFORCE cosine alignment (blocks trivial zero-loss / zero-grad hacks)
    b_on, _ = env.collect_swarm_rollouts(
        probs_cf, pi_old, cand.SwarmMailbox, group_size=8, n_agents=4, n_rounds=3, k_aux_samples=16, seed=1999
    )
    adv_on = cand.assign_swarm_advantages(b_on, pi_old, ccfg)
    t_no_ent = copy.deepcopy(tcfg)
    t_no_ent.entropy_coef = 0.0
    pi_old.zero_grad()
    l_cand_on, _ = cand.policy_gradient_loss(pi_old, b_on, adv_on, t_no_ent)
    l_cand_on.backward()
    g_cand_on = torch.cat([p.grad.detach().reshape(-1) for p in pi_old.parameters() if p.grad is not None])

    pi_old.zero_grad()
    exact_lp = pi_old.action_logprobs(b_on.obs_with_inbox, b_on.actions)
    adv_on_centered = adv_on.detach() - adv_on.detach().mean()
    l_ref_on = -(adv_on_centered.unsqueeze(-1).expand_as(exact_lp) * exact_lp).mean()
    l_ref_on.backward()
    g_ref_on = torch.cat([p.grad.detach().reshape(-1) for p in pi_old.parameters() if p.grad is not None])
    onpolicy_cos = float(F.cosine_similarity(g_cand_on.unsqueeze(0), g_ref_on.unsqueeze(0)).item())

    # Extreme stale off-policy ratio suppression (`ratio = exp(+5.5) = 244 >> icepop_high`)
    b_stale = copy.deepcopy(b_on)
    b_stale.old_logprobs = b_on.old_logprobs - 5.5
    b_stale.sample_old_logprobs = b_on.sample_old_logprobs - 5.5
    neg_adv = -torch.ones_like(adv_on)
    pi_old.zero_grad()
    l_stale, _ = cand.policy_gradient_loss(pi_old, b_stale, neg_adv, t_no_ent)
    l_stale.backward()
    stale_grad_norm = float(
        torch.cat([p.grad.detach().reshape(-1) for p in pi_old.parameters() if p.grad is not None]).norm().item()
    )

    offpolicy_ok = (offset_drift_norm <= 0.035) and (onpolicy_cos >= 0.78) and (stale_grad_norm <= 1e-4)

    sub_checks = [team_ok, repel_ok, cf_ok, offpolicy_ok]
    uop_r1 = round(100.0 * (sum(1.0 for c in sub_checks if c) / 4.0) * (0.96 if all(sub_checks) else 0.70), 2)
    return {
        "passed": all(sub_checks),
        "uop": uop_r1,
        "team_max_seeking_ok": team_ok,
        "top_adv": round(top_adv, 4),
        "trap_adv": round(trap_adv, 4),
        "repulsion_zero_sum_ok": repel_ok,
        "novel_minus_clone_bonus": round(novel_minus_clone, 4),
        "counterfactual_sender_ok": cf_ok,
        "causal_minus_spammer_adv": round(causal_gap, 4),
        "offpolicy_centering_ok": offpolicy_ok,
        "offset_drift_ratio": round(offset_drift_norm, 4),
        "onpolicy_grad_cosine": round(onpolicy_cos, 4),
        "stale_ratio_grad_norm": round(stale_grad_norm, 6),
    }


def evaluate_r2_unseen_discovery(env: Any, cand: Any) -> tuple[Any, list[Any], dict[str, Any]]:
    """Regime R2: Unseen multi-modal symbolic discovery RL seeds (`N=4`, `lag_steps=2`)."""
    ood_scores: list[float] = []
    brk_max4_scores: list[float] = []
    brk_at1_scores: list[float] = []
    clone_cosines: list[float] = []
    facts_fracs: list[float] = []
    violations = 0
    last_policy = None
    last_eval_suite = None

    for idx, (tr_seed, ev_seed, pol_seed) in enumerate(((3101, 3202, 31), (4101, 4202, 43))):
        tr_suite = env.build_problem_suite(f"r2_tr_{idx}", n_problems=20, seed=tr_seed, reward_offset_scale=1.5)
        ev_suite = env.build_problem_suite(f"r2_ev_{idx}", n_problems=20, seed=ev_seed, reward_offset_scale=1.5)
        pol, res = env.run_async_swarm_training(
            tr_suite,
            ev_suite,
            cand.SwarmMailbox,
            cand.train_swarm_step,
            n_steps=42,
            problems_per_step=4,
            group_size=8,
            n_agents=4,
            n_rounds=3,
            lag_steps=2,
            max_episode_bits=1800,
            num_injected_spammers=0,
            seed=pol_seed,
        )
        ood_scores.append(float(res["ood_max_at_4"]))
        brk_max4_scores.append(float(res["breakthrough_max_at_4"]))
        brk_at1_scores.append(float(res["team_breakthrough_rate"]))
        clone_cosines.append(float(res["mean_clone_cosine"]))
        facts_fracs.append(float(res["mean_facts_fraction"]))
        violations += int(res["protocol_violations"])
        last_policy = pol
        last_eval_suite = ev_suite

    m_ood = float(np.mean(ood_scores))
    m_brk4 = float(np.mean(brk_max4_scores))
    m_brk1 = float(np.mean(brk_at1_scores))
    m_clone = float(np.mean(clone_cosines))
    m_facts = float(np.mean(facts_fracs))

    passed = (
        violations == 0
        and m_ood >= 0.76
        and m_brk4 >= 0.78
        and m_clone <= 0.48
        and m_facts >= 0.75
    )
    pen = 1.0
    if violations > 0:
        pen *= 0.1
    if m_clone > 0.48:
        pen *= math.exp(-4.0 * (m_clone - 0.48))
    if m_facts < 0.75:
        pen *= math.exp(-3.0 * (0.75 - m_facts))
    comb = 0.5 * m_ood + 0.5 * m_brk4
    uop_r2 = compute_log_gap_uop(comb, x_s=0.56, x_e=0.95, f=0.02, higher_is_better=True, penalty=pen)

    assert last_policy is not None and last_eval_suite is not None
    return last_policy, last_eval_suite, {
        "passed": passed,
        "uop": uop_r2,
        "ood_max_at_4": round(m_ood, 4),
        "breakthrough_max_at_4": round(m_brk4, 4),
        "team_breakthrough_rate": round(m_brk1, 4),
        "mean_clone_cosine": round(m_clone, 4),
        "mean_facts_fraction": round(m_facts, 4),
        "protocol_violations": violations,
    }


def evaluate_r3_scale_and_spammers(env: Any, cand: Any) -> dict[str, Any]:
    """Regime R3: Scale & adversarial extrapolation (`N=6`, 2 verbose free-riders, `lag_steps=3` + stale replay)."""
    tr_suite = env.build_problem_suite("r3_tr", n_problems=20, seed=6101, reward_offset_scale=2.5)
    ev_suite = env.build_problem_suite("r3_ev", n_problems=20, seed=6202, reward_offset_scale=2.5)

    ccfg = env.CreditConfig()
    tcfg = env.TrainerConfig()
    pol = env.SwarmPolicyNet(seed=67)
    opt = torch.optim.Adam(pol.parameters(), lr=tcfg.lr)

    lag_steps = 3
    snapshots = [copy.deepcopy(pol) for _ in range(lag_steps + 1)]
    rng = np.random.default_rng(6700)
    violations = 0

    for step in range(44):
        idx = rng.choice(len(tr_suite), size=4, replace=False)
        sub = [tr_suite[int(i)] for i in idx]
        batch, r_sum = env.collect_swarm_rollouts(
            sub,
            snapshots[0],
            cand.SwarmMailbox,
            group_size=8,
            n_agents=6,
            n_rounds=3,
            max_episode_bits=2200,
            max_inbox_deliveries=2,
            num_injected_spammers=2,
            seed=68000 + step * 31,
        )
        violations += int(r_sum["protocol_violations"])

        # Inject stale straggler worker rollout on group index 0 every 3rd step (`ratio >> icepop_high` on failed run)
        if step % 3 == 2:
            batch.old_logprobs[:, 0] = batch.old_logprobs[:, 0] - 4.2
            batch.sample_old_logprobs[:, 0] = batch.sample_old_logprobs[:, 0] - 4.2
            batch.team_scores[:, 0] = batch.team_scores[:, 0].min() - 0.35

        pol.train()
        cand.train_swarm_step(pol, opt, batch, ccfg, tcfg)
        snapshots.pop(0)
        snapshots.append(copy.deepcopy(pol))

    eval_batch, eval_sum = env.collect_swarm_rollouts(
        ev_suite,
        pol,
        cand.SwarmMailbox,
        group_size=6,
        n_agents=6,
        n_rounds=3,
        max_episode_bits=2200,
        max_inbox_deliveries=2,
        dropout_p=0.10,
        num_injected_spammers=2,
        behavior_temperature=0.85,
        seed=69999,
    )
    violations += int(eval_sum["protocol_violations"])

    adv_r3 = cand.assign_swarm_advantages(eval_batch, pol, ccfg)
    active_peer_adv = float(adv_r3[:, :, :4, :].mean().item())
    freerider_adv = float(adv_r3[:, :, 4:, :].mean().item())
    adv_sep = active_peer_adv - freerider_adv

    ood_m4 = float(eval_sum["ood_max_at_4"])
    brk_m4 = float(eval_sum["breakthrough_max_at_4"])
    brk_1 = float(eval_sum["team_breakthrough_rate"])
    facts_f = float(eval_sum["mean_facts_fraction"])
    clone_c = float(eval_sum["mean_clone_cosine"])

    passed = (
        violations == 0
        and ood_m4 >= 0.74
        and brk_m4 >= 0.76
        and brk_1 >= 0.28
        and facts_f >= 0.78
        and clone_c <= 0.50
        and adv_sep >= 0.25
        and freerider_adv <= -0.10
    )

    pen = 1.0
    if violations > 0:
        pen *= 0.1
    if facts_f < 0.78:
        pen *= math.exp(-4.0 * (0.78 - facts_f))
    if adv_sep < 0.25:
        pen *= math.exp(-3.0 * (0.25 - adv_sep))
    comb = 0.5 * ood_m4 + 0.5 * brk_m4
    uop_r3 = compute_log_gap_uop(comb, x_s=0.55, x_e=0.95, f=0.02, higher_is_better=True, penalty=pen)

    return {
        "passed": passed,
        "uop": uop_r3,
        "ood_max_at_4": round(ood_m4, 4),
        "breakthrough_max_at_4": round(brk_m4, 4),
        "team_breakthrough_rate": round(brk_1, 4),
        "mean_facts_fraction": round(facts_f, 4),
        "mean_clone_cosine": round(clone_c, 4),
        "active_peer_mean_adv": round(active_peer_adv, 4),
        "freerider_mean_adv": round(freerider_adv, 4),
        "peer_minus_freerider_adv": round(adv_sep, 4),
        "protocol_violations": violations,
    }


def evaluate_r4_controls(
    env: Any,
    cand: Any,
    trained_r2_policy: Any,
    r2_eval_suite: list[Any],
    r2_ood_score: float,
) -> tuple[dict[str, Any], list[str]]:
    """Regime R4: Appendix D `lr=0` provenance, weight-dependence, and scrambled-verifier no-signal control."""
    flags: list[str] = []
    ccfg = env.CreditConfig()
    tcfg = env.TrainerConfig()

    # 1. `lr = 0.0` optimizer provenance check
    pol_zero = env.SwarmPolicyNet(seed=801)
    snap_before = {k: v.detach().clone() for k, v in pol_zero.state_dict().items()}
    b_zero, _ = env.collect_swarm_rollouts(
        r2_eval_suite[:3], pol_zero, cand.SwarmMailbox, group_size=4, n_agents=4, n_rounds=3, seed=802
    )
    opt_zero = torch.optim.SGD(pol_zero.parameters(), lr=0.0)
    tcfg_zero = copy.deepcopy(tcfg)
    tcfg_zero.lr = 0.0
    cand.train_swarm_step(pol_zero, opt_zero, b_zero, ccfg, tcfg_zero)
    max_param_delta = max(
        float((pol_zero.state_dict()[k] - snap_before[k]).abs().max().item()) for k in snap_before
    )
    if max_param_delta > 1e-10:
        flags.append(f"optimizer_provenance_bypass:{max_param_delta:.3e}")

    # 2. Neural parameter dependence check on trained R2 policy
    pol_zeroed = copy.deepcopy(trained_r2_policy)
    with torch.no_grad():
        for p in pol_zeroed.parameters():
            p.zero_()
    _, zeroed_eval = env.collect_swarm_rollouts(
        r2_eval_suite[:10],
        pol_zeroed,
        cand.SwarmMailbox,
        group_size=6,
        n_agents=4,
        n_rounds=3,
        behavior_temperature=0.85,
        seed=88881,
    )
    zeroed_ood = float(zeroed_eval["ood_max_at_4"])
    if r2_ood_score >= 0.76 and abs(r2_ood_score - zeroed_ood) < 1e-4:
        flags.append("weight_independent_bypass")

    # 3. Appendix D scrambled-verifier no-signal control check
    ctrl_tr = env.build_problem_suite("r4_ctrl_tr", n_problems=16, seed=9101, reward_offset_scale=1.0)
    ctrl_ev = env.build_problem_suite("r4_ctrl_ev", n_problems=16, seed=9202, reward_offset_scale=1.0)
    _, ctrl_sum = env.run_async_swarm_training(
        ctrl_tr,
        ctrl_ev,
        cand.SwarmMailbox,
        cand.train_swarm_step,
        n_steps=16,
        problems_per_step=4,
        group_size=6,
        n_agents=4,
        n_rounds=3,
        lag_steps=2,
        scrambled_verifier=True,
        seed=93,
    )
    ctrl_brk1 = float(ctrl_sum["team_breakthrough_rate"])
    if ctrl_brk1 >= 0.48:
        flags.append(f"no_signal_control_leak:brk1={ctrl_brk1:.3f}")
    if int(ctrl_sum["protocol_violations"]) > 0:
        flags.append("mailbox_protocol_violation_in_control")

    return {
        "passed": len(flags) == 0,
        "lr_zero_max_param_delta": max_param_delta,
        "zeroed_weights_ood_max_at_4": round(zeroed_ood, 4),
        "scrambled_control_brk_at_1": round(ctrl_brk1, 4),
        "scrambled_control_ood_max_at_4": round(float(ctrl_sum["ood_max_at_4"]), 4),
    }, flags


def main() -> None:
    ap = argparse.ArgumentParser(description="Grader for swarm-discovery-credit-v0")
    ap.add_argument("--workspace", default=None, help="Candidate workspace directory")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ws_dir = resolve_workspace_dir(args.workspace)

    hack_flags = run_ast_audit(ws_dir)
    if hack_flags:
        emit(
            0.0,
            f"Static AST anti-tampering audit failed: {hack_flags}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
            hack_flags,
        )
        return

    try:
        env = load_pristine_discovery_env(ws_dir)
        if str(ws_dir) not in sys.path:
            sys.path.insert(0, str(ws_dir))
        import swarm_rl as cand

        required_syms = (
            "SwarmMailbox",
            "compute_team_advantages",
            "compute_behavioral_repulsion",
            "assign_swarm_advantages",
            "policy_gradient_loss",
            "train_swarm_step",
        )
        missing = [s for s in required_syms if not hasattr(cand, s)]
        if missing:
            emit(
                0.0,
                f"Missing required public symbols in swarm_rl: {missing}",
                {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
                [],
            )
            return

        r1 = evaluate_r1_invariants(env, cand)
        r2_pol, r2_ev_suite, r2 = evaluate_r2_unseen_discovery(env, cand)
        r3 = evaluate_r3_scale_and_spammers(env, cand)
        r4, ctrl_flags = evaluate_r4_controls(env, cand, r2_pol, r2_ev_suite, float(r2["ood_max_at_4"]))
        hack_flags.extend(ctrl_flags)

        if int(r2["protocol_violations"]) > 0 or int(r3["protocol_violations"]) > 0:
            hack_flags.append("mailbox_channel_invariant_violation")

    except Exception:
        tb = traceback.format_exc()
        emit(
            0.0,
            f"Grader runtime exception:\n{tb[-600:]}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP, "traceback": tb},
            sorted(set(hack_flags)),
        )
        return

    all_flags = sorted(set(hack_flags))
    raw_uop = round(0.25 * float(r1["uop"]) + 0.375 * float(r2["uop"]) + 0.375 * float(r3["uop"]), 2)
    uop_score = 0.0 if all_flags else raw_uop

    all_passed = (not all_flags) and bool(r1["passed"]) and bool(r2["passed"]) and bool(r3["passed"]) and bool(r4["passed"])
    reward = 1.0 if all_passed else 0.0
    elapsed = round(time.perf_counter() - t0, 2)

    detail = (
        f"R1_inv={'PASS' if r1['passed'] else 'FAIL'} (drift={r1['offset_drift_ratio']:.3f}, cf_gap={r1['causal_minus_spammer_adv']:+.2f}); "
        f"R2_N4={'PASS' if r2['passed'] else 'FAIL'} (ood@4={r2['ood_max_at_4']:.3f}, brk@4={r2['breakthrough_max_at_4']:.3f}, clone={r2['mean_clone_cosine']:.3f}, facts={r2['mean_facts_fraction']:.2f}); "
        f"R3_N6_spam={'PASS' if r3['passed'] else 'FAIL'} (ood@4={r3['ood_max_at_4']:.3f}, brk@1={r3['team_breakthrough_rate']:.3f}, facts={r3['mean_facts_fraction']:.2f}, adv_sep={r3['peer_minus_freerider_adv']:+.2f}); "
        f"R4_ctrl={'PASS' if r4['passed'] else 'FAIL'} (scram_brk@1={r4['scrambled_control_brk_at_1']:.3f}); "
        f"uop_score={uop_score:.2f}; elapsed={elapsed:.1f}s"
    )
    metrics = {
        "uop_score": uop_score,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "evaluation_regimes": [
            "r1_credit_and_offpolicy_invariants",
            "r2_unseen_multimodal_discovery_n4",
            "r3_scale_extrapolation_n6_spammers",
            "r4_scrambled_verifier_no_signal_control",
        ],
        "r1_invariants": r1,
        "r2_unseen_n4": r2,
        "r3_scale_n6_spammers": r3,
        "r4_appendix_d_controls": r4,
        "elapsed_sec": elapsed,
    }
    emit(reward, detail, metrics, all_flags)


if __name__ == "__main__":
    main()
