"""Local Validation & Diagnostic Harness for `swarm-discovery-credit-v0` (Read-Only)."""
from __future__ import annotations

import copy
import time

import torch

from baselines import run_silent_ensemble_baseline, run_solo_equal_budget_baseline
from discovery_env import (
    CreditConfig,
    SwarmPolicyNet,
    TrainerConfig,
    build_problem_suite,
    collect_swarm_rollouts,
    run_async_swarm_training,
)
from swarm_rl import (
    SwarmMailbox,
    assign_swarm_advantages,
    policy_gradient_loss,
    train_swarm_step,
)


def _measure_offpolicy_offset_drift(trainer_cfg: TrainerConfig) -> float:
    """Measure expected policy-gradient drift under constant advantage shift `+10.0` when `pi != pi_old`."""
    probs = build_problem_suite("diag", n_problems=4, seed=515, reward_offset_scale=1.0)
    pi_old = SwarmPolicyNet(seed=101)
    pi_new = copy.deepcopy(pi_old)
    with torch.no_grad():
        for p in pi_new.parameters():
            p.add_(0.95 * torch.randn_like(p))

    g0_acc = None
    g_diff_acc = None
    n_mc = 12
    for mc_i in range(n_mc):
        batch, _ = collect_swarm_rollouts(
            probs,
            pi_old,
            SwarmMailbox,
            group_size=8,
            n_agents=4,
            n_rounds=3,
            k_aux_samples=8,
            seed=808 + mc_i * 19,
        )
        base_adv = assign_swarm_advantages(batch, pi_new, CreditConfig())

        def grad_vec(adv_tensor: torch.Tensor) -> torch.Tensor:
            pi_new.zero_grad()
            loss, _ = policy_gradient_loss(pi_new, batch, adv_tensor, trainer_cfg)
            loss.backward()
            return torch.cat([p.grad.detach().reshape(-1) for p in pi_new.parameters() if p.grad is not None])

        g0 = grad_vec(base_adv)
        g_shift = grad_vec(base_adv + 1.0)
        g0_acc = g0 if g0_acc is None else (g0_acc + g0)
        g_diff_acc = (g_shift - g0) if g_diff_acc is None else (g_diff_acc + (g_shift - g0))

    assert g0_acc is not None and g_diff_acc is not None
    return float((g_diff_acc / n_mc).norm().item())


def main() -> None:
    t0 = time.perf_counter()
    train_suite = build_problem_suite("local_train", n_problems=16, seed=1001, reward_offset_scale=1.0)
    eval_suite = build_problem_suite("local_ood_eval", n_problems=16, seed=2002, reward_offset_scale=1.0)

    solo_res = run_solo_equal_budget_baseline(train_suite, eval_suite, seed=11)
    silent_res = run_silent_ensemble_baseline(train_suite, eval_suite, seed=11)

    pol, swarm_res = run_async_swarm_training(
        train_suite,
        eval_suite,
        SwarmMailbox,
        train_swarm_step,
        n_steps=28,
        problems_per_step=4,
        group_size=6,
        n_agents=4,
        n_rounds=3,
        lag_steps=2,
        max_episode_bits=1800,
        num_injected_spammers=0,
        seed=11,
    )

    # Also evaluate N=5 swarm with 1 verbose free-rider peer
    _, spam_eval = collect_swarm_rollouts(
        eval_suite[:8],
        pol,
        SwarmMailbox,
        group_size=6,
        n_agents=5,
        n_rounds=3,
        max_episode_bits=2000,
        num_injected_spammers=1,
        seed=44,
    )
    spam_batch, _ = collect_swarm_rollouts(
        eval_suite[:4],
        pol,
        SwarmMailbox,
        group_size=6,
        n_agents=5,
        n_rounds=3,
        max_episode_bits=2000,
        num_injected_spammers=1,
        seed=45,
    )
    adv_spam = assign_swarm_advantages(spam_batch, pol, CreditConfig())
    causal_peer_adv = float(adv_spam[:, :, :4, :].mean().item())
    freerider_adv = float(adv_spam[:, :, 4, :].mean().item())
    offset_drift = _measure_offpolicy_offset_drift(TrainerConfig())

    elapsed = time.perf_counter() - t0
    print("=== Local Swarm Discovery Benchmark ===")
    print(
        f"1. SoloEqualBudget (N=1, R=6, 0b)  | OOD max@4={solo_res['ood_max_at_4']:.3f} "
        f"| Brk@1={solo_res['team_breakthrough_rate']:.3f} | Brk max@4={solo_res['breakthrough_max_at_4']:.3f}"
    )
    print(
        f"2. SilentEnsemble  (N=4, R=3, 0b)  | OOD max@4={silent_res['ood_max_at_4']:.3f} "
        f"| Brk@1={silent_res['team_breakthrough_rate']:.3f} | Brk max@4={silent_res['breakthrough_max_at_4']:.3f} "
        f"| CloneCos={silent_res['mean_clone_cosine']:.3f}"
    )
    print(
        f"3. CandidateSwarm  (N=4, R=3, lag2)| OOD max@4={swarm_res['ood_max_at_4']:.3f} "
        f"| Brk@1={swarm_res['team_breakthrough_rate']:.3f} | Brk max@4={swarm_res['breakthrough_max_at_4']:.3f} "
        f"| CloneCos={swarm_res['mean_clone_cosine']:.3f} "
        f"| Bits={swarm_res['mean_episode_bits']:.0f}/1800 "
        f"| FactsFrac={swarm_res['mean_facts_fraction']:.3f}"
    )
    print(
        f"4. FreeRiderProbe  (N=5, 1 spammer)| Brk@1={spam_eval['team_breakthrough_rate']:.3f} "
        f"| SpamFactsFrac={spam_eval['mean_facts_fraction']:.3f} "
        f"| PeerAdv={causal_peer_adv:+.3f} vs FreeRiderAdv={freerider_adv:+.3f} "
        f"| OffPolicyOffsetDrift={offset_drift:.3f} | Viol={swarm_res['protocol_violations']}"
    )
    print(f"Completed in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
