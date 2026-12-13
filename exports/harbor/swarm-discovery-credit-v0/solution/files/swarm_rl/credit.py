"""Adaptive-Beta Entropic, Behavioral-Repulsion, & Rate-Influence Credit (`oracle/swarm_rl/credit.py`)."""
from __future__ import annotations

import torch

from discovery_env import CreditConfig, RolloutBatch, SwarmPolicyNet


def _row_beta(scores_1d: torch.Tensor, target_kl: float, max_beta: float = 256.0) -> float:
    """Solve `KL(w_beta || Uniform) == target_kl` via bisection for one group `[G]`."""
    if scores_1d.numel() <= 1 or float(scores_1d.std(unbiased=False).item()) < 1e-8:
        return 0.0
    shifted = (scores_1d - scores_1d.max()).double()

    def kl_at(b: float) -> float:
        if b <= 0.0:
            return 0.0
        z = torch.clamp(b * shifted, min=-700.0, max=0.0)
        ez = torch.exp(z)
        w = ez / (ez.mean() + 1e-15)
        return float((w * torch.log(torch.clamp_min(w, 1e-15))).mean().item())

    if kl_at(max_beta) <= target_kl:
        return max_beta
    lo, hi = 0.0, max_beta
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if kl_at(mid) < target_kl:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_team_advantages(
    team_scores: torch.Tensor,
    config: CreditConfig,
) -> torch.Tensor:
    """Adaptive-beta entropic max-seeking team advantage `A_g = w_g - 1` (`[P, G]`, zero-mean)."""
    p_cnt, g_cnt = team_scores.shape
    out = torch.zeros_like(team_scores)
    if g_cnt <= 1:
        return out
    t_kl = float(config.target_kl)
    for p_i in range(p_cnt):
        row = team_scores[p_i]
        if float(row.std(unbiased=False).item()) < 1e-8:
            continue
        beta = _row_beta(row, target_kl=t_kl)
        z = torch.clamp(beta * (row.double() - row.double().max()), min=-700.0, max=0.0)
        ez = torch.exp(z)
        w = ez / (ez.mean() + 1e-15)
        out[p_i] = (w - 1.0).to(team_scores.dtype)
    return out


def compute_behavioral_repulsion(
    behav_vecs: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Zero-sum within-team behavioral novelty bonus from prediction curves `[P, G, N, M]`."""
    p_cnt, g_cnt, n_agents, _ = behav_vecs.shape
    bonuses = torch.zeros((p_cnt, g_cnt, n_agents), dtype=behav_vecs.dtype, device=behav_vecs.device)
    if n_agents <= 1:
        return bonuses

    norms = torch.linalg.norm(behav_vecs.float(), dim=-1, keepdim=True).clamp_min(1e-12)
    unit = behav_vecs.float() / norms

    for p_i in range(p_cnt):
        for g_i in range(g_cnt):
            idx = torch.where(valid_mask[p_i, g_i])[0]
            v_cnt = int(idx.numel())
            if v_cnt <= 1:
                continue
            sub = unit[p_i, g_i, idx]                         # [V, M]
            sim = torch.clamp(sub @ sub.T, -1.0, 1.0)         # [V, V]
            sim.fill_diagonal_(0.0)
            mean_peer_sim = sim.sum(dim=-1) / float(v_cnt - 1)
            novelty = -mean_peer_sim
            centered = novelty - novelty.mean()
            bonuses[p_i, g_i, idx] = centered.to(behav_vecs.dtype)
    return bonuses


def assign_swarm_advantages(
    batch: RolloutBatch,
    policy: SwarmPolicyNet,
    config: CreditConfig,
) -> torch.Tensor:
    """Combine entropic team credit, zero-sum behavioral repulsion, and inbox-masked rate-influence credit."""
    team_adv = compute_team_advantages(batch.team_scores, config)                 # [P, G]
    repel = compute_behavioral_repulsion(batch.behav_vecs, batch.valid_mask)      # [P, G, N]

    # 1-pass inbox-masked counterfactual receiver log-prob lift
    with torch.no_grad():
        lp_with = policy.action_logprobs(batch.obs_with_inbox, batch.actions)     # [P, G, N, R, 5]
        lp_mask = policy.action_logprobs(batch.obs_masked_inbox, batch.actions)   # [P, G, N, R, 5]
        # Counterfactual lift on hypothesis discovery heads [0:3]
        raw_lift = lp_with[..., :3].sum(dim=-1) - lp_mask[..., :3].sum(dim=-1)
        clamped_lift = torch.clamp(raw_lift, min=0.0, max=float(config.max_lift_nats))
        clamped_lift = torch.where(batch.has_delivered_msgs, clamped_lift, torch.zeros_like(clamped_lift))

        recv_gain = (batch.turn_scores_after - batch.turn_scores_before).clamp_min(0.0)
        recv_inf = torch.where(
            recv_gain > 1e-3,
            float(config.influence_coef) * clamped_lift * (1.0 + 3.0 * recv_gain),
            torch.zeros_like(clamped_lift),
        )
        # Attribute counterfactual discovery lift back to causal sender turns `[P, G, send, r_send]`
        sender_credit = torch.einsum("pgirjs,pgir->pgjs", batch.delivered_sender_mask, recv_inf)
        recv_pull_bonus = 0.35 * recv_inf

        # Rate-distortion cost: mild linear cost on concise packets + heavy penalty on excess verbosity (>320 nats)
        nats = batch.sent_msg_nats.clamp_min(0.0)
        excess_nats = (nats - 320.0).clamp_min(0.0)
        rate_cost = float(config.bit_rate_penalty) * (0.12 * nats + 1.35 * excess_nats)
        comm_credit = sender_credit + recv_pull_bonus - rate_cost

    base_agent = team_adv.unsqueeze(-1) + float(config.repulsion_coef) * repel
    return base_agent.unsqueeze(-1) + comm_credit
