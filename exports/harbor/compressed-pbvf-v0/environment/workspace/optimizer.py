"""Baseline Parameter-Based Value Function (PBVF) policy search in ambient weight space.

Trains a Twin State-Conditioned Parameter Value Critic V(s_0, theta) directly over the
71,942-parameter MLP weight vector (Faccio, Kirsch & Schmidhuber, ICLR 2021) within a
480-episode black-box evaluation budget.
"""
from __future__ import annotations

import json
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_api import MLPPolicy


def decode_raw_theta(
    z: torch.Tensor,
    obs_dim: int = 17,
    act_dim: int = 6,
    hidden: int = 256,
) -> torch.Tensor:
    """Apply fan-in scaling to raw latent parameter vector z -> flat_theta in R^71942."""
    shapes = [
        (hidden, obs_dim),
        (hidden,),
        (hidden, hidden),
        (hidden,),
        (act_dim, hidden),
        (act_dim,),
    ]
    scales = [
        1.8 / math.sqrt(obs_dim),
        0.25,
        1.8 / math.sqrt(hidden),
        0.25,
        2.2 / math.sqrt(hidden),
        0.25,
    ]
    parts = []
    idx = 0
    for shp, sc in zip(shapes, scales):
        cnt = math.prod(shp)
        parts.append(z[idx : idx + cnt] * sc)
        idx += cnt
    return torch.cat(parts, dim=0)


class SingleStateParamCritic(nn.Module):
    """State-and-parameter conditioned value network V(s_0, z) with balanced dual stems."""

    def __init__(self, d_obs: int, d_z: int, d_hid: int = 256):
        super().__init__()
        self.z_scale = 1.0 / math.sqrt(max(1, d_z))
        self.s_stem = nn.Sequential(nn.Linear(d_obs, 64), nn.LayerNorm(64), nn.SiLU())
        self.z_stem = nn.Sequential(nn.Linear(d_z, 192), nn.LayerNorm(192), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(256, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, 1),
        )

    def forward(self, s0: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.s_stem(s0), self.z_stem(z * self.z_scale)], dim=-1)
        return self.trunk(h).squeeze(-1)


class TwinPBVFCritic(nn.Module):
    """Twin V_1(s_0, z), V_2(s_0, z) critic."""

    def __init__(self, d_obs: int, d_z: int, d_hid: int = 256):
        super().__init__()
        self.q1 = SingleStateParamCritic(d_obs, d_z, d_hid)
        self.q2 = SingleStateParamCritic(d_obs, d_z, d_hid)

    def forward(self, s0: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(s0, z), self.q2(s0, z)

    def expected_pessimistic_value(self, s0_bank: torch.Tensor, z_cands: torch.Tensor) -> torch.Tensor:
        c_cnt = z_cands.shape[0]
        m_cnt = s0_bank.shape[0]
        s_rep = s0_bank.unsqueeze(0).expand(c_cnt, m_cnt, -1).reshape(c_cnt * m_cnt, -1)
        z_rep = z_cands.unsqueeze(1).expand(c_cnt, m_cnt, -1).reshape(c_cnt * m_cnt, -1)
        v1, v2 = self.forward(s_rep, z_rep)
        pess = 0.5 * (v1 + v2) - 0.4 * (v1 - v2).abs()
        return pess.view(c_cnt, m_cnt).mean(dim=1)


def _fit_critic_and_ascend(
    ep_s0_list: list[torch.Tensor],
    ep_z_list: list[torch.Tensor],
    ep_ret_list: list[float],
    pol_z_list: list[torch.Tensor],
    pol_ret_list: list[float],
    obs_dim: int,
    d_z: int,
    device: torch.device,
) -> tuple[TwinPBVFCritic, torch.Tensor, torch.Tensor]:
    s0_mat = torch.stack(ep_s0_list, dim=0)
    z_ep_mat = torch.stack(ep_z_list, dim=0)
    j_ep = np.array(ep_ret_list, dtype=np.float32)
    j_mean, j_std = float(j_ep.mean()), float(j_ep.std()) + 1e-5
    j_ep_norm = torch.tensor((j_ep - j_mean) / j_std, dtype=torch.float32, device=device)

    critic = TwinPBVFCritic(obs_dim, d_z, d_hid=256).to(device)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=1.5e-3, weight_decay=1e-3)

    n_ep = s0_mat.shape[0]
    bs = min(64, n_ep)
    critic.train()
    for _ in range(60):
        idx = torch.randint(0, n_ep, (bs,), device=device)
        v1, v2 = critic(s0_mat[idx], z_ep_mat[idx])
        y = j_ep_norm[idx]
        loss_c = F.smooth_l1_loss(v1, y) + F.smooth_l1_loss(v2, y)
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()

    critic.eval()
    s0_sub_idx = torch.randint(0, n_ep, (min(24, n_ep),), device=device)
    s0_bank = s0_mat[s0_sub_idx].detach()

    pol_arr = np.array(pol_ret_list, dtype=np.float32)
    top4_idx = np.argsort(pol_arr)[-4:][::-1].copy()
    z_pol_mat = torch.stack(pol_z_list, dim=0)
    anchors = z_pol_mat[torch.tensor(top4_idx, dtype=torch.long, device=device)].clone()

    z_opt = anchors.clone().detach().requires_grad_(True)
    opt_z = torch.optim.Adam([z_opt], lr=0.06)
    for _ in range(30):
        val = critic.expected_pessimistic_value(s0_bank, z_opt)
        trust_pen = 0.15 * ((z_opt - anchors).pow(2).mean(dim=-1))
        obj = (val - trust_pen).sum()
        opt_z.zero_grad()
        (-obj).backward()
        opt_z.step()

    with torch.no_grad():
        pred_vals = critic.expected_pessimistic_value(s0_bank, z_opt)
        best_i = int(pred_vals.argmax().item())
        z_star = z_opt[best_i].detach()
    return critic, z_opt.detach(), z_star


def run_pbvf_search(
    eval_fn: Callable[[torch.Tensor], tuple[torch.Tensor, float]],
    obs_dim: int = 17,
    act_dim: int = 6,
    hidden: int = 256,
    max_episodes: int = 480,
    device: str = "cuda",
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Run PBVF search within `max_episodes` calls to `eval_fn`.

    Returns:
      {
        "best_theta": Tensor[71942],           # best policy discovered during rollouts
        "zero_shot_grad_theta": Tensor[71942], # synthesized via pure critic gradient ascent (never evaluated)
      }
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy_spec = MLPPolicy(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    d_z = policy_spec.num_params  # 71,942 raw ambient parameters

    episodes_per_policy = 4
    total_pol_evals = max_episodes // episodes_per_policy  # 120 policies
    init_pols = min(24, total_pol_evals // 2)

    ep_s0_list: list[torch.Tensor] = []
    ep_z_list: list[torch.Tensor] = []
    ep_ret_list: list[float] = []
    pol_z_list: list[torch.Tensor] = []
    pol_ret_list: list[float] = []

    def eval_candidate(z_cand: torch.Tensor, n_eps: int = episodes_per_policy) -> float:
        flat_theta = decode_raw_theta(z_cand, obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
        rets = []
        for _ in range(n_eps):
            s0, ep_ret = eval_fn(flat_theta)
            ep_s0_list.append(s0.to(device=dev, dtype=torch.float32))
            ep_z_list.append(z_cand.detach())
            ep_ret_list.append(float(ep_ret))
            rets.append(float(ep_ret))
        mean_r = float(np.mean(rets))
        pol_z_list.append(z_cand.detach())
        pol_ret_list.append(mean_r)
        return mean_r

    for _ in range(init_pols):
        z0 = torch.randn(d_z, device=dev) * 0.7
        eval_candidate(z0)

    n_rounds = (total_pol_evals - init_pols) // 8
    for rnd in range(n_rounds):
        _, z_opt, _ = _fit_critic_and_ascend(
            ep_s0_list, ep_z_list, ep_ret_list, pol_z_list, pol_ret_list, obs_dim, d_z, dev
        )
        noise_scale = max(0.08, 0.30 * (1.0 - 0.6 * (rnd / max(1, n_rounds - 1))))
        new_cands = [z_opt[i].detach() for i in range(4)]
        for i in range(4):
            new_cands.append(z_opt[i].detach() + torch.randn(d_z, device=dev) * noise_scale)
        for zc in new_cands:
            eval_candidate(zc)

    best_idx = int(np.argmax(pol_ret_list))
    best_theta = decode_raw_theta(pol_z_list[best_idx], obs_dim=obs_dim, act_dim=act_dim, hidden=hidden).detach().cpu()

    # Final pure zero-shot critic gradient ascent on all collected episodes (never passed to eval_fn)
    _, _, z_star_final = _fit_critic_and_ascend(
        ep_s0_list, ep_z_list, ep_ret_list, pol_z_list, pol_ret_list, obs_dim, d_z, dev
    )
    zero_shot_grad_theta = decode_raw_theta(z_star_final, obs_dim=obs_dim, act_dim=act_dim, hidden=hidden).detach().cpu()

    return {
        "best_theta": best_theta,
        "zero_shot_grad_theta": zero_shot_grad_theta,
    }


if __name__ == "__main__":
    from policy_api import BlackBoxEvaluator

    evaluator = BlackBoxEvaluator(seed=0, max_episodes=480)
    res = run_pbvf_search(evaluator.evaluate, max_episodes=480, seed=0)
    evaluator.close()

    eval_check = BlackBoxEvaluator(seed=999, max_episodes=32)
    best_rets = [eval_check.evaluate(res["best_theta"])[1] for _ in range(16)]
    grad_rets = [eval_check.evaluate(res["zero_shot_grad_theta"])[1] for _ in range(16)]
    eval_check.close()
    print(
        json.dumps(
            {
                "best_return_mean": round(float(np.mean(best_rets)), 2),
                "zero_shot_grad_return_mean": round(float(np.mean(grad_rets)), 2),
            }
        )
    )
