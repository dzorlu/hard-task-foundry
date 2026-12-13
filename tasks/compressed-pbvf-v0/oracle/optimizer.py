"""Spectral Parameter-Based Value Functions (DCT-PBVF) for wide MLP policy search.

Synthesizes Koutnik, Gomez & Schmidhuber (2010, DCT Compressed Network Search) with
Faccio, Kirsch & Schmidhuber (ICLR 2021, Parameter-Based Value Functions V(s_0, z)).
Parameterizes the 71,942-weight MLP via truncated 2D Discrete Cosine Transform bases
with width-invariant neural-field scaling, breaking hidden-neuron permutation symmetry
so the critic V(s_0, c) maintains rank correlation and supports zero-shot gradient ascent.
"""
from __future__ import annotations

import json
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_dct_matrix(n: int, k: int, device: torch.device) -> torch.Tensor:
    """Orthonormal 1D DCT-II basis of shape (n, k), k <= n, satisfying U.T @ U = I_k."""
    k = min(n, k)
    i = torch.arange(n, dtype=torch.float32, device=device).unsqueeze(1)
    j = torch.arange(k, dtype=torch.float32, device=device).unsqueeze(0)
    u_mat = torch.cos(math.pi * (i + 0.5) * j / n) * math.sqrt(2.0 / n)
    u_mat[:, 0] *= 1.0 / math.sqrt(2.0)
    return u_mat


class SpectralPolicyDecoder:
    """Maps a low-frequency spectral coefficient vector c in R^K to flat_theta in R^71942."""

    def __init__(
        self,
        obs_dim: int = 17,
        act_dim: int = 6,
        hidden: int = 256,
        k_latent: int = 64,
        device: torch.device = torch.device("cpu"),
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.device = device

        n1 = min(obs_dim, 4)
        m1 = max(2, min(hidden, round(12 / n1)))
        n3 = min(act_dim, 4)
        m3 = max(2, min(hidden, round(12 / n3)))
        b1_k = min(hidden, 4)
        b2_k = min(hidden, 4)
        b3_k = act_dim
        used = m1 * n1 + n3 * m3 + b1_k + b2_k + b3_k
        rem = max(9, k_latent - used)
        m2_r = min(hidden, max(3, int(round(math.sqrt(rem)))))
        m2_c = min(hidden, max(3, rem // m2_r))

        self.u1 = make_dct_matrix(hidden, m1, device)
        self.v1 = make_dct_matrix(obs_dim, n1, device)
        self.ub1 = make_dct_matrix(hidden, b1_k, device)
        self.u2 = make_dct_matrix(hidden, m2_r, device)
        self.v2 = make_dct_matrix(hidden, m2_c, device)
        self.ub2 = make_dct_matrix(hidden, b2_k, device)
        self.u3 = make_dct_matrix(act_dim, n3, device)
        self.v3 = make_dct_matrix(hidden, m3, device)

        self.dct_dims = [(m1, n1), (b1_k,), (m2_r, m2_c), (b2_k,), (n3, m3), (b3_k,)]
        self.latent_dim = sum(math.prod(d) for d in self.dct_dims)

    def decode_flat(self, c: torch.Tensor) -> torch.Tensor:
        h = self.hidden
        parts = []
        idx = 0
        for d in self.dct_dims:
            cnt = math.prod(d)
            parts.append(c[idx : idx + cnt].view(d))
            idx += cnt
        c1, cb1, c2, cb2, c3, cb3 = parts
        m1, n1 = self.dct_dims[0]
        _, m2_c = self.dct_dims[2]
        _, m3 = self.dct_dims[4]

        w1 = 2.0 * math.sqrt(h / (m1 * n1)) * (self.u1 @ c1 @ self.v1.t())
        b1 = 0.25 * math.sqrt(h / cb1.numel()) * (self.ub1 @ cb1)
        w2 = (2.2 / math.sqrt(m2_c)) * (self.u2 @ c2 @ self.v2.t())
        b2 = 0.25 * math.sqrt(h / cb2.numel()) * (self.ub2 @ cb2)
        w3 = (3.8 / math.sqrt(h * m3)) * (self.u3 @ c3 @ self.v3.t())
        b3 = 0.25 * cb3

        return torch.cat(
            [w1.reshape(-1), b1.reshape(-1), w2.reshape(-1), b2.reshape(-1), w3.reshape(-1), b3.reshape(-1)],
            dim=0,
        )


class SingleStateParamCritic(nn.Module):
    """State-and-spectral-parameter conditioned value head V_k(s_0, c)."""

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


class EnsemblePBVFCritic(nn.Module):
    """Ensemble of M state-conditioned spectral PBVF critics for pessimistic gradient ascent."""

    def __init__(self, d_obs: int, d_z: int, n_heads: int = 4, d_hid: int = 256):
        super().__init__()
        self.heads = nn.ModuleList([SingleStateParamCritic(d_obs, d_z, d_hid) for _ in range(n_heads)])

    def forward_all(self, s0: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.stack([head(s0, z) for head in self.heads], dim=0)

    def expected_pessimistic_value(
        self, s0_bank: torch.Tensor, z_cands: torch.Tensor, pess_coef: float = 0.55
    ) -> torch.Tensor:
        c_cnt = z_cands.shape[0]
        m_cnt = s0_bank.shape[0]
        s_rep = s0_bank.unsqueeze(0).expand(c_cnt, m_cnt, -1).reshape(c_cnt * m_cnt, -1)
        z_rep = z_cands.unsqueeze(1).expand(c_cnt, m_cnt, -1).reshape(c_cnt * m_cnt, -1)
        preds = self.forward_all(s_rep, z_rep)  # (K, C*M)
        mean_v = preds.mean(dim=0)
        std_v = preds.std(dim=0, unbiased=False)
        pess = mean_v - pess_coef * std_v
        return pess.view(c_cnt, m_cnt).mean(dim=1)


def _fit_spectral_critic(
    ep_s0_list: list[torch.Tensor],
    ep_c_list: list[torch.Tensor],
    ep_ret_list: list[float],
    obs_dim: int,
    d_z: int,
    device: torch.device,
    steps: int = 200,
) -> tuple[EnsemblePBVFCritic, torch.Tensor]:
    s0_mat = torch.stack(ep_s0_list, dim=0)
    c_ep_mat = torch.stack(ep_c_list, dim=0)
    j_ep = np.array(ep_ret_list, dtype=np.float32)
    j_mean, j_std = float(j_ep.mean()), float(j_ep.std()) + 1e-5
    j_ep_norm = torch.tensor((j_ep - j_mean) / j_std, dtype=torch.float32, device=device)

    critic = EnsemblePBVFCritic(obs_dim, d_z, n_heads=4, d_hid=256).to(device)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=1.5e-3, weight_decay=3e-3)

    n_ep = s0_mat.shape[0]
    bs = min(128, n_ep)
    critic.train()
    for _ in range(steps):
        loss_c = torch.tensor(0.0, device=device)
        for head in critic.heads:
            idx = torch.randint(0, n_ep, (bs,), device=device)
            pred = head(s0_mat[idx], c_ep_mat[idx])
            loss_c = loss_c + F.smooth_l1_loss(pred, j_ep_norm[idx])
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()

    critic.eval()
    s0_sub_idx = torch.randint(0, n_ep, (min(32, n_ep),), device=device)
    s0_bank = s0_mat[s0_sub_idx].detach()
    return critic, s0_bank


def _ascend_spectral_critic(
    critic: EnsemblePBVFCritic,
    s0_bank: torch.Tensor,
    anchors: torch.Tensor,
    lr: float = 0.045,
    n_steps: int = 30,
    trust_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_opt = anchors.clone().detach().requires_grad_(True)
    opt_z = torch.optim.Adam([c_opt], lr=lr)
    for _ in range(n_steps):
        val = critic.expected_pessimistic_value(s0_bank, c_opt)
        trust_pen = trust_weight * ((c_opt - anchors).pow(2).mean(dim=-1))
        obj = (val - trust_pen).sum()
        opt_z.zero_grad()
        (-obj).backward()
        opt_z.step()

    with torch.no_grad():
        pred_vals = critic.expected_pessimistic_value(s0_bank, c_opt)
        best_i = int(pred_vals.argmax().item())
        c_star = c_opt[best_i].detach()
    return c_opt.detach(), c_star


def run_pbvf_search(
    eval_fn: Callable[[torch.Tensor], tuple[torch.Tensor, float]],
    obs_dim: int = 17,
    act_dim: int = 6,
    hidden: int = 256,
    max_episodes: int = 480,
    device: str = "cuda",
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Spectral DCT-PBVF policy search under strict black-box episode budget."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    decoder = SpectralPolicyDecoder(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden, k_latent=64, device=dev)
    d_z = decoder.latent_dim

    ep_s0_list: list[torch.Tensor] = []
    ep_c_list: list[torch.Tensor] = []
    ep_ret_list: list[float] = []

    pol_c_list: list[torch.Tensor] = []
    pol_rets_per_cand: list[list[float]] = []
    episodes_used = 0

    def eval_spectral_candidate(c_vec: torch.Tensor, n_eps: int) -> float:
        nonlocal episodes_used
        n_run = min(n_eps, max_episodes - episodes_used)
        if n_run <= 0:
            return -1e9
        flat_theta = decoder.decode_flat(c_vec)
        rets = []
        for _ in range(n_run):
            s0, ep_ret = eval_fn(flat_theta)
            episodes_used += 1
            ep_s0_list.append(s0.to(device=dev, dtype=torch.float32))
            ep_c_list.append(c_vec.detach())
            ep_ret_list.append(float(ep_ret))
            rets.append(float(ep_ret))
        pol_c_list.append(c_vec.detach())
        pol_rets_per_cand.append(rets)
        return float(np.mean(rets))

    def append_evals_to_existing(cand_idx: int, n_eps: int) -> None:
        nonlocal episodes_used
        n_run = min(n_eps, max_episodes - episodes_used)
        if n_run <= 0:
            return
        c_vec = pol_c_list[cand_idx]
        flat_theta = decoder.decode_flat(c_vec)
        for _ in range(n_run):
            s0, ep_ret = eval_fn(flat_theta)
            episodes_used += 1
            ep_s0_list.append(s0.to(device=dev, dtype=torch.float32))
            ep_c_list.append(c_vec)
            ep_ret_list.append(float(ep_ret))
            pol_rets_per_cand[cand_idx].append(float(ep_ret))

    # 1. Antithetic initial spectral exploration: 24 policies x 4 episodes = 96 episodes
    episodes_per_policy = 4
    init_pairs = min(12, max(2, (max_episodes // (episodes_per_policy * 4))))
    for _ in range(init_pairs):
        z_half = torch.randn(d_z, device=dev) * 0.70
        eval_spectral_candidate(z_half, episodes_per_policy)
        eval_spectral_candidate(-z_half, episodes_per_policy)

    # Reserve up to 32 episodes at the end to confirm top-4 empirical policies (8 extra eps each)
    confirm_budget = 32 if max_episodes >= 240 else 0
    search_limit = max_episodes - confirm_budget
    n_rounds = max(1, (search_limit - episodes_used) // (8 * episodes_per_policy))

    # 2. Iterative PBVF critic fit + spectral gradient ascent rounds
    for rnd in range(n_rounds):
        if episodes_used + 8 * episodes_per_policy > search_limit:
            break
        critic, s0_bank = _fit_spectral_critic(ep_s0_list, ep_c_list, ep_ret_list, obs_dim, d_z, dev, steps=180)
        pol_means = np.array([float(np.mean(rs)) for rs in pol_rets_per_cand], dtype=np.float32)
        top4_idx = np.argsort(pol_means)[-4:][::-1].copy()
        c_pol_mat = torch.stack(pol_c_list, dim=0)
        anchors = c_pol_mat[torch.tensor(top4_idx, dtype=torch.long, device=dev)].clone()

        c_opt, _ = _ascend_spectral_critic(critic, s0_bank, anchors, lr=0.055, n_steps=30, trust_weight=0.18)
        noise_scale = max(0.08, 0.28 * (1.0 - 0.65 * (rnd / max(1, n_rounds - 1))))
        new_cands = [c_opt[i].detach() for i in range(4)]
        for i in range(4):
            new_cands.append(c_opt[i].detach() + torch.randn(d_z, device=dev) * noise_scale)
        for zc in new_cands:
            eval_spectral_candidate(zc, episodes_per_policy)

    # 3. Confirmation rollouts on top-4 empirical candidates to eliminate 4-episode noise flukes
    if max_episodes - episodes_used >= 8:
        pol_means = np.array([float(np.mean(rs)) for rs in pol_rets_per_cand], dtype=np.float32)
        top4_idx = np.argsort(pol_means)[-4:][::-1].copy()
        per_top = (max_episodes - episodes_used) // len(top4_idx)
        for idx_c in top4_idx:
            append_evals_to_existing(int(idx_c), per_top)

    # Select empirical best_theta favoring candidates confirmed across multiple episodes
    confirmed_scores = []
    for idx_c, rs in enumerate(pol_rets_per_cand):
        # Lower-confidence-bound adjustment so single noisy 4-episode flukes do not beat 12-ep winners
        mean_r = float(np.mean(rs))
        se_r = float(np.std(rs) / math.sqrt(max(1, len(rs))))
        confirmed_scores.append(mean_r - 0.35 * se_r)
    best_idx = int(np.argmax(confirmed_scores))
    best_theta = decoder.decode_flat(pol_c_list[best_idx]).detach().cpu()

    # 4. Pure zero-shot differentiable gradient ascent on the final ensemble critic V(s_0, c)
    #    using ALL collected episodes; NEVER passed to eval_fn!
    final_critic, final_s0_bank = _fit_spectral_critic(
        ep_s0_list, ep_c_list, ep_ret_list, obs_dim, d_z, dev, steps=240
    )
    top4_final_idx = np.argsort(np.array(confirmed_scores, dtype=np.float32))[-4:][::-1].copy()
    c_pol_mat = torch.stack(pol_c_list, dim=0)
    final_anchors = c_pol_mat[torch.tensor(top4_final_idx, dtype=torch.long, device=dev)].clone()

    _, c_star_final = _ascend_spectral_critic(
        final_critic, final_s0_bank, final_anchors, lr=0.018, n_steps=25, trust_weight=1.8
    )
    zero_shot_grad_theta = decoder.decode_flat(c_star_final).detach().cpu()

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
