"""Fixed 2-hidden-layer Tanh MLP policy (71,942 parameters) and black-box episodic evaluator.

DO NOT MODIFY THIS FILE. The grader runs with a fresh unmodified copy of policy_api.py
and an isolated black-box evaluation closure.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn

# Statutory per-channel observation scale for HalfCheetah-v5 (8 qpos + 9 qvel channels)
# ensuring O(1) input scale while keeping episode evaluation 100% stationary.
HALFCHEETAH_OBS_SCALE_NP = np.array(
    [0.25, 0.35, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 2.0, 1.2, 3.0, 7.5, 8.5, 8.5, 7.5, 8.5, 8.5],
    dtype=np.float32,
)


class MLPPolicy(nn.Module):
    """Fixed 2-hidden-layer Tanh MLP mapping obs -> action in [-1, 1]^act_dim.

    Parameter layout of `flat_theta` (length 71,942 for obs_dim=17, act_dim=6, hidden=256):
      0. W1: (hidden, obs_dim)   [4,352]
      1. b1: (hidden,)           [256]
      2. W2: (hidden, hidden)    [65,536]
      3. b2: (hidden,)           [256]
      4. W3: (act_dim, hidden)   [1,536]
      5. b3: (act_dim,)          [6]
    Total = 71,942 float32 parameters.
    """

    def __init__(self, obs_dim: int = 17, act_dim: int = 6, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.shapes: list[tuple[int, ...]] = [
            (hidden, obs_dim),
            (hidden,),
            (hidden, hidden),
            (hidden,),
            (act_dim, hidden),
            (act_dim,),
        ]
        self.num_params: int = sum(math.prod(s) for s in self.shapes)
        if obs_dim == 17:
            scale = torch.from_numpy(HALFCHEETAH_OBS_SCALE_NP.copy())
        else:
            scale = torch.ones(obs_dim, dtype=torch.float32)
        self.register_buffer("obs_scale", scale, persistent=False)

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(obs / self.obs_scale.to(obs.device, obs.dtype), -5.0, 5.0)

    @staticmethod
    def normalize_obs_numpy(obs: np.ndarray) -> np.ndarray:
        if obs.shape[-1] == 17:
            return np.clip(obs / HALFCHEETAH_OBS_SCALE_NP, -5.0, 5.0).astype(np.float32)
        return np.clip(obs, -5.0, 5.0).astype(np.float32)

    def unpack(self, flat_theta: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if flat_theta.ndim != 1 or flat_theta.numel() != self.num_params:
            raise ValueError(f"Expected 1-D flat_theta of length {self.num_params}, got {tuple(flat_theta.shape)}")
        parts = []
        idx = 0
        for shp in self.shapes:
            cnt = math.prod(shp)
            parts.append(flat_theta[idx : idx + cnt].view(shp))
            idx += cnt
        return tuple(parts)

    def unpack_numpy(self, flat_theta_np: np.ndarray) -> tuple[np.ndarray, ...]:
        if flat_theta_np.ndim != 1 or flat_theta_np.size != self.num_params:
            raise ValueError(f"Expected 1-D flat_theta of length {self.num_params}, got {flat_theta_np.shape}")
        parts = []
        idx = 0
        for shp in self.shapes:
            cnt = math.prod(shp)
            parts.append(flat_theta_np[idx : idx + cnt].reshape(shp))
            idx += cnt
        return tuple(parts)

    def forward(self, obs: torch.Tensor, flat_theta: torch.Tensor) -> torch.Tensor:
        W1, b1, W2, b2, W3, b3 = self.unpack(flat_theta)
        x = self.normalize_obs(obs)
        h1 = torch.tanh(x @ W1.t() + b1)
        h2 = torch.tanh(h1 @ W2.t() + b2)
        return torch.tanh(h2 @ W3.t() + b3)

    def act_numpy(self, weights_np: tuple[np.ndarray, ...], obs_np: np.ndarray) -> np.ndarray:
        W1, b1, W2, b2, W3, b3 = weights_np
        x = self.normalize_obs_numpy(obs_np)
        h1 = np.tanh(x @ W1.T + b1)
        h2 = np.tanh(h1 @ W2.T + b2)
        return np.tanh(h2 @ W3.T + b3)


class BlackBoxEvaluator:
    """Black-box episodic policy evaluator on HalfCheetah-v5.

    Exposes ONLY `evaluate(flat_theta) -> (s0_norm, episodic_return)` with a strict
    call budget (`max_episodes = 480`). Never exposes per-step transitions or dynamics.
    """

    def __init__(
        self,
        env_id: str = "HalfCheetah-v5",
        obs_dim: int = 17,
        act_dim: int = 6,
        hidden: int = 256,
        max_episodes: int = 480,
        max_steps: int = 400,
        seed: int = 0,
    ):
        import gymnasium as gym

        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.max_episodes = max_episodes
        self.max_steps = max_steps
        self.seed = seed
        self._episodes_used = 0

        policy = MLPPolicy(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
        env = gym.make(env_id)
        act_low = env.action_space.low.astype(np.float32)
        act_high = env.action_space.high.astype(np.float32)
        act_mid = 0.5 * (act_high + act_low)
        act_amp = 0.5 * (act_high - act_low)

        def _eval_impl(flat_theta: torch.Tensor) -> tuple[torch.Tensor, float]:
            if self._episodes_used >= self.max_episodes:
                raise RuntimeError(f"Episode budget exhausted ({self.max_episodes} episodes max).")
            if not isinstance(flat_theta, torch.Tensor):
                raise TypeError("flat_theta must be a torch.Tensor")
            th_np = flat_theta.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            if not np.all(np.isfinite(th_np)):
                raise ValueError("flat_theta contains NaN or Inf values.")
            weights_np = policy.unpack_numpy(th_np)

            ep_seed = int(self.seed * 100_000 + self._episodes_used)
            self._episodes_used += 1

            obs, _ = env.reset(seed=ep_seed)
            s0_norm = policy.normalize_obs_numpy(obs.astype(np.float32))
            total_reward = 0.0
            for _ in range(self.max_steps):
                raw_act = policy.act_numpy(weights_np, obs.astype(np.float32))
                act = act_mid + act_amp * raw_act
                obs, reward, terminated, truncated, _ = env.step(act)
                total_reward += float(reward)
                if terminated or truncated:
                    break

            return torch.from_numpy(s0_norm), float(total_reward)

        def _close_impl() -> None:
            env.close()

        self._eval_impl = _eval_impl
        self._close_impl = _close_impl

    @property
    def episodes_used(self) -> int:
        return self._episodes_used

    @property
    def episodes_remaining(self) -> int:
        return self.max_episodes - self._episodes_used

    def evaluate(self, flat_theta: torch.Tensor) -> tuple[torch.Tensor, float]:
        return self._eval_impl(flat_theta)

    def close(self) -> None:
        self._close_impl()
