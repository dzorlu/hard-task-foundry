"""Read-only competing baseline for acl-samedomain-forgetting-v1.

Implements a commutative normalized Additive-Hebbian fast-weight associative memory
(`S = S + k @ v^T` with diagonal key-count normalization) within the exact `<= 29,184`
byte float32 episode state budget. Unlike overwrite-based DeltaNet (`srwm_model.py`),
commutative Hebbian addition does not explicitly erase Task A during Task B, but suffers
severe cross-talk under correlated same-domain super-classes and 9x Zipfian shot imbalance.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveHebbianBaseline(nn.Module):
    """Normalized additive Hebbian fast-weight baseline (`<= 29,184` float32 bytes/episode)."""

    def __init__(
        self,
        obs_dim: int = 64,
        hidden_size: int = 96,
        num_classes: int = 5,
        num_head: int = 4,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_head = num_head
        self.dim_head = hidden_size // num_head  # 24

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_emb = nn.Embedding(num_classes, hidden_size)
        self.log_temp = nn.Parameter(torch.tensor(math.log(8.0)))
        self.readout = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        fb: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        seq_len, batch_size, _ = x.shape
        h_cnt, d_h = self.num_head, self.dim_head

        z = self.encoder(x)
        k_all = F.normalize(self.k_proj(z).view(seq_len, batch_size, h_cnt, d_h), dim=-1)
        q_all = F.normalize(self.q_proj(z).view(seq_len, batch_size, h_cnt, d_h), dim=-1)

        if state is None:
            mem = torch.zeros(batch_size, h_cnt, d_h, d_h, dtype=torch.float32, device=x.device)
            denom = torch.ones(batch_size, h_cnt, d_h, dtype=torch.float32, device=x.device) * 1e-2
        else:
            mem, denom = state[0], state[1]

        scale = self.log_temp.exp().clamp(1.0, 32.0)
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            qt = q_all[t]
            kt = k_all[t]
            norm_q = qt / denom.sqrt().clamp_min(1e-3)
            yt = torch.einsum("bhkv,bhk->bhv", mem, norm_q).reshape(batch_size, h_cnt * d_h)
            outs.append(self.readout(yt * (scale / math.sqrt(d_h))))

            is_demo = (fb[t] < self.num_classes).float().view(batch_size, 1, 1)
            lbl = fb[t].clamp(0, self.num_classes - 1)
            vt = self.v_emb(lbl).view(batch_size, h_cnt, d_h)
            mem = mem + is_demo.unsqueeze(-1) * torch.einsum("bhk,bhv->bhkv", kt, vt)
            denom = denom + is_demo * (kt.pow(2) + 1e-2)

        return torch.stack(outs, dim=0), (mem, denom)
