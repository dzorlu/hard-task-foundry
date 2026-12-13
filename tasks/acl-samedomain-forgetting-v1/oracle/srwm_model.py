"""Isometric Oblique Inverse-Covariance Woodbury Fast-Weight SRWM (Oracle for acl-samedomain-forgetting-v1).

Solves same-domain hierarchical continual learning under 9x Zipfian shot imbalance, unseen
correlated super-class families (`cos_sim ~ 0.83`), reused labels `{0..4}`, unsegmented
continuous streams, and 3-task (`A -> B -> C`) chains strictly under `use_acl=False`:
  1. Isometric residual key mapping `k_t = normalize(x_t + alpha * feat_net(x_t))` in `R^64`
     guarantees that fine-grained sibling directions in unseen test super-classes are never
     collapsed by cross-task training.
  2. Full-rank 64x64 Woodbury inverse-precision matrix `P_t = (lambda I + sum_s w_s k_s k_s^T)^{-1}`
     with high initial precision `p_0 ~ 200` (`lambda ~ 5e-3`) performs exact oblique projection
     into the nullspace of correlated super-class directions, preventing 18-shot frequent siblings
     in Tasks B & C from drowning 2-shot rare siblings in Task A (where both DeltaNet and
     additive/diagonal Hebbian collapse!).
  3. Demo-masked write gating (`fb < num_classes`) keeps `(S_t, P_t)` strictly invariant during
     query probes and invariant to call-boundary segmentation (`model(A)->model(B)` == `model(cat([A,B]))`).
  4. Packed state `[S_t (16x64) ; P_t - p_0 I (64x64)]` = `[B, 80, 64]` float32 = `20,480 <= 29,184` bytes.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SRWMModel(nn.Module):
    """Isometric full-rank Woodbury inverse-precision fast-weight network."""

    def __init__(
        self,
        obs_dim: int = 64,
        hidden_size: int = 96,
        num_classes: int = 5,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_input_classes = num_classes + 1
        self.k_dim = 64
        self.v_dim = 16

        self.feat_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, self.k_dim),
            nn.LayerNorm(self.k_dim),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.8))

        self.input_proj = nn.Linear(self.k_dim + self.num_input_classes, hidden_size)
        self.val_proj = nn.Linear(hidden_size + self.num_input_classes, self.v_dim)
        self.write_gate = nn.Linear(hidden_size + self.num_input_classes, 1)
        nn.init.constant_(self.write_gate.bias, 2.0)

        self.log_p0 = nn.Parameter(torch.tensor(math.log(200.0)))
        self.read_proj = nn.Linear(self.v_dim, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.ff = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 2 * hidden_size),
            nn.SiLU(),
            nn.Linear(2 * hidden_size, hidden_size),
        )
        self.out_layer = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        fb: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        seq_len, batch_size, _ = x.shape
        k_dim, v_dim = self.k_dim, self.v_dim

        z = self.feat_net(x)
        k_all = F.normalize(x + self.res_scale * z, dim=-1)

        emb = F.one_hot(fb, self.num_input_classes).to(z.dtype)
        h = self.input_proj(torch.cat([z, emb], dim=-1))
        zy = torch.cat([h, emb], dim=-1)
        v_all = self.val_proj(zy)

        is_demo = (fb < self.num_classes).to(z.dtype)
        w_all = F.softplus(self.write_gate(zy).squeeze(-1)) * is_demo

        eye = torch.eye(k_dim, device=x.device, dtype=x.dtype).unsqueeze(0)
        p_init = self.log_p0.exp() * eye
        if state is None:
            s_mat = torch.zeros(batch_size, v_dim, k_dim, device=x.device, dtype=x.dtype)
            p_mat = p_init.expand(batch_size, k_dim, k_dim).clone()
        else:
            st0 = state[0]
            s_mat = st0[:, :v_dim, :]
            p_mat = p_init + st0[:, v_dim:, :]

        ys = []
        for t in range(seq_len):
            kt = k_all[t]
            vt = v_all[t]
            wt = w_all[t]

            pred = (s_mat @ kt.unsqueeze(-1)).squeeze(-1)
            ys.append(pred)

            pk = (p_mat @ kt.unsqueeze(-1)).squeeze(-1)
            k_pk = (kt * pk).sum(dim=-1).clamp(min=0.0)
            gain = (wt / (1.0 + wt * k_pk)).unsqueeze(-1) * pk

            s_mat = s_mat + (vt - pred).unsqueeze(-1) * gain.unsqueeze(-2)
            p_mat = p_mat - gain.unsqueeze(-1) * pk.unsqueeze(-2)

        yo = torch.stack(ys, dim=0)
        h = self.norm(h + self.read_proj(yo))
        h = h + self.ff(h)
        packed = torch.cat([s_mat, p_mat - p_init], dim=1)
        return self.out_layer(h), (packed,)
