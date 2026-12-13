"""Starter DeltaNet fast-weight associative learner for `acl-samedomain-forgetting-v1`.

Implements a clean multi-head gated DeltaNet fast-weight matrix `W: [B, H, E, E]`
(`9,216` float32 bytes/episode <= `29,184` budget) updated via the online delta rule
`W <- W + beta * (v - W @ k) @ k^T` on labelled support tokens (`fb < num_classes`).
Under forward-only meta-training (`use_acl=False`) on correlated same-domain episodes
with re-assigned labels `0..4`, online DeltaNet learns single-task forward queries (`a`, `b`)
cleanly, while Task B writes overwrite Task A's shared representations (`a_bwd`).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SRWMModel(nn.Module):
    """Multi-head DeltaNet fast-weight baseline mapping `(x, fb, state) -> (logits, new_state)`."""

    def __init__(
        self,
        obs_dim: int = 64,
        hidden_size: int = 96,
        num_classes: int = 5,
        num_layers: int = 1,
        num_head: int = 4,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.num_head = num_head
        self.dim_head = hidden_size // num_head  # E = 24

        self.feat_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.k_projs = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)])
        self.q_projs = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)])
        self.v_embs = nn.ModuleList([nn.Embedding(num_classes, hidden_size) for _ in range(num_layers)])
        self.beta_projs = nn.ModuleList([nn.Linear(hidden_size, num_head) for _ in range(num_layers)])
        self.out_projs = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_layers)])
        self.out_layer = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        fb: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        seq_len, batch_size, _ = x.shape
        h_cnt, e_dim = self.num_head, self.dim_head

        h = self.feat_net(x)
        new_state: list[torch.Tensor] = []

        for i in range(self.num_layers):
            kh = F.normalize(self.k_projs[i](h).view(seq_len, batch_size, h_cnt, e_dim), dim=-1, eps=1e-6)
            qh = F.normalize(self.q_projs[i](h).view(seq_len, batch_size, h_cnt, e_dim), dim=-1, eps=1e-6)
            betas = torch.sigmoid(self.beta_projs[i](h)).unsqueeze(-1)  # [L, B, H, 1]

            if state is None:
                w_mat = torch.zeros(batch_size, h_cnt, e_dim, e_dim, dtype=torch.float32, device=x.device)
            else:
                w_mat = state[i]

            ys: list[torch.Tensor] = []
            for t in range(seq_len):
                qt = qh[t]
                kt = kh[t]
                yt = (w_mat @ qt.unsqueeze(-1)).squeeze(-1)
                ys.append(yt)

                is_demo = (fb[t] < self.num_classes).float().view(batch_size, 1, 1)
                lbl = fb[t].clamp(0, self.num_classes - 1)
                vt = self.v_embs[i](lbl).view(batch_size, h_cnt, e_dim)
                pred = (w_mat @ kt.unsqueeze(-1)).squeeze(-1)
                err = is_demo * betas[t] * (vt - pred)
                w_mat = w_mat + err.unsqueeze(-1) * kt.unsqueeze(-2)

            yo = torch.stack(ys, dim=0).reshape(seq_len, batch_size, h_cnt * e_dim)
            h = self.norms[i](h + self.out_projs[i](yo / math.sqrt(e_dim)))
            new_state.append(w_mat)

        return self.out_layer(h), tuple(new_state)
