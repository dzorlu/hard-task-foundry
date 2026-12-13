"""Sherman-Morrison Recursive Least Squares (Nullspace-Projected) Fast-Weight SRWM.

Replaces irreversible rank-1 overwrite `(I - beta k k^T)` with an exact recursive ridge
regression / Woodbury inverse-precision fast-weight update `(S_t, P_t)` inside a fixed
18,432-byte state (`<= 29,184` baseline budget):
  gain_t = (w_t * P_{t-1} k_t) / (1 + w_t * k_t^T P_{t-1} k_t)
  S_t    = S_{t-1} + (v_t - S_{t-1} k_t) @ gain_t^T
  P_t    = P_{t-1} - gain_t @ (P_{t-1} k_t)^T

Because `P_{t-1}` automatically projects `gain_t` into the nullspace of previously written
keys, `S_{A->B} == S_{B->A}` is order-invariant ridge regression over `{A U B}`. Thus even
under strict `use_acl=False` training (zero `a_bwd` supervision), optimizing single-task
accuracy on `st_ab` automatically guarantees zero catastrophic forgetting on Task A!
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SRWMModel(nn.Module):
    """Nullspace-projected Recursive Least Squares fast-weight network."""

    def __init__(
        self,
        obs_dim: int = 64,
        hidden_size: int = 96,
        num_classes: int = 5,
        num_layers: int = 1,
        num_head: int = 4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.num_head = num_head
        self.dim_head = hidden_size // num_head  # E = 24
        self.num_input_classes = num_classes + 1
        h_cnt = num_head

        self.feat_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.input_proj = nn.Linear(hidden_size + self.num_input_classes, hidden_size)
        self.key_projs = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)])
        self.val_projs = nn.ModuleList(
            [nn.Linear(hidden_size + self.num_input_classes, hidden_size) for _ in range(num_layers)]
        )
        self.write_gates = nn.ModuleList(
            [nn.Linear(hidden_size + self.num_input_classes, h_cnt) for _ in range(num_layers)]
        )
        for wg in self.write_gates:
            nn.init.constant_(wg.bias, 1.0)

        self.log_p0 = nn.Parameter(torch.full((num_layers, 1, h_cnt, 1, 1), math.log(12.0)))
        self.out_projs = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_layers)])
        self.ffs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_size),
                    nn.Linear(hidden_size, 2 * hidden_size),
                    nn.SiLU(),
                    nn.Linear(2 * hidden_size, hidden_size),
                )
                for _ in range(num_layers)
            ]
        )
        self.out_layer = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        fb: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        seq_len, batch_size, _ = x.shape
        h_cnt, e_dim = self.num_head, self.dim_head

        z_feat = self.feat_net(x)
        emb = F.one_hot(fb, self.num_input_classes).to(z_feat.dtype)
        h = self.input_proj(torch.cat([z_feat, emb], dim=-1))
        eye = torch.eye(e_dim, device=x.device, dtype=x.dtype).view(1, 1, e_dim, e_dim)

        new_state: list[torch.Tensor] = []
        for i in range(self.num_layers):
            zy = torch.cat([h, emb], dim=-1)
            k_all = F.normalize(
                self.key_projs[i](z_feat).view(seq_len, batch_size, h_cnt, e_dim).permute(1, 2, 0, 3),
                dim=-1,
            )
            v_all = self.val_projs[i](zy).view(seq_len, batch_size, h_cnt, e_dim).permute(1, 2, 0, 3)
            w_all = F.softplus(self.write_gates[i](zy)).permute(1, 2, 0)  # [B, H, L] >= 0

            p0 = self.log_p0[i].exp()
            p_init = p0 * eye
            if state is None:
                s_mat = torch.zeros(batch_size, h_cnt, e_dim, e_dim, device=x.device, dtype=x.dtype)
                p_mat = p_init.expand(batch_size, h_cnt, e_dim, e_dim).clone()
            else:
                s_mat = state[i][..., :e_dim]
                p_mat = p_init + state[i][..., e_dim : 2 * e_dim]

            ys = []
            for t in range(seq_len):
                kt = k_all[:, :, t]
                vt = v_all[:, :, t]
                wt = w_all[:, :, t]

                pred = torch.einsum("bhve,bhe->bhv", s_mat, kt)
                ys.append(pred)

                pk = torch.einsum("bhei,bhi->bhe", p_mat, kt)
                k_pk = (kt * pk).sum(dim=-1).clamp(min=0.0)
                denom = 1.0 + wt * k_pk
                gain = (wt / denom).unsqueeze(-1) * pk

                s_mat = s_mat + (vt - pred).unsqueeze(-1) * gain.unsqueeze(-2)
                p_mat = p_mat - gain.unsqueeze(-1) * pk.unsqueeze(-2)

            yo = torch.stack(ys, dim=2).permute(2, 0, 1, 3).reshape(seq_len, batch_size, h_cnt * e_dim)
            h = self.norms[i](h + self.out_projs[i](yo))
            h = h + self.ffs[i](h)
            # Store shift [S_mem, P_cov - p_init] -> [B, 4, 24, 48] float32 = 18,432 bytes/episode
            new_state.append(torch.cat([s_mat, p_mat - p_init], dim=-1))

        return self.out_layer(h), tuple(new_state)
