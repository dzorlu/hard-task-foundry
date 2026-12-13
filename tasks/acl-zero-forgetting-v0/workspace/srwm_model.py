"""Baseline Self-Referential Weight Matrix (SRWM) model for continual few-shot learning.

Maintains a self-modifying fast-weight tensor W = [W_y | W_q | W_k | w_b] of shape
[B, H, E, 3E+4] per layer updated via the delta rule at every sequence step.
When meta-trained without explicit backward-transfer supervision (`use_acl=False`),
writing Task B into W_y overwrites Task A's associations, causing severe forgetting on `a_bwd`.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SRWMModel(nn.Module):
    """Self-modifying fast-weight network mapping `(x, fb, state) -> (logits, new_state)`.

    Args:
      obs_dim: input observation dimension (64)
      hidden_size: model hidden width (96 = 4 heads x 24 head_dim)
      num_classes: number of episode classes (5; `fb == 5` denotes unknown query label)
      num_layers: number of fast-weight layers (1)
      num_head: number of fast-weight heads (4)
    """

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
        h_cnt, e_dim = num_head, self.dim_head

        self.feat_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.input_proj = nn.Linear(hidden_size + self.num_input_classes, hidden_size)

        # Base self-referential weights [1, H, E, 3E+4] = [W_y (E) | W_q (E) | W_k (E) | w_b (4)]
        w_list = []
        for _ in range(num_layers):
            w_param = nn.Parameter(torch.randn(1, h_cnt, e_dim, 3 * e_dim + 4) / math.sqrt(e_dim))
            with torch.no_grad():
                w_param[..., :e_dim].zero_()
            w_list.append(w_param)
        self.W_base = nn.ParameterList(w_list)

        self.val_projs = nn.ModuleList(
            [nn.Linear(hidden_size + self.num_input_classes, hidden_size) for _ in range(num_layers)]
        )
        gate_init = torch.tensor([1.2, -4.5, -4.5, -4.5]).view(1, 1, 1, 4).expand(num_layers, 1, h_cnt, 4).clone()
        self.gate_bias = nn.Parameter(gate_init)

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
        """Run causal fast-weight recurrence over sequence length L.

        Args:
          x: `[L, B, 64]` float32 observations
          fb: `[L, B]` int64 label tokens (`0..4` for demos, `5` for queries)
          state: optional tuple of per-layer `float32` state tensors (`<= 29,184` bytes/episode)

        Returns:
          logits: `[L, B, 5]` class logits
          new_state: tuple of per-layer `float32` state tensors
        """
        seq_len, batch_size, _ = x.shape
        h_cnt, e_dim = self.num_head, self.dim_head

        z_feat = self.feat_net(x)
        emb = F.one_hot(fb, self.num_input_classes).to(z_feat.dtype)
        h = self.input_proj(torch.cat([z_feat, emb], dim=-1))

        new_state: list[torch.Tensor] = []
        for i in range(self.num_layers):
            zy = torch.cat([h, emb], dim=-1)
            xh = z_feat.view(seq_len, batch_size, h_cnt, e_dim).permute(1, 2, 0, 3)
            vh = self.val_projs[i](zy).view(seq_len, batch_size, h_cnt, e_dim).permute(1, 2, 0, 3)
            hy = h.view(seq_len, batch_size, h_cnt, e_dim).permute(1, 2, 0, 3)

            w0 = self.W_base[i]
            w_mat = w0.expand(batch_size, -1, -1, -1) if state is None else (w0 + state[i])

            ys = []
            for t in range(seq_len):
                xt = xh[:, :, t]
                ht = hy[:, :, t]
                vt = vh[:, :, t]
                _, qt, kt, _ = torch.einsum("nhe,nhem->nhm", xt, w_mat).split([e_dim, e_dim, e_dim, 4], -1)
                _, _, _, bt_raw = torch.einsum("nhe,nhem->nhm", ht, w_mat).split([e_dim, e_dim, e_dim, 4], -1)
                kt = F.normalize(kt, dim=-1)
                qt = F.normalize(qt + kt, dim=-1)
                beta = torch.sigmoid(bt_raw + self.gate_bias[i])

                wy = w_mat[..., :e_dim]
                yt = torch.einsum("nhve,nhe->nhv", wy, qt)
                ys.append(yt)

                cur_y = torch.einsum("nhve,nhe->nhv", wy, kt)
                err_y = beta[..., 0:1] * (vt - cur_y)
                wy_new = wy + err_y.unsqueeze(-1) * kt.unsqueeze(-2)

                w_rest = w_mat[..., e_dim:]
                cur_rest = torch.einsum("nhe,nhem->nhm", kt, w_rest)
                tgt_rest = torch.cat([qt, kt, bt_raw], dim=-1)
                lr_rest = torch.cat(
                    [
                        beta[..., 1:2].expand(-1, -1, e_dim),
                        beta[..., 2:3].expand(-1, -1, e_dim),
                        beta[..., 3:4].expand(-1, -1, 4),
                    ],
                    dim=-1,
                )
                w_rest_new = w_rest + kt.unsqueeze(-1) * (lr_rest * (tgt_rest - cur_rest)).unsqueeze(-2)
                w_mat = torch.cat([wy_new, w_rest_new], dim=-1)

            yo = torch.stack(ys, dim=2).permute(2, 0, 1, 3).reshape(seq_len, batch_size, h_cnt * e_dim)
            h = self.norms[i](h + self.out_projs[i](yo))
            h = h + self.ffs[i](h)
            new_state.append(w_mat - w0)

        return self.out_layer(h), tuple(new_state)
