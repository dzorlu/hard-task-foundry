"""Stateful Self-Referential Weight Matrix (SRWM) layer."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def srwm_recurrence(x: torch.Tensor, W: torch.Tensor):
    """Reference PyTorch recurrence for one SRWM layer over a sequence.

    Args:
        x: [N, H, L, E] per-head input slices.
        W: [N, H, E, 3*E + 4] initial fast weights [W_y | W_q | W_k | w_b].
    Returns:
        y: [N, H, L, E] output slices, W_final: [N, H, E, 3*E + 4] updated fast weights.
    """
    N, H, L, E = x.shape
    ys = []
    for t in range(L):
        xt = x[:, :, t]
        out = torch.einsum("nhe,nhem->nhm", xt, W)
        y, q, k, b = out.split([E, E, E, 4], -1)
        q = F.softmax(q, -1)
        k = F.softmax(k, -1)
        beta = torch.sigmoid(b)
        qk = torch.stack([q, k], 2)
        vv = torch.einsum("nhse,nhem->nhsm", qk, W)
        diff = vv[:, :, 0] - vv[:, :, 1]
        lr = torch.cat(
            [
                beta[..., 0:1].expand(-1, -1, E),
                beta[..., 1:2].expand(-1, -1, E),
                beta[..., 2:3].expand(-1, -1, E),
                beta[..., 3:4].expand(-1, -1, 4),
            ],
            -1,
        )
        ins = lr * diff
        W = W + k.unsqueeze(-1) * ins.unsqueeze(-2)
        ys.append(y)
    return torch.stack(ys, 2), W


class SRWMlayer(nn.Module):
    def __init__(
        self,
        num_head: int,
        dim_head: int,
        in_dim: int,
        dropout: float = 0.0,
        beta_init: float = 0.0,
        init_scaler: float = 1.0,
        q_init_scaler: float = 0.01,
        backend: str = "kernel",
    ):
        super().__init__()
        self.num_head = num_head
        self.dim_head = dim_head
        self.in_dim = in_dim
        self.backend = backend

        H, E = num_head, dim_head
        self.W_y = nn.Parameter(torch.empty(1, H, E, E))
        self.W_q = nn.Parameter(torch.empty(1, H, E, E))
        self.W_k = nn.Parameter(torch.empty(1, H, E, E))
        self.w_b = nn.Parameter(torch.empty(1, H, E, 4))
        self.layer_norm = nn.LayerNorm(in_dim)
        self.out_linear = nn.Linear(H * E, in_dim, bias=False)
        self.drop = nn.Dropout(dropout)

        std = init_scaler / math.sqrt(E)
        nn.init.normal_(self.W_y, 0.0, std)
        nn.init.normal_(self.W_q, 0.0, q_init_scaler / math.sqrt(E))
        nn.init.normal_(self.W_k, 0.0, std)
        nn.init.normal_(self.w_b, beta_init, std)

    def base(self) -> torch.Tensor:
        return torch.cat([self.W_y, self.W_q, self.W_k, self.w_b], -1)

    def forward(self, h: torch.Tensor, state: torch.Tensor | None = None):
        # h: [L, B, H*E]; state: [B, H, E, 3*E+4] shift from base weights, or None
        L, B, _ = h.shape
        x = h.reshape(L, B, self.num_head, self.dim_head).permute(1, 2, 0, 3)
        W = self.base().expand(B, -1, -1, -1)
        if state is not None:
            W = W + state

        if self.backend == "kernel":
            from third_party.self_ref_v0 import stateful_self_ref_v0

            E = self.dim_head
            Wy, Wq, Wk, wb = [t.contiguous().clone() for t in W.split([E, E, E, 4], -1)]
            y, Wy, Wq, Wk, wb = stateful_self_ref_v0(x.contiguous(), Wy, Wq, Wk, wb)
            W = torch.cat([Wy, Wq, Wk, wb], -1)
        elif self.backend == "python":
            y, W = srwm_recurrence(x, W)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        y = y.transpose(1, 2).reshape(B, L, -1).transpose(0, 1)
        out = self.layer_norm(h) + self.drop(self.out_linear(y))
        return out, W - self.base().detach()
