"""Baseline Causal Role-Filler DeltaNet Fast-Weight Model for 4-block world streams.

Maintains a single multi-head associative fast-weight matrix `S` of shape `(B, 4, 24, 16)`
plus previous-step key `prev_k` (`1,632` float32 scalars per item).
Achieves strong 1-hop recall (`~90%`), silent fact overwrite (`~99%`), and online drift
adaptation (`~96%`), but fails cross-block 2-hop composition (`~0%`), calibrated TTL
`<unk>` expiry (`~45%`), and `A -> B -> A` unrepeated-key retention (`~13%`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WorldDriftModel(nn.Module):
    """Causal block-recurrent fast-weight model (`<= 200,000` params, `<= 6,144` state floats/item)."""

    def __init__(
        self,
        vocab_size: int = 64,
        n_classes: int = 25,
        d_emb: int = 32,
        d_model: int = 96,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.d_emb = d_emb
        self.h = 4
        self.ek = 24
        self.ev = 16

        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.key_proj = nn.Sequential(
            nn.Linear(2 * d_emb, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.h * self.ek, bias=False),
        )
        self.val_proj = nn.Linear(d_emb, self.h * self.ev, bias=False)
        self.unp_val = nn.Linear(self.h * self.ev, d_emb, bias=False)
        self.write_gate = nn.Linear(d_emb, self.h)
        nn.init.constant_(self.write_gate.bias, -2.0)
        self.fb_gate = nn.Linear(d_emb, self.h)
        nn.init.constant_(self.fb_gate.bias, -1.0)

        self.head = nn.Sequential(
            nn.LayerNorm(6 * d_emb),
            nn.Linear(6 * d_emb, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_emb),
        )
        self.out_scale = nn.Parameter(torch.tensor(3.0))
        self.out_bias = nn.Parameter(torch.zeros(n_classes))

    def forward_block(
        self,
        block_inputs: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Process one block of shape `(B, T, 6)` causally, returning `(logits [B, T, 25], new_state)`."""
        batch_size, seq_len, _ = block_inputs.shape
        h_cnt, ek, ev = self.h, self.ek, self.ev
        dev = block_inputs.device

        if state is None:
            s_mat = torch.zeros(batch_size, h_cnt, ek, ev, dtype=torch.float32, device=dev)
            prev_k = torch.zeros(batch_size, h_cnt, ek, dtype=torch.float32, device=dev)
        else:
            s_mat, prev_k = state

        embs = self.tok_emb(block_inputs)
        k_cur = F.normalize(
            self.key_proj(embs[:, :, 1:3].reshape(batch_size, seq_len, -1)).view(batch_size, seq_len, h_cnt, ek),
            dim=-1,
            eps=1e-6,
        )
        v_fact = self.val_proj(embs[:, :, 3]).view(batch_size, seq_len, h_cnt, ev)
        v_fb = self.val_proj(embs[:, :, 5]).view(batch_size, seq_len, h_cnt, ev)
        b_fact = torch.sigmoid(self.write_gate(embs[:, :, 0])).unsqueeze(-1)
        b_fb = torch.sigmoid(self.fb_gate(embs[:, :, 5])).unsqueeze(-1)

        outs = []
        for t in range(seq_len):
            pred_prev = torch.einsum("bhe,bhev->bhv", prev_k, s_mat)
            s_mat = s_mat + torch.einsum("bhe,bhv->bhev", prev_k, b_fb[:, t] * (v_fb[:, t] - pred_prev))

            kt = k_cur[:, t]
            pred_cur = torch.einsum("bhe,bhev->bhv", kt, s_mat)
            s_mat = s_mat + torch.einsum("bhe,bhv->bhev", kt, b_fact[:, t] * (v_fact[:, t] - pred_cur))

            u = torch.einsum("bhe,bhev->bhv", kt, s_mat).reshape(batch_size, h_cnt * ev)
            hat_v = self.unp_val(u)
            fuse = torch.cat([embs[:, t, :5].reshape(batch_size, -1), hat_v], dim=-1)
            outs.append(hat_v + 0.5 * self.head(fuse))
            prev_k = kt

        seq_v = F.normalize(torch.stack(outs, dim=1), dim=-1, eps=1e-6)
        emb_cls = F.normalize(self.tok_emb.weight[: self.n_classes], dim=-1, eps=1e-6)
        logits = F.softplus(self.out_scale) * 4.0 * torch.matmul(seq_v, emb_cls.t()) + self.out_bias
        return logits, (s_mat, prev_k)
