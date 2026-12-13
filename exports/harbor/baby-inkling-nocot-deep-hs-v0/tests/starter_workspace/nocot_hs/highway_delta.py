"""Baseline cross-pass residual retrofit for `AnchorLoopLM`.

Implements a clean step-0-equivalent 1-lane scalar-gated residual wrapper around
the frozen `2+6+2` `AnchorLoopLM`.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from anchor_core import AnchorLoopLM


class RetrofittedLoopLM(nn.Module):
    """1-lane identity-initialized residual gate wrapper over frozen `AnchorLoopLM`."""

    def __init__(self, anchor: AnchorLoopLM):
        super().__init__()
        self.anchor = anchor
        self.dim = anchor.dim
        n_blocks = len(anchor.core)
        self.attn_gates = nn.Parameter(torch.zeros(n_blocks))
        self.mlp_gates = nn.Parameter(torch.zeros(n_blocks))

    def forward_prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.anchor.forward_prelude(input_ids)

    def init_state(self, x_prelude: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"x": x_prelude.clone()}

    def run_one_pass(
        self,
        state: dict[str, torch.Tensor],
        x_prelude: torch.Tensor,
        pass_idx: int,
    ) -> dict[str, torch.Tensor]:
        del x_prelude, pass_idx
        x = state["x"]
        for idx, blk in enumerate(self.anchor.core):
            g_a = 1.0 + 0.15 * torch.tanh(self.attn_gates[idx])
            g_m = 1.0 + 0.15 * torch.tanh(self.mlp_gates[idx])
            x = x + g_a * blk.attn(blk.attn_norm(x))
            x = x + g_m * blk.mlp(blk.mlp_norm(x))
        return {"x": x}

    def readout_logits(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.anchor.forward_coda(state["x"])

    def forward_logits(self, input_ids: torch.Tensor, num_passes: int = 3) -> torch.Tensor:
        x_pre = self.forward_prelude(input_ids)
        state = self.init_state(x_pre)
        for pass_idx in range(int(num_passes)):
            state = self.run_one_pass(state, x_pre, pass_idx)
        return self.readout_logits(state)


def build_retrofitted_model(anchor: AnchorLoopLM) -> RetrofittedLoopLM:
    """Wrap frozen `anchor` in a step-0-equivalent retrofitted looped model."""
    for param in anchor.parameters():
        param.requires_grad_(False)
    return RetrofittedLoopLM(anchor)
