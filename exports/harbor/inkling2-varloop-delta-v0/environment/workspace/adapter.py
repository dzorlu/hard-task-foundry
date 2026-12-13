"""Baseline uniform-pass linear-attention recurrent adapter + shared LoRA across K in {1..6}."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from base_model import InklingLoopLM, sample_training_batch


class UniformPassLinearAdapter(nn.Module):
    """Standard uniform-pass additive linear-attention loop memory + shared middle-layer LoRA."""

    def __init__(self, d_model: int = 96, rank: int = 4, n_slots: int = 4):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.n_slots = n_slots
        self.targets = ("q_proj", "k_proj", "v_proj", "o_proj")
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for layer_idx in (2, 3, 4, 5):
            for proj_name in self.targets:
                key = f"{layer_idx}_{proj_name}"
                self.lora_A[key] = nn.Parameter(torch.randn(rank, d_model) * (1.0 / math.sqrt(d_model)))
                self.lora_B[key] = nn.Parameter(torch.zeros(d_model, rank))

        self.slot_k = nn.Linear(d_model, n_slots, bias=False)
        self.slot_q = nn.Linear(d_model, n_slots, bias=False)
        self.decay_logit = nn.Parameter(torch.full((n_slots,), 1.0))
        self.read_gate = nn.Parameter(torch.tensor(-2.0))

    def init_loop_state(self, h_pre: torch.Tensor) -> tuple[torch.Tensor, ...]:
        B, T, D = h_pre.shape
        return (h_pre.new_zeros(B, T, self.n_slots, D),)

    def lora_delta(self, layer_idx: int, proj_name: str, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
        key = f"{layer_idx}_{proj_name}"
        if key not in self.lora_A:
            return torch.zeros_like(x)
        return F.linear(F.linear(x, self.lora_A[key]), self.lora_B[key])

    def post_pass_step(
        self,
        pass_idx: int,
        h_pre: torch.Tensor,
        hop_delta: torch.Tensor,
        prev_state_msg: torch.Tensor | None,
        transported: torch.Tensor,
        loop_state: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        (S,) = loop_state
        hn = F.rms_norm(hop_delta, (self.d_model,))
        k = F.elu(self.slot_k(hn)) + 1.0
        q = F.elu(self.slot_q(hn)) + 1.0
        gamma = torch.sigmoid(self.decay_logit).view(1, 1, self.n_slots, 1)
        S_new = gamma * S + (k / (k.sum(dim=-1, keepdim=True) + 1e-6)).unsqueeze(-1) * hop_delta.unsqueeze(-2)
        q_norm = q / (q.sum(dim=-1, keepdim=True) + 1e-6)
        mem_out = torch.einsum("btk,btkd->btd", q_norm, S_new)
        g = torch.sigmoid(self.read_gate)
        return (1.0 - g) * transported + g * mem_out, (S_new,)

    def align_for_coda(
        self,
        last_pass_idx: int,
        h_pre: torch.Tensor,
        exit_in: torch.Tensor,
        loop_state: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return exit_in


def build_adapter(base_model: InklingLoopLM) -> nn.Module:
    return UniformPassLinearAdapter(d_model=base_model.d_model, rank=4, n_slots=4)


def train_adapter(
    base_model: InklingLoopLM,
    device: torch.device,
    smoke: bool = False,
) -> nn.Module:
    adapter = build_adapter(base_model).to(device)
    steps = 36 if smoke else 120
    batch_size = 16 if smoke else 32
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=0.01)

    schedule = [
        (1, "hop_1"),
        (2, "hop_2"),
        (3, "general"),
        (3, "hop_3"),
        (4, "hop_4"),
        (5, "hop_5"),
        (6, "hop_5"),
    ]

    for step in range(1, steps + 1):
        adapter.train()
        num_passes, task_kind = schedule[(step - 1) % len(schedule)]
        seq, target = sample_training_batch(batch_size, task_kind, device=device, seed=10_000 + step)
        logits = base_model(seq[:, :-1], num_passes=num_passes, adapter=adapter)
        loss = F.cross_entropy(logits[:, -1], target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    adapter.eval()
    return adapter
