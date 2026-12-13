"""R3 Gated-Delta Recurrent Adapter with Pass-Aligned Coda Bridge and K=3 KL Self-Distillation."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from base_model import InklingLoopLM, sample_training_batch


class R3GatedDeltaAdapter(nn.Module):
    """Per-token gated-delta recurrent memory S + pass-conditioned attention LoRA + Coda carrier bridge."""

    def __init__(self, d_model: int = 96, lora_rank: int = 4, bridge_rank: int = 24, d_slots: int = 8):
        super().__init__()
        self.d_model = d_model
        self.d_slots = d_slots

        # 1. Pass-conditioned LoRA on shared middle attention projections (`pass 0` vs `pass >= 1`)
        self.targets = ("q_proj", "v_proj", "o_proj")
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self.pg = nn.ParameterDict()
        for li in (2, 3, 4, 5):
            for tn in self.targets:
                key = f"{li}_{tn}"
                self.A[key] = nn.Parameter(torch.randn(lora_rank, d_model) * (1.0 / math.sqrt(d_model)))
                self.B[key] = nn.Parameter(torch.zeros(d_model, lora_rank))
                self.pg[key] = nn.Parameter(torch.ones(2, lora_rank))

        # 2. Per-token Gated-Delta associative slot state `S` (`[B, T, d_slots, d_model]`):
        #    `err = hop_delta - (k * alpha) @ S`, `S_new = alpha * S + (beta * k)^T err`
        self.norm_d = nn.RMSNorm(d_model)
        self.W_k = nn.Linear(d_model, d_slots, bias=False)
        self.gate_proj_in = nn.Linear(d_model, 4, bias=False)
        nn.init.normal_(self.gate_proj_in.weight, 0.0, 0.02)

        self.alpha_head = nn.Linear(5, d_slots, bias=True)
        nn.init.zeros_(self.alpha_head.weight)
        with torch.no_grad():
            self.alpha_head.weight[:, 0] = -24.0
        nn.init.constant_(self.alpha_head.bias, 31.5)

        self.beta_head = nn.Linear(5, 1, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        with torch.no_grad():
            self.beta_head.weight[0, 0] = 24.0
        nn.init.constant_(self.beta_head.bias, -31.5)

        # 3. Pass-bucket Coda exit bridge (`buckets 0, 1, 2, >=3` so all deep passes share identical exit alignment)
        self.bucket_emb = nn.Parameter(torch.randn(4, bridge_rank) * 0.8)
        self.ctx_A = nn.Linear(d_model, bridge_rank, bias=False)
        nn.init.normal_(self.ctx_A.weight, 0.0, 0.20)
        self.coda_B = nn.Linear(bridge_rank, d_model, bias=True)
        nn.init.zeros_(self.coda_B.weight)
        nn.init.zeros_(self.coda_B.bias)

        self.mix_logit = nn.Parameter(torch.tensor(2.8))

    def init_loop_state(self, h_pre: torch.Tensor) -> tuple[torch.Tensor, ...]:
        B, T, D = h_pre.shape
        S = h_pre.new_zeros(B, T, self.d_slots, D)
        o_mem = h_pre.new_zeros(B, T, D)
        mem_res = h_pre.new_zeros(B, T, D)
        return (S, o_mem, mem_res)

    def lora_delta(self, layer_idx: int, proj_name: str, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
        key = f"{layer_idx}_{proj_name}"
        if key not in self.A:
            return torch.zeros_like(x)
        gate = self.pg[key][0 if pass_idx == 0 else 1]
        return F.linear(F.linear(x, self.A[key]) * gate, self.B[key])

    def post_pass_step(
        self,
        pass_idx: int,
        h_pre: torch.Tensor,
        hop_delta: torch.Tensor,
        prev_state_msg: torch.Tensor | None,
        transported: torch.Tensor,
        loop_state: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        S, prev_mem, _ = loop_state
        dn = self.norm_d(hop_delta)
        rms = hop_delta.norm(dim=-1, keepdim=True) * (self.d_model ** -0.5)
        g_in = torch.cat([rms, torch.tanh(self.gate_proj_in(dn))], dim=-1)

        k = F.normalize(self.W_k(dn), p=2, dim=-1, eps=1e-6)
        alpha = torch.sigmoid(self.alpha_head(g_in))
        beta = torch.sigmoid(self.beta_head(g_in))

        pred = torch.einsum("btk,btkd->btd", k * alpha, S)
        err = hop_delta - pred
        S_new = alpha.unsqueeze(-1) * S + (beta * k).unsqueeze(-1) * err.unsqueeze(-2)
        o_step = pred + beta * err
        o_mem = (1.0 - beta) * prev_mem + beta * o_step

        mix = torch.sigmoid(self.mix_logit)
        state_next = (1.0 - mix) * transported + mix * hop_delta
        return state_next, (S_new, o_mem, o_mem - 2.0 * hop_delta)

    def align_for_coda(
        self,
        last_pass_idx: int,
        h_pre: torch.Tensor,
        exit_in: torch.Tensor,
        loop_state: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        _, _, mem_res = loop_state
        mix = torch.sigmoid(self.mix_logit)
        b_idx = min(int(last_pass_idx), 3)
        z = torch.tanh(self.bucket_emb[b_idx] + 0.60 * self.ctx_A(F.rms_norm(h_pre, (self.d_model,))))
        return exit_in + mix * mem_res + self.coda_B(z)


def build_adapter(base_model: InklingLoopLM) -> nn.Module:
    return R3GatedDeltaAdapter(d_model=base_model.d_model, lora_rank=4, bridge_rank=24, d_slots=8)


def train_adapter(
    base_model: InklingLoopLM,
    device: torch.device,
    smoke: bool = False,
) -> nn.Module:
    adapter = build_adapter(base_model).to(device)
    steps = 32 if smoke else 120
    sub_bs = 4 if smoke else 8

    lora_p, coda_p, mem_p, mix_p = [], [], [], [adapter.mix_logit]
    for name, param in adapter.named_parameters():
        if name == "mix_logit":
            continue
        elif name.startswith(("A.", "B.", "pg.")):
            lora_p.append(param)
        elif name.startswith(("bucket_emb", "ctx_A", "coda_B")):
            coda_p.append(param)
        else:
            mem_p.append(param)

    optimizer = torch.optim.AdamW([
        {"params": coda_p, "lr": 4.0e-2 if smoke else 2.2e-2, "weight_decay": 0.005},
        {"params": lora_p, "lr": 5.0e-4, "weight_decay": 0.005},
        {"params": mem_p,  "lr": 1.0e-3, "weight_decay": 0.0},
        {"params": mix_p,  "lr": 5.0e-3, "weight_decay": 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-3)
    deep_choices = [(4, "hop_4"), (5, "hop_5"), (6, "hop_5"), (6, "hop_2")]

    seed_base = int(torch.randint(0, 1_000_000, (1,)).item())

    for st in range(1, steps + 1):
        adapter.train()
        optimizer.zero_grad(set_to_none=True)

        # 1. Shallow K in {1, 2} + KL self-distillation from frozen K=3 teacher
        K_sh, tk_sh = (1, "hop_1") if (st % 2 == 1) else (2, "hop_2")
        s1, y1 = sample_training_batch(sub_bs, tk_sh, device=device, seed=seed_base + 5 * st)
        in1 = s1[:, :-1]
        lg1 = base_model(in1, num_passes=K_sh, adapter=adapter)[:, -1]
        with torch.no_grad():
            t1 = base_model(in1, num_passes=3, adapter=None)[:, -1]
        loss_sh = F.cross_entropy(lg1, y1) + 0.5 * F.kl_div(
            F.log_softmax(lg1 / 2.0, dim=-1), F.softmax(t1 / 2.0, dim=-1), reduction="batchmean"
        ) * 4.0

        # 2. K=3 capability anchor (`general` + `hop_3` combined every step) with KL preservation
        half_k3 = max(2, sub_bs // 2)
        sg, yg = sample_training_batch(half_k3, "general", device=device, seed=seed_base + 5 * st + 1)
        sh3, yh3 = sample_training_batch(half_k3, "hop_3", device=device, seed=seed_base + 5 * st + 2)
        in2 = torch.cat([sg[:, :-1], sh3[:, :-1]], dim=0)
        y2 = torch.cat([yg, yh3], dim=0)
        lg2 = base_model(in2, num_passes=3, adapter=adapter)[:, -1]
        with torch.no_grad():
            t2 = base_model(in2, num_passes=3, adapter=None)[:, -1]
        loss_k3 = F.cross_entropy(lg2, y2) + 1.0 * F.kl_div(
            F.log_softmax(lg2 / 2.0, dim=-1), F.softmax(t2 / 2.0, dim=-1), reduction="batchmean"
        ) * 4.0

        # 3. Deep K in {4, 5, 6} (`<= 6` strictly) on up to 5-hop chains & early-settled retention
        K_dp, tk_dp = deep_choices[(st - 1) % len(deep_choices)]
        s3, y3 = sample_training_batch(sub_bs * 2, tk_dp, device=device, seed=seed_base + 5 * st + 3)
        in3 = s3[:, :-1]
        lg3 = base_model(in3, num_passes=K_dp, adapter=adapter)[:, -1]
        loss_dp = F.cross_entropy(lg3, y3)

        loss = (loss_sh + loss_k3 + loss_dp) / 3.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    adapter.eval()
    return adapter
