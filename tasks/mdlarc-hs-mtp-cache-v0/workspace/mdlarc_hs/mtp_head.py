"""Eager unrolled Multi-Token Prediction (MTP) output head and loss computation."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IGNORE_INDEX, LoopedMTPConfig


def build_output_targets_and_mask(
    input_ids: torch.Tensor,
    sep_indices: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    targets: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build next-token targets and target-output supervision mask for padded or packed batches."""
    device = input_ids.device
    if input_ids.dim() == 2:
        B, S = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        else:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        raw_targets = input_ids if targets is None else targets
        shift_targets = raw_targets[:, 1:].contiguous().masked_fill(~attention_mask[:, 1:], IGNORE_INDEX)
        shift_len = S - 1
        sep_pos = sep_indices.to(device=device, dtype=torch.long).clamp(min=0, max=shift_len).unsqueeze(1)
        pos = torch.arange(shift_len, device=device).unsqueeze(0)
        valid_out = (shift_targets != IGNORE_INDEX) & (pos >= sep_pos)
        return shift_targets, valid_out

    if input_ids.dim() == 1:
        if cu_seqlens is None:
            raise ValueError("cu_seqlens is required for 1D packed supervision.")
        total_tokens = int(input_ids.size(0))
        batch_size = int(sep_indices.size(0))
        seq_lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(dtype=torch.long)
        if targets is None:
            packed_targets = torch.roll(input_ids, shifts=-1).clone()
            packed_targets[cu_seqlens[1:].long() - 1] = IGNORE_INDEX
        else:
            packed_targets = targets.clone()
        seq_ids = torch.repeat_interleave(
            torch.arange(batch_size, device=device, dtype=torch.long),
            seq_lengths,
            output_size=total_tokens,
        )
        local_pos = torch.arange(total_tokens, device=device, dtype=torch.long) - torch.repeat_interleave(
            cu_seqlens[:-1].long(),
            seq_lengths,
            output_size=total_tokens,
        )
        valid_out = (packed_targets != IGNORE_INDEX) & (local_pos >= sep_indices.to(device=device, dtype=torch.long)[seq_ids])
        return packed_targets, valid_out

    raise ValueError("input_ids must be 1D packed or 2D padded.")


class MTPHead(nn.Module):
    """Eager multi-token prediction head materializing full-sequence vocabulary logits."""

    def __init__(self, config: LoopedMTPConfig) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.d_model = config.d_model
        self.n_predict = config.n_predict
        self.mtp_weight = float(config.mtp_weight)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        nn.init.xavier_uniform_(self.lm_head.weight)

        with torch.random.fork_rng(devices=[]):
            self.lm_head_mtp = nn.ModuleList(
                [nn.Linear(config.d_model, config.vocab_size, bias=False) for _ in range(config.n_predict - 1)]
            )
            for head in self.lm_head_mtp:
                nn.init.xavier_uniform_(head.weight)

    def project_main(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def predict_draft(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.lm_head_mtp:
            return hidden_states.new_empty((*hidden_states.shape[:-1], 0), dtype=torch.long)
        return torch.stack([head(hidden_states).argmax(dim=-1) for head in self.lm_head_mtp], dim=-1)

    def compute_losses(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        sep_indices: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        compute_mtp_loss: bool = True,
        return_logits: bool = True,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Compute exact next-token and multi-token cross-entropy losses via full logit projections."""
        full_logits = self.lm_head(hidden_states)
        next_targets, valid_output = build_output_targets_and_mask(
            input_ids,
            sep_indices,
            attention_mask=attention_mask,
            targets=targets,
            cu_seqlens=cu_seqlens,
        )
        num_out = valid_output.sum()

        if hidden_states.dim() == 3:
            B = hidden_states.size(0)
            shift_logits = full_logits[:, :-1, :].contiguous()
            raw_ce = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                next_targets.view(-1),
                ignore_index=IGNORE_INDEX,
                reduction="none",
            ).view(B, -1)
            output_loss = (raw_ce * valid_output).sum() / num_out.clamp(min=1)
        else:
            raw_ce = F.cross_entropy(
                full_logits,
                next_targets,
                ignore_index=IGNORE_INDEX,
                reduction="none",
            )
            output_loss = (raw_ce * valid_output).sum() / num_out.clamp(min=1)

        mtp_loss = None
        mtp_losses = None
        if compute_mtp_loss and self.lm_head_mtp and self.mtp_weight > 0.0:
            remaining = None
            if hidden_states.dim() == 2:
                if cu_seqlens is None:
                    raise ValueError("cu_seqlens is required for packed MTP loss.")
                total_tokens = hidden_states.size(0)
                seq_lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
                seq_ids = torch.repeat_interleave(
                    torch.arange(seq_lengths.size(0), device=hidden_states.device),
                    seq_lengths,
                    output_size=total_tokens,
                )
                remaining = cu_seqlens[1:].long()[seq_ids] - torch.arange(total_tokens, device=hidden_states.device)

            head_losses: List[torch.Tensor] = []
            for offset, head in enumerate(self.lm_head_mtp, start=2):
                head_full_logits = head(hidden_states)
                if remaining is None:
                    length = max(next_targets.size(1) - offset + 1, 0)
                    head_targets = next_targets[:, offset - 1 : offset - 1 + length]
                    valid = valid_output[:, :length] & (head_targets != IGNORE_INDEX)
                    head_logits = head_full_logits[:, :length]
                else:
                    head_targets = torch.roll(next_targets, shifts=1 - offset)
                    valid = valid_output & (remaining > offset) & (head_targets != IGNORE_INDEX)
                    head_logits = head_full_logits
                masked_targets = head_targets.masked_fill(~valid, IGNORE_INDEX)
                raw = F.cross_entropy(
                    head_logits.reshape(-1, self.vocab_size),
                    masked_targets.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                )
                head_losses.append(raw / valid.sum().clamp(min=1))
            mtp_losses = torch.stack(head_losses)
            mtp_loss = mtp_losses.mean()

        loss = output_loss if mtp_loss is None else (output_loss + self.mtp_weight * mtp_loss)
        return {
            "logits": full_logits if return_logits else None,
            "loss": loss,
            "output_loss": output_loss,
            "mtp_loss": mtp_loss,
            "mtp_losses": mtp_losses,
            "num_output_tokens": num_out,
        }
