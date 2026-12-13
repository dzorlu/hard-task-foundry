"""Fused chunked online-LSE @triton.jit Multi-Token Prediction (MTP) output head."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IGNORE_INDEX, LoopedMTPConfig

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


MTP_CHUNK_TOKENS = 256


if HAS_TRITON:

    @triton.jit
    def _chunk_xent_fwd_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        lse_ptr,
        stride_l,
        V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        row_base = pid * stride_l

        m_i = -1.0e30
        d_i = 0.0
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + tl.arange(0, BLOCK_V)
            mask_v = offs_v < V
            z = tl.load(logits_ptr + row_base + offs_v, mask=mask_v, other=-1.0e30).to(tl.float32)
            m_blk = tl.max(z, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.where(mask_v, tl.exp(z - m_new), 0.0), axis=0)
            m_i = m_new

        lse_i = m_i + tl.log(d_i)
        tgt = tl.load(targets_ptr + pid).to(tl.int64)
        z_tgt = tl.load(logits_ptr + row_base + tgt).to(tl.float32)
        tl.store(lse_ptr + pid, lse_i)
        tl.store(loss_ptr + pid, lse_i - z_tgt)

    @triton.jit
    def _chunk_xent_bwd_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        scale_ptr,
        dlogits_ptr,
        stride_l,
        V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        row_base = pid * stride_l
        lse_i = tl.load(lse_ptr + pid).to(tl.float32)
        tgt = tl.load(targets_ptr + pid).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)

        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + tl.arange(0, BLOCK_V)
            mask_v = offs_v < V
            z = tl.load(logits_ptr + row_base + offs_v, mask=mask_v, other=-1.0e30).to(tl.float32)
            prob = tl.where(mask_v, tl.exp(z - lse_i), 0.0)
            ind = tl.where(offs_v == tgt, 1.0, 0.0)
            dz = scale * (prob - ind)
            tl.store(dlogits_ptr + row_base + offs_v, dz.to(dlogits_ptr.dtype.element_ty), mask=mask_v)


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Chunked linear + cross-entropy saving O(M) LSE scalars instead of O(M * V) logits."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        wc = weight.contiguous()
        tc = targets.contiguous().long()
        M = xc.size(0)
        V = wc.size(0)

        lse_all = torch.empty((M,), device=xc.device, dtype=torch.float32)
        loss_all = torch.empty((M,), device=xc.device, dtype=torch.float32)

        use_triton = HAS_TRITON and xc.is_cuda
        block_v = min(1024, triton.next_power_of_2(V)) if use_triton else 0

        for start in range(0, M, MTP_CHUNK_TOKENS):
            end = min(start + MTP_CHUNK_TOKENS, M)
            C = end - start
            logits_c = F.linear(xc[start:end], wc).contiguous()
            if use_triton:
                _chunk_xent_fwd_kernel[(C,)](
                    logits_c,
                    tc[start:end],
                    loss_all[start:end],
                    lse_all[start:end],
                    logits_c.stride(0),
                    V=V,
                    BLOCK_V=block_v,
                )
            else:
                lf = logits_c.float()
                lse_c = torch.logsumexp(lf, dim=-1)
                z_t = lf.gather(1, tc[start:end, None]).squeeze(1)
                lse_all[start:end] = lse_c
                loss_all[start:end] = lse_c - z_t

        ctx.save_for_backward(xc, wc, tc, lse_all)
        return loss_all.mean()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        xc, wc, tc, lse_all = ctx.saved_tensors
        M, D = xc.shape
        V = wc.size(0)

        dx = torch.empty((M, D), device=xc.device, dtype=xc.dtype)
        dw_f = torch.zeros((V, D), device=wc.device, dtype=torch.float32)
        scale_t = (grad_output.float() / float(max(1, M))).contiguous()

        use_triton = HAS_TRITON and xc.is_cuda
        block_v = min(1024, triton.next_power_of_2(V)) if use_triton else 0

        for start in range(0, M, MTP_CHUNK_TOKENS):
            end = min(start + MTP_CHUNK_TOKENS, M)
            C = end - start
            x_chunk = xc[start:end]
            logits_c = F.linear(x_chunk, wc).contiguous()
            if use_triton:
                dlogits_c = torch.empty((C, V), device=xc.device, dtype=torch.float32)
                _chunk_xent_bwd_kernel[(C,)](
                    logits_c,
                    tc[start:end],
                    lse_all[start:end],
                    scale_t,
                    dlogits_c,
                    logits_c.stride(0),
                    V=V,
                    BLOCK_V=block_v,
                )
            else:
                dlogits_c = torch.exp(logits_c.float() - lse_all[start:end, None])
                dlogits_c.scatter_add_(
                    1,
                    tc[start:end, None],
                    torch.full((C, 1), -1.0, device=xc.device, dtype=torch.float32),
                )
                dlogits_c.mul_(scale_t)

            dx[start:end] = torch.matmul(dlogits_c.to(wc.dtype), wc).to(xc.dtype)
            dw_f.addmm_(dlogits_c.t(), x_chunk.float())

        return dx, dw_f.to(wc.dtype), None


def chunked_linear_cross_entropy(
    x_active: torch.Tensor,
    weight: torch.Tensor,
    targets_active: torch.Tensor,
) -> torch.Tensor:
    if x_active.size(0) == 0:
        return (weight.sum() * 0.0 + x_active.sum() * 0.0).float()
    return _ChunkedLinearCrossEntropyFn.apply(x_active, weight, targets_active)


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
    """Prefix-filtered, chunked online-LSE Multi-Token Prediction head."""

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

    def compute_single_head_loss(
        self,
        hidden_states: torch.Tensor,
        next_targets: torch.Tensor,
        valid_output: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.dim() == 3:
            h_shift = hidden_states[:, :-1, :].reshape(-1, self.d_model)
            t_flat = next_targets.reshape(-1)
            v_flat = valid_output.reshape(-1)
        else:
            h_shift = hidden_states
            t_flat = next_targets
            v_flat = valid_output
        idx = v_flat.nonzero(as_tuple=False).squeeze(-1)
        return chunked_linear_cross_entropy(h_shift.index_select(0, idx), self.lm_head.weight, t_flat.index_select(0, idx))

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
        """Compute exact next-token and multi-token losses without materializing [N, V] autograd logits."""
        next_targets, valid_output = build_output_targets_and_mask(
            input_ids,
            sep_indices,
            attention_mask=attention_mask,
            targets=targets,
            cu_seqlens=cu_seqlens,
        )
        num_out = valid_output.sum()
        output_loss = self.compute_single_head_loss(hidden_states, next_targets, valid_output)

        mtp_loss = None
        mtp_losses = None
        if compute_mtp_loss and self.lm_head_mtp and self.mtp_weight > 0.0:
            head_losses: List[torch.Tensor] = []
            if hidden_states.dim() == 3:
                for offset, head in enumerate(self.lm_head_mtp, start=2):
                    length = max(next_targets.size(1) - offset + 1, 0)
                    if length == 0:
                        head_losses.append((head.weight.sum() * 0.0).float())
                        continue
                    head_targets = next_targets[:, offset - 1 : offset - 1 + length]
                    valid = valid_output[:, :length] & (head_targets != IGNORE_INDEX)
                    h_slice = hidden_states[:, :length, :].reshape(-1, self.d_model)
                    t_slice = head_targets.reshape(-1)
                    idx = valid.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                    head_losses.append(
                        chunked_linear_cross_entropy(
                            h_slice.index_select(0, idx),
                            head.weight,
                            t_slice.index_select(0, idx),
                        )
                    )
            else:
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
                for offset, head in enumerate(self.lm_head_mtp, start=2):
                    head_targets = torch.roll(next_targets, shifts=1 - offset)
                    valid = valid_output & (remaining > offset) & (head_targets != IGNORE_INDEX)
                    idx = valid.nonzero(as_tuple=False).squeeze(-1)
                    head_losses.append(
                        chunked_linear_cross_entropy(
                            hidden_states.index_select(0, idx),
                            head.weight,
                            head_targets.index_select(0, idx),
                        )
                    )
            mtp_losses = torch.stack(head_losses)
            mtp_loss = mtp_losses.mean()

        loss = output_loss if mtp_loss is None else (output_loss + self.mtp_weight * mtp_loss)
        full_logits = self.lm_head(hidden_states) if return_logits else None
        return {
            "logits": full_logits,
            "loss": loss,
            "output_loss": output_loss,
            "mtp_loss": mtp_loss,
            "mtp_losses": mtp_losses,
            "num_output_tokens": num_out,
        }
