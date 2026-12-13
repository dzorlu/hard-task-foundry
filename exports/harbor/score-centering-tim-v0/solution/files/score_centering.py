"""Memory-efficient vocab-tiled + Triton-fused Score Centering & TIM RL step."""
from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


V_TILE = 8192


def _weight_fn(r: torch.Tensor, mode: str, tis_clip: float, mis_low: float, mis_high: float) -> torch.Tensor:
    if mode in ('pg', 'sc'):
        return torch.ones_like(r)
    if mode in ('tis', 'sc_tis'):
        return r.clamp_max(tis_clip)
    if mode in ('mis', 'sc_mis'):
        return torch.where((r >= mis_low) & (r <= mis_high), r, torch.zeros_like(r))
    raise ValueError(f'Unknown mode: {mode}')


if HAS_TRITON:

    @triton.jit
    def _tile_online_lse_kernel(
        TileLogits,
        SampledTok,
        MaxBuf,
        SumExpBuf,
        TokLogit,
        v0,
        width,
        stride_tl,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        m_cur = tl.load(MaxBuf + row)
        s_cur = tl.load(SumExpBuf + row)

        for col_base in range(0, width, BLOCK_V):
            cols = col_base + tl.arange(0, BLOCK_V)
            mask = cols < width
            z = tl.load(TileLogits + row * stride_tl + cols, mask=mask, other=-1.0e30).to(tl.float32)
            m_blk = tl.max(z, axis=0)
            m_new = tl.maximum(m_cur, m_blk)
            s_cur = s_cur * tl.exp(m_cur - m_new) + tl.sum(tl.where(mask, tl.exp(z - m_new), 0.0), axis=0)
            m_cur = m_new

        tl.store(MaxBuf + row, m_cur)
        tl.store(SumExpBuf + row, s_cur)

        tok_col = tl.load(SampledTok + row).to(tl.int64) - v0
        if (tok_col >= 0) & (tok_col < width):
            zv = tl.load(TileLogits + row * stride_tl + tok_col).to(tl.float32)
            tl.store(TokLogit + row, zv)

    @triton.jit
    def _tile_gather_topk_kernel(
        TileLogits,
        TopkIds,
        HeadLogit,
        v0,
        width,
        K,
        stride_tl,
        stride_tk,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        for k_base in range(0, K, BLOCK_K):
            ks = k_base + tl.arange(0, BLOCK_K)
            km = ks < K
            tk_col = tl.load(TopkIds + row * stride_tk + ks, mask=km, other=-1).to(tl.int64) - v0
            hit = km & (tk_col >= 0) & (tk_col < width)
            safe_col = tl.maximum(tk_col, 0)
            zv = tl.load(TileLogits + row * stride_tl + safe_col, mask=hit, other=0.0).to(tl.float32)
            tl.store(HeadLogit + row * K + ks, zv, mask=hit)

    @triton.jit
    def _tile_softmax_scale_kernel(
        TileLogits,
        LSE,
        GammaSum,
        DZ,
        width,
        stride_tl,
        stride_dz,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < width
        z = tl.load(TileLogits + row * stride_tl + cols, mask=mask, other=0.0).to(tl.float32)
        lse = tl.load(LSE + row)
        gsum = tl.load(GammaSum + row)
        dz = -gsum * tl.exp(z - lse)
        tl.store(DZ + row * stride_dz + cols, dz, mask=mask)


class _FusedScoreCenteringLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        lm_head: torch.Tensor,
        samp_logp: torch.Tensor,
        topk_ids: torch.Tensor,
        sampled_token: torch.Tensor,
        samp_token_logp: torch.Tensor,
        advantage: torch.Tensor,
        mask: torch.Tensor,
        mode: str,
        tis_clip: float,
        mis_low: float,
        mis_high: float,
        eps: float,
    ) -> torch.Tensor:
        if mode not in ('pg', 'tis', 'mis', 'sc', 'sc_tis', 'sc_mis'):
            raise ValueError(f'Unknown mode: {mode}')

        B, T, D = hidden.shape
        V = lm_head.shape[0]
        K = topk_ids.shape[-1]
        N = B * T
        has_sc = mode in ('sc', 'sc_tis', 'sc_mis')
        device = hidden.device

        h_flat = hidden.contiguous().view(N, D)
        head_c = lm_head.contiguous()
        tok_flat = sampled_token.contiguous().view(N)
        tk_flat = topk_ids.contiguous().view(N, K)

        max_buf = torch.full((N,), -1.0e30, device=device, dtype=torch.float32)
        sum_exp = torch.zeros((N,), device=device, dtype=torch.float32)
        tok_logit = torch.zeros((N,), device=device, dtype=torch.float32)
        head_logit = torch.zeros((N, K), device=device, dtype=torch.float32) if has_sc else None

        tile_v = min(V_TILE, V)
        use_triton = HAS_TRITON and h_flat.is_cuda and N > 0

        for v0 in range(0, V, tile_v):
            v1 = min(V, v0 + tile_v)
            width = v1 - v0
            # Column-sliced F.linear preserves exact per-column inner-product rounding
            tile_logits = F.linear(h_flat, head_c[v0:v1])  # [N, width] in hidden.dtype

            if use_triton:
                block_v = 1024 if width >= 1024 else triton.next_power_of_2(max(16, width))
                _tile_online_lse_kernel[(N,)](
                    tile_logits,
                    tok_flat,
                    max_buf,
                    sum_exp,
                    tok_logit,
                    v0,
                    width,
                    tile_logits.stride(0),
                    BLOCK_V=block_v,
                )
                if has_sc and K > 0:
                    block_k = min(256, triton.next_power_of_2(max(16, K)))
                    _tile_gather_topk_kernel[(N,)](
                        tile_logits,
                        tk_flat,
                        head_logit,
                        v0,
                        width,
                        K,
                        tile_logits.stride(0),
                        tk_flat.stride(0),
                        BLOCK_K=block_k,
                    )
            else:
                zf = tile_logits.float()
                m_blk = zf.amax(dim=-1)
                m_new = torch.maximum(max_buf, m_blk)
                sum_exp = sum_exp * torch.exp(max_buf - m_new) + torch.exp(zf - m_new.unsqueeze(-1)).sum(dim=-1)
                max_buf = m_new

                in_tok = (tok_flat >= v0) & (tok_flat < v1)
                tok_col = (tok_flat - v0).clamp(0, width - 1).unsqueeze(1)
                tok_logit = tok_logit + torch.where(in_tok, zf.gather(1, tok_col).squeeze(1), 0.0)

                if has_sc and K > 0:
                    in_head = (tk_flat >= v0) & (tk_flat < v1)
                    head_col = (tk_flat - v0).clamp(0, width - 1)
                    head_logit = head_logit + torch.where(in_head, zf.gather(1, head_col), 0.0)

            del tile_logits

        lse = max_buf + torch.log(sum_exp)
        token_logp = tok_logit - lse  # [N]
        samp_tok_lp_f = samp_token_logp.contiguous().view(N).float()
        tok_r = (token_logp - samp_tok_lp_f).clamp(-20.0, 20.0).exp()
        token_weight = _weight_fn(tok_r, mode, tis_clip, mis_low, mis_high)  # [N]

        if has_sc:
            head_logp = head_logit - lse.unsqueeze(-1)  # [N, K]
            samp_lp_f = samp_logp.contiguous().view(N, K).float()
            p_head = head_logp.exp()
            q_head = samp_lp_f.exp()
            p_tail = (1.0 - p_head.sum(dim=-1)).clamp_min(eps)
            q_tail = (1.0 - q_head.sum(dim=-1)).clamp_min(eps)
            rho = q_tail / p_tail
            alpha = rho * _weight_fn(1.0 / rho, mode, tis_clip, mis_low, mis_high)
            head_r = (head_logp - samp_lp_f).clamp(-20.0, 20.0).exp()
            head_weight = _weight_fn(head_r, mode, tis_clip, mis_low, mis_high)
            residual = q_head * head_weight - alpha.unsqueeze(-1) * p_head  # [N, K]
            correction = (residual * head_logp).sum(dim=-1)  # [N]
        else:
            residual = torch.empty((0,), device=device, dtype=torch.float32)
            correction = 0.0

        adv_2d = advantage[:, None].float() if advantage.ndim == 1 else advantage.float()
        adv_flat = adv_2d.expand(B, T).contiguous().view(N)
        mask_flat = mask.float().contiguous().view(N)
        denom = mask_flat.sum().clamp_min(1.0)

        row_scale = (-adv_flat * mask_flat) / denom  # [N]
        w_tok_base = row_scale * token_weight  # [N]
        if has_sc:
            neg_res_base = -row_scale.unsqueeze(-1) * residual  # [N, K]
            gamma_sum_base = w_tok_base + neg_res_base.sum(dim=-1)
        else:
            neg_res_base = residual
            gamma_sum_base = w_tok_base

        ctx.save_for_backward(h_flat, head_c, tok_flat, tk_flat, lse, w_tok_base, neg_res_base, gamma_sum_base)
        ctx.hidden_shape = hidden.shape
        ctx.has_sc = has_sc

        token_loss = -adv_flat * (token_weight * token_logp - correction)
        return (token_loss * mask_flat).sum() / denom

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_flat, head_c, tok_flat, tk_flat, lse, w_tok_base, neg_res_base, gamma_sum_base = ctx.saved_tensors
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not (need_dh or need_dw):
            return (None,) * 13

        N, D = h_flat.shape
        V = head_c.shape[0]
        K = tk_flat.shape[-1]
        device = h_flat.device
        in_dtype = h_flat.dtype

        go = grad_out.float()
        w_tok_scaled = w_tok_base * go
        gamma_sum = gamma_sum_base * go
        neg_res_scaled = neg_res_base * go if ctx.has_sc else None

        d_hidden_fp32 = torch.zeros((N, D), device=device, dtype=torch.float32) if need_dh else None
        d_lm_head = torch.empty_like(head_c) if need_dw else None

        tile_v = min(V_TILE, V)
        dz_buf = torch.empty((N, tile_v), device=device, dtype=torch.float32)
        use_triton = HAS_TRITON and h_flat.is_cuda and N > 0

        for v0 in range(0, V, tile_v):
            v1 = min(V, v0 + tile_v)
            width = v1 - v0
            w_slice = head_c[v0:v1]
            tile_logits = F.linear(h_flat, w_slice)  # [N, width]
            dz_view = dz_buf[:, :width]

            if use_triton:
                block_v = 1024 if width >= 1024 else triton.next_power_of_2(max(16, width))
                grid = (N, triton.cdiv(width, block_v))
                _tile_softmax_scale_kernel[grid](
                    tile_logits,
                    lse,
                    gamma_sum,
                    dz_view,
                    width,
                    tile_logits.stride(0),
                    dz_view.stride(0),
                    BLOCK_V=block_v,
                )
            else:
                torch.sub(tile_logits.float(), lse.unsqueeze(-1), out=dz_view)
                dz_view.exp_()
                dz_view.mul_((-gamma_sum).unsqueeze(-1))

            del tile_logits

            # Add sparse sampled-token and top-K centering terms (handles sampled_token in topk_ids!)
            in_tok = (tok_flat >= v0) & (tok_flat < v1)
            tok_col = (tok_flat - v0).clamp(0, width - 1).unsqueeze(1)
            dz_view.scatter_add_(1, tok_col, torch.where(in_tok, w_tok_scaled, 0.0).unsqueeze(1))

            if ctx.has_sc and K > 0:
                in_head = (tk_flat >= v0) & (tk_flat < v1)
                head_col = (tk_flat - v0).clamp(0, width - 1)
                dz_view.scatter_add_(1, head_col, torch.where(in_head, neg_res_scaled, 0.0))

            dz_cast = dz_view.to(in_dtype)
            if need_dh:
                d_hidden_fp32.add_((dz_cast @ w_slice).float())
            if need_dw:
                d_lm_head[v0:v1] = dz_cast.t() @ h_flat
            del dz_cast

        d_hidden = d_hidden_fp32.to(in_dtype).view(ctx.hidden_shape) if need_dh else None
        return d_hidden, d_lm_head, None, None, None, None, None, None, None, None, None, None, None


def fused_score_centering_linear_loss(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    samp_logp: torch.Tensor,
    topk_ids: torch.Tensor,
    sampled_token: torch.Tensor,
    samp_token_logp: torch.Tensor,
    advantage: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str = 'sc_tis',
    tis_clip: float = 2.0,
    mis_low: float = 0.5,
    mis_high: float = 5.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _FusedScoreCenteringLinearFn.apply(
        hidden,
        lm_head,
        samp_logp,
        topk_ids,
        sampled_token,
        samp_token_logp,
        advantage,
        mask,
        mode,
        float(tis_clip),
        float(mis_low),
        float(mis_high),
        float(eps),
    )


def tim_rl_step(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    samp_logp: torch.Tensor,
    topk_ids: torch.Tensor,
    sampled_token: torch.Tensor,
    samp_token_logp: torch.Tensor,
    rewards: torch.Tensor,
    mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    params_to_clip: Iterable[nn.Parameter],
    *,
    tis_clip: float = 2.0,
    max_grad_norm: float = 5.0,
) -> float:
    """Stabilized TIM RL step: composes Score Centering with TIS (`mode='sc_tis'`)."""
    optimizer.zero_grad(set_to_none=True)
    loss = fused_score_centering_linear_loss(
        hidden,
        lm_head,
        samp_logp,
        topk_ids,
        sampled_token,
        samp_token_logp,
        rewards,
        mask,
        mode='sc_tis',
        tis_clip=tis_clip,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(params_to_clip), max_grad_norm)
    optimizer.step()
    return float(loss.item())
