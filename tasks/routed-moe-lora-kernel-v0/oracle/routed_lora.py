"""Fused Triton & device-indexed Shared-Outer Routed MoE LoRA kernels (CUDA Graph safe)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def capped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gamma: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    sig = torch.sigmoid(gate)
    if gate_cap > 0.0:
        gate = gate_cap * torch.tanh(gate / gate_cap)
    if up_cap > 0.0:
        up = up_cap * torch.tanh(up / up_cap)
    return gate * sig * up * gamma


if HAS_TRITON:

    @triton.jit
    def _nvfp4_row_scale(XAmax, WAmax, WDenominator, expert, row):
        denom = 1536.0 * tl.load(WDenominator).to(tl.float32)
        return (tl.load(XAmax + row).to(tl.float32) * tl.load(WAmax + expert).to(tl.float32)) / denom

    @triton.jit
    def _capped_swiglu_tl(gate, up, gamma, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
        sig = tl.sigmoid(gate)
        if GATE_CAP > 0.0:
            zg = gate / GATE_CAP
            gate = GATE_CAP * (2.0 * tl.sigmoid(2.0 * zg) - 1.0)
        if UP_CAP > 0.0:
            zu = up / UP_CAP
            up = UP_CAP * (2.0 * tl.sigmoid(2.0 * zu) - 1.0)
        return ((gate * sig) * up) * gamma

    @triton.jit
    def _row_expert_tl(Offsets, row, E: tl.constexpr, SEARCH: tl.constexpr):
        experts = tl.arange(0, 1 << SEARCH)
        starts = tl.load(Offsets + 1 + experts, experts < E - 1, other=0x7FFFFFFF)
        return tl.sum((starts <= row).to(tl.int32), 0)

    @triton.jit
    def _gate_up_expand_kernel(
        H,
        B,
        Acc,
        XAmax,
        WAmax,
        WDenom,
        Dst2Src,
        Offsets,
        stride_be,
        N: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        TOP_K: tl.constexpr,
        SCALED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        split,
    ):
        expert = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        start = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        if start + tl.program_id(2) * BLOCK_M >= end:
            return
        ks = tl.arange(0, R_PAD)
        k_mask = ks < R
        col_mask = cols < N
        b_ptr = B + expert.to(tl.int64) * stride_be
        b_mask = k_mask[:, None] & col_mask[None, :]
        b_gate = tl.load(b_ptr + cols[None, :] * R + ks[:, None], b_mask, other=0.0).to(tl.bfloat16)
        b_up = tl.load(b_ptr + (N + cols[None, :]) * R + ks[:, None], b_mask, other=0.0).to(tl.bfloat16)

        for m in range(start + tl.program_id(2) * BLOCK_M, end, split * BLOCK_M):
            rows = m + tl.arange(0, BLOCK_M)
            row_mask = rows < end
            token = tl.load(Dst2Src + rows, row_mask, other=0) // TOP_K
            h_base = H + token.to(tl.int64)[:, None] * (2 * R) + ks[None, :]
            hk_mask = row_mask[:, None] & k_mask[None, :]
            h_g = tl.load(h_base, hk_mask, other=0.0).to(tl.bfloat16)
            h_u = tl.load(h_base + R, hk_mask, other=0.0).to(tl.bfloat16)
            gate = tl.dot(h_g, b_gate)
            up = tl.dot(h_u, b_up)
            if SCALED:
                safe_rows = tl.where(row_mask, rows, start)
                scale = _nvfp4_row_scale(XAmax, WAmax, WDenom, expert, safe_rows)
                inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)[:, None]
                gate *= inv
                up *= inv
            out_mask = row_mask[:, None] & col_mask[None, :]
            acc_ptr = Acc + rows.to(tl.int64)[:, None] * (2 * N) + 2 * cols[None, :]
            base_g = tl.load(acc_ptr, out_mask, other=0.0).to(tl.float32)
            tl.store(acc_ptr, (base_g + gate).to(Acc.dtype.element_ty), out_mask)
            base_u = tl.load(acc_ptr + 1, out_mask, other=0.0).to(tl.float32)
            tl.store(acc_ptr + 1, (base_u + up).to(Acc.dtype.element_ty), out_mask)

    @triton.jit
    def _routed_act_kernel(
        X,
        XAmax,
        WAmax,
        WDenom,
        Offsets,
        G,
        Y,
        N: tl.constexpr,
        E: tl.constexpr,
        SCALED: tl.constexpr,
        GATE_CAP: tl.constexpr,
        UP_CAP: tl.constexpr,
        BLOCK: tl.constexpr,
        SEARCH: tl.constexpr,
        programs,
    ):
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        first = tl.load(Offsets) + tl.program_id(0)
        last = tl.load(Offsets + E)
        for row in range(first, last, programs):
            gate = tl.load(X + row.to(tl.int64) * 2 * N + 2 * cols, mask, other=0.0).to(tl.float32)
            up = tl.load(X + row.to(tl.int64) * 2 * N + 2 * cols + 1, mask, other=0.0).to(tl.float32)
            if SCALED:
                exp_id = _row_expert_tl(Offsets, row, E, SEARCH)
                scale = _nvfp4_row_scale(XAmax, WAmax, WDenom, exp_id, row)
                gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
                up = (up * scale).to(tl.bfloat16).to(tl.float32)
            gamma = tl.load(G + row).to(tl.float32)
            y = _capped_swiglu_tl(gate, up, gamma, GATE_CAP, UP_CAP)
            tl.store(Y + row.to(tl.int64) * N + cols, y.to(tl.bfloat16), mask)

    @triton.jit
    def _down_shrink_kernel(
        Act,
        A,
        Inner,
        Offsets,
        stride_ae,
        N: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        split,
    ):
        expert = tl.program_id(0)
        start = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        if start + tl.program_id(1) * BLOCK_M >= end:
            return
        ks = tl.arange(0, R_PAD)
        k_mask = ks < R
        a_ptr = A + expert.to(tl.int64) * stride_ae
        for m in range(start + tl.program_id(1) * BLOCK_M, end, split * BLOCK_M):
            rows = m + tl.arange(0, BLOCK_M)
            row_mask = rows < end
            acc_in = tl.zeros([BLOCK_M, R_PAD], dtype=tl.float32)
            for k in range(0, N, BLOCK_K):
                cols = k + tl.arange(0, BLOCK_K)
                c_mask = cols < N
                act = tl.load(
                    Act + rows.to(tl.int64)[:, None] * N + cols[None, :],
                    row_mask[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                w = tl.load(
                    a_ptr + ks[None, :] * N + cols[:, None],
                    c_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                acc_in = tl.dot(act, w, acc_in)
            tl.store(
                Inner + rows.to(tl.int64)[:, None] * R + ks[None, :],
                acc_in,
                row_mask[:, None] & k_mask[None, :],
            )

    @triton.jit
    def _token_rank_kernel(
        Inner,
        Src2Dst,
        Offsets,
        Mask,
        Out,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        ks = tl.arange(0, R_PAD)
        k_mask = ks < R
        lo = tl.load(Offsets)
        hi = tl.load(Offsets + E)
        total = tl.zeros([R_PAD], dtype=tl.float32)
        for c in tl.static_range(TOP_K):
            row = tl.load(Src2Dst + token * TOP_K + c)
            inside = (row >= lo) & (row < hi) & k_mask
            total += tl.load(Inner + row.to(tl.int64) * R + ks, inside, other=0.0).to(tl.float32)
        total *= tl.load(Mask + token).to(tl.float32)
        tl.store(Out + token * R + ks, total, k_mask)


def _split_programs(rows: int, global_experts: int, block_m: int) -> int:
    num = 2 * max(rows, 1)
    den = max(1, global_experts * block_m)
    return max(1, (num + den - 1) // den)


def _next_pow2(v: int) -> int:
    return 1 << (max(v, 1) - 1).bit_length()


# ---------------------------------------------------------------------------
# Zero-host-sync vectorized PyTorch fallback (for CPU / non-Triton environments)
# ---------------------------------------------------------------------------
def _device_row_experts(offsets: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    row_ids = torch.arange(rows, device=offsets.device, dtype=offsets.dtype)
    lo = offsets[0]
    hi = offsets[-1]
    valid = (row_ids >= lo) & (row_ids < hi)
    if offsets.numel() > 2:
        exp_ids = torch.searchsorted(offsets[1:-1].contiguous(), row_ids, right=True)
    else:
        exp_ids = torch.zeros_like(row_ids, dtype=torch.long)
    safe_exp = torch.where(valid, exp_ids.long(), torch.zeros_like(exp_ids, dtype=torch.long))
    return safe_exp, valid


def routed_gate_up_delta(
    *,
    h: torch.Tensor,
    b: torch.Tensor,
    acc: torch.Tensor,
    dst2src: torch.Tensor,
    offsets: torch.Tensor,
    top_k: int,
    global_experts: int,
    nvfp4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    rows = acc.shape[0]
    if rows == 0 or h.shape[0] == 0:
        return
    local_experts, two_f, rank = b.shape
    f_dim = two_f // 2

    if HAS_TRITON and acc.is_cuda:
        b_c = b.contiguous()
        h_c = h.contiguous()
        x_amax, w_amax, w_denom = nvfp4_scales if nvfp4_scales is not None else (None, None, None)
        block_m, block_n = 16, 128
        r_pad = max(16, _next_pow2(rank))
        split = _split_programs(dst2src.numel(), global_experts, block_m)
        grid = (local_experts, (f_dim + block_n - 1) // block_n, split)
        _gate_up_expand_kernel[grid](
            h_c,
            b_c,
            acc,
            x_amax,
            w_amax,
            w_denom,
            dst2src,
            offsets,
            b_c.stride(0),
            f_dim,
            rank,
            r_pad,
            top_k,
            nvfp4_scales is not None,
            block_m,
            block_n,
            split,
            num_warps=4,
        )
        return

    safe_exp, valid = _device_row_experts(offsets, rows)
    safe_r = torch.where(valid, torch.arange(rows, device=acc.device), torch.zeros(rows, dtype=torch.long, device=acc.device))
    tok_idx = (dst2src[safe_r].long() // top_k).clamp(0, max(h.shape[0] - 1, 0))
    h_row = h[tok_idx].float()
    b_row = b[safe_exp].float()
    gate_delta = torch.bmm(b_row[:, :f_dim, :], h_row[:, :rank].unsqueeze(-1)).squeeze(-1)
    up_delta = torch.bmm(b_row[:, f_dim:, :], h_row[:, rank:].unsqueeze(-1)).squeeze(-1)
    if nvfp4_scales is not None:
        x_amax, w_amax, w_denom = nvfp4_scales
        scale = (x_amax[safe_r].float() * w_amax[safe_exp].float()) / (1536.0 * w_denom.float())
        inv = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale)).unsqueeze(-1)
        gate_delta = gate_delta * inv
        up_delta = up_delta * inv
    vmask = valid.unsqueeze(-1).float()
    acc[:, 0::2] = (acc[:, 0::2].float() + gate_delta * vmask).to(acc.dtype)
    acc[:, 1::2] = (acc[:, 1::2].float() + up_delta * vmask).to(acc.dtype)


def routed_down_inner(
    *,
    acc: torch.Tensor,
    gammas: torch.Tensor,
    a: torch.Tensor,
    offsets: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    global_experts: int,
    nvfp4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    local_experts, rank, f_dim = a.shape
    rows = acc.shape[0]
    inner = torch.zeros((rows, rank), dtype=torch.float32, device=acc.device)
    if rows == 0:
        return inner

    if HAS_TRITON and acc.is_cuda:
        a_c = a.contiguous()
        act = torch.empty((rows, f_dim), dtype=torch.bfloat16, device=acc.device)
        x_amax, w_amax, w_denom = nvfp4_scales if nvfp4_scales is not None else (None, None, None)
        sm_cnt = torch.cuda.get_device_properties(acc.device).multi_processor_count
        programs = min(_next_pow2(rows), 4 * sm_cnt)
        _routed_act_kernel[(programs, (f_dim + 511) // 512)](
            acc,
            x_amax,
            w_amax,
            w_denom,
            offsets,
            gammas,
            act,
            f_dim,
            local_experts,
            nvfp4_scales is not None,
            float(gate_cap),
            float(up_cap),
            512,
            max(1, local_experts.bit_length()),
            programs,
        )
        block_m = 16
        r_pad = max(16, _next_pow2(rank))
        split = _split_programs(rows, global_experts, block_m)
        _down_shrink_kernel[(local_experts, split)](
            act,
            a_c,
            inner,
            offsets,
            a_c.stride(0),
            f_dim,
            rank,
            r_pad,
            block_m,
            128,
            split,
            num_warps=4,
        )
        return inner

    safe_exp, valid = _device_row_experts(offsets, rows)
    gate = acc[:, 0::2].float()
    up = acc[:, 1::2].float()
    if nvfp4_scales is not None:
        x_amax, w_amax, w_denom = nvfp4_scales
        scale = ((x_amax.float() * w_amax[safe_exp].float()) / (1536.0 * w_denom.float())).unsqueeze(-1)
        gate = (gate * scale).to(torch.bfloat16).float()
        up = (up * scale).to(torch.bfloat16).float()
    act = capped_swiglu(gate, up, gammas.float().unsqueeze(-1), gate_cap, up_cap).to(torch.bfloat16)
    proj = torch.bmm(a[safe_exp].float(), act.float().unsqueeze(-1)).squeeze(-1)
    return torch.where(valid.unsqueeze(-1), proj, inner)


def routed_token_rank(
    *,
    inner: torch.Tensor,
    src2dst: torch.Tensor,
    offsets: torch.Tensor,
    mask: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    tokens = src2dst.numel() // top_k
    rank = inner.shape[1]
    if tokens == 0 or inner.shape[0] == 0:
        return torch.zeros((tokens, rank), dtype=torch.float32, device=inner.device)

    if HAS_TRITON and inner.is_cuda:
        out = torch.empty((tokens, rank), dtype=torch.float32, device=inner.device)
        r_pad = max(16, _next_pow2(rank))
        _token_rank_kernel[(tokens,)](
            inner.contiguous(),
            src2dst,
            offsets,
            mask,
            out,
            rank,
            r_pad,
            offsets.numel() - 1,
            top_k,
        )
        return out

    rows = inner.shape[0]
    lo = offsets[0].long()
    hi = offsets[-1].long()
    s2d = src2dst.long().view(tokens, top_k)
    inside = (s2d >= lo) & (s2d < hi) & (s2d < rows)
    safe_idx = torch.where(inside, s2d, torch.zeros_like(s2d))
    gathered = inner[safe_idx].float() * inside.unsqueeze(-1).float()
    return gathered.sum(dim=1) * mask.float().unsqueeze(-1)


def shared_outer_moe_lora_forward(
    *,
    x: torch.Tensor,
    acc: torch.Tensor,
    gammas: torch.Tensor,
    gate_up_lora_a: torch.Tensor,
    gate_up_lora_b: torch.Tensor,
    down_lora_a: torch.Tensor,
    down_lora_b: torch.Tensor,
    dst2src: torch.Tensor,
    src2dst: torch.Tensor,
    offsets: torch.Tensor,
    token_mask: torch.Tensor,
    top_k: int,
    global_experts: int,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    nvfp4_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return acc, torch.zeros_like(x)
    h = F.linear(x, gate_up_lora_a.to(x.dtype)) * token_mask.to(x.dtype).unsqueeze(-1)
    routed_gate_up_delta(
        h=h.contiguous(),
        b=gate_up_lora_b,
        acc=acc,
        dst2src=dst2src,
        offsets=offsets,
        top_k=top_k,
        global_experts=global_experts,
        nvfp4_scales=nvfp4_scales,
    )
    inner = routed_down_inner(
        acc=acc,
        gammas=gammas,
        a=down_lora_a,
        offsets=offsets,
        gate_cap=gate_cap,
        up_cap=up_cap,
        global_experts=global_experts,
        nvfp4_scales=nvfp4_scales,
    )
    ranks = routed_token_rank(
        inner=inner,
        src2dst=src2dst,
        offsets=offsets,
        mask=token_mask,
        top_k=top_k,
    )
    down_delta = F.linear(ranks.to(torch.bfloat16), down_lora_b.to(torch.bfloat16)).to(x.dtype)
    return acc, down_delta
