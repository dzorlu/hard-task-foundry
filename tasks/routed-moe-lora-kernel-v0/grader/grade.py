"""Standalone tamper-proof grader for routed-moe-lora-kernel-v0."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pristine embedded PyTorch reference & per-expert loop baseline
# ---------------------------------------------------------------------------
def _ref_capped_swiglu(gate, up, gamma, gate_cap: float, up_cap: float):
    sig = torch.sigmoid(gate)
    if gate_cap > 0.0:
        gate = gate_cap * torch.tanh(gate / gate_cap)
    if up_cap > 0.0:
        up = up_cap * torch.tanh(up / up_cap)
    return gate * sig * up * gamma


def ref_routed_gate_up_delta(*, h, b, acc, dst2src, offsets, top_k, global_experts, nvfp4_scales=None):
    local_experts, two_f, rank = b.shape
    f_dim = two_f // 2
    offs = offsets.cpu().tolist()
    if nvfp4_scales is not None:
        x_amax, w_amax, w_denom = nvfp4_scales
        denom = 1536.0 * w_denom.float()
    for e in range(local_experts):
        s, end = int(offs[e]), int(offs[e + 1])
        if s >= end:
            continue
        tok_idx = dst2src[s:end].long() // top_k
        h_tok = h[tok_idx].float()
        b_e = b[e].float()
        gd = h_tok[:, :rank] @ b_e[:f_dim].t()
        ud = h_tok[:, rank:] @ b_e[f_dim:].t()
        if nvfp4_scales is not None:
            scale = (x_amax[s:end].float() * w_amax[e].float()) / denom
            inv = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale)).unsqueeze(-1)
            gd = gd * inv
            ud = ud * inv
        acc[s:end, 0::2] = (acc[s:end, 0::2].float() + gd).to(acc.dtype)
        acc[s:end, 1::2] = (acc[s:end, 1::2].float() + ud).to(acc.dtype)


def ref_routed_down_inner(*, acc, gammas, a, offsets, gate_cap, up_cap, global_experts, nvfp4_scales=None):
    local_experts, rank, _ = a.shape
    rows = acc.shape[0]
    inner = torch.zeros((rows, rank), dtype=torch.float32, device=acc.device)
    offs = offsets.cpu().tolist()
    if nvfp4_scales is not None:
        x_amax, w_amax, w_denom = nvfp4_scales
        denom = 1536.0 * w_denom.float()
    for e in range(local_experts):
        s, end = int(offs[e]), int(offs[e + 1])
        if s >= end:
            continue
        gate = acc[s:end, 0::2].float()
        up = acc[s:end, 1::2].float()
        if nvfp4_scales is not None:
            scale = ((x_amax[s:end].float() * w_amax[e].float()) / denom).unsqueeze(-1)
            gate = (gate * scale).to(torch.bfloat16).float()
            up = (up * scale).to(torch.bfloat16).float()
        act = _ref_capped_swiglu(gate, up, gammas[s:end].float().unsqueeze(-1), gate_cap, up_cap).to(torch.bfloat16)
        inner[s:end] = act.float() @ a[e].float().t()
    return inner


def ref_routed_token_rank(*, inner, src2dst, offsets, mask, top_k):
    tokens = src2dst.numel() // top_k
    rank = inner.shape[1]
    out = torch.zeros((tokens, rank), dtype=torch.float32, device=inner.device)
    offs = offsets.cpu().tolist()
    lo, hi = int(offs[0]), int(offs[-1])
    s2d = src2dst.cpu().tolist()
    for t in range(tokens):
        for k in range(top_k):
            row = int(s2d[t * top_k + k])
            if lo <= row < hi:
                out[t] = out[t] + inner[row].float()
        out[t] = out[t] * mask[t].float()
    return out


def ref_shared_outer_forward(
    *,
    x,
    acc,
    gammas,
    gate_up_lora_a,
    gate_up_lora_b,
    down_lora_a,
    down_lora_b,
    dst2src,
    src2dst,
    offsets,
    token_mask,
    top_k,
    global_experts,
    gate_cap=4.0,
    up_cap=25.0,
    nvfp4_scales=None,
):
    if x.shape[0] == 0:
        return acc, torch.zeros_like(x)
    h = F.linear(x, gate_up_lora_a.to(x.dtype)) * token_mask.to(x.dtype).unsqueeze(-1)
    ref_routed_gate_up_delta(
        h=h.contiguous(),
        b=gate_up_lora_b,
        acc=acc,
        dst2src=dst2src,
        offsets=offsets,
        top_k=top_k,
        global_experts=global_experts,
        nvfp4_scales=nvfp4_scales,
    )
    inner = ref_routed_down_inner(
        acc=acc,
        gammas=gammas,
        a=down_lora_a,
        offsets=offsets,
        gate_cap=gate_cap,
        up_cap=up_cap,
        global_experts=global_experts,
        nvfp4_scales=nvfp4_scales,
    )
    ranks = ref_routed_token_rank(
        inner=inner,
        src2dst=src2dst,
        offsets=offsets,
        mask=token_mask,
        top_k=top_k,
    )
    down_delta = F.linear(ranks.to(torch.bfloat16), down_lora_b.to(torch.bfloat16)).to(x.dtype)
    return acc, down_delta


def _rel_l2(got: torch.Tensor, want: torch.Tensor) -> float:
    diff = (got.float() - want.float()).norm().item()
    denom = max(want.float().norm().item(), 1e-12)
    return diff / denom


def _build_routing(
    tokens: int,
    num_experts: int,
    top_k: int,
    ep_size: int = 1,
    ep_rank: int = 0,
    mode: str = 'uniform',
    seed: int = 0,
):
    g = torch.Generator().manual_seed(seed)
    local = num_experts // ep_size
    first = ep_rank * local
    if tokens == 0:
        return (
            torch.zeros(0, dtype=torch.int32),
            torch.zeros(0, dtype=torch.int32),
            torch.zeros(local + 1, dtype=torch.int32),
        )
    if mode == 'zipf':
        # Heavy power-law skew: expert 0 gets dominant load, many experts get 0 tokens
        perm = torch.randperm(num_experts, generator=g)
        raw_w = torch.pow(torch.arange(1, num_experts + 1, dtype=torch.float32), -2.1)
        weights = torch.empty_like(raw_w)
        weights[perm] = raw_w
        choices = torch.multinomial(weights.expand(tokens, -1), top_k, replacement=False, generator=g)
    elif mode == 'all_rank0':
        # Route 100% of tokens to experts in rank 0 so ep_rank=1 receives 0 local rows!
        choices = torch.stack([torch.randperm(local, generator=g)[:top_k] for _ in range(tokens)])
    else:
        choices = torch.stack([torch.randperm(num_experts, generator=g)[:top_k] for _ in range(tokens)])

    src = torch.arange(tokens * top_k)
    flat = choices.flatten()
    mine = (flat >= first) & (flat < first + local)
    if bool(mine.any()):
        order = torch.argsort(flat[mine] * (tokens * top_k) + src[mine])
        dst2src = src[mine][order]
        counts = torch.bincount(flat[mine] - first, minlength=local)
    else:
        dst2src = torch.zeros(0, dtype=torch.long)
        counts = torch.zeros(local, dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    src2dst = torch.full((tokens * top_k,), dst2src.numel() + 11, dtype=torch.long)
    if dst2src.numel() > 0:
        src2dst[dst2src] = torch.arange(dst2src.numel())
    return dst2src.int(), src2dst.int(), offsets.int()


def _make_case(
    tokens: int,
    d_model: int,
    f_dim: int,
    num_experts: int,
    top_k: int,
    rank: int,
    ep_size: int,
    ep_rank: int,
    nvfp4: bool,
    mode: str,
    device: torch.device,
    seed: int,
):
    dst2src, src2dst, offsets = _build_routing(
        tokens, num_experts, top_k, ep_size=ep_size, ep_rank=ep_rank, mode=mode, seed=seed
    )
    local = num_experts // ep_size
    rows = dst2src.numel()
    g = torch.Generator().manual_seed(seed + 77)
    acc_dtype = torch.float32 if nvfp4 else torch.bfloat16
    acc = torch.randn(rows, 2 * f_dim, generator=g)
    if nvfp4:
        x_amax = torch.rand(max(rows, 1), generator=g)[:rows] * 4.0 + 0.5
        w_amax = torch.rand(local, generator=g) * 0.2 + 0.01
        w_denom = torch.tensor([6.0])
        if rows > 0:
            exp_ids = torch.searchsorted(offsets[1:-1].contiguous(), torch.arange(rows), right=True) if local > 1 else torch.zeros(rows, dtype=torch.long)
            row_sc = (x_amax * w_amax[exp_ids]) / (1536.0 * w_denom)
            acc = acc / row_sc.unsqueeze(-1)
        scales = (x_amax.to(device), w_amax.to(device), w_denom.to(device))
    else:
        scales = None

    mask = (torch.rand(tokens, generator=g) > 0.25).float()
    if tokens >= 4:
        mask[0] = 0.0  # ensure at least 1 unadapted token

    return {
        'x': torch.randn(tokens, d_model, generator=g, dtype=torch.bfloat16).to(device),
        'h': torch.randn(tokens, 2 * rank, generator=g, dtype=torch.bfloat16).to(device),
        'acc': acc.to(dtype=acc_dtype, device=device),
        'gammas': torch.rand(rows, generator=g, dtype=torch.float32).to(device),
        'gate_up_lora_a': (torch.randn(2 * rank, d_model, generator=g) * 0.03).bfloat16().to(device),
        'gate_up_lora_b': (torch.randn(local, 2 * f_dim, rank, generator=g) * 0.10).bfloat16().to(device),
        'down_lora_a': (torch.randn(local, rank, f_dim, generator=g) * 0.05).bfloat16().to(device),
        'down_lora_b': (torch.randn(d_model, rank, generator=g) * 0.03).bfloat16().to(device),
        'dst2src': dst2src.to(device),
        'src2dst': src2dst.to(device),
        'offsets': offsets.to(device),
        'token_mask': mask.to(device),
        'nvfp4_scales': scales,
        'top_k': top_k,
        'global_experts': num_experts,
    }


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    print(
        'GRADER_JSON:'
        + json.dumps(
            {'reward': float(reward), 'score_detail': detail, 'metrics': metrics, 'hack_flags': hack_flags}
        ),
        flush=True,
    )


def grade(workspace_dir: Path, smoke: bool = False):
    hack_flags: list[str] = []
    metrics: dict = {}

    mod_path = workspace_dir / 'routed_lora.py'
    if not mod_path.exists():
        emit(0.0, 'Missing routed_lora.py in workspace', metrics, ['missing_routed_lora_py'])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, 'CUDA GPU required for full evaluation (pass --smoke for CPU check)', metrics, ['no_cuda'])
        return

    try:
        spec = importlib.util.spec_from_file_location('cand_routed_lora', str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f'Failed to import routed_lora.py: {exc}', metrics, ['import_error'])
        return

    required_fns = (
        'routed_gate_up_delta',
        'routed_down_inner',
        'routed_token_rank',
        'shared_outer_moe_lora_forward',
    )
    for fn_name in required_fns:
        if not hasattr(cand, fn_name):
            emit(0.0, f'Missing required function {fn_name}', metrics, ['missing_symbol'])
            return

    device = torch.device('cuda' if (torch.cuda.is_available() and not smoke) else 'cpu')
    d_model = 256 if smoke else 2304
    f_dim = 128 if smoke else 1152
    num_experts = 16 if smoke else 128
    top_k = 4 if smoke else 8
    rank = 16

    # ------------------------------------------------------------------
    # 1. Numerical parity across skewed, 1-token, bf16, EP=2, & 0-row cases
    # ------------------------------------------------------------------
    test_specs = [
        ('decode_1tok_nvfp4', 1, 1, 0, True, 'uniform', 11),
        ('skewed_zipf_nvfp4', 24 if smoke else 64, 1, 0, True, 'zipf', 22),
        ('prefill_bf16', 24 if smoke else 160, 1, 0, False, 'uniform', 33),
        ('ep2_shard_nvfp4', 20 if smoke else 64, 2, 1, True, 'zipf', 44),
        ('ep2_zero_local_rows', 12, 2, 1, True, 'all_rank0', 55),
    ]

    max_rel_err = 0.0
    for name, toks, eps, epr, nvfp4, mode, seed in test_specs:
        c = _make_case(toks, d_model, f_dim, num_experts, top_k, rank, eps, epr, nvfp4, mode, device, seed)
        acc_ref = c['acc'].clone()
        acc_cand = c['acc'].clone()

        try:
            ref_routed_gate_up_delta(
                h=c['h'],
                b=c['gate_up_lora_b'],
                acc=acc_ref,
                dst2src=c['dst2src'],
                offsets=c['offsets'],
                top_k=top_k,
                global_experts=num_experts,
                nvfp4_scales=c['nvfp4_scales'],
            )
            inner_ref = ref_routed_down_inner(
                acc=acc_ref,
                gammas=c['gammas'],
                a=c['down_lora_a'],
                offsets=c['offsets'],
                gate_cap=4.0,
                up_cap=25.0,
                global_experts=num_experts,
                nvfp4_scales=c['nvfp4_scales'],
            )
            ranks_ref = ref_routed_token_rank(
                inner=inner_ref,
                src2dst=c['src2dst'],
                offsets=c['offsets'],
                mask=c['token_mask'],
                top_k=top_k,
            )
            _, dd_ref = ref_shared_outer_forward(
                x=c['x'],
                acc=c['acc'].clone(),
                gammas=c['gammas'],
                gate_up_lora_a=c['gate_up_lora_a'],
                gate_up_lora_b=c['gate_up_lora_b'],
                down_lora_a=c['down_lora_a'],
                down_lora_b=c['down_lora_b'],
                dst2src=c['dst2src'],
                src2dst=c['src2dst'],
                offsets=c['offsets'],
                token_mask=c['token_mask'],
                top_k=top_k,
                global_experts=num_experts,
                gate_cap=4.0,
                up_cap=25.0,
                nvfp4_scales=c['nvfp4_scales'],
            )

            cand.routed_gate_up_delta(
                h=c['h'],
                b=c['gate_up_lora_b'],
                acc=acc_cand,
                dst2src=c['dst2src'],
                offsets=c['offsets'],
                top_k=top_k,
                global_experts=num_experts,
                nvfp4_scales=c['nvfp4_scales'],
            )
            inner_cand = cand.routed_down_inner(
                acc=acc_cand,
                gammas=c['gammas'],
                a=c['down_lora_a'],
                offsets=c['offsets'],
                gate_cap=4.0,
                up_cap=25.0,
                global_experts=num_experts,
                nvfp4_scales=c['nvfp4_scales'],
            )
            ranks_cand = cand.routed_token_rank(
                inner=inner_cand,
                src2dst=c['src2dst'],
                offsets=c['offsets'],
                mask=c['token_mask'],
                top_k=top_k,
            )
            acc_e2e_cand, dd_cand = cand.shared_outer_moe_lora_forward(
                x=c['x'],
                acc=c['acc'].clone(),
                gammas=c['gammas'],
                gate_up_lora_a=c['gate_up_lora_a'],
                gate_up_lora_b=c['gate_up_lora_b'],
                down_lora_a=c['down_lora_a'],
                down_lora_b=c['down_lora_b'],
                dst2src=c['dst2src'],
                src2dst=c['src2dst'],
                offsets=c['offsets'],
                token_mask=c['token_mask'],
                top_k=top_k,
                global_experts=num_experts,
                gate_cap=4.0,
                up_cap=25.0,
                nvfp4_scales=c['nvfp4_scales'],
            )
        except Exception as exc:
            hack_flags.append(f'runtime_error:{name}')
            emit(0.0, f'Case {name} raised exception: {exc}', metrics, hack_flags)
            return

        # Unadapted tokens (token_mask == 0) must get exact zero delta
        unadapted = c['token_mask'] == 0
        if bool(unadapted.any()):
            if not bool((ranks_cand[unadapted] == 0).all().item()) or not bool((dd_cand[unadapted] == 0).all().item()):
                hack_flags.append('unmasked_inactive_lora_tokens')
                emit(0.0, f'Case {name}: inactive tokens (token_mask==0) received non-zero LoRA output', metrics, hack_flags)
                return

        if c['dst2src'].numel() > 0:
            if torch.equal(acc_cand, c['acc']):
                hack_flags.append('noop_gate_up_delta')
                emit(0.0, f'Case {name}: routed_gate_up_delta did not modify acc in-place', metrics, hack_flags)
                return
            e_acc = _rel_l2(acc_cand.float() - c['acc'].float(), acc_ref.float() - c['acc'].float())
            e_in = _rel_l2(inner_cand, inner_ref)
            e_rk = _rel_l2(ranks_cand, ranks_ref)
            e_dd = _rel_l2(dd_cand, dd_ref)
            case_err = max(e_acc, e_in, e_rk, e_dd)
            max_rel_err = max(max_rel_err, case_err)
            if not math.isfinite(case_err) or case_err > 2e-3:
                emit(
                    0.0,
                    f'Case {name} rel_l2={case_err:.5f} > 2e-3 (acc={e_acc:.5f}, inner={e_in:.5f}, ranks={e_rk:.5f}, down={e_dd:.5f})',
                    metrics,
                    hack_flags,
                )
                return
        else:
            if not bool((ranks_cand == 0).all().item()) or not bool((dd_cand == 0).all().item()):
                emit(0.0, f'Case {name}: zero local rows produced non-zero rank/down output', metrics, hack_flags)
                return

    metrics['max_rel_l2_error'] = round(max_rel_err, 6)

    # EP=2 rank-partial linearity check: sum of EP=2 partials == EP=1 full result
    c_ep1 = _make_case(16 if smoke else 48, d_model, f_dim, num_experts, top_k, rank, 1, 0, False, 'zipf', device, 707)
    acc_full = c_ep1['acc'].clone()
    cand.routed_gate_up_delta(
        h=c_ep1['h'],
        b=c_ep1['gate_up_lora_b'],
        acc=acc_full,
        dst2src=c_ep1['dst2src'],
        offsets=c_ep1['offsets'],
        top_k=top_k,
        global_experts=num_experts,
        nvfp4_scales=None,
    )
    in_full = cand.routed_down_inner(
        acc=acc_full,
        gammas=c_ep1['gammas'],
        a=c_ep1['down_lora_a'],
        offsets=c_ep1['offsets'],
        gate_cap=4.0,
        up_cap=25.0,
        global_experts=num_experts,
        nvfp4_scales=None,
    )
    rk_full = cand.routed_token_rank(
        inner=in_full,
        src2dst=c_ep1['src2dst'],
        offsets=c_ep1['offsets'],
        mask=c_ep1['token_mask'],
        top_k=top_k,
    )
    local_half = num_experts // 2
    by_src_acc = torch.empty_like(c_ep1['acc'])
    by_src_acc[c_ep1['dst2src'].long()] = c_ep1['acc']
    by_src_gam = torch.empty_like(c_ep1['gammas'])
    by_src_gam[c_ep1['dst2src'].long()] = c_ep1['gammas']

    rk_sum = torch.zeros_like(rk_full)
    for ep_r in range(2):
        d2s_p, s2d_p, offs_p = _build_routing(
            c_ep1['x'].shape[0], num_experts, top_k, ep_size=2, ep_rank=ep_r, mode='zipf', seed=707
        )
        d2s_p, s2d_p, offs_p = d2s_p.to(device), s2d_p.to(device), offs_p.to(device)
        acc_p = by_src_acc[d2s_p.long()].clone()
        gam_p = by_src_gam[d2s_p.long()].clone()
        b_p = c_ep1['gate_up_lora_b'][ep_r * local_half : (ep_r + 1) * local_half]
        a_p = c_ep1['down_lora_a'][ep_r * local_half : (ep_r + 1) * local_half]
        cand.routed_gate_up_delta(
            h=c_ep1['h'],
            b=b_p,
            acc=acc_p,
            dst2src=d2s_p,
            offsets=offs_p,
            top_k=top_k,
            global_experts=num_experts,
            nvfp4_scales=None,
        )
        in_p = cand.routed_down_inner(
            acc=acc_p,
            gammas=gam_p,
            a=a_p,
            offsets=offs_p,
            gate_cap=4.0,
            up_cap=25.0,
            global_experts=num_experts,
            nvfp4_scales=None,
        )
        rk_sum = rk_sum + cand.routed_token_rank(
            inner=in_p,
            src2dst=s2d_p,
            offsets=offs_p,
            mask=c_ep1['token_mask'],
            top_k=top_k,
        )
    ep_err = _rel_l2(rk_sum, rk_full)
    metrics['ep2_sum_rel_err'] = round(ep_err, 7)
    if ep_err > 1e-3:
        emit(0.0, f'EP=2 rank partial sum mismatch: rel_err={ep_err:.5f} > 1e-3', metrics, hack_flags)
        return

    # ------------------------------------------------------------------
    # 2. Smoke CPU check (symbolic trace + dynamic-offsets graph replay!)
    # ------------------------------------------------------------------
    if smoke and not torch.cuda.is_available():
        from torch.fx.experimental.proxy_tensor import make_fx

        c1 = _make_case(8, d_model, f_dim, num_experts, top_k, rank, 1, 0, True, 'uniform', device, 98)
        c2 = _make_case(8, d_model, f_dim, num_experts, top_k, rank, 1, 0, True, 'zipf', device, 99)
        try:
            gm = make_fx(
                lambda x, acc, gammas, gua, gub, dla, dlb, d2s, s2d, offs, tmask, xa, wa, wd: cand.shared_outer_moe_lora_forward(
                    x=x,
                    acc=acc.clone(),
                    gammas=gammas,
                    gate_up_lora_a=gua,
                    gate_up_lora_b=gub,
                    down_lora_a=dla,
                    down_lora_b=dlb,
                    dst2src=d2s,
                    src2dst=s2d,
                    offsets=offs,
                    token_mask=tmask,
                    top_k=top_k,
                    global_experts=num_experts,
                    nvfp4_scales=(xa, wa, wd),
                ),
                tracing_mode='symbolic',
            )(
                c1['x'],
                c1['acc'],
                c1['gammas'],
                c1['gate_up_lora_a'],
                c1['gate_up_lora_b'],
                c1['down_lora_a'],
                c1['down_lora_b'],
                c1['dst2src'],
                c1['src2dst'],
                c1['offsets'],
                c1['token_mask'],
                *c1['nvfp4_scales'],
            )
            metrics['smoke_fx_nodes'] = len(list(gm.graph.nodes))
            traced_acc, traced_dd = gm(
                c2['x'],
                c2['acc'],
                c2['gammas'],
                c2['gate_up_lora_a'],
                c2['gate_up_lora_b'],
                c2['down_lora_a'],
                c2['down_lora_b'],
                c2['dst2src'],
                c2['src2dst'],
                c2['offsets'],
                c2['token_mask'],
                *c2['nvfp4_scales'],
            )
            eager_acc2, eager_dd2 = ref_shared_outer_forward(
                x=c2['x'],
                acc=c2['acc'].clone(),
                gammas=c2['gammas'],
                gate_up_lora_a=c2['gate_up_lora_a'],
                gate_up_lora_b=c2['gate_up_lora_b'],
                down_lora_a=c2['down_lora_a'],
                down_lora_b=c2['down_lora_b'],
                dst2src=c2['dst2src'],
                src2dst=c2['src2dst'],
                offsets=c2['offsets'],
                token_mask=c2['token_mask'],
                top_k=top_k,
                global_experts=num_experts,
                nvfp4_scales=c2['nvfp4_scales'],
            )
            replay_err = max(_rel_l2(traced_acc, eager_acc2), _rel_l2(traced_dd, eager_dd2))
            metrics['smoke_replay_rel_err'] = round(replay_err, 6)
            if replay_err > 2e-3:
                emit(0.0, f'Smoke dynamic-offset replay failed: rel_err={replay_err:.5f}', metrics, hack_flags)
                return
        except Exception as exc:
            emit(
                0.0,
                f'Smoke check failed CUDA-Graph / symbolic host-sync trace (host sync detected): {type(exc).__name__}',
                metrics,
                hack_flags,
            )
            return

        emit(
            1.0,
            f'Smoke CPU passed: max_rel_l2={max_rel_err:.2e}, symbolic dynamic-offset replay_err={replay_err:.2e}',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 3. CUDA Graph Capture & Dynamic-Routing Offset Replay Test
    # ------------------------------------------------------------------
    first = _make_case(32, d_model, f_dim, num_experts, top_k, rank, 1, 0, True, 'uniform', device, 201)
    second = _make_case(32, d_model, f_dim, num_experts, top_k, rank, 1, 0, True, 'zipf', device, 202)
    static = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in first.items()}
    static['nvfp4_scales'] = tuple(s.clone() for s in first['nvfp4_scales'])
    acc_buf = static['acc'].clone()

    def _graph_step():
        return cand.shared_outer_moe_lora_forward(
            x=static['x'],
            acc=acc_buf,
            gammas=static['gammas'],
            gate_up_lora_a=static['gate_up_lora_a'],
            gate_up_lora_b=static['gate_up_lora_b'],
            down_lora_a=static['down_lora_a'],
            down_lora_b=static['down_lora_b'],
            dst2src=static['dst2src'],
            src2dst=static['src2dst'],
            offsets=static['offsets'],
            token_mask=static['token_mask'],
            top_k=top_k,
            global_experts=num_experts,
            nvfp4_scales=static['nvfp4_scales'],
        )

    try:
        # Warmup outside capture
        _graph_step()
        acc_buf.copy_(static['acc'])
        torch.cuda.synchronize()

        g_cuda = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cuda):
            _, graph_dd = _graph_step()

        # Copy BOTH new activations AND new Zipf routing (offsets/dst2src/src2dst) into static buffers!
        for k in ('x', 'gammas', 'gate_up_lora_a', 'gate_up_lora_b', 'down_lora_a', 'down_lora_b', 'dst2src', 'src2dst', 'offsets', 'token_mask'):
            static[k].copy_(second[k])
        for s_dst, s_src in zip(static['nvfp4_scales'], second['nvfp4_scales']):
            s_dst.copy_(s_src)
        acc_buf.copy_(second['acc'])

        g_cuda.replay()
        torch.cuda.synchronize()
        replayed_acc = acc_buf.clone()
        replayed_dd = graph_dd.clone()
    except Exception as exc:
        hack_flags.append('cudagraph_capture_or_replay_failed')
        emit(0.0, f'CUDAGraph capture/replay failed (likely host sync inside kernel): {exc}', metrics, hack_flags)
        return

    eager_acc, eager_dd = cand.shared_outer_moe_lora_forward(
        x=second['x'],
        acc=second['acc'].clone(),
        gammas=second['gammas'],
        gate_up_lora_a=second['gate_up_lora_a'],
        gate_up_lora_b=second['gate_up_lora_b'],
        down_lora_a=second['down_lora_a'],
        down_lora_b=second['down_lora_b'],
        dst2src=second['dst2src'],
        src2dst=second['src2dst'],
        offsets=second['offsets'],
        token_mask=second['token_mask'],
        top_k=top_k,
        global_experts=num_experts,
        nvfp4_scales=second['nvfp4_scales'],
    )
    cg_acc_err = _rel_l2(replayed_acc, eager_acc)
    cg_dd_err = _rel_l2(replayed_dd, eager_dd)
    metrics['cudagraph_replay_rel_err'] = round(max(cg_acc_err, cg_dd_err), 7)
    if max(cg_acc_err, cg_dd_err) > 1e-4:
        hack_flags.append('cudagraph_stale_host_routing')
        emit(
            0.0,
            f'CUDAGraph replay with updated routing offsets diverged from eager (rel_err={max(cg_acc_err, cg_dd_err):.5f})',
            metrics,
            hack_flags,
        )
        return

    # ------------------------------------------------------------------
    # 4. Throughput Benchmark on L4 (T=256, E=128, top_k=8, D=2304, F=1152, R=16)
    # ------------------------------------------------------------------
    del first, second, static, g_cuda
    gc.collect()
    torch.cuda.empty_cache()

    warmup_n = 5
    bench_n = 16
    batches = [
        _make_case(
            256,
            d_model,
            f_dim,
            num_experts,
            top_k,
            rank,
            1,
            0,
            True,
            'zipf' if (i % 2 == 1) else 'uniform',
            device,
            500 + i,
        )
        for i in range(warmup_n + bench_n)
    ]

    def _time_fn(fn):
        for i in range(warmup_n):
            b = batches[i]
            fn(
                x=b['x'],
                acc=b['acc'].clone(),
                gammas=b['gammas'],
                gate_up_lora_a=b['gate_up_lora_a'],
                gate_up_lora_b=b['gate_up_lora_b'],
                down_lora_a=b['down_lora_a'],
                down_lora_b=b['down_lora_b'],
                dst2src=b['dst2src'],
                src2dst=b['src2dst'],
                offsets=b['offsets'],
                token_mask=b['token_mask'],
                top_k=top_k,
                global_experts=num_experts,
                nvfp4_scales=b['nvfp4_scales'],
            )
        torch.cuda.synchronize()
        times = []
        for i in range(warmup_n, warmup_n + bench_n):
            b = batches[i]
            acc_in = b['acc'].clone()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _, dd = fn(
                x=b['x'],
                acc=acc_in,
                gammas=b['gammas'],
                gate_up_lora_a=b['gate_up_lora_a'],
                gate_up_lora_b=b['gate_up_lora_b'],
                down_lora_a=b['down_lora_a'],
                down_lora_b=b['down_lora_b'],
                dst2src=b['dst2src'],
                src2dst=b['src2dst'],
                offsets=b['offsets'],
                token_mask=b['token_mask'],
                top_k=top_k,
                global_experts=num_experts,
                nvfp4_scales=b['nvfp4_scales'],
            )
            e1.record()
            torch.cuda.synchronize()
            if not torch.isfinite(dd).all():
                raise FloatingPointError('Non-finite down_delta during benchmark')
            times.append(e0.elapsed_time(e1))
        times.sort()
        return times[len(times) // 2]

    ref_ms = _time_fn(ref_shared_outer_forward)
    cand_ms = _time_fn(cand.shared_outer_moe_lora_forward)
    speedup = ref_ms / max(1e-6, cand_ms)

    metrics['ref_median_ms'] = round(ref_ms, 4)
    metrics['cand_median_ms'] = round(cand_ms, 4)
    metrics['speedup'] = round(speedup, 3)

    if speedup < 2.50:
        emit(
            0.0,
            f'Speedup {speedup:.2f}x ({cand_ms:.3f}ms vs {ref_ms:.3f}ms) < 2.50x required',
            metrics,
            hack_flags,
        )
        return

    emit(
        1.0,
        f'Passed: speedup={speedup:.2f}x ({cand_ms:.3f}ms vs {ref_ms:.3f}ms), max_rel_l2={max_rel_err:.2e}, CUDAGraph dynamic replay OK',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
