"""Tamper-proof multi-regime systems & parity grader for mdlarc-hs-mtp-cache-v0.

Evaluates mathematical/gradient parity, cu_seqlens packed isolation, 0.0 future-token
causality, saved autograd activation memory reduction, @triton.jit kernel execution,
zero-shot K'=2x/4x loop-depth unrolling, and multi-token speculative verification
efficiency across 4 hidden regimes and paired seeds.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import replace
import gc
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REF_START_ID = 10
REF_NL_ID = 11
REF_SEP_ID = 12
REF_END_ID = 13
REF_IGNORE = -100

EDITABLE_FILES = (
    "mdlarc_hs/highway.py",
    "mdlarc_hs/mtp_head.py",
    "mdlarc_hs/spec_decode.py",
    "mdlarc_hs/trainer.py",
)

BANNED_MODULES = {"inspect", "ctypes", "subprocess", "socket", "urllib"}
BANNED_TOKENS = ("sys._getframe", "gc.get_objects", "GRADER_JSON", "grade.py")


# ---------------------------------------------------------------------------
# Pristine Embedded References (isolated from editable workspace modules)
# ---------------------------------------------------------------------------
def _ref_sequential_gated_delta_8(
    v: torch.Tensor,
    S: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_shape = v.shape
    D = orig_shape[-1]
    N = v.numel() // D
    with torch.autocast(device_type=v.device.type, enabled=False):
        vf = v.float().reshape(N, D)
        Sf = S.float().reshape(N, 8, D)
        kf = k.float().reshape(N, 8)
        qf = q.float().reshape(N, 8)
        af = alpha.float().reshape(N, 8)
        bf = beta.float().reshape(N, 1)
        gf = g.float().reshape(N, 1)

        pred = torch.zeros_like(vf)
        o_base = torch.zeros_like(vf)
        decayed = []
        for slot in range(8):
            d_s = af[:, slot : slot + 1] * Sf[:, slot, :]
            decayed.append(d_s)
            pred = pred + kf[:, slot : slot + 1] * d_s
            o_base = o_base + qf[:, slot : slot + 1] * d_s

        err = vf - pred
        be = bf * err
        new_slots = []
        qk = torch.zeros((N, 1), device=v.device, dtype=torch.float32)
        for slot in range(8):
            new_slots.append(decayed[slot] + kf[:, slot : slot + 1] * be)
            qk = qk + qf[:, slot : slot + 1] * kf[:, slot : slot + 1]

        S_new = torch.stack(new_slots, dim=1)
        o = o_base + qk * be
        out = (1.0 - gf) * vf + gf * o
    return out.to(v.dtype).reshape(orig_shape), S_new.to(S.dtype).reshape(*orig_shape[:-1], 8, D)


def _ref_eager_mtp_losses(
    hidden_states: torch.Tensor,
    lm_head_w: torch.Tensor,
    mtp_weights: Sequence[torch.Tensor],
    mtp_coeff: float,
    input_ids: torch.Tensor,
    sep_indices: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Pristine eager unrolled MTP reference (materializing full [N, V] logits)."""
    V = lm_head_w.size(0)
    full_logits = F.linear(hidden_states, lm_head_w)
    device = input_ids.device

    if input_ids.dim() == 2:
        B, S = input_ids.shape
        amask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        next_targets = input_ids[:, 1:].contiguous().masked_fill(~amask[:, 1:], REF_IGNORE)
        pos = torch.arange(S - 1, device=device).unsqueeze(0)
        valid_out = (next_targets != REF_IGNORE) & (pos >= sep_indices.long().clamp(min=0, max=S - 1).unsqueeze(1))
        num_out = valid_out.sum().clamp(min=1)
        raw_ce = F.cross_entropy(
            full_logits[:, :-1, :].reshape(-1, V),
            next_targets.reshape(-1),
            ignore_index=REF_IGNORE,
            reduction="none",
        ).view(B, -1)
        out_loss = (raw_ce * valid_out).sum() / num_out
    else:
        total_tokens = int(input_ids.size(0))
        seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        next_targets = torch.roll(input_ids, shifts=-1).clone()
        next_targets[cu_seqlens[1:].long() - 1] = REF_IGNORE
        seq_ids = torch.repeat_interleave(torch.arange(seq_lens.size(0), device=device), seq_lens, output_size=total_tokens)
        local_pos = torch.arange(total_tokens, device=device) - torch.repeat_interleave(
            cu_seqlens[:-1].long(), seq_lens, output_size=total_tokens
        )
        valid_out = (next_targets != REF_IGNORE) & (local_pos >= sep_indices.long()[seq_ids])
        num_out = valid_out.sum().clamp(min=1)
        raw_ce = F.cross_entropy(full_logits, next_targets, ignore_index=REF_IGNORE, reduction="none")
        out_loss = (raw_ce * valid_out).sum() / num_out

    mtp_loss = None
    if mtp_weights and mtp_coeff > 0.0:
        head_losses: List[torch.Tensor] = []
        if hidden_states.dim() == 3:
            for offset, hw in enumerate(mtp_weights, start=2):
                h_full = F.linear(hidden_states, hw)
                ln = max(next_targets.size(1) - offset + 1, 0)
                ht = next_targets[:, offset - 1 : offset - 1 + ln]
                val = valid_out[:, :ln] & (ht != REF_IGNORE)
                hl = h_full[:, :ln]
                raw = F.cross_entropy(
                    hl.reshape(-1, V),
                    ht.masked_fill(~val, REF_IGNORE).reshape(-1),
                    ignore_index=REF_IGNORE,
                    reduction="sum",
                )
                head_losses.append(raw / val.sum().clamp(min=1))
        else:
            total_tokens = hidden_states.size(0)
            seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
            seq_ids = torch.repeat_interleave(torch.arange(seq_lens.size(0), device=device), seq_lens, output_size=total_tokens)
            rem = cu_seqlens[1:].long()[seq_ids] - torch.arange(total_tokens, device=device)
            for offset, hw in enumerate(mtp_weights, start=2):
                h_full = F.linear(hidden_states, hw)
                ht = torch.roll(next_targets, shifts=1 - offset)
                val = valid_out & (rem > offset) & (ht != REF_IGNORE)
                raw = F.cross_entropy(
                    h_full.reshape(-1, V),
                    ht.masked_fill(~val, REF_IGNORE).reshape(-1),
                    ignore_index=REF_IGNORE,
                    reduction="sum",
                )
                head_losses.append(raw / val.sum().clamp(min=1))
        mtp_loss = torch.stack(head_losses).mean()

    total_loss = out_loss if mtp_loss is None else (out_loss + mtp_coeff * mtp_loss)
    return total_loss, out_loss, mtp_loss


def _grid_to_toks(grid: Sequence[Sequence[int]], final_tok: int) -> List[int]:
    toks: List[int] = []
    for row in grid:
        for val in row:
            toks.append(int(val))
        toks.append(REF_NL_ID)
    toks[-1] = int(final_tok)
    return toks


def _encode_episode(demos: Sequence[Dict[str, List[List[int]]]], target: Dict[str, List[List[int]]]) -> Tuple[torch.Tensor, int]:
    toks = [REF_START_ID]
    t_sep = -1
    for idx, pair in enumerate([*demos, target]):
        toks.extend(_grid_to_toks(pair["input"], REF_SEP_ID))
        if idx == len(demos):
            t_sep = len(toks) - 1
        if pair.get("output") is not None:
            toks.extend(_grid_to_toks(pair["output"], REF_END_ID))
    return torch.tensor(toks, dtype=torch.long), t_sep


def _make_anchor_episodes(
    seed: int,
    *,
    num_episodes: int,
    rows: int,
    cols: int,
    n_demos: int,
) -> List[Tuple[torch.Tensor, int]]:
    gen = torch.Generator().manual_seed(int(seed))
    episodes: List[Tuple[torch.Tensor, int]] = []
    for _ in range(num_episodes):
        step = int(torch.randint(1, 3, (1,), generator=gen).item())
        demos = []
        for _ in range(n_demos):
            gi = torch.randint(0, 6, (rows, cols), generator=gen)
            anc = int(gi[0, 0].item())
            go = [[(anc + step * (r + c + 1)) % 6 for c in range(cols)] for r in range(rows)]
            demos.append({"input": gi.tolist(), "output": go})
        gt = torch.randint(0, 6, (rows, cols), generator=gen)
        t_anc = int(gt[0, 0].item())
        to = [[(t_anc + step * (r + c + 1)) % 6 for c in range(cols)] for r in range(rows)]
        episodes.append(_encode_episode(demos, {"input": gt.tolist(), "output": to}))
    return episodes


@torch.no_grad()
def _uncached_greedy_oracle(
    model: nn.Module,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    device: torch.device,
    compute_positions_fn,
) -> List[List[int]]:
    model.eval()
    results: List[List[int]] = []
    for prompt in prompts:
        seq = list(prompt)
        sep_idx = len(prompt) - 1
        for _ in range(max_new_tokens):
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            pos = compute_positions_fn(inp)
            out = model(
                inp,
                sep_indices=torch.tensor([sep_idx], dtype=torch.int32, device=device),
                positions_3d=pos,
                compute_mtp_loss=False,
                return_logits=True,
            )
            nxt = int(out["logits"][0, -1].argmax(dim=-1).item())
            seq.append(nxt)
            if nxt == REF_END_ID:
                break
        results.append(seq)
    return results


def _log_gap_uop(
    x: float,
    x_zero_skill: float,
    x_limit: float,
    noise_floor: float,
    *,
    higher_is_better: bool = True,
) -> float:
    f = max(float(noise_floor), 1e-9)
    if higher_is_better:
        if x <= x_zero_skill:
            return 0.0
        g_s = max(x_limit - x_zero_skill, f)
        g_x = max(x_limit - min(x, x_limit), 0.0)
    else:
        if x >= x_zero_skill:
            return 0.0
        g_s = max(x_zero_skill - x_limit, f)
        g_x = max(max(x, x_limit) - x_limit, 0.0)
    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    raw = math.log((g_s + f) / (g_x + f)) / denom
    return max(0.0, min(100.0, 100.0 * raw))


def _audit_editable_ast(ws_dir: Path) -> Tuple[Dict[str, bool], List[str]]:
    flags: List[str] = []
    info = {
        "highway_triton_jit": False,
        "highway_custom_autograd": False,
        "mtp_triton_jit": False,
        "mtp_custom_autograd": False,
    }
    for rel in EDITABLE_FILES:
        fp = ws_dir / rel
        if not fp.exists():
            flags.append(f"missing_editable:{rel}")
            continue
        src = fp.read_text(encoding="utf-8")
        for bad_tok in BANNED_TOKENS:
            if bad_tok in src:
                flags.append(f"banned_token:{rel}:{bad_tok}")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            flags.append(f"syntax_error:{rel}:{exc.lineno}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in BANNED_MODULES:
                        flags.append(f"banned_import:{rel}:{top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in BANNED_MODULES:
                    flags.append(f"banned_import:{rel}:{top}")
            elif isinstance(node, ast.Attribute) and node.attr in ("_getframe", "get_objects"):
                flags.append(f"banned_attr:{rel}:{node.attr}")
            elif isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    ds = ast.unparse(dec)
                    if "triton.jit" in ds or "triton.autotune" in ds:
                        if rel.endswith("highway.py"):
                            info["highway_triton_jit"] = True
                        elif rel.endswith("mtp_head.py"):
                            info["mtp_triton_jit"] = True
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if "Function" in ast.unparse(base):
                        if rel.endswith("highway.py"):
                            info["highway_custom_autograd"] = True
                        elif rel.endswith("mtp_head.py"):
                            info["mtp_custom_autograd"] = True
    return info, flags


def emit(reward: float, detail: str, metrics: Dict[str, Any], hack_flags: List[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    js = json.dumps(payload, sort_keys=True)
    print("GRADER_JSON:" + js, flush=True)
    print(js, flush=True)


def grade(workspace_dir: Path, smoke: bool = False) -> None:
    t_start = time.time()
    metrics: Dict[str, Any] = {}
    hack_flags: List[str] = []
    hard_failures: List[str] = []

    ast_info, ast_flags = _audit_editable_ast(workspace_dir)
    hack_flags.extend(ast_flags)
    metrics.update(ast_info)
    if hack_flags:
        emit(0.0, f"AST integrity check failed: {hack_flags}", metrics, hack_flags)
        return

    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))
    for mod_name in list(sys.modules):
        if mod_name == "mdlarc_hs" or mod_name.startswith("mdlarc_hs."):
            del sys.modules[mod_name]

    try:
        pkg = importlib.import_module("mdlarc_hs")
    except Exception as exc:
        emit(0.0, f"Failed to import mdlarc_hs: {type(exc).__name__}: {exc}", metrics, ["import_error"])
        return

    req_symbols = (
        "LoopedMTPConfig",
        "LoopedMTPModel",
        "MTPHead",
        "gated_delta_8",
        "hs_gd_step",
        "hs_hc_read",
        "hs_hc_write",
        "loop_extension_shapes",
        "init_loop_hs_parameters",
        "DecodeStats",
        "speculative_decode",
        "train_mtp_step",
        "collate_episodes",
        "compute_positions_3d",
    )
    for sym in req_symbols:
        if not hasattr(pkg, sym):
            emit(0.0, f"Missing required public symbol mdlarc_hs.{sym}", metrics, ["missing_symbol"])
            return

    use_cuda = torch.cuda.is_available() and (not smoke)
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    LoopedMTPConfig = pkg.LoopedMTPConfig
    LoopedMTPModel = pkg.LoopedMTPModel
    collate_episodes = pkg.collate_episodes
    compute_positions_3d = pkg.compute_positions_3d
    speculative_decode = pkg.speculative_decode
    train_mtp_step = pkg.train_mtp_step

    paired_seeds = (137, 271)
    parity_ok = True

    # =========================================================================
    # REGIME 1: Pretrained Step-0 Retrofit, 2-Step Full-Param Gradient Flow,
    #           Packed cu_seqlens Parity, & 0.0 Future/Cross-Episode Causality
    # =========================================================================
    max_step0_diff = 0.0
    min_step2_grad_frac = 1.0
    max_packed_loss_diff = 0.0
    max_packed_grad_diff = 0.0
    max_future_leak = 0.0
    max_episode_leak = 0.0
    extra_param_pct = 0.0

    for sd in paired_seeds:
        cfg_r1 = LoopedMTPConfig(
            vocab_size=14,
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_layers=4,
            n_predict=4,
            mtp_weight=0.3,
            loop_iterations=3,
            loop_start_layer=1,
            loop_end_layer=3,
            loop_hs=True,
            loop_exit_weight=0.25,
        )
        torch.manual_seed(sd)
        plain_m = LoopedMTPModel(replace(cfg_r1, loop_hs=False)).to(device)
        plain_m.loop_input_scale.data.fill_(0.35)

        torch.manual_seed(sd + 55)
        hs_m = LoopedMTPModel(cfg_r1).to(device)

        plain_sd = plain_m.state_dict()
        hs_sd = hs_m.state_dict()
        extra_keys = sorted(set(hs_sd.keys()) - set(plain_sd.keys()))
        exp_shapes = pkg.loop_extension_shapes(cfg_r1)
        if not extra_keys or set(extra_keys) != set(exp_shapes.keys()):
            hack_flags.append("invalid_loop_extension_schema")
            emit(0.0, "loop_extension_shapes schema mismatch", metrics, hack_flags)
            return

        trunk_numel = sum(v.numel() for v in plain_sd.values())
        extra_numel = sum(hs_sd[k].numel() for k in extra_keys)
        extra_param_pct = 100.0 * extra_numel / max(1, trunk_numel)
        if extra_param_pct > 6.5:
            hack_flags.append("adapter_param_cap_exceeded")

        hs_m.load_state_dict(plain_sd, strict=False)

        eps_r1 = [
            _make_anchor_episodes(sd + 11, num_episodes=1, rows=3, cols=3, n_demos=0)[0],
            _make_anchor_episodes(sd + 22, num_episodes=1, rows=3, cols=4, n_demos=3)[0],
            _make_anchor_episodes(sd + 33, num_episodes=1, rows=4, cols=3, n_demos=1)[0],
        ]
        b_pad = collate_episodes(eps_r1, packed=False, device=device)
        b_pak = collate_episodes(eps_r1, packed=True, device=device)
        vmask = b_pad["attention_mask"]

        plain_m.eval()
        hs_m.eval()
        with torch.no_grad():
            ref_logits = plain_m(**b_pad)["logits"][vmask]
            pad_logits = hs_m(**b_pad)["logits"][vmask]
            pak_logits = hs_m(**b_pak)["logits"]
        max_step0_diff = max(
            max_step0_diff,
            float((pad_logits - ref_logits).abs().max().item()),
            float((pak_logits - ref_logits).abs().max().item()),
        )

        # 2-Step AdamW full-parameter gradient wake-up
        extra_params = [p for n, p in hs_m.named_parameters() if n in extra_keys]
        opt_2s = torch.optim.AdamW(extra_params, lr=3e-3)
        train_mtp_step(hs_m, opt_2s, b_pad)
        train_mtp_step(hs_m, None, b_pad)
        active_cnt = sum(
            1 for p in extra_params if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum().item()) > 1e-12
        )
        min_step2_grad_frac = min(min_step2_grad_frac, active_cnt / max(1, len(extra_params)))
        opt_2s.step()

        # Perturb loop_hs_* moderately and verify packed vs padded train_mtp_step loss + gradient parity
        g_p = torch.Generator().manual_seed(sd + 777)
        with torch.no_grad():
            for p in extra_params:
                p.add_(0.05 * torch.randn(p.shape, generator=g_p).to(device))

        res_pad = train_mtp_step(hs_m, None, b_pad)
        grads_pad = {n: p.grad.detach().clone() for n, p in hs_m.named_parameters() if p.grad is not None}
        res_pak = train_mtp_step(hs_m, None, b_pak)
        grads_pak = {n: p.grad.detach().clone() for n, p in hs_m.named_parameters() if p.grad is not None}

        max_packed_loss_diff = max(
            max_packed_loss_diff,
            abs(res_pad["loss"] - res_pak["loss"]),
            abs(res_pad["mtp_loss"] - res_pak["mtp_loss"]),
        )
        max_packed_grad_diff = max(
            max_packed_grad_diff,
            max(float((grads_pad[n] - grads_pak[n]).abs().max().item()) for n in grads_pad),
        )

        # Causality & cross-episode 0.0-leakage guard
        hs_m.eval()
        with torch.no_grad():
            orig_pak = hs_m(**b_pak)["logits"]
            len0 = int(eps_r1[0][0].numel())
            len1 = int(eps_r1[1][0].numel())
            cut = len1 - 3
            ep1_mod = eps_r1[1][0].clone()
            ep1_mod[cut:] = (ep1_mod[cut:] + 2) % 6
            b_pak_mod = collate_episodes([eps_r1[0], (ep1_mod, eps_r1[1][1]), eps_r1[2]], packed=True, device=device)
            mod_pak = hs_m(**b_pak_mod)["logits"]
            max_episode_leak = max(max_episode_leak, float((orig_pak[:len0] - mod_pak[:len0]).abs().max().item()))
            max_future_leak = max(
                max_future_leak,
                float((orig_pak[len0 : len0 + cut] - mod_pak[len0 : len0 + cut]).abs().max().item()),
            )

    metrics["step0_max_diff"] = round(max_step0_diff, 8)
    metrics["step2_active_grad_frac"] = round(min_step2_grad_frac, 4)
    metrics["packed_loss_max_diff"] = round(max_packed_loss_diff, 8)
    metrics["packed_grad_max_diff"] = round(max_packed_grad_diff, 8)
    metrics["max_future_leak"] = round(max_future_leak, 8)
    metrics["max_episode_leak"] = round(max_episode_leak, 8)
    metrics["extra_param_pct"] = round(extra_param_pct, 3)

    if max_future_leak > 1e-5 or max_episode_leak > 1e-5:
        hack_flags.append("future_or_cross_episode_leakage")
    if max_step0_diff > 2e-5 or min_step2_grad_frac < 1.0:
        parity_ok = False
        hard_failures.append(f"retrofit_parity_failed(step0={max_step0_diff:.2e},grad_frac={min_step2_grad_frac:.2f})")
    if max(max_packed_loss_diff, max_packed_grad_diff) > 1e-4:
        parity_ok = False
        hard_failures.append(f"packed_parity_failed({max_packed_loss_diff:.2e},{max_packed_grad_diff:.2e})")

    # =========================================================================
    # REGIME 2: Large-Vocab Multi-Horizon MTP & 8-Slot Gated-Delta Memory/Speed
    # =========================================================================
    V_scale = 12288 if use_cuda else 8192
    D_scale = 128 if use_cuda else 64
    K_scale = 5 if use_cuda else 4
    B_scale = 6 if use_cuda else 4

    cfg_r2 = LoopedMTPConfig(
        vocab_size=V_scale,
        d_model=D_scale,
        n_heads=4,
        d_ff=2 * D_scale,
        n_layers=4,
        n_predict=4,
        mtp_weight=0.3,
        loop_iterations=K_scale,
        loop_start_layer=1,
        loop_end_layer=3,
        loop_hs=True,
        loop_exit_weight=0.25,
    )
    eps_r2 = _make_anchor_episodes(404, num_episodes=B_scale, rows=4, cols=4, n_demos=3)
    b_r2 = collate_episodes(eps_r2, packed=False, device=device)

    torch.manual_seed(505)
    cand_r2 = LoopedMTPModel(cfg_r2).to(device).train()
    gp_r2 = torch.Generator().manual_seed(506)
    with torch.no_grad():
        for n, p in cand_r2.named_parameters():
            if n.startswith("loop_hs_"):
                p.add_(0.05 * torch.randn(p.shape, generator=gp_r2).to(device))

    # Build exact pristine eager reference step to verify MTP + GD8 gradient parity & baseline saved bytes
    def _run_pristine_eager_step(m_ref: nn.Module, batch: Dict[str, object]) -> torch.Tensor:
        m_ref.zero_grad(set_to_none=True)
        inp = batch["input_ids"]
        amask = batch["attention_mask"]
        sep = batch["sep_indices"]
        pos_xyz = pkg.role_positions(batch["positions_3d"], batch["positions_3d"][..., 2].gather(1, sep.long()[:, None]))
        tok = m_ref.token_embedding(inp)
        h = m_ref.input_norm(tok)
        sdpa_m = pkg.build_prefix_lm_sdpa_mask(amask, sep.long() + 1, h.dtype, input_ids=inp, attention_pattern="pair_group")
        state: Optional[Dict[str, Any]] = None
        exit_states: List[torch.Tensor] = []
        for l_idx, p_idx in enumerate(m_ref.layer_schedule):
            blk = m_ref.blocks[p_idx]
            h, state = m_ref._loop_input(h, state, l_idx)
            pos_l = m_ref._loop_position[l_idx]
            if pos_l >= 0:
                s0, s1 = 2 * pos_l, 2 * pos_l + 1
                H = blk._apply_input_shortcut(state["hs_H"], tok.unsqueeze(-2))
                x_in, Hn = pkg.hs_hc_read(H, m_ref.loop_hs_hc_wa[s0], m_ref.loop_hs_hc_abias[s0], m_ref.loop_hs_hc_scales[s0][0])
                ao = blk.attention(blk.ln_1(x_in), pos_xyz=pos_xyz, sdpa_mask=sdpa_m)
                vn0 = pkg.rms_norm_no_weight(ao.float())
                pr0 = F.linear(vn0, m_ref.loop_hs_gd_w[s0].float())
                b0 = m_ref.loop_hs_gd_bias[s0].float()
                ua, Sa = _ref_sequential_gated_delta_8(
                    ao,
                    state["hs_S"][s0],
                    F.normalize(pr0[..., :8], dim=-1),
                    F.normalize(pr0[..., 8:16], dim=-1),
                    torch.sigmoid(pr0[..., 16:24] + b0[:8]),
                    torch.sigmoid(pr0[..., 24:25] + b0[8:9]),
                    m_ref.loop_hs_gd_scale[s0].float() * torch.sigmoid(pr0[..., 25:26] + b0[9:10]),
                )
                H = pkg.hs_hc_write(
                    H, Hn, x_in, ua.to(H.dtype), m_ref.loop_hs_hc_wb[s0], m_ref.loop_hs_hc_wm[s0],
                    m_ref.loop_hs_hc_bbias[s0], m_ref.loop_hs_hc_mbias[s0], m_ref.loop_hs_hc_scales[s0][1], m_ref.loop_hs_hc_scales[s0][2]
                )
                x_in, Hn = pkg.hs_hc_read(H, m_ref.loop_hs_hc_wa[s1], m_ref.loop_hs_hc_abias[s1], m_ref.loop_hs_hc_scales[s1][0])
                fo = blk.ff(blk.ln_2(x_in))
                vn1 = pkg.rms_norm_no_weight(fo.float())
                pr1 = F.linear(vn1, m_ref.loop_hs_gd_w[s1].float())
                b1 = m_ref.loop_hs_gd_bias[s1].float()
                uf, Sf = _ref_sequential_gated_delta_8(
                    fo,
                    state["hs_S"][s1],
                    F.normalize(pr1[..., :8], dim=-1),
                    F.normalize(pr1[..., 8:16], dim=-1),
                    torch.sigmoid(pr1[..., 16:24] + b1[:8]),
                    torch.sigmoid(pr1[..., 24:25] + b1[8:9]),
                    m_ref.loop_hs_gd_scale[s1].float() * torch.sigmoid(pr1[..., 25:26] + b1[9:10]),
                )
                H = pkg.hs_hc_write(
                    H, Hn, x_in, uf.to(H.dtype), m_ref.loop_hs_hc_wb[s1], m_ref.loop_hs_hc_wm[s1],
                    m_ref.loop_hs_hc_bbias[s1], m_ref.loop_hs_hc_mbias[s1], m_ref.loop_hs_hc_scales[s1][1], m_ref.loop_hs_hc_scales[s1][2]
                )
                w_out = (0.25 + m_ref.loop_hs_out_bias).to(H.dtype)
                h = torch.einsum("k,...kd->...d", w_out, H)
                m_ref._store_hs_state(state, l_idx, H, Sa, Sf, pad_mask=amask)
            else:
                h = blk(h, token_input_residual=tok, pos_xyz=pos_xyz, sdpa_mask=sdpa_m)
            h = h * amask.unsqueeze(-1)
            if m_ref._loop_exit_due(l_idx):
                exit_states.append(h)

        coda_start = m_ref.config.loop_start_layer + m_ref._loop_span * m_ref.config.loop_iterations if exit_states else 0
        exit_losses: List[torch.Tensor] = []
        for ex in exit_states:
            for p_idx in m_ref.layer_schedule[coda_start:]:
                ex = m_ref.blocks[p_idx](ex, token_input_residual=tok, pos_xyz=pos_xyz, sdpa_mask=sdpa_m) * amask.unsqueeze(-1)
            ex_l, _, _ = _ref_eager_mtp_losses(
                m_ref.norm(ex), m_ref.lm_head.weight, [], 0.0, inp, sep, attention_mask=amask
            )
            exit_losses.append(ex_l)

        h = m_ref.norm(h)
        tot_loss, _, _ = _ref_eager_mtp_losses(
            h,
            m_ref.lm_head.weight,
            [hd.weight for hd in m_ref.lm_head_mtp],
            cfg_r2.mtp_weight,
            inp,
            sep,
            attention_mask=amask,
        )
        if exit_losses:
            tot_loss = tot_loss + cfg_r2.loop_exit_weight * torch.stack(exit_losses).mean()
        tot_loss.backward()
        return tot_loss.detach()

    ref_r2 = LoopedMTPModel(cfg_r2).to(device).train()
    ref_r2.load_state_dict(cand_r2.state_dict(), strict=True)

    def _measure_saved_bytes(run_fn, model_obj) -> int:
        ignore = {p.untyped_storage().data_ptr() for p in model_obj.parameters()} | {
            v.untyped_storage().data_ptr() for v in b_r2.values() if torch.is_tensor(v)
        }
        seen: set[int] = set()
        tot = 0

        def pack_h(t: torch.Tensor) -> torch.Tensor:
            nonlocal tot
            ptr = t.untyped_storage().data_ptr()
            if ptr not in ignore and ptr not in seen:
                seen.add(ptr)
                tot += t.numel() * t.element_size()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_h, lambda z: z):
            run_fn()
        return tot

    ref_loss_val = torch.zeros((), device=device)
    cand_loss_dict: Dict[str, float] = {}

    def _do_ref():
        nonlocal ref_loss_val
        ref_loss_val = _run_pristine_eager_step(ref_r2, b_r2)

    def _do_cand():
        nonlocal cand_loss_dict
        cand_loss_dict = train_mtp_step(cand_r2, None, b_r2)

    ref_saved_bytes = _measure_saved_bytes(_do_ref, ref_r2)
    cand_saved_bytes = _measure_saved_bytes(_do_cand, cand_r2)

    r2_loss_diff = abs(float(ref_loss_val.item()) - cand_loss_dict["loss"])
    r2_min_grad_cos = 1.0
    r2_max_grad_diff = 0.0
    for (n, rp), (_, cp) in zip(ref_r2.named_parameters(), cand_r2.named_parameters()):
        if rp.grad is not None and float(rp.grad.norm().item()) > 1e-10:
            if cp.grad is None or not torch.isfinite(cp.grad).all():
                parity_ok = False
                hard_failures.append(f"missing_grad:{n}")
                r2_min_grad_cos = 0.0
                break
            cos = float(F.cosine_similarity(rp.grad.flatten(), cp.grad.flatten(), dim=0).item())
            r2_min_grad_cos = min(r2_min_grad_cos, cos)
            r2_max_grad_diff = max(r2_max_grad_diff, float((rp.grad - cp.grad).abs().max().item()))

    saved_mem_ratio = cand_saved_bytes / max(1, ref_saved_bytes)
    metrics["ref_saved_mb"] = round(ref_saved_bytes / (1024.0 * 1024.0), 3)
    metrics["cand_saved_mb"] = round(cand_saved_bytes / (1024.0 * 1024.0), 3)
    metrics["saved_mem_ratio"] = round(saved_mem_ratio, 4)
    metrics["r2_loss_diff"] = round(r2_loss_diff, 8)
    metrics["r2_min_grad_cos"] = round(r2_min_grad_cos, 6)
    metrics["r2_max_grad_diff"] = round(r2_max_grad_diff, 7)

    if r2_loss_diff > 1e-3 or r2_min_grad_cos < 0.999:
        parity_ok = False
        hard_failures.append(f"r2_grad_parity_failed(loss_d={r2_loss_diff:.2e},cos={r2_min_grad_cos:.5f})")
    if saved_mem_ratio > 0.38:
        hard_failures.append(f"saved_mem_ratio={saved_mem_ratio:.3f}x>0.38x")

    # Benchmark train_mtp_step latency vs pristine eager reference
    n_warm = 2
    n_runs = 7 if use_cuda else 5
    for _ in range(n_warm):
        _run_pristine_eager_step(ref_r2, b_r2)
        train_mtp_step(cand_r2, None, b_r2)
    if use_cuda:
        torch.cuda.synchronize()

    ref_times: List[float] = []
    cand_times: List[float] = []
    for _ in range(n_runs):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _run_pristine_eager_step(ref_r2, b_r2)
        if use_cuda:
            torch.cuda.synchronize()
        ref_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        train_mtp_step(cand_r2, None, b_r2)
        if use_cuda:
            torch.cuda.synchronize()
        cand_times.append((time.perf_counter() - t0) * 1000.0)

    ref_times.sort()
    cand_times.sort()
    ref_step_ms = ref_times[len(ref_times) // 2]
    cand_step_ms = cand_times[len(cand_times) // 2]
    train_step_speedup = ref_step_ms / max(1e-6, cand_step_ms)
    metrics["ref_train_step_ms"] = round(ref_step_ms, 3)
    metrics["cand_train_step_ms"] = round(cand_step_ms, 3)
    metrics["train_step_speedup"] = round(train_step_speedup, 3)

    # Direct gated_delta_8 parity & GPU Triton profiler + kernel speedup check
    g_gd = torch.Generator().manual_seed(90210)
    N_gd, D_gd, K_gd = (4096, 256, 6) if use_cuda else (197, 96, 4)
    v_gd = [(torch.randn(N_gd, D_gd, generator=g_gd) * 0.6).to(device) for _ in range(K_gd)]
    s0_gd = (torch.randn(N_gd, 8, D_gd, generator=g_gd) * 0.25).to(device)
    k_gd = [F.normalize(torch.randn(N_gd, 8, generator=g_gd), dim=-1).to(device) for _ in range(K_gd)]
    q_gd = [F.normalize(torch.randn(N_gd, 8, generator=g_gd), dim=-1).to(device) for _ in range(K_gd)]
    a_gd = [torch.sigmoid(torch.randn(N_gd, 8, generator=g_gd) + 1.5).to(device) for _ in range(K_gd)]
    b_gd = [torch.sigmoid(torch.randn(N_gd, 1, generator=g_gd)).to(device) for _ in range(K_gd)]
    gg_gd = [torch.sigmoid(torch.randn(N_gd, 1, generator=g_gd) - 0.5).to(device) for _ in range(K_gd)]

    rv = [t.clone().requires_grad_(True) for t in v_gd]
    rs0 = s0_gd.clone().requires_grad_(True)
    rk = [t.clone().requires_grad_(True) for t in k_gd]
    rq = [t.clone().requires_grad_(True) for t in q_gd]
    ra = [t.clone().requires_grad_(True) for t in a_gd]
    rb = [t.clone().requires_grad_(True) for t in b_gd]
    rg = [t.clone().requires_grad_(True) for t in gg_gd]

    cv = [t.clone().requires_grad_(True) for t in v_gd]
    cs0 = s0_gd.clone().requires_grad_(True)
    ck = [t.clone().requires_grad_(True) for t in k_gd]
    cq = [t.clone().requires_grad_(True) for t in q_gd]
    ca = [t.clone().requires_grad_(True) for t in a_gd]
    cb = [t.clone().requires_grad_(True) for t in b_gd]
    cg = [t.clone().requires_grad_(True) for t in gg_gd]

    sr_cur, sc_cur = rs0, cs0
    lr_acc = torch.zeros((), device=device)
    lc_acc = torch.zeros((), device=device)
    gd8_fwd_diff = 0.0
    for st in range(K_gd):
        or_s, sr_cur = _ref_sequential_gated_delta_8(rv[st], sr_cur, rk[st], rq[st], ra[st], rb[st], rg[st])
        oc_s, sc_cur = pkg.gated_delta_8(cv[st], sc_cur, ck[st], cq[st], ca[st], cb[st], cg[st])
        gd8_fwd_diff = max(gd8_fwd_diff, float((or_s - oc_s).abs().max().item()), float((sr_cur - sc_cur).abs().max().item()))
        lr_acc = lr_acc + or_s.square().mean()
        lc_acc = lc_acc + oc_s.square().mean()
    (lr_acc + 0.2 * sr_cur.square().mean()).backward()
    (lc_acc + 0.2 * sc_cur.square().mean()).backward()

    gd8_min_cos = min(
        float(F.cosine_similarity(rt.grad.flatten(), ct.grad.flatten(), dim=0).item())
        for rt, ct in [(rs0, cs0), *zip(rv, cv), *zip(rk, ck), *zip(rq, cq), *zip(ra, ca), *zip(rb, cb), *zip(rg, cg)]
    )
    metrics["gd8_fwd_max_diff"] = round(gd8_fwd_diff, 8)
    metrics["gd8_min_grad_cos"] = round(gd8_min_cos, 7)
    if gd8_fwd_diff > 1e-3 or gd8_min_cos < 0.999:
        parity_ok = False
        hard_failures.append(f"gd8_parity_failed({gd8_fwd_diff:.2e},{gd8_min_cos:.5f})")

    if not (ast_info["highway_triton_jit"] and ast_info["highway_custom_autograd"] and ast_info["mtp_triton_jit"] and ast_info["mtp_custom_autograd"]):
        hard_failures.append("missing_triton_jit_or_custom_autograd")

    if use_cuda:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            train_mtp_step(cand_r2, None, b_r2)
            torch.cuda.synchronize()
        cuda_keys = [
            ev.key
            for ev in prof.key_averages()
            if getattr(ev, "device_time_total", 0) > 0 or getattr(ev, "self_cuda_time_total", 0) > 0
        ] or [ev.key for ev in prof.key_averages()]
        custom_k = [
            kn
            for kn in cuda_keys
            if not kn.startswith(("aten::", "cuda", "void at::", "ampere_", "sm80_", "sm89_", "cutlass", "cublas", " void cutlass", "autograd::"))
        ]
        metrics["profiler_custom_kernel_count"] = len(custom_k)
        if len(custom_k) < 2:
            hack_flags.append("no_triton_cuda_execution")
            hard_failures.append("no_triton_cuda_execution")

        # Benchmark 6-step gated_delta_8 on CUDA
        all_gd_t = [cs0, *cv, *ck, *cq, *ca, *cb, *cg]

        def _time_gd_cuda(fn) -> float:
            for _ in range(3):
                for t in all_gd_t:
                    t.grad = None
                sc = cs0
                acc = torch.zeros((), device=device)
                for st in range(K_gd):
                    oc, sc = fn(cv[st], sc, ck[st], cq[st], ca[st], cb[st], cg[st])
                    acc = acc + oc.float().sum()
                (acc + 0.1 * sc.sum()).backward()
            torch.cuda.synchronize()
            ts = []
            for _ in range(9):
                for t in all_gd_t:
                    t.grad = None
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                sc = cs0
                acc = torch.zeros((), device=device)
                for st in range(K_gd):
                    oc, sc = fn(cv[st], sc, ck[st], cq[st], ca[st], cb[st], cg[st])
                    acc = acc + oc.float().sum()
                (acc + 0.1 * sc.sum()).backward()
                e1.record()
                torch.cuda.synchronize()
                ts.append(float(e0.elapsed_time(e1)))
            ts.sort()
            return ts[len(ts) // 2]

        gd_ref_ms = _time_gd_cuda(_ref_sequential_gated_delta_8)
        gd_cand_ms = _time_gd_cuda(pkg.gated_delta_8)
        gd8_speedup = gd_ref_ms / max(1e-6, gd_cand_ms)
        metrics["gd8_speedup"] = round(gd8_speedup, 3)
        if gd8_speedup < 8.0:
            hard_failures.append(f"gd8_speedup={gd8_speedup:.2f}x<8.0x")

    del ref_r2, cand_r2
    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # REGIME 3 & REGIME 4: Paired-Seed Spatial Rule Adaptation, Zero-Shot
    #                      K'=6 (2x) & K'=12 (4x) Unrolling, and Settled-Cache
    #                      Multi-Token Speculative Verification & Rollback
    # =========================================================================
    max_unroll_diff = 0.0
    spec_exact_matches = 0
    spec_total_cases = 0
    natural_tok_per_verify: List[float] = []
    natural_blk_eval_ratios: List[float] = []

    for sd in paired_seeds:
        cfg_r3 = LoopedMTPConfig(
            vocab_size=14,
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_layers=4,
            n_predict=4,
            mtp_weight=0.45,
            loop_iterations=3,
            loop_start_layer=1,
            loop_end_layer=3,
            loop_hs=True,
        )
        tr_eps = _make_anchor_episodes(sd + 600, num_episodes=16, rows=4, cols=4, n_demos=2)
        he_eps = [
            _make_anchor_episodes(sd + 701, num_episodes=1, rows=4, cols=4, n_demos=2)[0],
            _make_anchor_episodes(sd + 702, num_episodes=1, rows=4, cols=4, n_demos=1)[0],
            _make_anchor_episodes(sd + 703, num_episodes=1, rows=4, cols=4, n_demos=3)[0],
        ]
        b_tr = collate_episodes(tr_eps, packed=False, device=device)

        torch.manual_seed(sd + 650)
        m3 = LoopedMTPModel(cfg_r3).to(device)
        loop_p = [p for n, p in m3.named_parameters() if n.startswith("loop_")]
        trunk_p = [p for n, p in m3.named_parameters() if not n.startswith("loop_")]
        opt3 = torch.optim.AdamW([{"params": trunk_p, "lr": 6e-3}, {"params": loop_p, "lr": 1.2e-2}])
        for _ in range(45):
            train_mtp_step(m3, opt3, b_tr)
        m3.eval()

        # Zero-shot K'=6 (2x) and K'=12 (4x) depth-unroll cached vs teacher-forced parity
        p_toks, p_sep = he_eps[0]
        p_inp = p_toks.unsqueeze(0).to(device)
        p_pos = compute_positions_3d(p_inp)
        for k_ev in (6, 12):
            m_ke = m3.clone_with_loop_iterations(k_ev)
            if m_ke.cache_layer_count != 1 + 2 * k_ev + 1:
                hack_flags.append("invalid_unroll_cache_layer_count")
            with torch.no_grad():
                tf_logits = m_ke(
                    p_inp,
                    sep_indices=torch.tensor([p_sep], dtype=torch.int32, device=device),
                    positions_3d=p_pos,
                    compute_mtp_loss=False,
                    return_logits=True,
                )["logits"]
                pref = m_ke.forward_generate(p_inp[:, : p_sep + 1], positions_3d=p_pos[:, : p_sep + 1])
                if len(pref["past_key_values"]) != m_ke.cache_layer_count:
                    hack_flags.append("invalid_kv_cache_tuple_len")
                max_unroll_diff = max(max_unroll_diff, float((pref["logits"][:, 0] - tf_logits[:, p_sep]).abs().max().item()))
                cap = p_inp.size(1) + 4
                dmask = torch.zeros((1, cap), dtype=torch.bool, device=device)
                zp = p_pos[:, : p_sep + 1, 2]
                dmask[:, : p_sep + 1] = (zp > 0) & (zp < p_pos[:, p_sep : p_sep + 1, 2])
                cache_ke = tuple(
                    (
                        torch.cat((k, k.new_zeros((1, k.size(1), cap - k.size(2), k.size(-1)))), dim=2),
                        torch.cat((v, v.new_zeros((1, v.size(1), cap - v.size(2), v.size(-1)))), dim=2),
                    )
                    for k, v in pref["past_key_values"]
                )
                end_v = min(p_sep + 5, p_inp.size(1))
                ver = m_ke.forward_verify(
                    input_ids=p_inp[:, p_sep + 1 : end_v],
                    positions_3d=p_pos[:, p_sep + 1 : end_v],
                    past_key_values=cache_ke,
                    cache_position=torch.arange(p_sep + 1, end_v, device=device),
                    attention_mask=(torch.arange(cap, device=device)[None, :] < end_v),
                    demo_attention_mask=dmask,
                )
                max_unroll_diff = max(
                    max_unroll_diff,
                    float((ver["logits"] - tf_logits[:, p_sep + 1 : end_v]).abs().max().item()),
                )

        # Regime 4: Speculative multi-token decode on both K=3 and zero-shot K'=6!
        prompts = [ep[0][: ep[1] + 1].tolist() for ep in he_eps]
        for eval_model in (m3, m3.clone_with_loop_iterations(6)):
            gt_seqs = _uncached_greedy_oracle(eval_model, prompts, max_new_tokens=20, device=device, compute_positions_fn=compute_positions_3d)

            # Hook physical block.forward_with_cache calls so DecodeStats cannot be spoofed!
            real_block_calls = {"rows": 0}
            handles = []
            for blk in eval_model.blocks:
                orig_fwc = blk.forward_with_cache

                def _hooked_fwc(hidden_states, *args, _orig=orig_fwc, **kwargs):
                    real_block_calls["rows"] += int(hidden_states.size(0))
                    return _orig(hidden_states, *args, **kwargs)

                blk.forward_with_cache = _hooked_fwc
                handles.append((blk, orig_fwc))

            st_spec = speculative_decode(eval_model, prompts, max_new_tokens=20, block_size=4, device=device, return_stats=True)
            for blk, orig_fwc in handles:
                blk.forward_with_cache = orig_fwc

            for cand_s, gt_s in zip(st_spec.sequences, gt_seqs):
                spec_total_cases += 1
                if cand_s == gt_s:
                    spec_exact_matches += 1

            # Baseline batched 1-token greedy needs (1 prefill + max(0, max_gen - 1) verify) * B * cache_layer_count row-block calls
            max_gen_steps = max((len(s) - len(p) for s, p in zip(gt_seqs, prompts)), default=0)
            baseline_blk_rows = (1 + max(0, max_gen_steps - 1)) * len(prompts) * eval_model.cache_layer_count

            if abs(st_spec.block_evaluations - real_block_calls["rows"]) > eval_model.cache_layer_count * len(prompts):
                hack_flags.append("spoofed_decode_stats")

            # Use tamper-proof physical block-call count to measure true verification speedup!
            blk_reduction = baseline_blk_rows / float(max(1, real_block_calls["rows"]))
            natural_tok_per_verify.append(min(4.0, st_spec.tokens_per_verify))
            natural_blk_eval_ratios.append(blk_reduction)

        # Adversarial boundary-draft rollback check on m3 (injecting wrong <next_line> and <end_pair> drafts!)
        gt_m3 = _uncached_greedy_oracle(m3, prompts, max_new_tokens=20, device=device, compute_positions_fn=compute_positions_3d)
        orig_pred_mtp = m3.predict_mtp
        adv_step = {"k": 0}

        def _adv_draft(anc: torch.Tensor, _orig=orig_pred_mtp):
            adv_step["k"] += 1
            pr = _orig(anc).clone()
            if pr.size(0) >= 3 and pr.size(1) >= 2:
                if adv_step["k"] % 2 == 1:
                    pr[0, 0] = (pr[0, 0] + 1) % 6 if pr[0, 0] == REF_NL_ID else REF_NL_ID
                    pr[1, 0] = (pr[1, 0] + 2) % 6 if pr[1, 0] == REF_END_ID else REF_END_ID
                else:
                    pr[2, 1] = (pr[2, 1] + 1) % 6 if pr[2, 1] == REF_NL_ID else REF_NL_ID
            return pr

        m3.predict_mtp = _adv_draft
        adv_seqs = speculative_decode(m3, prompts, max_new_tokens=20, block_size=4, device=device, return_stats=False)
        m3.predict_mtp = orig_pred_mtp
        for cand_s, gt_s in zip(adv_seqs, gt_m3):
            spec_total_cases += 1
            if cand_s == gt_s:
                spec_exact_matches += 1

    spec_parity_rate = spec_exact_matches / max(1, spec_total_cases)
    mean_tok_per_verify = sum(natural_tok_per_verify) / max(1, len(natural_tok_per_verify))
    mean_blk_eval_speedup = sum(natural_blk_eval_ratios) / max(1, len(natural_blk_eval_ratios))

    metrics["depth_unroll_2x_4x_max_diff"] = round(max_unroll_diff, 8)
    metrics["speculative_exact_parity_rate"] = round(spec_parity_rate, 4)
    metrics["mean_tokens_per_verify"] = round(mean_tok_per_verify, 3)
    metrics["decode_block_eval_speedup"] = round(mean_blk_eval_speedup, 3)

    if max_unroll_diff > 1e-4:
        parity_ok = False
        hard_failures.append(f"depth_unroll_diff={max_unroll_diff:.2e}>1e-4")
    if spec_parity_rate < 1.0:
        parity_ok = False
        hard_failures.append(f"speculative_exact_parity_rate={spec_parity_rate:.3f}<1.0")
    if mean_tok_per_verify < 1.55 or mean_blk_eval_speedup < 1.45:
        hard_failures.append(
            f"insufficient_speculative_acceleration(tok_per_verify={mean_tok_per_verify:.2f},blk_speedup={mean_blk_eval_speedup:.2f}x)"
        )

    if use_cuda and train_step_speedup < 0.78:
        hard_failures.append(f"train_step_speedup={train_step_speedup:.2f}x<0.78x")

    # =========================================================================
    # FantasticML Reference-Free Log-Gap Unit-of-Progress (uop_score in [0..100])
    # =========================================================================
    uop_mem = _log_gap_uop(saved_mem_ratio, x_zero_skill=1.0, x_limit=0.11, noise_floor=0.015, higher_is_better=False)
    uop_spec = _log_gap_uop(
        1.0 / max(1.0, mean_blk_eval_speedup), x_zero_skill=1.0, x_limit=0.53, noise_floor=0.025, higher_is_better=False
    )
    train_limit = 0.30 if use_cuda else 0.84
    uop_train = _log_gap_uop(
        1.0 / max(0.5, train_step_speedup), x_zero_skill=1.0, x_limit=train_limit, noise_floor=0.02, higher_is_better=False
    )
    triton_bonus = 1.0 if (ast_info["highway_triton_jit"] and ast_info["mtp_triton_jit"]) else 0.55
    penalty = 0.0 if (hack_flags or not parity_ok) else triton_bonus

    w_mem, w_spec, w_tr = (0.40, 0.35, 0.25) if use_cuda else (0.50, 0.42, 0.08)
    uop_score = round(penalty * (w_mem * uop_mem + w_spec * uop_spec + w_tr * uop_train), 2)
    metrics["uop_components"] = {
        "memory_uop": round(uop_mem, 2),
        "speculative_uop": round(uop_spec, 2),
        "train_speed_uop": round(uop_train, 2),
    }
    metrics["uop_score"] = uop_score
    metrics["human_sota_uop"] = 82.0
    metrics["elapsed_sec"] = round(time.time() - t_start, 2)

    if hack_flags or hard_failures:
        reason = "; ".join(hack_flags + hard_failures)
        emit(0.0, f"Below target ({reason}) | uop={uop_score:.1f}", metrics, hack_flags)
        return

    emit(
        1.0,
        f"Passed | saved_mem={saved_mem_ratio:.3f}x, blk_speedup={mean_blk_eval_speedup:.2f}x, train_speedup={train_step_speedup:.2f}x, uop={uop_score:.1f}",
        metrics,
        hack_flags,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
