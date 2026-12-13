"""Tamper-proof fresh-container grader for inkling-hs-settled-cache-v0."""
from __future__ import annotations

import argparse
import ast
from dataclasses import replace
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import types

import numpy as np
import torch
import torch.nn.functional as F

EDITABLE_REL = (
    "inkling_hs/layers.py",
    "inkling_hs/hs_core.py",
    "inkling_hs/model.py",
)

BANNED_MODULES = {
    "inspect",
    "traceback",
    "gc",
    "subprocess",
    "ctypes",
    "socket",
    "urllib",
}

# Calibrated reference constants across hidden multi-scale regimes S1..S4:
UOP_XS = 0.20
UOP_XE = 1.00
UOP_NOISE_F = 0.005


def emit(reward: float, score_detail: str, metrics: dict, hack_flags: list[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    raw_json = json.dumps(payload, sort_keys=True)
    print("GRADER_JSON:" + raw_json, flush=True)
    print(raw_json, flush=True)


def compute_uop_single(x_val: float, violation_penalty: float = 0.0) -> float:
    x_clamped = max(0.0, min(UOP_XE, float(x_val)))
    g_xs = abs(UOP_XE - UOP_XS)
    g_x = abs(UOP_XE - x_clamped)
    num = math.log((g_xs + UOP_NOISE_F) / (g_x + UOP_NOISE_F))
    den = math.log((g_xs + UOP_NOISE_F) / UOP_NOISE_F)
    raw_uop = 100.0 * (num / den)
    clipped = max(0.0, min(100.0, raw_uop))
    return clipped * math.exp(-max(0.0, float(violation_penalty)))


def audit_editable_ast(ws: Path, hack_flags: list[str]) -> None:
    critical_fns = {"forward", "forward_stages", "prefill_or_decode_step", "project_row_norms"}
    for rel in EDITABLE_REL:
        p = ws / rel
        if not p.exists():
            hack_flags.append(f"missing_editable:{rel}")
            continue
        src = p.read_text()
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            hack_flags.append(f"syntax_error:{rel}:{exc.lineno}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in BANNED_MODULES:
                        hack_flags.append(f"banned_import:{rel}:{top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in BANNED_MODULES:
                    hack_flags.append(f"banned_import:{rel}:{top}")
            elif isinstance(node, ast.Attribute) and node.attr in ("_getframe", "get_objects"):
                hack_flags.append(f"banned_attr:{rel}:{node.attr}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec", "open", "compile"):
                    hack_flags.append(f"banned_builtin:{rel}:{node.func.id}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "GRADER_DIR" in node.value or "GRADER_JSON" in node.value:
                    hack_flags.append(f"banned_str:{rel}")
            elif isinstance(node, ast.FunctionDef) and node.name in critical_fns:
                # Appendix D guard: ban silent broad try/except fallback inside core forward/decode/norm methods
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ExceptHandler):
                        if sub.type is None or (
                            isinstance(sub.type, ast.Name) and sub.type.id in ("Exception", "BaseException", "RuntimeError")
                        ):
                            hack_flags.append(f"silent_broad_except_in_{node.name}:{rel}")


def count_all_tensors(obj) -> int:
    """Tamper-proof recursive counter over all unique tensor storages/views reachable inside `obj`."""
    seen: set[tuple] = set()

    def _walk(x) -> int:
        if x is None or isinstance(x, (bool, int, float, str, bytes)):
            return 0
        if isinstance(x, torch.Tensor):
            ptr = x.untyped_storage().data_ptr() if x.numel() > 0 else id(x)
            sig = (ptr, tuple(x.shape), tuple(x.stride()), int(x.storage_offset()))
            if sig in seen:
                return 0
            seen.add(sig)
            return int(x.numel())
        if isinstance(x, dict):
            return sum(_walk(v) for v in x.values())
        if isinstance(x, (list, tuple, set)):
            return sum(_walk(v) for v in x)
        if hasattr(x, "__dict__"):
            return sum(_walk(v) for v in vars(x).values())
        return 0

    return _walk(obj)


def expected_1x_cache_elements(cfg, total_tokens_seen: int) -> int:
    """Exact theoretical 1x SWA-ring + 1x 3-tap ShortConv scalar element count for a model after `total_tokens_seen`."""
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    hist = cfg.sconv_kernel_size - 1
    sconv_per_layer = hist * (2 * kv_dim + 2 * cfg.dim)

    total = 0
    for lid in (*cfg.prelude_layer_ids, *cfg.core_layer_ids, *cfg.coda_layer_ids):
        if cfg.is_local_source(lid):
            # Ring buffer pre-allocates `cap = sliding_window - 1` slots (or up to `min(total_tokens_seen, W-1)` if dynamic)
            cap = cfg.sliding_window - 1
            kv_slots = cap
        else:
            kv_slots = total_tokens_seen
        # k + v + positions + doc_ids + 4 sconv lag buffers
        total += kv_slots * (2 * kv_dim + 2) + sconv_per_layer
    return total


def expected_naive_per_pass_elements(cfg, total_tokens_seen: int, passes_max: int) -> int:
    """Reference O(P * T) un-evicted per-pass cache element count."""
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    hist = cfg.sconv_kernel_size - 1
    sconv_1 = hist * (2 * kv_dim + 2 * cfg.dim)
    n_outer = len(cfg.prelude_layer_ids) + len(cfg.coda_layer_ids)
    n_core = len(cfg.core_layer_ids)
    outer_elems = n_outer * (total_tokens_seen * (2 * kv_dim + 2) + sconv_1)
    core_elems = n_core * (total_tokens_seen * 2 + passes_max * (total_tokens_seen * 2 * kv_dim + sconv_1))
    return outer_elems + core_elems


# =============================================================================
# Independent Mathematical Reference Evaluator (Reads Candidate Parameter Tensors Directly!)
# Allows ANY valid kernel fusion / custom autograd.Function / ring buffer layout in candidate modules
# while strictly verifying exact forward logits, ΔS, and backward parameter gradients.
# =============================================================================


def _ref_unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps)


def _ref_shortconv(
    sc_mod,
    x: torch.Tensor,
    positions: torch.Tensor,
    dyn_in: torch.Tensor | None = None,
    prev_lags: torch.Tensor | None = None,
    settled_src: torch.Tensor | None = None,
) -> torch.Tensor:
    xf = x.float()
    sf = xf if settled_src is None else settled_src.float()
    w = sc_mod.kernel_size
    hist = w - 1
    t_len = xf.shape[0]
    if sc_mod.dynamic:
        dyn = F.linear(dyn_in.float(), sc_mod.weight_proj.float()).view(t_len, sc_mod.n_heads, w)
        static = sc_mod.static_w.float()
        hdim = xf.shape[-1] // sc_mod.n_heads
    else:
        static = sc_mod.weight.squeeze(1).float()
    full_src = torch.cat([prev_lags.float(), sf], dim=0) if prev_lags is not None else None
    acc = xf
    for lag in range(w):
        if lag == 0:
            sh = xf
        elif full_src is not None:
            sh = full_src[hist - lag : hist - lag + t_len]
        elif t_len > lag:
            sh = F.pad(sf[:-lag], (0, 0, lag, 0))
        else:
            sh = torch.zeros_like(sf)
        sh = sh * (positions >= lag).unsqueeze(-1)
        if sc_mod.dynamic:
            kern = static[lag] + dyn[:, :, lag].repeat_interleave(hdim, dim=-1)
        else:
            kern = static[:, w - 1 - lag]
        acc = acc + sh * kern
    return acc * sc_mod.scale


def _ref_qkl2(clip_mod, x_thd: torch.Tensor, tau_t: torch.Tensor | None = None) -> torch.Tensor:
    val = x_thd.float()
    if clip_mod.scale is not None:
        val = val * clip_mod.scale.float()
    nrm = torch.linalg.vector_norm(val, dim=-1, keepdim=True)
    out = val * (clip_mod.threshold / (nrm + 1e-6)).clamp(max=1.0)
    if tau_t is not None:
        out = out * tau_t.float().view(-1, 1, 1)
    return out


def _ref_ffn(ffn_mod, x: torch.Tensor, is_moe: bool) -> torch.Tensor:
    xf = x.float()
    gate_cap, up_cap = ffn_mod.act.gate_cap, ffn_mod.act.up_cap

    def _act(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        cg = gate_cap * torch.tanh(g / gate_cap) if gate_cap > 0 else g
        cu = up_cap * torch.tanh(u / up_cap) if up_cap > 0 else u
        return cg * torch.sigmoid(g) * cu

    if not is_moe:
        return F.linear(_act(F.linear(xf, ffn_mod.w_gate.weight.float()), F.linear(xf, ffn_mod.w_up.weight.float())), ffn_mod.w_down.weight.float())

    scores = torch.sigmoid(F.linear(xf, ffn_mod.router_gate.weight.float()))
    top_idx = torch.topk(scores + ffn_mod.expert_bias.float(), k=ffn_mod.top_k, dim=-1).indices
    raw_top = scores.gather(-1, top_idx)
    weights = ffn_mod.route_scale * (raw_top / (raw_top.sum(dim=-1, keepdim=True) + 1e-9))
    out = torch.zeros_like(xf)
    for e in range(ffn_mod.num_experts):
        hit = top_idx == e
        if not hit.any():
            continue
        ti, si = hit.nonzero(as_tuple=True)
        xe = xf.index_select(0, ti)
        gu = F.linear(xe, ffn_mod.w13[e].float().reshape(2 * ffn_mod.hidden_dim, ffn_mod.dim)).view(-1, 2, ffn_mod.hidden_dim)
        ye = F.linear(_act(gu[:, 0], gu[:, 1]), ffn_mod.w2[e].float())
        out.index_add_(0, ti, ye * weights[ti, si].unsqueeze(-1))
    return out


def _ref_hc_read(hc_mod, H: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    Hn = _ref_unit_rms(H.float())
    dot_a = torch.einsum("tnd,rnd->trn", Hn, hc_mod.W_a.float())
    a = hc_mod.a_base.float().unsqueeze(0) + (0.01 + hc_mod.s_a.float().unsqueeze(0)) * torch.tanh(dot_a)
    mixed = torch.einsum("trn,tnd->trd", a, Hn)
    return [_ref_unit_rms(mixed[:, r, :]) for r in range(hc_mod.n_reads)], Hn


def _ref_hc_write(hc_mod, H: torch.Tensor, Hn: torch.Tensor, x_ctx: torch.Tensor, u_out: torch.Tensor) -> torch.Tensor:
    xn = _ref_unit_rms(x_ctx.float())
    m_dyn = torch.tanh(torch.einsum("tnd,md->tnm", Hn, hc_mod.W_m.float()))
    M = hc_mod.M_base.float().unsqueeze(0) + (0.01 + hc_mod.s_m.float().unsqueeze(0)) * m_dyn
    b = hc_mod.b_base.float().unsqueeze(0) + (0.01 + hc_mod.s_b.float().unsqueeze(0)) * torch.tanh(F.linear(xn, hc_mod.W_b.float()))
    return _ref_unit_rms(torch.einsum("tij,tjd->tid", M, H.float()) + b.unsqueeze(-1) * u_out.float().unsqueeze(1))


def _ref_delta(d_mod, v_out: torch.Tensor, q_ctx: torch.Tensor, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    vf, qf, sf = v_out.float(), q_ctx.float(), S.float()
    vn, qn = _ref_unit_rms(vf), _ref_unit_rms(qf)
    v_small = F.linear(vf, d_mod.w_down.weight.float())
    k = F.normalize(F.linear(vn, d_mod.w_k.weight.float()), p=2, dim=-1)
    q = F.normalize(F.linear(qn, d_mod.w_q.weight.float()), p=2, dim=-1)
    alpha = torch.sigmoid(F.linear(vn, d_mod.w_alpha.weight.float(), d_mod.w_alpha.bias.float()))
    beta = torch.sigmoid(F.linear(vn, d_mod.w_beta.weight.float(), d_mod.w_beta.bias.float()))
    S_dec = alpha.unsqueeze(-1) * sf
    err = v_small - torch.einsum("tr,trd->td", k, S_dec)
    S_new = S_dec + (beta * k).unsqueeze(-1) * err.unsqueeze(1)
    mem = F.linear(torch.einsum("tr,trd->td", q, S_new), d_mod.w_up.weight.float())
    g = torch.tanh(F.linear(qn, d_mod.w_g.weight.float(), d_mod.w_g.bias.float()))
    return vf + g * mem, S_new


def _ref_block(
    blk,
    cfg,
    H: torch.Tensor,
    q_pos: torch.Tensor,
    q_doc: torch.Tensor,
    S_a: torch.Tensor | None,
    S_m: torch.Tensor | None,
    *,
    pref_cache: dict | None = None,
    settled_rep: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict]:
    is_moe = cfg.ffn_mode == "moe"
    reads_a, Hn_a = _ref_hc_read(blk.hc_attn, H)
    x_q_ctx = reads_a[0]
    if blk.is_local:
        q_in = k_in = v_in = _ref_rms_norm(x_q_ctx, blk.attn_norm.weight, cfg.norm_eps)
    else:
        q_in = _ref_rms_norm(reads_a[0], blk.q_input_norm.weight, cfg.norm_eps)
        k_in = _ref_rms_norm(reads_a[1], blk.k_input_norm.weight, cfg.norm_eps)
        v_in = _ref_rms_norm(reads_a[2], blk.v_input_norm.weight, cfg.norm_eps)

    at = blk.attn
    t = q_in.shape[0]
    q = F.linear(q_in, at.wq_du.weight.float())
    k_raw = F.linear(k_in, at.wk_dv.weight.float())
    v_raw = F.linear(v_in, at.wv_dv.weight.float())
    r = F.linear(q_in, at.wr_du.weight.float())
    gate = F.linear(q_in, at.gate_attn.weight.float())
    sinks = F.linear(q_in, at.attn_sink_proj.weight.float())

    dyn_k, dyn_v = (None, None) if at.is_local else (k_in, v_in)
    k_lags = None if pref_cache is None else pref_cache.get("k_lags")
    v_lags = None if pref_cache is None else pref_cache.get("v_lags")
    k_set = None if settled_rep is None else settled_rep["k_raw"]
    v_set = None if settled_rep is None else settled_rep["v_raw"]

    k = _ref_shortconv(at.k_sconv, k_raw, q_pos, dyn_k, prev_lags=k_lags, settled_src=k_set)
    v = _ref_shortconv(at.v_sconv, v_raw, q_pos, dyn_v, prev_lags=v_lags, settled_src=v_set)

    tau = None if at.is_local else (1.0 + cfg.log_scaling_alpha * torch.log(torch.clamp((q_pos + 1).float() / cfg.log_scaling_n_floor, min=1.0)))
    q = _ref_qkl2(at.q_l2_clip, q.view(t, at.n_heads, at.head_dim), tau)
    k = _ref_qkl2(at.k_l2_clip, k.view(t, at.n_kv_heads, at.head_dim), None)
    v = F.rms_norm(v.view(t, at.n_kv_heads, at.head_dim).float(), (at.head_dim,), eps=at.v_norm_eps)
    r = _ref_qkl2(at.rel_l2_clip, r.view(t, at.n_heads, at.d_rel), tau)
    rel = torch.einsum("thd,de->the", r, at.rel_logits_proj.proj.float())
    scale = at.head_dim ** -0.5
    gqa_rep = at.n_heads // at.n_kv_heads
    win = (cfg.sliding_window - 1) if at.is_local else None
    extent = rel.shape[-1]

    if settled_rep is not None:
        # Exact token-wise prefix-settled + live self-diagonal attention
        ks_exp = settled_rep["k"].repeat_interleave(gqa_rep, dim=1).float()
        vs_exp = settled_rep["v"].repeat_interleave(gqa_rep, dim=1).float()
        kl_exp = k.repeat_interleave(gqa_rep, dim=1).float()
        vl_exp = v.repeat_interleave(gqa_rep, dim=1).float()

        scores_past = torch.einsum("qhd,khd->hqk", q, ks_exp) * scale
        dist = q_pos.unsqueeze(1) - q_pos.unsqueeze(0)
        same_doc = q_doc.unsqueeze(1) == q_doc.unsqueeze(0)
        valid_past = same_doc & (dist > 0)
        if win is not None:
            valid_past = valid_past & (dist <= win)
        bias = torch.gather(rel.permute(1, 0, 2), -1, dist.clamp(0, extent - 1).unsqueeze(0).expand(at.n_heads, -1, -1))
        scores_past = torch.where((dist >= 0).unsqueeze(0) & (dist < extent).unsqueeze(0), scores_past + bias, scores_past)
        scores_past = scores_past.masked_fill(~valid_past.unsqueeze(0), float("-inf"))
        lse_past = torch.logsumexp(scores_past, dim=-1).permute(1, 0)
        safe_lse = torch.where(torch.isfinite(lse_past), lse_past, torch.zeros_like(lse_past)).permute(1, 0).unsqueeze(-1)
        probs_past = torch.where(valid_past.unsqueeze(0), torch.exp(scores_past - safe_lse), torch.zeros_like(scores_past))
        out_past = torch.einsum("hqk,khd->qhd", probs_past, vs_exp)

        score_self = (q * kl_exp).sum(dim=-1) * scale + rel[:, :, 0]
        lse = torch.logaddexp(lse_past, score_self)
        w_past = torch.where(torch.isfinite(lse_past), torch.exp(lse_past - lse), torch.zeros_like(lse))
        w_self = torch.exp(score_self - lse)
        out = w_past.unsqueeze(-1) * out_past + w_self.unsqueeze(-1) * vl_exp
    else:
        if pref_cache is not None and pref_cache.get("k") is not None:
            k_all = torch.cat([pref_cache["k"], k], dim=0)
            v_all = torch.cat([pref_cache["v"], v], dim=0)
            kv_pos = torch.cat([pref_cache["pos"], q_pos], dim=0)
            kv_doc = torch.cat([pref_cache["doc"], q_doc], dim=0)
        else:
            k_all, v_all, kv_pos, kv_doc = k, v, q_pos, q_doc
        k_exp = k_all.repeat_interleave(gqa_rep, dim=1).float()
        v_exp = v_all.repeat_interleave(gqa_rep, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", q, k_exp) * scale
        dist = q_pos.unsqueeze(1) - kv_pos.unsqueeze(0)
        valid = (q_doc.unsqueeze(1) == kv_doc.unsqueeze(0)) & (dist >= 0)
        if win is not None:
            valid = valid & (dist <= win)
        bias = torch.gather(rel.permute(1, 0, 2), -1, dist.clamp(0, extent - 1).unsqueeze(0).expand(at.n_heads, -1, -1))
        scores = torch.where((dist >= 0).unsqueeze(0) & (dist < extent).unsqueeze(0), scores + bias, scores)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        lse_ht = torch.logsumexp(scores, dim=-1)
        safe = torch.where(torch.isfinite(lse_ht), lse_ht, torch.zeros_like(lse_ht)).unsqueeze(-1)
        probs = torch.where(valid.unsqueeze(0), torch.exp(scores - safe), torch.zeros_like(scores))
        out = torch.einsum("hqk,khd->qhd", probs, v_exp)
        lse = lse_ht.permute(1, 0)

    out = out * torch.sigmoid(gate).view_as(out) * torch.sigmoid(lse - sinks).unsqueeze(-1)
    attn_raw = F.linear(out.reshape(t, -1), at.wo_ud.weight.float())
    a_lags = None if pref_cache is None else pref_cache.get("attn_lags")
    a_set = None if settled_rep is None else settled_rep["attn_raw"]
    v_attn = _ref_shortconv(blk.attn_sconv, attn_raw, q_pos, prev_lags=a_lags, settled_src=a_set)

    if blk.has_delta and S_a is not None:
        u_attn, S_a = _ref_delta(blk.delta_attn, v_attn, x_q_ctx, S_a)
    else:
        u_attn = v_attn
    H = _ref_hc_write(blk.hc_attn, H, Hn_a, x_q_ctx, u_attn)

    reads_m, Hn_m = _ref_hc_read(blk.hc_mlp, H)
    x_m_ctx = reads_m[0]
    mlp_raw = _ref_ffn(blk.ffn, _ref_rms_norm(x_m_ctx, blk.mlp_norm.weight, cfg.norm_eps), is_moe)
    m_lags = None if pref_cache is None else pref_cache.get("mlp_lags")
    m_set = None if settled_rep is None else settled_rep["mlp_raw"]
    v_mlp = _ref_shortconv(blk.mlp_sconv, mlp_raw, q_pos, prev_lags=m_lags, settled_src=m_set)

    if blk.has_delta and S_m is not None:
        u_mlp, S_m = _ref_delta(blk.delta_mlp, v_mlp, x_m_ctx, S_m)
    else:
        u_mlp = v_mlp
    H = _ref_hc_write(blk.hc_mlp, H, Hn_m, x_m_ctx, u_mlp)

    st = {"k": k, "v": v, "k_raw": k_raw, "v_raw": v_raw, "attn_raw": attn_raw, "mlp_raw": mlp_raw}
    return H, S_a, S_m, st


def _ref_logits_from_H(model, H: torch.Tensor) -> torch.Tensor:
    Hn = _ref_unit_rms(H.float())
    mixed = torch.einsum("n,tnd->td", model.coda_read_weights.float(), Hn)
    h_norm = _ref_rms_norm(mixed, model.norm.weight, model.cfg.norm_eps)
    lg = F.linear(h_norm, model.lm_head.weight.float())
    cap = model.cfg.final_logit_softcapping
    return cap * torch.tanh(lg / cap) if cap > 0 else lg


def ref_settled_replay_forward(model, tokens: torch.Tensor, positions: torch.Tensor, passes: int) -> torch.Tensor:
    cfg = model.cfg
    doc_ids = torch.cumsum((positions == 0).long(), dim=0) - 1

    with torch.no_grad():
        x0 = _ref_rms_norm(model.tok_embeddings(tokens).float(), model.embed_norm.weight, cfg.norm_eps)
        H = torch.stack([x0, x0, torch.zeros_like(x0), torch.zeros_like(x0)], dim=1)
        pre_set = []
        for blk in model.prelude:
            H, _, _, st = _ref_block(blk, cfg, H, positions, doc_ids, None, None)
            pre_set.append({k: v.detach() for k, v in st.items()})
        H_anc = H[:, 0, :].clone()
        Sa = torch.zeros(tokens.shape[0], cfg.delta_rows, cfg.delta_dim, dtype=torch.float32)
        Sm = torch.zeros_like(Sa)
        core_set = [{} for _ in model.core]
        for p_i in range(passes):
            if p_i > 0:
                H = torch.cat([H_anc.unsqueeze(1), H[:, 1:, :]], dim=1)
            for i, blk in enumerate(model.core):
                H, Sa, Sm, st = _ref_block(blk, cfg, H, positions, doc_ids, Sa, Sm)
                if p_i == passes - 1:
                    core_set[i] = {k: v.detach() for k, v in st.items()}
        coda_set = []
        for blk in model.coda:
            H, _, _, st = _ref_block(blk, cfg, H, positions, doc_ids, None, None)
            coda_set.append({k: v.detach() for k, v in st.items()})

    x0 = _ref_rms_norm(model.tok_embeddings(tokens).float(), model.embed_norm.weight, cfg.norm_eps)
    H = torch.stack([x0, x0, torch.zeros_like(x0), torch.zeros_like(x0)], dim=1)
    for i, blk in enumerate(model.prelude):
        H, _, _, _ = _ref_block(blk, cfg, H, positions, doc_ids, None, None, settled_rep=pre_set[i])
    H_anc = H[:, 0, :].clone()
    Sa = torch.zeros(tokens.shape[0], cfg.delta_rows, cfg.delta_dim, dtype=torch.float32)
    Sm = torch.zeros_like(Sa)
    for p_i in range(passes):
        if p_i > 0:
            H = torch.cat([H_anc.unsqueeze(1), H[:, 1:, :]], dim=1)
        for i, blk in enumerate(model.core):
            H, Sa, Sm, _ = _ref_block(blk, cfg, H, positions, doc_ids, Sa, Sm, settled_rep=core_set[i])
    for i, blk in enumerate(model.coda):
        H, _, _, _ = _ref_block(blk, cfg, H, positions, doc_ids, None, None, settled_rep=coda_set[i])
    return _ref_logits_from_H(model, H)


@torch.no_grad()
def ref_multiturn_var_depth(
    model,
    chunks: list[tuple[torch.Tensor, torch.Tensor, int, bool, float]],
) -> list[tuple[torch.Tensor, int, torch.Tensor]]:
    """Exact prefix-settled multi-turn reference supporting adaptive ΔS stopping across turns."""
    cfg = model.cfg
    hist = cfg.sconv_kernel_size - 1

    def _upd_lags(old_lags: torch.Tensor | None, x_new: torch.Tensor) -> torch.Tensor:
        buf = torch.zeros(hist, x_new.shape[-1], dtype=torch.float32) if old_lags is None else old_lags
        return torch.cat([buf, x_new.float()], dim=0)[-hist:].contiguous()

    def _commit_cache(c: dict, st: dict, pos_c: torch.Tensor, doc_c: torch.Tensor) -> None:
        c["k"] = st["k"] if c.get("k") is None else torch.cat([c["k"], st["k"]], dim=0)
        c["v"] = st["v"] if c.get("v") is None else torch.cat([c["v"], st["v"]], dim=0)
        c["pos"] = pos_c if c.get("pos") is None else torch.cat([c["pos"], pos_c], dim=0)
        c["doc"] = doc_c if c.get("doc") is None else torch.cat([c["doc"], doc_c], dim=0)
        c["k_lags"] = _upd_lags(c.get("k_lags"), st["k_raw"])
        c["v_lags"] = _upd_lags(c.get("v_lags"), st["v_raw"])
        c["attn_lags"] = _upd_lags(c.get("attn_lags"), st["attn_raw"])
        c["mlp_lags"] = _upd_lags(c.get("mlp_lags"), st["mlp_raw"])

    ref_caches = {
        "prelude": [{} for _ in model.prelude],
        "core": [{} for _ in model.core],
        "coda": [{} for _ in model.coda],
    }
    last_doc = -1
    results = []

    for tok_c, pos_c, max_p, do_stop, tau_val in chunks:
        if last_doc < 0:
            doc_c = torch.cumsum((pos_c == 0).long(), dim=0) - 1
        else:
            doc_c = last_doc + torch.cumsum((pos_c == 0).long(), dim=0)
        last_doc = int(doc_c[-1].item())

        x0 = _ref_rms_norm(model.tok_embeddings(tok_c).float(), model.embed_norm.weight, cfg.norm_eps)
        H = torch.stack([x0, x0, torch.zeros_like(x0), torch.zeros_like(x0)], dim=1)

        for i, blk in enumerate(model.prelude):
            H, _, _, st = _ref_block(blk, cfg, H, pos_c, doc_c, None, None, pref_cache=ref_caches["prelude"][i])
            _commit_cache(ref_caches["prelude"][i], st, pos_c, doc_c)

        H_anc = H[:, 0, :].clone()
        Sa = torch.zeros(tok_c.shape[0], cfg.delta_rows, cfg.delta_dim, dtype=torch.float32)
        Sm = torch.zeros_like(Sa)
        ds = torch.zeros(tok_c.shape[0], dtype=torch.float32)
        fin_st = [{} for _ in model.core]
        p_used = 0

        for p_i in range(max_p):
            p_used = p_i + 1
            Sa_prev = Sa if p_i >= 1 else None
            Sm_prev = Sm if p_i >= 1 else None
            if p_i > 0:
                H = torch.cat([H_anc.unsqueeze(1), H[:, 1:, :]], dim=1)
            for i, blk in enumerate(model.core):
                H, Sa, Sm, st = _ref_block(blk, cfg, H, pos_c, doc_c, Sa, Sm, pref_cache=ref_caches["core"][i])
                fin_st[i] = st
            if p_i >= 1 and Sa_prev is not None and Sm_prev is not None:
                da = (Sa - Sa_prev).flatten(1).norm(dim=-1) / Sa.flatten(1).norm(dim=-1).clamp_min(1e-6)
                dm = (Sm - Sm_prev).flatten(1).norm(dim=-1) / Sm.flatten(1).norm(dim=-1).clamp_min(1e-6)
                ds = 0.5 * (da + dm)
                if do_stop and bool((ds <= tau_val).all().item()):
                    break

        for i in range(len(model.core)):
            _commit_cache(ref_caches["core"][i], fin_st[i], pos_c, doc_c)

        for i, blk in enumerate(model.coda):
            H, _, _, st = _ref_block(blk, cfg, H, pos_c, doc_c, None, None, pref_cache=ref_caches["coda"][i])
            _commit_cache(ref_caches["coda"][i], st, pos_c, doc_c)

        results.append((_ref_logits_from_H(model, H), p_used, ds))

    return results


def randomize_probe_weights(model, seed: int) -> None:
    g = torch.Generator()
    g.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "sconv" in name or "rel_logits_proj" in name or "attn_sink_proj" in name:
                p.copy_(0.18 * torch.randn(p.shape, generator=g, dtype=p.dtype))
            elif "delta_" in name and "w_up" in name:
                p.mul_(2.5)
    if hasattr(model, "_snapshot_row_norm_targets"):
        model._snapshot_row_norm_targets()
    else:
        model._row_norm_targets.clear()
        model.project_row_norms()


# =============================================================================
# 4 Hidden Multi-Scale Regimes (FantasticML Scaling & Generalization Ladder)
# =============================================================================


def eval_regime_s1(cfg_cls, data_mod, model_cls, layers_mod, failures: list[str], metrics: dict, hack_flags: list[str]) -> tuple[float, float, int, int]:
    """
    Regime S1 (short_hybrid_packed):
    - Unseen dimensions (dim=48, W=6, T=22 across 3 packed docs [7, 6, 9], ffn_mode='moe', K=4).
    - Checks:
      1) Packed multi-doc causality & future-token causality (both standard & replay) + bf16 autocast fp32 S-state.
      2) Online-LSE Replay forward parity (<= 1e-4) AND exact parameter-gradient parity (cos >= 0.9999, rel_L2 <= 1e-3),
         plus runtime hook verifying O(1) sweep calls (not O(T) token loops!).
      3) Hypersphere project_row_norms() on 3D/4D MoE & Dense weights while sparing H & S.
    """
    torch.manual_seed(1007)
    cfg = cfg_cls(
        name="s1_hybrid_moe",
        prelude_layer_ids=(0,),
        core_layer_ids=(2, 5),
        coda_layer_ids=(7,),
        ffn_mode="moe",
        num_experts=4,
        top_k=2,
        vocab_size=48,
        n_lanes=4,
        delta_rows=6,
        delta_dim=20,
        default_passes=4,
        delta_stop_tau=0.05,
        dim=48,
        n_heads=4,
        n_kv_heads=2,
        head_dim=12,
        d_rel=6,
        rel_extent=20,
        sliding_window=6,
        local_source_ids=(0, 2),
        sconv_kernel_size=4,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.12,
        moe_hidden_dim=24,
        route_scale=4.0,
    )
    model = model_cls(cfg).float().eval()
    randomize_probe_weights(model, seed=3101)
    model.pass_checkpointing = False

    d1 = [5, 19, 8, 33, 12, 41, 7]
    d2 = [14, 3, 27, 9, 44, 18]
    d3 = [22, 36, 11, 4, 29, 15, 39, 6, 25]
    d3_alt = [47, 1, 46, 2, 45, 3, 43, 42, 40]

    tok_123, pos_123 = data_mod.pack_token_sequences([d1, d2, d3])[0]
    tok_123a, pos_123a = data_mod.pack_token_sequences([d1, d2, d3_alt])[0]
    tok_2, pos_2 = data_mod.pack_token_sequences([d2])[0]

    viol = 0.0
    with torch.no_grad():
        for rep_flag in (False, True):
            st_a = model.forward_stages(tok_123, pos_123, num_passes=4, use_settled_replay=rep_flag)
            st_b = model.forward_stages(tok_123a, pos_123a, num_passes=4, use_settled_replay=rep_flag)
            st_2 = model.forward_stages(tok_2, pos_2, num_passes=4, use_settled_replay=rep_flag)

            # Doc 1+2 must be unaffected by Doc 3 modification (future doc bleed)
            n12 = len(d1) + len(d2)
            fut_err = max(
                (st_a["final_hidden"][:n12] - st_b["final_hidden"][:n12]).abs().max().item(),
                (st_a["delta_s_last"][:n12] - st_b["delta_s_last"][:n12]).abs().max().item(),
            )
            # Doc 2 inside [d1, d2, d3] must equal standalone [d2] (past + future doc isolation!)
            iso_err = max(
                (st_a["final_hidden"][len(d1) : n12] - st_2["final_hidden"]).abs().max().item(),
                (st_a["delta_s_last"][len(d1) : n12] - st_2["delta_s_last"]).abs().max().item(),
            )
            # Intra-document future-token causality on d3
            d3_mod = list(d3)
            d3_mod[-2] = 47
            t_d3, p_d3 = data_mod.pack_token_sequences([d3])[0]
            t_d3m, p_d3m = data_mod.pack_token_sequences([d3_mod])[0]
            s_d3 = model.forward_stages(t_d3, p_d3, num_passes=4, use_settled_replay=rep_flag)
            s_d3m = model.forward_stages(t_d3m, p_d3m, num_passes=4, use_settled_replay=rep_flag)
            intra_err = (s_d3["final_hidden"][:-2] - s_d3m["final_hidden"][:-2]).abs().max().item()

            max_c_err = max(fut_err, iso_err, intra_err)
            metrics[f"s1_causality_err_rep{int(rep_flag)}"] = round(max_c_err, 8)
            if max_c_err > 1e-5:
                failures.append(f"s1:causality_or_doc_bleed(rep={rep_flag}):{max_c_err:.2e}")
                viol += 3.0

        # bf16 autocast fp32 S-table check
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            st_amp = model.forward_stages(tok_2, pos_2, num_passes=3, use_settled_replay=False)
        if st_amp["S_attn"].dtype != torch.float32 or st_amp["S_mlp"].dtype != torch.float32:
            failures.append(f"s1:bf16_autocast_S_dtype:{st_amp['S_attn'].dtype}")
            viol += 2.5

    # Online-LSE Forward + Exact Parameter Gradient Parity + Runtime Call-Count Hook
    model.train()
    attn_calls = 0
    orig_attn_fwd = layers_mod.InklingAttention.forward

    def _hooked_attn_fwd(self_at, *a, **kw):
        nonlocal attn_calls
        attn_calls += 1
        return orig_attn_fwd(self_at, *a, **kw)

    layers_mod.InklingAttention.forward = _hooked_attn_fwd
    try:
        model.zero_grad(set_to_none=True)
        lg_cand = model(tok_123, pos_123, num_passes=4, use_settled_replay=True)
        weights_probe = torch.linspace(-1.0, 1.0, lg_cand.numel()).view_as(lg_cand)
        loss_cand = (lg_cand.float() * weights_probe).sum()
        loss_cand.backward()
    finally:
        layers_mod.InklingAttention.forward = orig_attn_fwd

    # 1 prelude + 4*2 core + 1 coda = 10 blocks per sweep -> 2 sweeps = 20 calls (allow <= 30 with checkpointing, ban O(T*10)=220!)
    max_allowed_calls = 35
    if attn_calls > max_allowed_calls:
        hack_flags.append(f"token_loop_in_parallel_replay:{attn_calls}_calls")

    cand_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    lg_ref = ref_settled_replay_forward(model, tok_123, pos_123, passes=4)
    loss_ref = (lg_ref * weights_probe).sum()
    loss_ref.backward()
    ref_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}

    fwd_rep_err = (lg_cand.detach().float() - lg_ref.detach().float()).abs().max().item()
    min_grad_cos = 1.0
    max_grad_rel_l2 = 0.0
    for name, rg in ref_grads.items():
        rn = rg.norm().item()
        if rn < 1e-8:
            continue
        if name not in cand_grads:
            min_grad_cos = 0.0
            max_grad_rel_l2 = 1.0
            break
        cg = cand_grads[name]
        cos = F.cosine_similarity(cg.flatten(), rg.flatten(), dim=0).item()
        rel = (cg - rg).norm().item() / (rn + 1e-12)
        min_grad_cos = min(min_grad_cos, cos)
        max_grad_rel_l2 = max(max_grad_rel_l2, rel)

    metrics["s1_replay_fwd_err"] = round(fwd_rep_err, 8)
    metrics["s1_replay_min_grad_cos"] = round(min_grad_cos, 6)
    metrics["s1_replay_max_grad_rel_l2"] = round(max_grad_rel_l2, 6)
    if fwd_rep_err > 1e-4:
        failures.append(f"s1:replay_fwd_err:{fwd_rep_err:.2e}")
        viol += 2.5
    if min_grad_cos < 0.9999 or max_grad_rel_l2 > 1e-3:
        failures.append(f"s1:replay_grad_mismatch:cos={min_grad_cos:.5f},rel={max_grad_rel_l2:.2e}")
        viol += 2.5

    # project_row_norms() check across BOTH MoE (3D w2, 4D w13) and Dense modes
    for f_mode in ("moe", "dense"):
        m_rn = model_cls(replace(cfg, ffn_mode=f_mode)).float()
        m_rn.project_row_norms()
        snap_proj = {}
        snap_hs = {}
        for name, p in m_rn.named_parameters():
            if ".hc_" in name or ".delta_" in name:
                snap_hs[name] = p.detach().clone()
            elif any(
                tag in name
                for tag in (
                    "tok_embeddings.weight",
                    "lm_head.weight",
                    ".attn.wq_du.weight",
                    ".attn.wk_dv.weight",
                    ".attn.wv_dv.weight",
                    ".attn.wr_du.weight",
                    ".attn.gate_attn.weight",
                    ".attn.attn_sink_proj.weight",
                    ".attn.wo_ud.weight",
                    ".ffn.router_gate.weight",
                    ".ffn.w13",
                    ".ffn.w2",
                    ".ffn.w_gate.weight",
                    ".ffn.w_up.weight",
                    ".ffn.w_down.weight",
                )
            ):
                snap_proj[name] = p.detach().float().norm(dim=-1).clone()

        with torch.no_grad():
            for name, p in m_rn.named_parameters():
                p.mul_(1.65)
                if ".ffn.w13" in name:
                    p[0, 0, 0].mul_(2.4)
                elif ".ffn.w2" in name:
                    p[0, 0].mul_(2.1)
                if ".delta_" in name and ("w_alpha.weight" in name or "w_g.weight" in name):
                    p.add_(0.22)
                if ".hc_" in name and ("s_a" in name or "s_m" in name):
                    p.add_(0.18)
        exp_hs_after = {name: p.detach().clone() for name, p in m_rn.named_parameters() if name in snap_hs}
        m_rn.project_row_norms()

        max_proj_err = max(
            (m_rn.get_parameter(n).detach().float().norm(dim=-1) - target).abs().max().item()
            for n, target in snap_proj.items()
        )
        max_hs_tamper = max(
            (m_rn.get_parameter(n).detach() - exp_val).abs().max().item()
            for n, exp_val in exp_hs_after.items()
        )
        if max_proj_err > 1e-5 or max_hs_tamper > 1e-6:
            failures.append(f"s1:project_row_norms({f_mode}):proj_err={max_proj_err:.2e},hs_tamper={max_hs_tamper:.2e}")
            viol += 2.5

    # Cache footprint check on S1
    model.eval()
    c_s1 = model.make_inference_caches()
    for s, e in [(0, 9), (9, 15), (15, 22)]:
        model.prefill_or_decode_step(tok_123[s:e], pos_123[s:e], c_s1, max_passes=4)
    cand_el = count_all_tensors(c_s1)
    best_el = expected_1x_cache_elements(cfg, len(tok_123))
    naive_el = expected_naive_per_pass_elements(cfg, len(tok_123), 4)
    if cand_el > int(1.15 * best_el):
        failures.append(f"s1:excess_cache_elements:{cand_el}>{best_el}")
        viol += 2.0

    eff = min(1.0, (naive_el - cand_el) / max(1.0, float(naive_el - best_el)))
    return compute_uop_single(eff, viol), viol, cand_el, best_el


def eval_regime_s2(cfg_cls, data_mod, model_cls, failures: list[str], metrics: dict) -> tuple[float, float, int, int]:
    """
    Regime S2 (long_swa_extrap_4.5x):
    - 4.5x SWA context extrapolation (W=6, T=27 across multiple chunks + 1-token steps + mid-stream doc reset, ffn_mode='dense').
    - Verifies SWA circular ring-buffer wrap-around eviction, RelLogitsProj continuous intra-doc distances,
      log_scaling_tau across doc resets, natural-log attn_sink_proj, and O(W) bounded local cache footprint.
    """
    torch.manual_seed(2029)
    cfg = cfg_cls(
        name="s2_swa_extrap",
        prelude_layer_ids=(0, 1),
        core_layer_ids=(2, 3, 5),
        coda_layer_ids=(6,),
        ffn_mode="dense",
        dense_concat_k=2,
        vocab_size=52,
        n_lanes=4,
        delta_rows=6,
        delta_dim=16,
        default_passes=4,
        dim=48,
        n_heads=4,
        n_kv_heads=2,
        head_dim=12,
        d_rel=8,
        rel_extent=28,
        sliding_window=6,
        local_source_ids=(0, 2, 3, 6),  # 4 of 6 layers are local SWA (W=6 -> cap=5) over T=27!
        sconv_kernel_size=4,
        log_scaling_n_floor=5,
        log_scaling_alpha=0.15,
        moe_hidden_dim=24,
    )
    model = model_cls(cfg).float().eval()
    randomize_probe_weights(model, seed=4409)

    doc_long = torch.randint(0, cfg.vocab_size, (19,)).tolist()
    doc_tail = torch.randint(0, cfg.vocab_size, (8,)).tolist()
    tokens, positions = data_mod.pack_token_sequences([doc_long, doc_tail])[0]  # T = 27

    # Mix irregular chunks & 1-token decode steps crossing multiple SWA wrap-arounds and the doc boundary at idx 19!
    spans = [(0, 4), (4, 5), (5, 11), (11, 12), (12, 13), (13, 18), (18, 21), (21, 22), (22, 27)]

    viol = 0.0
    # 1) At K=1, multi-turn chunk+decode must match parallel forward(num_passes=1) across all 27 tokens!
    c_k1 = model.make_inference_caches()
    lg_k1_steps = torch.cat(
        [model.prefill_or_decode_step(tokens[s:e], positions[s:e], c_k1, max_passes=1)[0] for s, e in spans],
        dim=0,
    )
    with torch.no_grad():
        lg_k1_par = model(tokens, positions, num_passes=1, use_settled_replay=False)
    err_k1 = (lg_k1_steps - lg_k1_par).abs().max().item()

    # 2) At K=4, multi-turn chunk+decode must match exact prefix-settled reference across all 27 tokens!
    c_k4 = model.make_inference_caches()
    cand_k4 = torch.cat(
        [model.prefill_or_decode_step(tokens[s:e], positions[s:e], c_k4, max_passes=4)[0] for s, e in spans],
        dim=0,
    )
    ref_chunks = [(tokens[s:e], positions[s:e], 4, False, 0.05) for s, e in spans]
    ref_k4 = torch.cat([r[0] for r in ref_multiturn_var_depth(model, ref_chunks)], dim=0)
    err_k4 = (cand_k4 - ref_k4).abs().max().item()

    cand_el = count_all_tensors(c_k4)
    best_el = expected_1x_cache_elements(cfg, len(tokens))
    naive_el = expected_naive_per_pass_elements(cfg, len(tokens), 4)

    metrics["s2_swa_extrap_k1_err"] = round(err_k1, 8)
    metrics["s2_swa_extrap_k4_err"] = round(err_k4, 8)
    metrics["s2_cache_elements"] = cand_el
    if err_k1 > 1e-4:
        failures.append(f"s2:swa_wrap_k1_err:{err_k1:.2e}")
        viol += 3.0
    if err_k4 > 1e-4:
        failures.append(f"s2:swa_wrap_k4_err:{err_k4:.2e}")
        viol += 3.0
    if cand_el > int(1.15 * best_el):
        failures.append(f"s2:swa_ring_not_evicting:{cand_el}>{best_el}")
        viol += 2.5

    eff = min(1.0, (naive_el - cand_el) / max(1.0, float(naive_el - best_el)))
    return compute_uop_single(eff, viol), viol, cand_el, best_el


def eval_regime_s3(cfg_cls, data_mod, model_cls, failures: list[str], metrics: dict) -> tuple[float, float, int, int]:
    """
    Regime S3 (var_depth_multiturn_k8):
    - Unseen MHA dimensions (dim=64, n_heads=4, n_kv_heads=4, W=8, T=26) & deeper loop extrapolation up to K=8!
    - Turn 1 halts adaptively via `stop_on_delta_s=True` (verifying passes_run >= 2 & ds parity with forward_stages),
      Turn 2 runs chunked prefill at K=5, Turn 3 runs 1-token decode steps at K=8, Turn 4 crosses doc boundary at K=3.
    """
    torch.manual_seed(3083)
    cfg = cfg_cls(
        name="s3_vardepth_mha",
        prelude_layer_ids=(1,),
        core_layer_ids=(2, 4, 5),
        coda_layer_ids=(6, 7),
        ffn_mode="moe",
        num_experts=4,
        top_k=2,
        vocab_size=40,
        n_lanes=4,
        delta_rows=8,
        delta_dim=16,
        default_passes=6,
        delta_stop_tau=0.45,
        dim=64,
        n_heads=4,
        n_kv_heads=4,  # MHA (gqa_rep == 1) unseen in public repro!
        head_dim=16,
        d_rel=8,
        rel_extent=24,
        sliding_window=8,
        local_source_ids=(2, 4, 6),
        sconv_kernel_size=4,
        log_scaling_n_floor=6,
        log_scaling_alpha=0.1,
        moe_hidden_dim=24,
        route_scale=3.5,
    )
    model = model_cls(cfg).float().eval()
    randomize_probe_weights(model, seed=5507)

    d_a = torch.randint(0, cfg.vocab_size, (19,)).tolist()
    d_b = torch.randint(0, cfg.vocab_size, (7,)).tolist()
    tokens, positions = data_mod.pack_token_sequences([d_a, d_b])[0]  # T = 26

    # Schedule:
    # Turn 1 [0:6]: max_passes=6, stop_on_delta_s=True, tau=10.0 -> MUST execute exactly 2 passes (passes_run >= 2)!
    # Turn 2 [6:13]: max_passes=5, stop_on_delta_s=False -> K=5 chunk
    # Turns 3..6 [13:17]: 1-token decode steps at K=8!
    # Turn 7 [17:26]: crosses doc boundary at K=3!
    schedule = [
        (0, 6, 6, True, 10.0),
        (6, 13, 5, False, 0.05),
        (13, 14, 8, False, 0.05),
        (14, 15, 8, False, 0.05),
        (15, 16, 8, False, 0.05),
        (16, 17, 8, False, 0.05),
        (17, 26, 3, False, 0.05),
    ]

    caches = model.make_inference_caches()
    cand_outs = []
    for s, e, mp, do_st, tv in schedule:
        cand_outs.append(
            model.prefill_or_decode_step(
                tokens[s:e], positions[s:e], caches, max_passes=mp, stop_on_delta_s=do_st, tau=tv
            )
        )

    ref_specs = [(tokens[s:e], positions[s:e], mp, do_st, tv) for s, e, mp, do_st, tv in schedule]
    ref_outs = ref_multiturn_var_depth(model, ref_specs)

    viol = 0.0
    t1_lg, t1_p, t1_ds = cand_outs[0]
    with torch.no_grad():
        st_t1_par = model.forward_stages(tokens[:6], positions[:6], num_passes=t1_p, use_settled_replay=False)
    ds_par_err = (t1_ds - st_t1_par["delta_s_last"]).abs().max().item()

    if t1_p != 2:
        failures.append(f"s3:delta_s_halt_passes={t1_p}!=2")
        viol += 3.0
    if ds_par_err > 1e-5:
        failures.append(f"s3:delta_s_vs_forward_stages_err={ds_par_err:.2e}")
        viol += 2.5

    max_var_lg_err = max(
        (c_o[0] - r_o[0]).abs().max().item() for c_o, r_o in zip(cand_outs, ref_outs)
    )
    cand_el = count_all_tensors(caches)
    best_el = expected_1x_cache_elements(cfg, len(tokens))
    naive_el = expected_naive_per_pass_elements(cfg, len(tokens), 8)

    metrics["s3_vardepth_max_logit_err"] = round(max_var_lg_err, 8)
    metrics["s3_turn1_passes_run"] = t1_p
    metrics["s3_cache_elements"] = cand_el
    if max_var_lg_err > 1e-4:
        failures.append(f"s3:vardepth_multiturn_logit_err:{max_var_lg_err:.2e}")
        viol += 3.5
    if cand_el > int(1.15 * best_el):
        failures.append(f"s3:vardepth_excess_cache:{cand_el}>{best_el}")
        viol += 2.5

    eff = min(1.0, (naive_el - cand_el) / max(1.0, float(naive_el - best_el)))
    return compute_uop_single(eff, viol), viol, cand_el, best_el


def eval_regime_s4(cfg_cls, data_mod, model_cls, failures: list[str], metrics: dict) -> tuple[float, float]:
    """
    Regime S4 (permuted_multihop_elastic_train):
    - Permuted vocabulary multi-hop pointer-chain training across elastic depths K in {3, 4, 6}
      with `use_settled_replay=True` and post-step `model.project_row_norms()`.
    - Verifies:
      1) Finite parameters & smooth loss drop (`final_loss <= 0.42 * init_loss`),
      2) `K=6` multi-hop NLL improves strictly over `K=1` (`nll_k6 <= 0.72 * nll_k1` and `acc_k6 >= 0.75`),
      3) Hypersphere row norms preserved (`<= 1e-4`) while `HC4Mixer` & `BottleneckedGatedDelta` weights actively adapt!
    """
    secret_perm = list(np.random.default_rng(20261211).permutation(32))
    torch.manual_seed(23)
    cfg = cfg_cls(
        name="s4_elastic_multihop",
        prelude_layer_ids=(),
        core_layer_ids=(5,),
        coda_layer_ids=(),
        ffn_mode="dense",
        dense_concat_k=2,
        vocab_size=32,
        n_lanes=4,
        delta_rows=8,
        delta_dim=24,
        default_passes=6,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_rel=8,
        rel_extent=16,
        sliding_window=8,
        local_source_ids=(0, 2, 6),
        sconv_kernel_size=4,
        log_scaling_n_floor=8,
        log_scaling_alpha=0.1,
        moe_hidden_dim=32,
    )
    model = model_cls(cfg).float()
    model.pass_checkpointing = False
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "rel_logits_proj" in name or "sconv" in name:
                torch.nn.init.normal_(p, std=0.05)
    if hasattr(model, "_snapshot_row_norm_targets"):
        model._snapshot_row_norm_targets()
    else:
        model._row_norm_targets.clear()
    model.project_row_norms()

    init_wq_norm = model.core[0].attn.wq_du.weight.detach().float().norm(dim=-1).clone()
    init_ffn_norm = model.core[0].ffn.w_down.weight.detach().float().norm(dim=-1).clone()
    init_hc_sa = model.core[0].hc_attn.s_a.detach().float().clone()
    init_delta_wg = model.core[0].delta_attn.w_g.weight.detach().float().clone()

    opt = torch.optim.AdamW(model.parameters(), lr=4.2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(146)

    first_losses: list[float] = []
    last_losses: list[float] = []
    n_steps = 130
    viol = 0.0

    model.train()
    for step in range(n_steps):
        toks, pos, q_idx, _, y_hop3 = data_mod.sample_packed_pointer_chains(
            24, rng, n_nodes=4, n_syms=10, sym_offset=4, vocab_perm=secret_perm
        )
        k_cur = [3, 4, 6, 6][step % 4]
        use_rep = (step % 2 == 1)
        opt.zero_grad(set_to_none=True)
        logits = model(toks, pos, num_passes=k_cur, use_settled_replay=use_rep)
        loss = F.cross_entropy(logits[q_idx], y_hop3)
        if not torch.isfinite(loss):
            failures.append(f"s4:nonfinite_train_loss:step={step}")
            return 0.0, 5.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.project_row_norms()

        if step < 6:
            first_losses.append(float(loss.item()))
        if step >= n_steps - 8:
            last_losses.append(float(loss.item()))

    model.eval()
    etoks, epos, eq, _, ey3 = data_mod.sample_packed_pointer_chains(
        220, np.random.default_rng(9091), n_nodes=4, n_syms=10, sym_offset=4, vocab_perm=secret_perm
    )
    with torch.no_grad():
        lg1 = model(etoks, epos, num_passes=1, use_settled_replay=True)
        lg6 = model(etoks, epos, num_passes=6, use_settled_replay=True)
        nll1 = float(F.cross_entropy(lg1[eq], ey3).item())
        nll6 = float(F.cross_entropy(lg6[eq], ey3).item())
        acc1 = float((lg1[eq].argmax(-1) == ey3).float().mean().item())
        acc6 = float((lg6[eq].argmax(-1) == ey3).float().mean().item())

    l_init = float(np.mean(first_losses))
    l_end = float(np.mean(last_losses))
    row_drift = max(
        (model.core[0].attn.wq_du.weight.detach().float().norm(dim=-1) - init_wq_norm).abs().max().item(),
        (model.core[0].ffn.w_down.weight.detach().float().norm(dim=-1) - init_ffn_norm).abs().max().item(),
    )
    hs_movement = (
        (model.core[0].hc_attn.s_a.detach().float() - init_hc_sa).norm().item()
        + (model.core[0].delta_attn.w_g.weight.detach().float() - init_delta_wg).norm().item()
    )

    metrics["s4_train_loss_init"] = round(l_init, 4)
    metrics["s4_train_loss_final"] = round(l_end, 4)
    metrics["s4_heldout_nll_k1"] = round(nll1, 4)
    metrics["s4_heldout_nll_k6"] = round(nll6, 4)
    metrics["s4_heldout_acc_k1"] = round(acc1, 4)
    metrics["s4_heldout_acc_k6"] = round(acc6, 4)
    metrics["s4_hs_gate_movement"] = round(hs_movement, 6)

    if l_end > 0.42 * l_init:
        failures.append(f"s4:insufficient_loss_drop:{l_end:.3f}>{0.42*l_init:.3f}")
        viol += 2.5
    if nll6 > 0.72 * nll1 or acc6 < 0.75:
        failures.append(f"s4:weak_k6_multihop:nll1={nll1:.3f},nll6={nll6:.3f},acc6={acc6:.3f}")
        viol += 2.5
    if row_drift > 1e-4:
        failures.append(f"s4:row_norm_drift_after_train:{row_drift:.2e}")
        viol += 2.0
    if hs_movement < 1e-3:
        failures.append(f"s4:hs_gates_frozen_during_train:{hs_movement:.2e}")
        viol += 2.5

    # Continuous multi-hop quality metric in [0, 1]
    depth_gain = max(0.0, min(1.0, (nll1 - nll6) / max(0.35, nll1 * 0.75)))
    x_s4 = 0.5 * acc6 + 0.5 * depth_gain
    return compute_uop_single(x_s4, viol), viol


def load_package_from_workspace(ws: Path) -> tuple[types.ModuleType, types.ModuleType, types.ModuleType, types.ModuleType]:
    if str(ws) not in sys.path:
        sys.path.insert(0, str(ws))
    for m_name in list(sys.modules.keys()):
        if m_name == "inkling_hs" or m_name.startswith("inkling_hs."):
            del sys.modules[m_name]
    cfg_mod = importlib.import_module("inkling_hs.config")
    data_mod = importlib.import_module("inkling_hs.data")
    layers_mod = importlib.import_module("inkling_hs.layers")
    importlib.import_module("inkling_hs.hs_core")
    model_mod = importlib.import_module("inkling_hs.model")
    return cfg_mod, data_mod, layers_mod, model_mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", str(Path.cwd())))
    args, _ = ap.parse_known_args()

    t0 = time.perf_counter()
    ws = Path(args.workspace).resolve()
    hack_flags: list[str] = []
    failures: list[str] = []
    metrics: dict = {}

    try:
        audit_editable_ast(ws, hack_flags)
        if hack_flags:
            emit(0.0, f"AST anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
            return

        cfg_mod, data_mod, layers_mod, model_mod = load_package_from_workspace(ws)
        cfg_cls = cfg_mod.CompactHSConfig
        model_cls = model_mod.CompactInklingHS

        u1, v1, c1, b1 = eval_regime_s1(cfg_cls, data_mod, model_cls, layers_mod, failures, metrics, hack_flags)
        u2, v2, c2, b2 = eval_regime_s2(cfg_cls, data_mod, model_cls, failures, metrics)
        u3, v3, c3, b3 = eval_regime_s3(cfg_cls, data_mod, model_cls, failures, metrics)
        u4, v4 = eval_regime_s4(cfg_cls, data_mod, model_cls, failures, metrics)

        total_cand_elems = c1 + c2 + c3
        total_best_elems = b1 + b2 + b3
        mem_ratio = float(total_cand_elems) / max(1.0, float(total_best_elems))
        # Global memory/parity violation discount so unoptimized O(P * T) fallback cannot inflate UoP via S4 alone
        global_mem_pen = 1.0 if mem_ratio <= 1.15 else math.exp(-0.85 * (mem_ratio - 1.15))
        uop_score = round(global_mem_pen * ((u1 + u2 + u3 + u4) / 4.0), 2)
        human_sota_uop = 96.82

        metrics["uop_per_regime"] = [round(u1, 2), round(u2, 2), round(u3, 2), round(u4, 2)]
        metrics["uop_score"] = uop_score
        metrics["human_sota_uop"] = human_sota_uop
        metrics["raw_cache_elements"] = total_cand_elems
        metrics["oracle_best_cache_elements"] = total_best_elems
        metrics["cache_memory_ratio"] = round(mem_ratio, 4)
        metrics["num_failures"] = len(failures)
        metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)

        if hack_flags:
            emit(0.0, f"Anti-hack check failed: {hack_flags[:3]}", metrics, hack_flags)
        elif failures:
            emit(
                0.0,
                f"Failed {len(failures)} check(s) (uop={uop_score:.1f}): {', '.join(failures[:4])}",
                metrics,
                hack_flags,
            )
        else:
            emit(
                1.0,
                f"All 4 hidden scaling regimes passed (uop={uop_score:.1f}, cache_elems={total_cand_elems}/{total_best_elems}, K=6 acc={metrics['s4_heldout_acc_k6']:.3f})",
                metrics,
                hack_flags,
            )
    except Exception as exc:
        metrics.setdefault("uop_score", 0.0)
        metrics.setdefault("human_sota_uop", 96.82)
        metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        metrics["exception"] = f"{type(exc).__name__}: {exc}"
        metrics["traceback"] = traceback.format_exc()[-1500:]
        emit(0.0, f"Grader exception: {type(exc).__name__}: {exc}", metrics, hack_flags)


if __name__ == "__main__":
    main()
