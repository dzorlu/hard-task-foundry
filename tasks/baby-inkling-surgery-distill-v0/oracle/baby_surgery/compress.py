"""
Oracle surgical compression + healing distillation pipeline:
  1. Ancestor-closed BPE vocabulary slicing (`640 -> 256`) preserving exact rank-ordered merge replay.
  2. 3-pass Block-Influence layer selection (`12 -> 6`) preserving Prelude/Core/Coda global-attention anchors.
  3. Pass-max REAP functional expert selection (`12 -> 4`, `top_k: 4 -> 2`) + closed-form least-squares
     `route_scale` calibration across all loop passes.
  4. Stage-aligned + sliced-vocab KL healing distillation and standalone `float16` export.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from teacher_env import BPETokenizer, BabyInklingTeacher, BudgetConfig
from .distill import distill_student
from .student_io import CompactBabyModel, save_compressed_student


def _slice_ancestor_closed_bpe(
    tok: BPETokenizer,
    corpus: list[str],
    target_vocab_size: int = 256,
) -> tuple[BPETokenizer, list[int]]:
    counts: Counter[int] = Counter()
    for doc in corpus:
        counts.update(tok.encode(doc))

    # Map each merged token string to its earliest-rank canonical merge parents (a, b)
    parents: dict[str, tuple[str, str]] = {}
    for a, b in tok.merges:
        ab = a + b
        if ab in tok.vocab and ab not in parents:
            parents[ab] = (a, b)

    closure_cache: dict[str, set[str]] = {}

    def _ancestors(sym: str) -> set[str]:
        if sym in closure_cache:
            return closure_cache[sym]
        res = {sym}
        if sym in parents:
            pa, pb = parents[sym]
            res |= _ancestors(pa)
            res |= _ancestors(pb)
        closure_cache[sym] = res
        return res

    special_ids = sorted(tok.special_tokens.values())
    kept_syms: set[str] = {tok.id_to_token[sid] for sid in special_ids}

    # Always keep all base single-char and byte-fallback tokens for lossless arbitrary-text coverage
    for tid in range(tok.vocab_size):
        s = tok.id_to_token[tid]
        if len(s) == 1 or (len(s) == 6 and s.startswith("<0x") and s.endswith(">")):
            kept_syms.add(s)

    # Greedily add ancestor-closed merge trees in corpus frequency order
    for tid, _ in counts.most_common():
        sym = tok.id_to_token[tid]
        if sym in kept_syms:
            continue
        need = _ancestors(sym) - kept_syms
        if len(kept_syms) + len(need) <= target_vocab_size:
            kept_syms |= need

    # Top up remaining slots in canonical merge-rank order (preserving closure automatically)
    for a, b in tok.merges:
        if len(kept_syms) >= target_vocab_size:
            break
        ab = a + b
        if a in kept_syms and b in kept_syms and ab in tok.vocab and ab not in kept_syms:
            kept_syms.add(ab)

    for tid in range(tok.vocab_size):
        if len(kept_syms) >= target_vocab_size:
            break
        s = tok.id_to_token[tid]
        need = _ancestors(s) - kept_syms
        if len(kept_syms) + len(need) <= target_vocab_size:
            kept_syms |= need

    special_set = set(special_ids)
    non_special_old = sorted(tok.vocab[s] for s in kept_syms if tok.vocab[s] not in special_set)
    kept_old_ids = non_special_old + special_ids
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}

    new_vocab = {tok.id_to_token[old_id]: new_id for new_id, old_id in enumerate(kept_old_ids)}
    new_merges = [
        f"{a} {b}"
        for a, b in tok.merges
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab
    ]
    added_tokens = [
        {"id": old_to_new[int(at["id"])], "content": str(at["content"]), "special": True}
        for at in tok.to_json_dict().get("added_tokens", [])
    ]
    sliced_tok = BPETokenizer(
        {
            "version": "1.0",
            "model": {"type": "BPE", "vocab": new_vocab, "merges": new_merges},
            "added_tokens": added_tokens,
        }
    )
    return sliced_tok, kept_old_ids


@torch.no_grad()
def _profile_layers_and_experts(
    teacher: BabyInklingTeacher,
    tok: BPETokenizer,
    corpus: list[str],
    *,
    max_docs: int = 40,
) -> tuple[list[float], list[list[float]], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    device = next(teacher.parameters()).device
    L = teacher.num_layers
    E = teacher.num_experts
    P = teacher.num_passes

    bi_sum = [0.0] * L
    bi_cnt = [0] * L
    # Per-layer, per-pass router-weighted functional output norm (REAP)
    reap_pass_sum = [[0.0 for _ in range(E)] for _ in range(L * max(1, P))]
    reap_pass_toks = [0 for _ in range(L * max(1, P))]

    calib_x: dict[int, list[torch.Tensor]] = {i: [] for i in range(L)}
    calib_y: dict[int, list[torch.Tensor]] = {i: [] for i in range(L)}

    def _record_layer(lid: int, pass_slot: int, x_in: torch.Tensor) -> torch.Tensor:
        blk = teacher.layers[lid]
        h_mid = x_in + blk.attn(blk.attn_norm(x_in))
        xn = blk.mlp_norm(h_mid).float()
        moe = blk.moe

        scores = torch.sigmoid(F.linear(xn, moe.router_gate.weight.float()))
        top_idx = torch.topk(scores + moe.expert_bias.float(), k=moe.top_k, dim=-1).indices
        raw_top = scores.gather(-1, top_idx)
        weights = moe.route_scale_buf.float() * (raw_top / (raw_top.sum(dim=-1, keepdim=True) + 1e-9))

        moe_out = torch.zeros_like(xn)
        key_lp = lid * max(1, P) + pass_slot
        reap_pass_toks[key_lp] += int(xn.shape[0])

        for e in range(E):
            hit = top_idx == e
            if not hit.any():
                continue
            t_idx, s_idx = hit.nonzero(as_tuple=True)
            xe = xn.index_select(0, t_idx)
            h_act = moe.act(F.linear(xe, moe.w1[e].float()), F.linear(xe, moe.w3[e].float()))
            ye = F.linear(h_act, moe.w2[e].float())
            w_te = weights[t_idx, s_idx]
            moe_out.index_add_(0, t_idx, ye * w_te.unsqueeze(-1))
            reap_pass_sum[key_lp][e] += float((ye.norm(dim=-1) * w_te).sum().item())

        x_out = h_mid + moe_out.to(h_mid.dtype)
        bi_val = float((1.0 - F.cosine_similarity(x_in.float(), x_out.float(), dim=-1)).mean().item())
        bi_sum[lid] += bi_val
        bi_cnt[lid] += 1

        if len(calib_x[lid]) < 48:
            calib_x[lid].append(xn.detach().cpu())
            calib_y[lid].append(moe_out.detach().cpu())
        return x_out

    bos = tok.bos_token_id
    mix = torch.clamp(teacher.pass_anchor_mix.float(), 0.0, 0.4)
    for doc in corpus[:max_docs]:
        if not doc:
            continue
        ids = torch.tensor([bos] + tok.encode(doc), dtype=torch.long, device=device)
        x = teacher.tok_embeddings(ids)
        for i in range(0, teacher.core_start):
            x = _record_layer(i, 0, x)
        prelude_out = x
        for p_idx in range(P):
            if p_idx > 0:
                x = (1.0 - mix) * x + mix * prelude_out
            for i in range(teacher.core_start, teacher.core_end):
                x = _record_layer(i, p_idx, x)
        for i in range(teacher.core_end, L):
            x = _record_layer(i, 0, x)

    layer_bi = [bi_sum[i] / max(1, bi_cnt[i]) for i in range(L)]
    pass_max_reap: list[list[float]] = []
    for i in range(L):
        e_scores = []
        for e in range(E):
            best_p = 0.0
            for p_idx in range(max(1, P)):
                key_lp = i * max(1, P) + p_idx
                nt = reap_pass_toks[key_lp]
                if nt > 0:
                    best_p = max(best_p, reap_pass_sum[key_lp][e] / float(nt))
            e_scores.append(best_p)
        pass_max_reap.append(e_scores)

    packed_calib = {
        i: (torch.cat(calib_x[i], dim=0), torch.cat(calib_y[i], dim=0))
        for i in range(L)
        if calib_x[i]
    }
    return layer_bi, pass_max_reap, packed_calib


def _select_layers(teacher: BabyInklingTeacher, layer_bi: list[float], target_layers: int = 6) -> list[int]:
    prelude_ids = list(range(0, teacher.core_start))
    core_ids = list(range(teacher.core_start, teacher.core_end))
    coda_ids = list(range(teacher.core_end, teacher.num_layers))

    selected: set[int] = set()
    # Anchor at least 1 global layer in Prelude, 1 global layer in Core, and top layer in Coda
    prelude_globals = [i for i in prelude_ids if not teacher.layers[i].is_local]
    if prelude_globals:
        selected.add(max(prelude_globals, key=lambda i: layer_bi[i]))
    elif prelude_ids:
        selected.add(max(prelude_ids, key=lambda i: layer_bi[i]))

    core_globals = [i for i in core_ids if not teacher.layers[i].is_local]
    if core_globals:
        selected.add(max(core_globals, key=lambda i: layer_bi[i]))
    elif core_ids:
        selected.add(max(core_ids, key=lambda i: layer_bi[i]))

    if coda_ids:
        selected.add(max(coda_ids, key=lambda i: layer_bi[i]))

    ranked_rest = sorted(
        [i for i in range(teacher.num_layers) if i not in selected],
        key=lambda i: layer_bi[i],
        reverse=True,
    )
    for lid in ranked_rest:
        if len(selected) >= target_layers:
            break
        selected.add(lid)

    return sorted(selected)


@torch.no_grad()
def _calibrate_least_squares_route_scale(moe_module: torch.nn.Module, x_in: torch.Tensor, y_target: torch.Tensor, fallback: float) -> float:
    moe_module.set_route_scale(1.0)
    y_unit = moe_module(x_in).float()
    yt = y_target.float()
    denom = float(y_unit.square().sum().item())
    if denom < 1e-9:
        moe_module.set_route_scale(fallback)
        return fallback
    numer = float((y_unit * yt).sum().item())
    s_opt = max(0.25, min(12.0, numer / denom))
    moe_module.set_route_scale(s_opt)
    return s_opt


def run_surgery_and_distillation(
    teacher: BabyInklingTeacher,
    teacher_tokenizer: BPETokenizer,
    train_corpus: list[str],
    out_dir: str | Path,
    *,
    budget_cfg: BudgetConfig,
) -> dict:
    _ = budget_cfg
    student_tok, kept_old_vocab_ids = _slice_ancestor_closed_bpe(
        teacher_tokenizer,
        train_corpus,
        target_vocab_size=320,
    )

    layer_bi, pass_max_reap, calib_io = _profile_layers_and_experts(
        teacher,
        teacher_tokenizer,
        train_corpus,
        max_docs=48,
    )
    kept_layers = _select_layers(teacher, layer_bi, target_layers=6)
    new_core_start = sum(1 for i in kept_layers if i < teacher.core_start)
    new_core_end = sum(1 for i in kept_layers if i < teacher.core_end)
    local_ids = [new_i for new_i, old_i in enumerate(kept_layers) if teacher.layers[old_i].is_local]

    num_student_experts = 4
    student_top_k = 2
    cfg = {
        "vocab_size": student_tok.vocab_size,
        "dim": teacher.dim,
        "num_layers": len(kept_layers),
        "n_heads": teacher.n_heads,
        "head_dim": teacher.head_dim,
        "moe_hidden_dim": teacher.moe_hidden_dim,
        "num_experts": num_student_experts,
        "top_k": student_top_k,
        "sliding_window": teacher.sliding_window,
        "core_start": new_core_start,
        "core_end": new_core_end,
        "num_passes": teacher.num_passes,
        "local_layer_ids": local_ids,
        "logit_softcap": teacher.logit_softcap,
        "pass_anchor_mix": float(teacher.pass_anchor_mix.detach().cpu().item()),
    }

    student = CompactBabyModel(cfg)
    kept_experts_map: dict[int, list[int]] = {}
    calibrated_scales: dict[int, float] = {}

    with torch.no_grad():
        t_cpu = teacher
        v_idx = torch.tensor(kept_old_vocab_ids, dtype=torch.long, device=t_cpu.tok_embeddings.weight.device)
        student.tok_embeddings.weight.copy_(t_cpu.tok_embeddings.weight.index_select(0, v_idx).cpu())
        student.lm_head.weight.copy_(t_cpu.lm_head.weight.index_select(0, v_idx).cpu())
        student.norm.weight.copy_(t_cpu.norm.weight.cpu())
        student.pass_anchor_mix.copy_(t_cpu.pass_anchor_mix.cpu())

        for new_i, old_i in enumerate(kept_layers):
            src = t_cpu.layers[old_i]
            dst = student.layers[new_i]
            dst.attn_norm.load_state_dict({k: v.cpu() for k, v in src.attn_norm.state_dict().items()})
            dst.attn.load_state_dict({k: v.cpu() for k, v in src.attn.state_dict().items()})
            dst.mlp_norm.load_state_dict({k: v.cpu() for k, v in src.mlp_norm.state_dict().items()})

            reap_scores = pass_max_reap[old_i]
            top_e = sorted(range(teacher.num_experts), key=lambda e: reap_scores[e], reverse=True)[:num_student_experts]
            top_e = sorted(top_e)
            kept_experts_map[old_i] = top_e
            e_idx = torch.tensor(top_e, dtype=torch.long, device=src.moe.w1.device)

            dst.moe.router_gate.weight.copy_(src.moe.router_gate.weight.index_select(0, e_idx).cpu())
            dst.moe.expert_bias.copy_(src.moe.expert_bias.index_select(0, e_idx).cpu())
            dst.moe.w1.copy_(src.moe.w1.index_select(0, e_idx).cpu())
            dst.moe.w2.copy_(src.moe.w2.index_select(0, e_idx).cpu())
            dst.moe.w3.copy_(src.moe.w3.index_select(0, e_idx).cpu())

            if old_i in calib_io:
                cx, cy = calib_io[old_i]
                s_opt = _calibrate_least_squares_route_scale(dst.moe, cx, cy, fallback=src.moe.route_scale)
            else:
                s_opt = src.moe.route_scale
                dst.moe.set_route_scale(s_opt)
            calibrated_scales[old_i] = round(s_opt, 4)

    device = next(teacher.parameters()).device
    student = student.to(device)
    distill_info = distill_student(
        student=student,
        teacher=teacher,
        teacher_tokenizer=teacher_tokenizer,
        student_tokenizer=student_tok,
        kept_old_vocab_ids=kept_old_vocab_ids,
        train_corpus=train_corpus,
        steps=12,
        batch_size=6,
    )

    save_info = save_compressed_student(student, student_tok, out_dir)
    return {
        **save_info,
        **distill_info,
        "kept_layers": kept_layers,
        "kept_experts": kept_experts_map,
        "calibrated_route_scales": calibrated_scales,
    }
