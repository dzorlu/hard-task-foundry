from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

import torch
import torch.nn.functional as F

from inkling_hs.config import CompactHSConfig, InklingArchConfig, pad_vocab_to_multiple
from inkling_hs.miles_adapter import CompactInklingHSStateDictAdapter
from inkling_hs.model_stub import CompactHSBlock, CompactInklingHS, PackedDocs, unit_rms_norm
from inkling_hs.teacher import Inkling2Teacher, NativeInklingBlock


def build_ancestor_closed_bpe_vocab(
    tokenizer_dir: str | Path,
    token_counts: torch.Tensor,
    target_vocab_size: int,
    *,
    padded_vocab_size: int | None = None,
    out_tokenizer_dir: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Lossless ancestor-closed BPE vocabulary reduction (Chijiwa et al.):
    1. Mandatory seed set:
       - All special / added control tokens (`added_tokens` and `added_tokens_decoder`).
       - All root base alphabet / byte-fallback tokens that have no BPE merge parent.
    2. Rank remaining candidate tokens by corpus frequency `token_counts` (descending, ties broken
       by ascending teacher token ID) and greedily include each candidate TOGETHER WITH ALL UNKEPT
       RECURSIVE BPE MERGE ANCESTORS (`left_id, right_id` from its canonical earliest merge) whenever
       `len(kept) + len(chain) <= target_vocab_size`.
    3. Build padded `new_to_old` (`[padded_vocab_size]`, default rounded up to a multiple of 64) with
       sorted kept teacher IDs in `0 .. target_vocab_size - 1` and `-1` in padded rows
       `target_vocab_size .. padded_vocab_size - 1`, plus `old_to_new` (`[full_vocab_size]`, `-1` for pruned).
    4. Optionally rewrite `tokenizer.json` and `tokenizer_config.json` in `out_tokenizer_dir` so all kept
       merges have left operand, right operand, AND merged product inside `new_vocab` in exact rank order.

    Returns:
        new_to_old: [padded_vocab_size] int64 (`0..V_teacher-1` on `0..target_vocab_size-1`, `-1` on padded rows).
        old_to_new: [full_vocab_size] int64 (`0..target_vocab_size-1` for kept IDs, `-1` for pruned IDs).
    """
    tokenizer_dir = Path(tokenizer_dir)
    tok_json = json.loads((tokenizer_dir / "tokenizer.json").read_text())
    model_sec = tok_json["model"]
    vocab: dict[str, int] = model_sec["vocab"]
    id_to_tok: dict[int, str] = {int(idx): tok for tok, idx in vocab.items()}

    merges = model_sec.get("merges", [])
    parents: dict[int, tuple[int, int]] = {}
    for m in merges:
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        merged = a + b
        if a in vocab and b in vocab and merged in vocab:
            cid = int(vocab[merged])
            if cid not in parents:
                parents[cid] = (int(vocab[a]), int(vocab[b]))

    added_tokens = tok_json.get("added_tokens", [])
    special_ids = {int(at["id"]) for at in added_tokens}
    tok_cfg_path = tokenizer_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tcfg = json.loads(tok_cfg_path.read_text())
        for k_id in tcfg.get("added_tokens_decoder", {}):
            special_ids.add(int(k_id))

    full_size = max(max(id_to_tok.keys(), default=0) + 1, max(special_ids, default=0) + 1, int(token_counts.numel()))
    pad_size = pad_vocab_to_multiple(target_vocab_size, 64) if padded_vocab_size is None else int(padded_vocab_size)
    assert pad_size >= target_vocab_size, f"padded_vocab_size ({pad_size}) < target_vocab_size ({target_vocab_size})"

    kept: set[int] = set()

    def collect_with_ancestors(tid: int) -> list[int]:
        needed: list[int] = []
        visited: set[int] = set()
        stack = [tid]
        while stack:
            cur = stack.pop()
            if cur in kept or cur in visited:
                continue
            visited.add(cur)
            needed.append(cur)
            if cur in parents:
                l_id, r_id = parents[cur]
                stack.append(l_id)
                stack.append(r_id)
        return needed

    for sid in sorted(special_ids):
        if sid < full_size:
            kept.add(sid)

    base_roots = [idx for idx in sorted(id_to_tok.keys()) if idx not in parents and idx not in special_ids]
    for bid in base_roots:
        if len(kept) < target_vocab_size:
            kept.add(bid)

    assert len(kept) <= target_vocab_size, (
        f"Base alphabet + special tokens ({len(kept)}) exceed target_vocab_size ({target_vocab_size})"
    )

    counts_cpu = token_counts.detach().cpu().float()
    if counts_cpu.numel() < full_size:
        counts_cpu = F.pad(counts_cpu, (0, full_size - counts_cpu.numel()))

    all_cands = [i for i in range(full_size) if i in id_to_tok or i in special_ids]
    ranked_ids = sorted(all_cands, key=lambda idx: (-float(counts_cpu[idx].item()), idx))

    for cand in ranked_ids:
        if len(kept) >= target_vocab_size:
            break
        if cand in kept:
            continue
        chain = collect_with_ancestors(cand)
        if len(kept) + len(chain) <= target_vocab_size:
            kept.update(chain)

    if len(kept) < target_vocab_size:
        for cand in sorted(id_to_tok.keys()):
            if len(kept) >= target_vocab_size:
                break
            if cand in kept:
                continue
            chain = collect_with_ancestors(cand)
            if len(kept) + len(chain) <= target_vocab_size:
                kept.update(chain)

    kept_sorted = sorted(kept)
    assert len(kept_sorted) == target_vocab_size, f"Expected {target_vocab_size}, got {len(kept_sorted)}"

    kept_tensor = torch.tensor(kept_sorted, dtype=torch.long)
    new_to_old = torch.full((pad_size,), -1, dtype=torch.long)
    new_to_old[:target_vocab_size] = kept_tensor

    old_to_new = torch.full((full_size,), -1, dtype=torch.long)
    old_to_new[kept_tensor] = torch.arange(target_vocab_size, dtype=torch.long)

    if out_tokenizer_dir is not None:
        _export_sliced_hf_tokenizer(tokenizer_dir, Path(out_tokenizer_dir), tok_json, kept_sorted, old_to_new)

    return new_to_old, old_to_new


def _export_sliced_hf_tokenizer(
    src_dir: Path,
    dst_dir: Path,
    tok_json: dict,
    kept_sorted: list[int],
    old_to_new: torch.Tensor,
) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    kept_set = set(kept_sorted)
    old_map = {old_id: int(old_to_new[old_id].item()) for old_id in kept_sorted}

    new_tok = copy.deepcopy(tok_json)
    old_vocab: dict[str, int] = tok_json["model"]["vocab"]
    kept_vocab_tokens = {tok for tok, idx in old_vocab.items() if int(idx) in kept_set}
    new_tok["model"]["vocab"] = {tok: old_map[int(idx)] for tok, idx in old_vocab.items() if int(idx) in kept_set}

    new_merges = []
    for m in tok_json["model"].get("merges", []):
        a, b = m.split(" ", 1) if isinstance(m, str) else (m[0], m[1])
        if a in kept_vocab_tokens and b in kept_vocab_tokens and (a + b) in kept_vocab_tokens:
            new_merges.append(m)
    new_tok["model"]["merges"] = new_merges

    new_added = []
    for at in tok_json.get("added_tokens", []):
        oid = int(at["id"])
        if oid in old_map:
            at_copy = copy.deepcopy(at)
            at_copy["id"] = old_map[oid]
            new_added.append(at_copy)
    new_tok["added_tokens"] = sorted(new_added, key=lambda x: x["id"])
    (dst_dir / "tokenizer.json").write_text(json.dumps(new_tok, ensure_ascii=False))

    for fname in ("special_tokens_map.json", "chat_template.jinja"):
        if (src_dir / fname).exists():
            shutil.copy2(src_dir / fname, dst_dir / fname)

    if (src_dir / "tokenizer_config.json").exists():
        tcfg = json.loads((src_dir / "tokenizer_config.json").read_text())
        if "added_tokens_decoder" in tcfg:
            remapped_dec = {}
            for k_str, val in tcfg["added_tokens_decoder"].items():
                oid = int(k_str)
                if oid in old_map:
                    remapped_dec[str(old_map[oid])] = val
            tcfg["added_tokens_decoder"] = remapped_dec
        (dst_dir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2, ensure_ascii=False))


@torch.no_grad()
def profile_teacher_layers_and_experts(
    teacher: Inkling2Teacher,
    calib_sequences: list[tuple[torch.Tensor, torch.Tensor]],
    max_calib_samples_per_layer: int = 4096,
) -> dict:
    """
    Profiles all `teacher.arch.num_passes` (3 passes) of `Inkling2Teacher` on calibration `(tokens, positions)`:
    1. Per-layer, per-pass Block Influence `BI = 1 - E[cos_sim(unit_rms(x_in), unit_rms(x_in + layer_delta))]`.
    2. Per-layer, per-pass REAP functional expert importance `E[gate_weight_e * ||expert_e(x)||_2]`
       and `pass_max_importance` across Passes `0 .. num_passes - 1` so late-pass reasoning experts survive.
    3. Sampled `(calib_ffn_x, calib_ffn_y)` pairs across all pass visits for step-0 least-squares FFN scaling.
    """
    device = next(teacher.parameters()).device
    n_layers = teacher.arch.num_layers
    n_passes = teacher.arch.num_passes
    n_exp = teacher.arch.num_experts
    c_start, c_end = teacher.arch.core_start, teacher.arch.core_end

    exp_imp = torch.zeros(n_layers, n_passes, n_exp, dtype=torch.float64, device=device)
    exp_freq = torch.zeros(n_layers, n_passes, n_exp, dtype=torch.float64, device=device)
    bi_sum = torch.zeros(n_layers, n_passes, dtype=torch.float64, device=device)
    visit_toks = torch.zeros(n_layers, n_passes, dtype=torch.float64, device=device)

    calib_x: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    calib_y: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    saved_counts = [0 for _ in range(n_layers)]

    def _score_layer_visit(
        l_id: int,
        p_idx: int,
        block: NativeInklingBlock,
        diag: dict[str, torch.Tensor],
        base_partial: torch.Tensor,
    ) -> None:
        x_m = diag["mlp_normed"]
        y_m = diag["mlp_ffn"]
        t = x_m.shape[0]

        before = unit_rms_norm(base_partial.float())
        after = unit_rms_norm(base_partial.float() + diag["layer_delta"].float())
        cos = F.cosine_similarity(before, after, dim=-1).clamp(-1.0, 1.0)
        bi_sum[l_id, p_idx] += (1.0 - cos).double().sum()
        visit_toks[l_id, p_idx] += float(t)

        moe = block.feed_forward
        scores = torch.sigmoid(F.linear(x_m.float(), moe.router_gate.weight.float()))
        top_idx = torch.topk(scores + moe.expert_bias.float(), k=moe.top_k, dim=-1).indices
        raw_top = scores.gather(-1, top_idx)
        weights = moe.route_scale * (raw_top / (raw_top.sum(dim=-1, keepdim=True) + 1e-9))

        xf = x_m.float()
        for e_val in range(moe.num_experts):
            hit = top_idx == e_val
            if not hit.any():
                continue
            tok_idx, slot_idx = hit.nonzero(as_tuple=True)
            xe = xf.index_select(0, tok_idx)
            gate = F.linear(xe, moe.w1[e_val].float())
            up = F.linear(xe, moe.w3[e_val].float())
            he = moe.act(gate, up)
            ye_norm = F.linear(he, moe.w2[e_val].float()).norm(dim=-1)
            we = weights[tok_idx, slot_idx]
            exp_imp[l_id, p_idx, e_val] += (we * ye_norm).double().sum()
            exp_freq[l_id, p_idx, e_val] += float(tok_idx.numel())

        if saved_counts[l_id] < max_calib_samples_per_layer:
            stride = max(1, t // 256)
            rem = max_calib_samples_per_layer - saved_counts[l_id]
            xs = x_m[::stride][:rem].detach().cpu()
            ys = y_m[::stride][:rem].detach().cpu()
            calib_x[l_id].append(xs)
            calib_y[l_id].append(ys)
            saved_counts[l_id] += xs.shape[0]

    for tokens, positions in calib_sequences:
        tokens = tokens.to(device)
        positions = positions.to(device)
        docs = PackedDocs.build(
            positions,
            n_floor=teacher.arch.log_scaling_n_floor,
            alpha=teacher.arch.log_scaling_alpha,
        )
        partial = teacher.embed_norm(teacher.tok_embeddings(tokens))
        blocks: list[torch.Tensor] = []

        for l_id in range(0, c_start):
            prev_p = partial
            blocks, partial, diag = teacher.layers[l_id](blocks, partial, docs)
            _score_layer_visit(l_id, 0, teacher.layers[l_id], diag, prev_p)

        pre_blocks, pre_partial = list(blocks), partial
        for p_idx in range(n_passes):
            bank = None
            if p_idx > 0:
                bank = [*blocks[len(pre_blocks) + 1 :], partial]
                blocks, partial = list(pre_blocks), pre_partial
            for c_idx, l_id in enumerate(range(c_start, c_end)):
                prev_p = partial
                msgs = None if bank is None else (teacher.loop_queries, bank, c_idx)
                blocks, partial, diag = teacher.layers[l_id](blocks, partial, docs, msgs)
                _score_layer_visit(l_id, p_idx, teacher.layers[l_id], diag, prev_p)

        for l_id in range(c_end, n_layers):
            prev_p = partial
            blocks, partial, diag = teacher.layers[l_id](blocks, partial, docs)
            _score_layer_visit(l_id, 0, teacher.layers[l_id], diag, prev_p)

    denom = visit_toks.clamp_min(1.0)
    bi_per_pass = (bi_sum / denom).cpu().float()
    imp_per_pass = (exp_imp / denom.unsqueeze(-1)).cpu().float()
    freq_per_pass = (exp_freq / denom.unsqueeze(-1)).cpu().float()
    pass_max_imp = imp_per_pass.amax(dim=1)

    return {
        "block_influence": bi_per_pass,
        "expert_importance_by_pass": imp_per_pass,
        "expert_freq_by_pass": freq_per_pass,
        "pass_max_importance": pass_max_imp,
        "calib_ffn_x": [torch.cat(xs, dim=0) for xs in calib_x],
        "calib_ffn_y": [torch.cat(ys, dim=0) for ys in calib_y],
    }


def select_surgical_layers(
    arch: InklingArchConfig,
    profile: dict,
    n_prelude: int,
    n_core: int,
    n_coda: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """
    Selects `(prelude_layer_ids, core_layer_ids, coda_layer_ids)` from the 3-pass Block Influence profile:
    - Scores Prelude/Coda layers by Pass-0 BI and Core layers by mean BI across all `arch.num_passes` passes.
    - Within each stage, mandatory global full-attention anchor layers (`l not in arch.local_layer_ids`)
      are retained first (ranked by BI if more global layers exist than the stage budget), and remaining
      slots are filled with the highest-BI local SWA layers, sorted in ascending `layer_id` order.
    """
    bi = profile["block_influence"]
    local_set = set(arch.local_layer_ids)

    def _pick_stage(start: int, end: int, k_keep: int, active_passes: int) -> tuple[int, ...]:
        assert 1 <= k_keep <= (end - start)
        scores = {
            lid: float(bi[lid, :active_passes].mean().item())
            for lid in range(start, end)
        }
        globals_ranked = sorted(
            [lid for lid in range(start, end) if lid not in local_set],
            key=lambda lid: (-scores[lid], lid),
        )
        locals_ranked = sorted(
            [lid for lid in range(start, end) if lid in local_set],
            key=lambda lid: (-scores[lid], lid),
        )
        chosen = globals_ranked[:k_keep]
        if len(chosen) < k_keep:
            chosen.extend(locals_ranked[: k_keep - len(chosen)])
        return tuple(sorted(chosen))

    pre_ids = _pick_stage(0, arch.core_start, n_prelude, 1)
    core_ids = _pick_stage(arch.core_start, arch.core_end, n_core, arch.num_passes)
    coda_ids = _pick_stage(arch.core_end, arch.num_layers, n_coda, 1)
    return pre_ids, core_ids, coda_ids


@torch.no_grad()
def build_surgical_student_from_teacher(
    teacher: Inkling2Teacher,
    cfg: CompactHSConfig,
    new_to_old: torch.Tensor,
    profile: dict,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> CompactInklingHS:
    """
    Constructs `CompactInklingHS` from `Inkling2Teacher`:
    1. Slices `tok_embeddings` and `output` (`lm_head`) to `new_to_old[:cfg.unpadded_vocab_size]`
       and strictly zeros padded rows `cfg.unpadded_vocab_size : cfg.vocab_size`.
    2. Copies attention, RMSNorms, QK-L2 clip scales, and 4x `ShortConv` weights for surviving layers.
    3. Compresses teacher MoE experts using Pass-Max REAP importance (`profile["pass_max_importance"]`):
       - `moe`: top-`cfg.num_experts` Pass-Max REAP experts + step-0 1D least-squares `route_scale_buf` fit!
       - `dense`: Kim et al. diversity-penalized top-`dense_concat_k` SwiGLU consolidation + Ridge LS scales!
    4. Restores `fp32` precision submodules and calls `student.project_row_norms()` AFTER FFN calibration.
    """
    assert new_to_old.numel() >= cfg.unpadded_vocab_size
    kept_ids = new_to_old[: cfg.unpadded_vocab_size].to(
        device=teacher.tok_embeddings.weight.device, dtype=torch.long
    )
    assert bool((kept_ids >= 0).all().item()) and bool((kept_ids < teacher.arch.unpadded_vocab_size).all().item()), (
        "Active prefix of new_to_old must contain valid unpadded teacher token IDs"
    )
    if new_to_old.numel() > cfg.unpadded_vocab_size:
        assert bool((new_to_old[cfg.unpadded_vocab_size :] == -1).all().item()), (
            "Padded suffix of new_to_old (>= cfg.unpadded_vocab_size) must be -1"
        )

    student = CompactInklingHS(cfg).to(device=device, dtype=dtype)
    student.embed_norm.weight.data = teacher.embed_norm.weight.data.float().to(device).clone()
    student.norm.weight.data = teacher.norm.weight.data.float().to(device).clone()
    student.coda_read_weights.data = student.coda_read_weights.data.float()

    student.tok_embeddings.weight.data.zero_()
    student.output.weight.data.zero_()
    student.tok_embeddings.weight.data[: cfg.unpadded_vocab_size].copy_(
        teacher.tok_embeddings.weight.data.index_select(0, kept_ids).to(device=device, dtype=dtype)
    )
    student.output.weight.data[: cfg.unpadded_vocab_size].copy_(
        teacher.lm_head.weight.data.index_select(0, kept_ids).to(device=device, dtype=dtype)
    )

    all_blocks: list[CompactHSBlock] = [*student.prelude, *student.core, *student.coda]
    for s_blk in all_blocks:
        s_blk.hc_attn.float()
        s_blk.hc_mlp.float()
        if s_blk.delta_attn is not None:
            s_blk.delta_attn.float()
        if s_blk.delta_mlp is not None:
            s_blk.delta_mlp.float()

        src_id = s_blk.source_layer_id
        t_blk = teacher.layers[src_id]
        _copy_attention_and_norms(t_blk, s_blk, device, dtype)

        x_cal = profile["calib_ffn_x"][src_id].to(device=device, dtype=dtype)
        y_cal = profile["calib_ffn_y"][src_id].to(device=device, dtype=torch.float32)
        imp_vec = profile["pass_max_importance"][src_id]

        if cfg.ffn_mode == "moe":
            _init_pruned_moe_ffn(t_blk, s_blk, imp_vec, x_cal, y_cal, device, dtype)
        else:
            _init_consolidated_dense_ffn(t_blk, s_blk, imp_vec, x_cal, y_cal, device, dtype)

    student.ensure_fp32_precision_submodules()
    student.project_row_norms()
    return student


def _copy_attention_and_norms(
    t_blk: NativeInklingBlock,
    s_blk: CompactHSBlock,
    device: str | torch.device,
    dtype: torch.dtype,
) -> None:
    s_blk.attn.load_state_dict(t_blk.attn.state_dict())
    s_blk.attn.to(device=device, dtype=dtype)
    if s_blk.attn.q_l2_clip.scale is not None:
        s_blk.attn.q_l2_clip.scale.data = t_blk.attn.q_l2_clip.scale.data.float().to(device).clone()
    if s_blk.attn.rel_l2_clip.scale is not None:
        s_blk.attn.rel_l2_clip.scale.data = t_blk.attn.rel_l2_clip.scale.data.float().to(device).clone()

    s_blk.attn_sconv.load_state_dict(t_blk.attn_sconv.state_dict())
    s_blk.attn_sconv.to(device=device, dtype=dtype)
    s_blk.mlp_sconv.load_state_dict(t_blk.mlp_sconv.state_dict())
    s_blk.mlp_sconv.to(device=device, dtype=dtype)

    if s_blk.is_local:
        s_blk.attn_norm.weight.data = t_blk.attn_norm.weight.data.float().to(device).clone()
    else:
        s_blk.q_input_norm.weight.data = t_blk.q_input_norm.weight.data.float().to(device).clone()
        s_blk.k_input_norm.weight.data = t_blk.k_input_norm.weight.data.float().to(device).clone()
        s_blk.v_input_norm.weight.data = t_blk.v_input_norm.weight.data.float().to(device).clone()
    s_blk.mlp_norm.weight.data = t_blk.mlp_norm.weight.data.float().to(device).clone()


def _init_pruned_moe_ffn(
    t_blk: NativeInklingBlock,
    s_blk: CompactHSBlock,
    imp_vec: torch.Tensor,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    device: str | torch.device,
    dtype: torch.dtype,
) -> None:
    s_moe = s_blk.ffn
    t_moe = t_blk.feed_forward
    keep_idx = torch.topk(imp_vec, k=s_moe.num_experts).indices.sort().values.to(t_moe.w1.device)

    s_moe.router_gate.weight.data.copy_(t_moe.router_gate.weight.data.index_select(0, keep_idx).to(device, dtype))
    s_moe.expert_bias.data = t_moe.expert_bias.data.index_select(0, keep_idx).float().to(device).clone()
    s_moe.w1.data.copy_(t_moe.w1.data.index_select(0, keep_idx).to(device, dtype))
    s_moe.w2.data.copy_(t_moe.w2.data.index_select(0, keep_idx).to(device, dtype))
    s_moe.w3.data.copy_(t_moe.w3.data.index_select(0, keep_idx).to(device, dtype))

    if s_moe.route_scale_buf is not None:
        s_moe.route_scale_buf = s_moe.route_scale_buf.float()
    y_raw = s_moe(x_cal).float()
    num = (y_raw * y_cal).sum()
    den = (y_raw * y_raw).sum().clamp_min(1e-8)
    ratio = float((num / den).clamp(0.15, 2.5).item())
    s_moe.set_route_scale(s_moe.current_route_scale * ratio)


def _init_consolidated_dense_ffn(
    t_blk: NativeInklingBlock,
    s_blk: CompactHSBlock,
    imp_vec: torch.Tensor,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    device: str | torch.device,
    dtype: torch.dtype,
) -> None:
    s_ffn = s_blk.ffn
    t_moe = t_blk.feed_forward
    k_pick = s_ffn.hidden_dim // t_moe.hidden_dim
    n_cand = min(16, t_moe.num_experts)
    cand_ids = torch.topk(imp_vec, k=n_cand).indices.tolist()

    xf = x_cal.float()
    cand_outs: list[torch.Tensor] = []
    for eid in cand_ids:
        gate = F.linear(xf, t_moe.w1[eid].data.to(device=device, dtype=torch.float32))
        up = F.linear(xf, t_moe.w3[eid].data.to(device=device, dtype=torch.float32))
        h = t_moe.act(gate, up)
        ye = F.linear(h, t_moe.w2[eid].data.to(device=device, dtype=torch.float32))
        cand_outs.append(ye)

    flat_normed = [F.normalize(y.reshape(-1), p=2, dim=0) for y in cand_outs]
    chosen_local = [0]
    while len(chosen_local) < k_pick:
        best_idx = -1
        best_score = -1.0
        for c_i in range(n_cand):
            if c_i in chosen_local:
                continue
            max_sim = max(abs(float(torch.dot(flat_normed[c_i], flat_normed[sel]).item())) for sel in chosen_local)
            score = float(imp_vec[cand_ids[c_i]].item()) * (1.0 - 0.5 * max_sim)
            if score > best_score:
                best_score = score
                best_idx = c_i
        chosen_local.append(best_idx)

    Y_mat = torch.stack([cand_outs[i].reshape(-1) for i in chosen_local], dim=1)
    y_vec = y_cal.reshape(-1, 1)
    gram = Y_mat.T @ Y_mat + 1e-3 * Y_mat.shape[0] * torch.eye(k_pick, device=device)
    rhs = Y_mat.T @ y_vec
    alphas = torch.linalg.solve(gram, rhs).squeeze(-1).clamp(0.1, 4.0)

    gates, ups, downs = [], [], []
    for k_i, loc_i in enumerate(chosen_local):
        eid = cand_ids[loc_i]
        gates.append(t_moe.w1[eid].data.to(device=device, dtype=torch.float32))
        ups.append(t_moe.w3[eid].data.to(device=device, dtype=torch.float32))
        downs.append(t_moe.w2[eid].data.to(device=device, dtype=torch.float32) * alphas[k_i])

    s_ffn.w_gate.weight.data.copy_(torch.cat(gates, dim=0).to(dtype))
    s_ffn.w_up.weight.data.copy_(torch.cat(ups, dim=0).to(dtype))
    s_ffn.w_down.weight.data.copy_(torch.cat(downs, dim=1).to(dtype))


def export_hf_checkpoint(
    student: CompactInklingHS,
    new_to_old: torch.Tensor,
    save_dir: str | Path,
    sliced_tokenizer_dir: str | Path | None = None,
) -> None:
    """
    Exports `CompactInklingHS` as a self-contained Hugging Face `model.llm.*` checkpoint directory
    (`model_state.pt`, `config.json`, `compact_hs_config.json`, `new_to_old.pt`, and sliced `tokenizer.json`).
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cfg = student.cfg
    cfg.to_json(save_dir / "compact_hs_config.json")
    torch.save(new_to_old.detach().cpu(), save_dir / "new_to_old.pt")

    all_blocks = [*student.prelude, *student.core, *student.coda]
    local_new_ids = [idx for idx, blk in enumerate(all_blocks) if blk.is_local]
    c_start = len(student.prelude)
    c_end = c_start + len(student.core)
    hf_cfg = {
        "architectures": ["CompactInklingHSForCausalLM"],
        "model_type": "inkling2_hs_loop",
        "dtype": "bfloat16",
        "text_config": {
            "model_type": "inkling2_hs_loop_text",
            "hidden_size": cfg.dim,
            "num_hidden_layers": len(all_blocks),
            "vocab_size": cfg.vocab_size,
            "unpadded_vocab_size": cfg.unpadded_vocab_size,
            "rms_norm_eps": cfg.norm_eps,
            "num_attention_heads": cfg.n_heads,
            "num_key_value_heads": cfg.n_kv_heads,
            "head_dim": cfg.head_dim,
            "swa_num_attention_heads": cfg.n_heads,
            "swa_num_key_value_heads": cfg.n_kv_heads,
            "swa_head_dim": cfg.head_dim,
            "d_rel": cfg.d_rel,
            "rel_extent": cfg.rel_extent,
            "sliding_window_size": cfg.sliding_window,
            "local_layer_ids": local_new_ids,
            "sconv_kernel_size": cfg.sconv_kernel_size,
            "qk_l2_clip_threshold": cfg.qk_clip,
            "rel_l2_clip_threshold": cfg.rel_clip,
            "log_scaling_n_floor": cfg.log_scaling_n_floor,
            "log_scaling_alpha": cfg.log_scaling_alpha,
            "final_logit_softcapping": cfg.final_logit_softcapping,
            "ffn_mode": cfg.ffn_mode,
            "n_routed_experts": cfg.num_experts if cfg.ffn_mode == "moe" else 0,
            "num_experts_per_tok": cfg.top_k if cfg.ffn_mode == "moe" else 0,
            "intermediate_size": (
                cfg.moe_hidden_dim if cfg.ffn_mode == "moe" else cfg.dense_concat_k * cfg.moe_hidden_dim
            ),
            "mlp_gate_softcap": cfg.gate_cap,
            "mlp_up_softcap": cfg.up_cap,
            "loop_config": {
                "core_start": c_start,
                "core_end": c_end,
                "num_passes": cfg.default_passes,
                "n_lanes": cfg.n_lanes,
                "delta_rows": cfg.delta_rows,
                "delta_dim": cfg.delta_dim,
                "delta_stop_tau": cfg.delta_stop_tau,
            },
            "source_layer_ids": list(cfg.all_source_layer_ids),
        },
    }
    (save_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2))

    cpu_miles_sd = {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()}
    hf_tensors = CompactInklingHSStateDictAdapter.to_hf(cpu_miles_sd, cfg)
    torch.save(hf_tensors, save_dir / "model_state.pt")

    if sliced_tokenizer_dir is not None:
        src_t = Path(sliced_tokenizer_dir)
        for item in src_t.iterdir():
            if item.is_file():
                shutil.copy2(item, save_dir / item.name)
