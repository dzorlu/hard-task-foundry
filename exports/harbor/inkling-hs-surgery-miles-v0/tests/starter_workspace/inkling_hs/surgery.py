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
    Slices a BPE vocabulary from `tokenizer_dir` down to `target_vocab_size` active tokens
    (padded up to `padded_vocab_size`) and optionally writes the sliced tokenizer files to
    `out_tokenizer_dir`.

    Returns:
        new_to_old: [padded_vocab_size] int64 teacher token ID lookup table.
        old_to_new: [full_vocab_size] int64 student token ID lookup table (-1 for pruned IDs).
    """
    tokenizer_dir = Path(tokenizer_dir)
    tok_json = json.loads((tokenizer_dir / "tokenizer.json").read_text())
    model_sec = tok_json["model"]
    vocab: dict[str, int] = model_sec["vocab"]
    id_to_tok: dict[int, str] = {int(idx): tok for tok, idx in vocab.items()}

    merges = model_sec.get("merges", [])
    merged_products: set[int] = set()
    for m in merges:
        a, b = m.split(" ", 1) if isinstance(m, str) else (m[0], m[1])
        if (a + b) in vocab:
            merged_products.add(int(vocab[a + b]))

    added_tokens = tok_json.get("added_tokens", [])
    special_ids = {int(at["id"]) for at in added_tokens}
    tok_cfg_path = tokenizer_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tcfg = json.loads(tok_cfg_path.read_text())
        for k_id in tcfg.get("added_tokens_decoder", {}):
            special_ids.add(int(k_id))

    full_size = max(max(id_to_tok.keys(), default=0) + 1, max(special_ids, default=0) + 1, int(token_counts.numel()))
    pad_size = pad_vocab_to_multiple(target_vocab_size, 64) if padded_vocab_size is None else int(padded_vocab_size)

    kept: set[int] = set()
    for sid in sorted(special_ids):
        if sid < full_size:
            kept.add(sid)
    for bid in sorted(id_to_tok.keys()):
        if bid not in merged_products and bid not in special_ids and len(kept) < target_vocab_size:
            kept.add(bid)

    counts_cpu = token_counts.detach().cpu().float()
    if counts_cpu.numel() < full_size:
        counts_cpu = F.pad(counts_cpu, (0, full_size - counts_cpu.numel()))

    all_cands = [i for i in range(full_size) if i in id_to_tok or i in special_ids]
    ranked_ids = sorted(all_cands, key=lambda idx: (-float(counts_cpu[idx].item()), idx))
    for cand in ranked_ids:
        if len(kept) >= target_vocab_size:
            break
        kept.add(cand)

    kept_sorted = sorted(kept)[:target_vocab_size]
    kept_tensor = torch.tensor(kept_sorted, dtype=torch.long)

    new_to_old = torch.zeros(pad_size, dtype=torch.long)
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
        if (a + b) in kept_vocab_tokens:
            new_merges.append(f"{a} {b}")
    new_tok["model"]["merges"] = sorted(new_merges)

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
    Profiles `Inkling2Teacher` on calibration sequences `(tokens, positions)` and returns
    layer importance, expert importance, and calibration FFN activation buffers.
    """
    device = next(teacher.parameters()).device
    n_layers = teacher.arch.num_layers
    n_passes = teacher.arch.num_passes
    n_exp = teacher.arch.num_experts
    c_start, c_end = teacher.arch.core_start, teacher.arch.core_end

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
        counts = torch.bincount(top_idx.reshape(-1), minlength=moe.num_experts)
        exp_freq[l_id, p_idx] += counts.double()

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

        for l_id in range(c_start, c_end):
            prev_p = partial
            blocks, partial, diag = teacher.layers[l_id](blocks, partial, docs, None)
            _score_layer_visit(l_id, 0, teacher.layers[l_id], diag, prev_p)

        for l_id in range(c_end, n_layers):
            prev_p = partial
            blocks, partial, diag = teacher.layers[l_id](blocks, partial, docs)
            _score_layer_visit(l_id, 0, teacher.layers[l_id], diag, prev_p)

    denom = visit_toks.clamp_min(1.0)
    bi_per_pass = (bi_sum / denom).cpu().float()
    freq_per_pass = (exp_freq / denom.unsqueeze(-1)).cpu().float()

    return {
        "block_influence": bi_per_pass,
        "expert_importance_by_pass": freq_per_pass,
        "expert_freq_by_pass": freq_per_pass,
        "pass_max_importance": freq_per_pass[:, 0, :],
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
    """Selects `(prelude_layer_ids, core_layer_ids, coda_layer_ids)` from teacher profile."""
    bi = profile["block_influence"]

    def _pick_stage(start: int, end: int, k_keep: int) -> tuple[int, ...]:
        ranked = sorted(range(start, end), key=lambda lid: (-float(bi[lid, 0].item()), lid))
        return tuple(sorted(ranked[:k_keep]))

    return (
        _pick_stage(0, arch.core_start, n_prelude),
        _pick_stage(arch.core_start, arch.core_end, n_core),
        _pick_stage(arch.core_end, arch.num_layers, n_coda),
    )


@torch.no_grad()
def build_surgical_student_from_teacher(
    teacher: Inkling2Teacher,
    cfg: CompactHSConfig,
    new_to_old: torch.Tensor,
    profile: dict,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> CompactInklingHS:
    """Constructs a `CompactInklingHS` student initialized from `teacher` and `profile`."""
    student = CompactInklingHS(cfg).to(device=device, dtype=dtype)
    student.project_row_norms()

    student.embed_norm.weight.data = teacher.embed_norm.weight.data.float().to(device).clone()
    student.norm.weight.data = teacher.norm.weight.data.float().to(device).clone()

    full_ids = new_to_old[: cfg.vocab_size].clamp_min(0).to(
        device=teacher.tok_embeddings.weight.device, dtype=torch.long
    )
    student.tok_embeddings.weight.data.copy_(
        teacher.tok_embeddings.weight.data.index_select(0, full_ids).to(device=device, dtype=dtype)
    )
    student.output.weight.data.copy_(
        teacher.lm_head.weight.data.index_select(0, full_ids).to(device=device, dtype=dtype)
    )

    all_blocks: list[CompactHSBlock] = [*student.prelude, *student.core, *student.coda]
    for s_blk in all_blocks:
        src_id = s_blk.source_layer_id
        t_blk = teacher.layers[src_id]
        _copy_attention_and_norms(t_blk, s_blk, device, dtype)

        imp_vec = profile["pass_max_importance"][src_id]
        if cfg.ffn_mode == "moe":
            _init_pruned_moe_ffn(t_blk, s_blk, imp_vec, device, dtype)
        else:
            _init_consolidated_dense_ffn(t_blk, s_blk, imp_vec, device, dtype)

    return student


def _copy_attention_and_norms(
    t_blk: NativeInklingBlock,
    s_blk: CompactHSBlock,
    device: str | torch.device,
    dtype: torch.dtype,
) -> None:
    s_blk.attn.load_state_dict(t_blk.attn.state_dict())
    s_blk.attn.to(device=device, dtype=dtype)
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


def _init_consolidated_dense_ffn(
    t_blk: NativeInklingBlock,
    s_blk: CompactHSBlock,
    imp_vec: torch.Tensor,
    device: str | torch.device,
    dtype: torch.dtype,
) -> None:
    s_ffn = s_blk.ffn
    t_moe = t_blk.feed_forward
    k_pick = s_ffn.hidden_dim // t_moe.hidden_dim
    keep_ids = torch.topk(imp_vec, k=k_pick).indices.tolist()

    gates = [t_moe.w1[eid].data.to(device=device, dtype=torch.float32) for eid in keep_ids]
    ups = [t_moe.w3[eid].data.to(device=device, dtype=torch.float32) for eid in keep_ids]
    downs = [t_moe.w2[eid].data.to(device=device, dtype=torch.float32) for eid in keep_ids]

    s_ffn.w_gate.weight.data.copy_(torch.cat(gates, dim=0).to(dtype))
    s_ffn.w_up.weight.data.copy_(torch.cat(ups, dim=0).to(dtype))
    s_ffn.w_down.weight.data.copy_(torch.cat(downs, dim=1).to(dtype))


def export_hf_checkpoint(
    student: CompactInklingHS,
    new_to_old: torch.Tensor,
    save_dir: str | Path,
    sliced_tokenizer_dir: str | Path | None = None,
) -> None:
    """Exports `CompactInklingHS` to `save_dir` in Hugging Face `model.llm.*` checkpoint layout."""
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
            "unpadded_vocab_size": cfg.vocab_size,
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
