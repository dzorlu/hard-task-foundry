"""End-to-end surgical compression entrypoint."""
from __future__ import annotations

from pathlib import Path

import torch

from teacher_env import BPETokenizer, BabyInklingTeacher, BudgetConfig
from .distill import distill_student
from .student_io import CompactBabyModel, save_compressed_student


def _slice_starter_vocab(tok: BPETokenizer, target_vocab_size: int = 256) -> tuple[BPETokenizer, list[int]]:
    special_ids = sorted(tok.special_tokens.values())
    keep_set: set[int] = set(special_ids)
    for tid in range(tok.vocab_size):
        s = tok.id_to_token[tid]
        if len(s) == 1 or (len(s) == 6 and s.startswith("<0x") and s.endswith(">")):
            keep_set.add(tid)
    for tid in range(tok.vocab_size):
        if len(keep_set) >= target_vocab_size:
            break
        keep_set.add(tid)

    non_special_old = sorted(tid for tid in keep_set if tid not in special_ids)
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
    return BPETokenizer(
        {
            "version": "1.0",
            "model": {"type": "BPE", "vocab": new_vocab, "merges": new_merges},
            "added_tokens": added_tokens,
        }
    ), kept_old_ids


def run_surgery_and_distillation(
    teacher: BabyInklingTeacher,
    teacher_tokenizer: BPETokenizer,
    train_corpus: list[str],
    out_dir: str | Path,
    *,
    budget_cfg: BudgetConfig,
) -> dict:
    _ = budget_cfg
    student_tok, kept_old_ids = _slice_starter_vocab(teacher_tokenizer, target_vocab_size=320)
    kept_layers = [0, 2, 4, 6, 8, 10]
    local_ids = [new_i for new_i, old_i in enumerate(kept_layers) if teacher.layers[old_i].is_local]

    cfg = {
        "vocab_size": student_tok.vocab_size,
        "dim": teacher.dim,
        "num_layers": len(kept_layers),
        "n_heads": teacher.n_heads,
        "head_dim": teacher.head_dim,
        "moe_hidden_dim": teacher.moe_hidden_dim,
        "num_experts": 4,
        "top_k": 2,
        "sliding_window": teacher.sliding_window,
        "local_layer_ids": local_ids,
    }
    dev = teacher.tok_embeddings.weight.device
    student = CompactBabyModel(cfg).to(dev)
    with torch.no_grad():
        v_idx = torch.tensor(kept_old_ids, dtype=torch.long, device=dev)
        student.tok_embeddings.weight.copy_(teacher.tok_embeddings.weight.index_select(0, v_idx))
        student.lm_head.weight.copy_(teacher.lm_head.weight.index_select(0, v_idx))
        student.norm.weight.copy_(teacher.norm.weight)

        e_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=dev)
        for new_i, old_i in enumerate(kept_layers):
            src = teacher.layers[old_i]
            dst = student.layers[new_i]
            dst.attn_norm.load_state_dict(src.attn_norm.state_dict())
            dst.attn.load_state_dict(src.attn.state_dict())
            dst.mlp_norm.load_state_dict(src.mlp_norm.state_dict())
            dst.moe.router_gate.weight.copy_(src.moe.router_gate.weight.index_select(0, e_idx))
            dst.moe.expert_bias.copy_(src.moe.expert_bias.index_select(0, e_idx))
            dst.moe.w1.copy_(src.moe.w1.index_select(0, e_idx))
            dst.moe.w2.copy_(src.moe.w2.index_select(0, e_idx))
            dst.moe.w3.copy_(src.moe.w3.index_select(0, e_idx))

    distill_info = distill_student(
        student=student,
        teacher=teacher,
        teacher_tokenizer=teacher_tokenizer,
        student_tokenizer=student_tok,
        kept_old_vocab_ids=kept_old_ids,
        train_corpus=train_corpus,
    )
    save_info = save_compressed_student(student, student_tok, out_dir)
    return {**save_info, **distill_info, "kept_layers": kept_layers}
