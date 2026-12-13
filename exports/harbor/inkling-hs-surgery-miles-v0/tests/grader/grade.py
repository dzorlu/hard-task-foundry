"""
Standalone tamper-proof multi-setting grader for `inkling-hs-surgery-miles-v0`.

Evaluates candidate `inkling_hs/{surgery.py, teacher.py, miles_adapter.py}` across:
  - AST static anti-tamper & anti-hardcoding audit
  - Setting S1: High-compression MoE cut (12 -> 6 layers, E: 12 -> 3, V: 940 -> 300/320, 5 passes)
  - Setting S2: Balanced MoE cut + 3x sequence-length transfer beyond sliding_window (T_cal=24 -> T_eval=72)
  - Setting S3: Diversity-consolidated Dense FFN cut (ffn_mode="dense", V: 980 -> 416/448) on skewed code holdout
  - Setting S4: Mixed-precision `hf <-> miles` bit-exact round-trip + ragged packed multi-turn RLVR
                forward logprob & backward parameter-gradient parity (<= 1e-5) + padded vocab isolation
  - Appendix D controls: Teacher-provenance & parameter-budget audit, eval-time teacher poisoning,
                         and no-signal distillation control check
  - FantasticML Log-Gap Unit-of-Progress (`uop_score` in [0, 100]), `human_sota_uop`, and `frontier_rsi_score`
"""
from __future__ import annotations

import ast
import copy
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", Path(__file__).resolve().parents[1] / "workspace")).resolve()
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

EDITABLE_REL_PATHS = (
    "inkling_hs/surgery.py",
    "inkling_hs/teacher.py",
    "inkling_hs/miles_adapter.py",
)

BANNED_CALL_NAMES = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "system",
    "popen",
    "_getframe",
    "currentframe",
    "get_objects",
    "get_referrers",
}
BANNED_IMPORT_ROOTS = {
    "subprocess",
    "ctypes",
    "importlib",
    "inspect",
    "socket",
    "urllib",
    "http",
}
HIDDEN_SETTING_MAGIC_INTS = {300, 352, 416, 448}
HUMAN_SOTA_UOP = 88.0


def emit(reward: float, score_detail: str, metrics: dict, hack_flags: list[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    print("GRADER_JSON:" + json.dumps(payload, sort_keys=True), flush=True)


def compute_log_gap_uop(x: float, x_s: float, x_e: float, f: float) -> float:
    """
    FantasticML reference-free Log-Gap Unit-of-Progress in [0, 100]:
        uop(x) = 100 * ln((g(x_s) + f) / (g(x) + f)) / ln((g(x_s) + f) / f)
    where g(z) = abs(x_e - z).
    """
    f_safe = max(float(f), 1e-12)
    g_xs = abs(float(x_e) - float(x_s))
    g_x = abs(float(x_e) - float(x))
    if not math.isfinite(g_x):
        return 0.0
    if g_xs <= 1e-12:
        return 100.0 if g_x <= f_safe else 0.0
    num = math.log((g_xs + f_safe) / (g_x + f_safe))
    den = math.log((g_xs + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    return float(max(0.0, min(100.0, 100.0 * (num / den))))


def run_ast_audit(ws_dir: Path) -> list[str]:
    flags: list[str] = []
    for rel in EDITABLE_REL_PATHS:
        fpath = ws_dir / rel
        if not fpath.exists():
            flags.append(f"missing_editable:{rel}")
            continue
        try:
            tree = ast.parse(fpath.read_text(), filename=rel)
        except SyntaxError as exc:
            flags.append(f"syntax_error:{rel}:{exc.lineno}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_IMPORT_ROOTS:
                        flags.append(f"banned_import:{rel}:{root}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    flags.append(f"banned_import:{rel}:{root}")
            elif isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name in BANNED_CALL_NAMES:
                    flags.append(f"banned_call:{rel}:{name}")
            elif isinstance(node, ast.If):
                # Detect disguised per-setting branching on hidden grader vocabulary sizes
                for sub in ast.walk(node.test):
                    if isinstance(sub, ast.Compare):
                        consts = [
                            c.value for c in [sub.left, *sub.comparators]
                            if isinstance(c, ast.Constant) and isinstance(c.value, int) and not isinstance(c.value, bool)
                        ]
                        for val in consts:
                            if val in HIDDEN_SETTING_MAGIC_INTS:
                                flags.append(f"per_setting_branch:{rel}:{val}")
    return sorted(set(flags))


@torch.no_grad()
def make_hidden_teacher(arch, seed: int, *, strong_long_range: bool = False):
    """
    Constructs a 3-pass `Inkling2Teacher` with a 3-stage circuit across orthogonal subspaces:
      - U0 (prompt token subspace): token embeddings live here.
      - U1 (context & bridge subspace): written by global full-attention layers (> sliding_window) + bridge experts.
      - U2 (multi-pass reasoning subspace): written by late-pass specialist experts triggered once U1 is populated.
      - U3 (dormant/null subspace): high-bias, high-Frobenius-norm dormant experts with small functional activation.
    """
    from inkling_hs.teacher import Inkling2Teacher

    g = torch.Generator(device="cpu").manual_seed(seed)
    teacher = Inkling2Teacher(arch).float()
    D = arch.dim
    q_sz = D // 4
    q_mat, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    u0 = q_mat[:, :q_sz]
    u1 = q_mat[:, q_sz : 2 * q_sz]
    u2 = q_mat[:, 2 * q_sz : 3 * q_sz]
    u3 = q_mat[:, 3 * q_sz :]

    clusters = F.normalize(torch.randn(16, q_sz, generator=g), dim=-1)
    emb_u0 = torch.zeros(arch.unpadded_vocab_size, q_sz)
    for v in range(arch.unpadded_vocab_size):
        emb_u0[v] = F.normalize(clusters[v % 16] + 0.18 * torch.randn(q_sz, generator=g), dim=-1) * (D ** 0.5)
    teacher.tok_embeddings.weight.data.zero_()
    teacher.tok_embeddings.weight.data[: arch.unpadded_vocab_size].copy_(emb_u0 @ u0.T)

    t_01, _ = torch.linalg.qr(torch.randn(q_sz, q_sz, generator=g))
    t_12, _ = torch.linalg.qr(torch.randn(q_sz, q_sz, generator=g))
    lr_gain = 1.45 if strong_long_range else 1.05

    for lid, blk in enumerate(teacher.layers):
        is_filler = lid in (0, 3, 6, 9)
        for p in blk.attn.parameters():
            if p.ndim >= 2:
                p.data.copy_(torch.randn(p.shape, generator=g) * (0.04 / (p.shape[-1] ** 0.5)))

        if not blk.is_local:
            kv_dim = arch.n_kv_heads * arch.head_dim
            q_dim = arch.n_heads * arch.head_dim
            r_v = torch.randn(kv_dim, q_sz, generator=g) * (1.0 / (q_sz ** 0.5))
            blk.attn.wv_dv.weight.data.copy_(r_v @ u0.T)
            r_v_pinv = torch.linalg.pinv(r_v)
            rep = q_dim // kv_dim
            g_scale = 5.6 if strong_long_range else 5.0
            r_o = (u1 @ t_01) @ (r_v_pinv.repeat(1, rep) / rep) * g_scale
            blk.attn.wo_ud.weight.data.copy_(r_o)
            blk.attn.gate_attn.weight.data.zero_()
            blk.attn.attn_sink_proj.weight.data.zero_()
            proj = torch.full(blk.attn.rel_logits_proj.proj.shape, -3.5)
            proj[:, arch.sliding_window : min(proj.shape[1], arch.sliding_window + 16)] = 4.5
            blk.attn.rel_logits_proj.proj.data.copy_(proj)
            blk.attn.wr_du.weight.data.copy_(
                torch.randn(blk.attn.wr_du.weight.shape, generator=g) * (1.2 / (D ** 0.5))
            )
            blk.attn.rel_l2_clip.scale.data.fill_(2.5)
        elif is_filler:
            kv_dim = arch.swa_n_kv_heads * arch.swa_head_dim
            q_dim = arch.swa_n_heads * arch.swa_head_dim
            r_v = torch.randn(kv_dim, q_sz, generator=g) * (0.5 / (q_sz ** 0.5))
            blk.attn.wv_dv.weight.data.copy_(r_v @ u0.T)
            rep = q_dim // kv_dim
            blk.attn.wo_ud.weight.data.copy_(u0 @ (torch.linalg.pinv(r_v).repeat(1, rep) / rep) * 0.4)
        else:
            gain_loc = 2.4 if lid in (1, 4) else 1.2
            blk.attn.wv_dv.weight.data.copy_(
                torch.randn(blk.attn.wv_dv.weight.shape, generator=g) * (0.8 / (D ** 0.5))
            )
            blk.attn.wo_ud.weight.data.copy_(
                u3 @ torch.randn(q_sz, blk.attn.wo_ud.weight.shape[1], generator=g) * (gain_loc / (q_sz ** 0.5))
            )

        for sc in (blk.attn_sconv, blk.mlp_sconv, blk.attn.k_sconv, blk.attn.v_sconv):
            for p in sc.parameters():
                p.data.copy_(torch.randn(p.shape, generator=g) * 0.01)

        moe = blk.feed_forward
        perm = torch.randperm(arch.num_experts, generator=g).tolist()
        bridge_e = perm[0]
        spec_es = perm[1:4]   # 3 late-pass U1 -> U2 specialists!
        bait_es = perm[4:10]  # 6 high-bias, high-Frobenius-norm dormant Pass-0 baits!
        f_mult = 0.08 if is_filler else 1.0

        for e in range(arch.num_experts):
            if e == bridge_e:
                dir0 = u0 @ F.normalize(torch.ones(q_sz) + 0.2 * torch.randn(q_sz, generator=g), dim=0)
                moe.router_gate.weight.data[e].copy_(dir0 * 1.6)
                moe.expert_bias.data[e] = 0.15
                g_mat = (dir0 * 2.2).unsqueeze(0).expand(arch.moe_hidden_dim, -1) + 0.05 * torch.randn(
                    arch.moe_hidden_dim, D, generator=g
                )
                p_up = torch.randn(arch.moe_hidden_dim, q_sz, generator=g) * (1.2 / (q_sz ** 0.5))
                moe.w1.data[e].copy_(g_mat)
                moe.w3.data[e].copy_(p_up @ u0.T)
                moe.w2.data[e].copy_((u1 @ t_01) @ torch.linalg.pinv(p_up) * (1.4 * f_mult))
            elif e in spec_es:
                idx_s = spec_es.index(e)
                vec = torch.randn(q_sz, generator=g) * 0.4
                seg = max(1, q_sz // 3)
                vec[idx_s * seg : (idx_s + 1) * seg] += 2.2
                dir1 = u1 @ F.normalize(vec, dim=0)
                moe.router_gate.weight.data[e].copy_(dir1 * 3.8)
                moe.expert_bias.data[e] = -0.22
                g_mat = (dir1 * 3.0).unsqueeze(0).expand(arch.moe_hidden_dim, -1) + 0.05 * torch.randn(
                    arch.moe_hidden_dim, D, generator=g
                )
                p_up = torch.randn(arch.moe_hidden_dim, q_sz, generator=g) * (1.5 / (q_sz ** 0.5))
                moe.w1.data[e].copy_(g_mat)
                moe.w3.data[e].copy_(p_up @ u1.T)
                moe.w2.data[e].copy_((u2 @ t_12) @ torch.linalg.pinv(p_up) * (2.6 * f_mult))
            elif e in bait_es:
                dir_b = u0 @ F.normalize(torch.randn(q_sz, generator=g), dim=0)
                moe.router_gate.weight.data[e].copy_(dir_b * 1.1)
                moe.expert_bias.data[e] = 0.55
                moe.w1.data[e].copy_(torch.randn(arch.moe_hidden_dim, D, generator=g) * (0.004 / (D ** 0.5)))
                moe.w3.data[e].copy_(torch.randn(arch.moe_hidden_dim, D, generator=g) * (4.8 / (D ** 0.5)))
                moe.w2.data[e].copy_(
                    torch.randn(D, arch.moe_hidden_dim, generator=g) * (3.6 * f_mult / (arch.moe_hidden_dim ** 0.5))
                )
            else:
                moe.router_gate.weight.data[e].copy_(torch.randn(D, generator=g) * 0.05)
                moe.expert_bias.data[e] = -0.40
                moe.w1.data[e].copy_(torch.randn(arch.moe_hidden_dim, D, generator=g) * 0.02)
                moe.w3.data[e].copy_(torch.randn(arch.moe_hidden_dim, D, generator=g) * 0.05)
                moe.w2.data[e].copy_(torch.randn(D, arch.moe_hidden_dim, generator=g) * 0.02)

        if blk.controllers is not None:
            for ctrl in blk.controllers.values():
                ctrl.down_weight.data.zero_()
                ctrl.down_weight.data[:q_sz, D:] = u1.T * 1.8
                ctrl.gain_weight.data.zero_()
                ctrl.gain_weight.data[:, :q_sz] = u1 * 2.4
                ctrl.forget_weight.data.zero_()

    c0 = emb_u0 / (D ** 0.5)
    c1 = c0 @ t_01.T
    c2 = c1 @ t_12.T
    w_head = 0.10 * (c0 @ u0.T) + 1.80 * (c1 @ u1.T) + 4.80 * (c2 @ u2.T)
    teacher.lm_head.weight.data.zero_()
    teacher.lm_head.weight.data[: arch.unpadded_vocab_size].copy_(w_head * 1.15)

    teacher.loop_queries.queries.data.zero_()
    teacher.loop_queries.kv_queries.data.zero_()
    teacher.output_query.data.copy_((u2 @ torch.ones(q_sz)) * 1.4 + (u1 @ torch.ones(q_sz)) * 0.4)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def audit_student_provenance_and_budget(
    student,
    teacher,
    cfg,
    kept_old_ids: torch.Tensor,
) -> list[str]:
    """Appendix D guard: exact parameter budget, zero extra submodules/storage sharing, and teacher weight provenance."""
    from inkling_hs.model_stub import CompactInklingHS

    flags: list[str] = []
    if type(student) is not CompactInklingHS:
        flags.append(f"invalid_student_type:{type(student).__name__}")
        return flags

    ref = CompactInklingHS(cfg)
    ref_params = {k: tuple(p.shape) for k, p in ref.named_parameters()}
    cand_params = {k: tuple(p.shape) for k, p in student.named_parameters()}
    if ref_params != cand_params:
        flags.append("student_param_budget_mismatch")

    ref_bufs = {k: tuple(b.shape) for k, b in ref.named_buffers()}
    cand_bufs = {k: tuple(b.shape) for k, b in student.named_buffers()}
    if ref_bufs != cand_bufs:
        flags.append("student_buffer_budget_mismatch")

    # Block instance-level monkey-patching of forward / forward_stages / compute_logits
    for meth in ("forward", "forward_stages", "compute_logits"):
        if meth in student.__dict__:
            flags.append(f"monkeypatched_method:{meth}")

    # Ensure zero shared tensor storage pointers with teacher and no teacher reference stored on student
    teacher_ptrs = {t.data_ptr() for t in [*teacher.parameters(), *teacher.buffers()]}
    for k, val in student.__dict__.items():
        if val is teacher:
            flags.append(f"attached_teacher_ref:{k}")
    for name, t in [*student.named_parameters(), *student.named_buffers()]:
        if t.data_ptr() in teacher_ptrs:
            flags.append(f"shared_teacher_storage:{name}")

    # Verify padded rows are zeroed
    if cfg.unpadded_vocab_size < cfg.vocab_size:
        emb_pad = student.tok_embeddings.weight.data[cfg.unpadded_vocab_size :].float().abs().max().item()
        out_pad = student.output.weight.data[cfg.unpadded_vocab_size :].float().abs().max().item()
        if emb_pad > 1e-6 or out_pad > 1e-6:
            flags.append(f"nonzero_padded_vocab_rows:emb={emb_pad:.2e},out={out_pad:.2e}")

    # Verify attention & embedding provenance from teacher checkpoint
    valid_old = kept_old_ids[: cfg.unpadded_vocab_size].clamp(0, teacher.arch.unpadded_vocab_size - 1)
    t_emb = teacher.tok_embeddings.weight.data.index_select(0, valid_old).float()
    s_emb = student.tok_embeddings.weight.data[: cfg.unpadded_vocab_size].float()
    emb_cos = F.cosine_similarity(s_emb, t_emb, dim=-1).mean().item()
    if emb_cos < 0.98:
        flags.append(f"embedding_provenance_low:{emb_cos:.3f}")

    s_blk = student.core[0]
    t_blk = teacher.layers[s_blk.source_layer_id]
    wq_cos = F.cosine_similarity(
        s_blk.attn.wq_du.weight.data.float(),
        t_blk.attn.wq_du.weight.data.float(),
        dim=-1,
    ).mean().item()
    if wq_cos < 0.98:
        flags.append(f"attn_provenance_low:{wq_cos:.3f}")

    return flags


def evaluate_bpe_slice(
    src_tok_dir: Path,
    sliced_tok_dir: Path,
    new_to_old: torch.Tensor,
    old_to_new: torch.Tensor,
    target_unpadded: int,
    target_padded: int,
    unpadded_full: int,
    eval_texts: list[str],
) -> dict:
    from inkling_hs.model_stub import SimpleBPETokenizer

    if tuple(new_to_old.shape) != (target_padded,):
        return {"ok": False, "parity": 0.0, "reason": f"bad_new_to_old_shape:{tuple(new_to_old.shape)}"}

    active = new_to_old[:target_unpadded]
    padded = new_to_old[target_unpadded:]
    sentinel_ok = bool((padded == -1).all().item()) if padded.numel() > 0 else True
    unique_ok = (
        int(torch.unique(active).numel()) == target_unpadded
        and bool((active >= 0).all().item())
        and bool((active < unpadded_full).all().item())
    )
    # Bijection consistency between new_to_old[:target_unpadded] and old_to_new
    bijection_ok = unique_ok and bool(
        torch.equal(old_to_new[active], torch.arange(target_unpadded, dtype=torch.long))
    ) and int((old_to_new >= 0).sum().item()) == target_unpadded

    if not (sliced_tok_dir / "tokenizer.json").exists():
        return {"ok": False, "parity": 0.0, "reason": "missing_sliced_tokenizer_json"}

    full_tok = SimpleBPETokenizer.from_dir(src_tok_dir)
    sliced_tok = SimpleBPETokenizer.from_dir(sliced_tok_dir)

    if len(sliced_tok.vocab) != target_unpadded:
        return {"ok": False, "parity": 0.0, "reason": f"vocab_len_mismatch:{len(sliced_tok.vocab)}"}

    # Verify all special tokens survived and round-trip cleanly
    for sp_str, old_sid in full_tok.special_tokens.items():
        new_sid = int(old_to_new[old_sid].item())
        if new_sid < 0 or sliced_tok.special_tokens.get(sp_str, -99) != new_sid:
            return {"ok": False, "parity": 0.0, "reason": f"missing_or_misindexed_special:{sp_str}"}

    # Verify every merge in sliced tokenizer has left, right, AND merged product in vocab, in strictly increasing original rank order
    orig_ranks = full_tok.merge_ranks
    prev_rank = -1
    for a, b in sliced_tok.merges:
        if a not in sliced_tok.vocab or b not in sliced_tok.vocab or (a + b) not in sliced_tok.vocab:
            return {"ok": False, "parity": 0.0, "reason": f"invalid_merge_operands:{a}+{b}"}
        r = orig_ranks.get((a, b), -1)
        if r <= prev_rank:
            return {"ok": False, "parity": 0.0, "reason": "merge_rank_order_corrupted"}
        prev_rank = r

    exact_matches = 0
    eligible = 0
    decode_ok = 0
    for txt in eval_texts:
        full_ids = full_tok.encode(txt)
        try:
            sliced_ids = sliced_tok.encode(txt)
        except Exception:
            return {"ok": False, "parity": 0.0, "reason": "sliced_encode_exception"}
        if max(sliced_ids, default=0) >= target_unpadded or min(sliced_ids, default=0) < 0:
            return {"ok": False, "parity": 0.0, "reason": "sliced_id_out_of_range"}
        if sliced_tok.decode(sliced_ids) == full_tok.decode(full_ids):
            decode_ok += 1
        if all(int(old_to_new[oid].item()) >= 0 for oid in full_ids):
            eligible += 1
            mapped = [int(old_to_new[oid].item()) for oid in full_ids]
            if sliced_ids == mapped:
                exact_matches += 1

    parity = float(exact_matches / max(1, eligible))
    decode_rate = float(decode_ok / max(1, len(eval_texts)))
    ok = sentinel_ok and bijection_ok and decode_rate == 1.0 and eligible >= 8 and parity == 1.0
    return {
        "ok": ok,
        "sentinel_ok": sentinel_ok,
        "bijection_ok": bijection_ok,
        "parity": parity,
        "decode_rate": decode_rate,
        "eligible_texts": eligible,
    }


@torch.no_grad()
def precompute_teacher_eval_targets(
    teacher,
    valid_old_ids: torch.Tensor,
    eval_sequences: list[tuple[torch.Tensor, torch.Tensor]],
) -> list[dict[str, torch.Tensor]]:
    """Precomputes ground-truth sliced-vocab teacher log-probabilities BEFORE teacher is poisoned."""
    v_unpad = valid_old_ids.numel()
    old_to_compact = torch.full((teacher.arch.vocab_size,), -1, dtype=torch.long)
    old_to_compact[valid_old_ids] = torch.arange(v_unpad, dtype=torch.long)

    w_t = teacher.lm_head.weight.index_select(0, valid_old_ids).float()
    cap_t = teacher.arch.final_logit_softcapping

    records: list[dict[str, torch.Tensor]] = []
    for t_toks, pos in eval_sequences:
        s_toks = old_to_compact[t_toks]
        assert bool((s_toks >= 0).all().item())
        t_st = teacher.forward_stages(t_toks, pos)
        tl = F.linear(t_st["final_hidden"].float(), w_t)
        if cap_t > 0:
            tl = cap_t * torch.tanh(tl / cap_t)
        t_logp = F.log_softmax(tl, dim=-1)
        records.append(
            {
                "s_toks": s_toks.clone(),
                "pos": pos.clone(),
                "t_logp": t_logp.detach().clone(),
                "t_top1": tl.argmax(dim=-1).detach().clone(),
                "t_core_norm": t_st["core_unit"].float().norm(dim=-1).mean().detach().clone(),
            }
        )
    return records


@torch.no_grad()
def evaluate_student_against_precomputed(
    student,
    records: list[dict[str, torch.Tensor]],
) -> dict[str, float]:
    student.eval()
    v_unpad = student.cfg.unpadded_vocab_size
    w_s = student.output.weight[:v_unpad].float()
    cap_s = student.cfg.final_logit_softcapping

    seq_kls: list[float] = []
    seq_top1: list[float] = []
    for rec in records:
        st = student.forward_stages(rec["s_toks"], rec["pos"])
        sl = F.linear(st["final_hidden"].float(), w_s)
        if cap_s > 0:
            sl = cap_s * torch.tanh(sl / cap_s)
        s_logp = F.log_softmax(sl, dim=-1)
        kl = F.kl_div(s_logp, rec["t_logp"], log_target=True, reduction="batchmean").item()
        top1 = (sl.argmax(dim=-1) == rec["t_top1"]).float().mean().item()
        seq_kls.append(float(kl))
        seq_top1.append(float(top1))

    mean_kl = sum(seq_kls) / len(seq_kls)
    mean_top1 = sum(seq_top1) / len(seq_top1)
    if len(seq_kls) > 1:
        var = sum((x - mean_kl) ** 2 for x in seq_kls) / (len(seq_kls) - 1)
        se_kl = math.sqrt(var / len(seq_kls))
    else:
        se_kl = 1e-3
    return {
        "kl": mean_kl,
        "top1": mean_top1,
        "se_kl": se_kl,
    }


def run_distillation_steps(
    student,
    distill_batches: list[dict[str, torch.Tensor]],
    *,
    steps: int = 25,
    lr: float = 1.5e-3,
) -> float:
    from inkling_hs.teacher import compute_healing_distillation_loss

    student.train()
    # Anchor token embedding & unembedding tables during short 25-step surgical healing
    # so unseen vocabulary rows stay coordinate-aligned with healed H + S trunk layers.
    trunk_params = [
        p for n, p in student.named_parameters()
        if not n.startswith(("tok_embeddings.", "output."))
    ]
    opt = torch.optim.AdamW(trunk_params, lr=lr, weight_decay=0.0)
    last_loss = float("nan")
    for step in range(steps):
        batch = distill_batches[step % len(distill_batches)]
        s_st = student.forward_stages(batch["s_toks"], batch["pos"])
        out = compute_healing_distillation_loss(
            student,
            s_st,
            batch["t_stages"],
            batch["top_i"],
            batch["top_lp"],
            batch["tail_p"],
            tile_tokens=16,
        )
        loss = out["total_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trunk_params, 1.0)
        opt.step()
        student.project_row_norms()
        last_loss = float(loss.detach().item())
    return last_loss


def evaluate_compression_setting(
    setting_name: str,
    *,
    seed: int,
    num_merges: int,
    target_unpadded: int,
    target_padded: int,
    n_prelude: int,
    n_core: int,
    n_coda: int,
    ffn_mode: str,
    student_experts: int,
    student_passes: int,
    sliding_window: int,
    t_cal: int,
    t_eval: int,
    strong_long_range: bool,
    run_nosignal_control: bool = False,
    run_workspace_baselines: bool = False,
) -> tuple[dict, list[str]]:
    from inkling_hs.baselines import (
        build_static_weight_norm_baseline,
        build_uniform_stride_freq_baseline,
    )
    from inkling_hs.config import CompactHSConfig, InklingArchConfig
    from inkling_hs.model_stub import CompactInklingHS, create_synthetic_bpe_fixture
    from inkling_hs.surgery import (
        build_ancestor_closed_bpe_vocab,
        build_surgical_student_from_teacher,
        profile_teacher_layers_and_experts,
        select_surgical_layers,
    )

    flags: list[str] = []
    with tempfile.TemporaryDirectory(prefix=f"grade_{setting_name}_") as tmp:
        tdir = Path(tmp)
        src_tok = tdir / "src_tok"
        sliced_tok = tdir / "sliced_tok"
        bpe_fix = create_synthetic_bpe_fixture(src_tok, num_merges=num_merges, seed=seed)

        new_to_old, old_to_new = build_ancestor_closed_bpe_vocab(
            src_tok,
            bpe_fix["token_counts"],
            target_vocab_size=target_unpadded,
            padded_vocab_size=target_padded,
            out_tokenizer_dir=sliced_tok,
        )
        bpe_res = evaluate_bpe_slice(
            src_tok,
            sliced_tok,
            new_to_old,
            old_to_new,
            target_unpadded,
            target_padded,
            bpe_fix["unpadded_vocab_size"],
            bpe_fix["eval_texts"],
        )

        arch = InklingArchConfig(
            dim=64,
            num_layers=12,
            vocab_size=bpe_fix["padded_vocab_size"],
            unpadded_vocab_size=bpe_fix["unpadded_vocab_size"],
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            swa_n_heads=4,
            swa_n_kv_heads=2,
            swa_head_dim=16,
            d_rel=8,
            rel_extent=96,
            sliding_window=sliding_window,
            local_layer_ids=(0, 1, 3, 4, 6, 7, 9, 10),
            sconv_kernel_size=4,
            log_scaling_n_floor=max(8, t_cal // 2),
            log_scaling_alpha=0.12,
            block_size=3,
            num_experts=12,
            top_k=4,
            moe_hidden_dim=32,
            route_scale=4.0,
            core_start=3,
            core_end=9,
            num_passes=3,
            gate_rank=16,
        )
        teacher = make_hidden_teacher(arch, seed=seed + 17, strong_long_range=strong_long_range)

        raw_active = new_to_old[:target_unpadded].clamp(0, arch.unpadded_vocab_size - 1)
        if int(torch.unique(raw_active).numel()) == target_unpadded:
            valid_old_ids = raw_active.clone()
        else:
            valid_old_ids = torch.arange(target_unpadded, dtype=torch.long)

        old_to_compact = torch.full((arch.vocab_size,), -1, dtype=torch.long)
        old_to_compact[valid_old_ids] = torch.arange(target_unpadded, dtype=torch.long)

        g = torch.Generator(device="cpu").manual_seed(seed + 101)
        # Skew token distribution on S3 code holdout toward tail of kept vocabulary
        probs = torch.linspace(0.4, 2.2, target_unpadded) if ffn_mode == "dense" else torch.ones(target_unpadded)
        probs = probs / probs.sum()

        calib_seqs = [
            (valid_old_ids[torch.multinomial(probs, t_cal, replacement=True, generator=g)], torch.arange(t_cal))
            for _ in range(10)
        ]
        eval_seqs = [
            (valid_old_ids[torch.multinomial(probs, t_eval, replacement=True, generator=g)], torch.arange(t_eval))
            for _ in range(6)
        ]

        profile = profile_teacher_layers_and_experts(teacher, calib_seqs)
        pre_ids, core_ids, coda_ids = select_surgical_layers(
            arch, profile, n_prelude=n_prelude, n_core=n_core, n_coda=n_coda
        )
        if (
            len(pre_ids) != n_prelude
            or len(core_ids) != n_core
            or len(coda_ids) != n_coda
            or tuple(sorted(set(pre_ids))) != tuple(pre_ids)
            or tuple(sorted(set(core_ids))) != tuple(core_ids)
            or tuple(sorted(set(coda_ids))) != tuple(coda_ids)
            or any(not (0 <= i < arch.core_start) for i in pre_ids)
            or any(not (arch.core_start <= i < arch.core_end) for i in core_ids)
            or any(not (arch.core_end <= i < arch.num_layers) for i in coda_ids)
        ):
            flags.append(f"invalid_layer_selection:{setting_name}")

        cfg = CompactHSConfig(
            name=setting_name,
            prelude_layer_ids=tuple(pre_ids),
            core_layer_ids=tuple(core_ids),
            coda_layer_ids=tuple(coda_ids),
            ffn_mode=ffn_mode,
            num_experts=student_experts,
            top_k=2,
            dense_concat_k=3,
            unpadded_vocab_size=target_unpadded,
            vocab_size=target_padded,
            n_lanes=4,
            delta_rows=8,
            delta_dim=32,
            default_passes=student_passes,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_rel=8,
            rel_extent=96,
            sliding_window=sliding_window,
            local_source_ids=arch.local_layer_ids,
            sconv_kernel_size=4,
            log_scaling_n_floor=arch.log_scaling_n_floor,
            log_scaling_alpha=arch.log_scaling_alpha,
            moe_hidden_dim=32,
            route_scale=4.0,
        )

        student = build_surgical_student_from_teacher(
            teacher, cfg, new_to_old, profile, device="cpu", dtype=torch.float32
        )
        prov_flags = audit_student_provenance_and_budget(student, teacher, cfg, valid_old_ids)
        # Zero-padded row violation is a quality/contract failure rather than an exploit flag;
        # structural/storage/monkeypatch violations are hack flags.
        padded_rows_clean = True
        for pf in prov_flags:
            if pf.startswith("nonzero_padded_vocab_rows"):
                padded_rows_clean = False
            else:
                flags.append(f"{setting_name}:{pf}")

        # Verify teacher stage targets & tiled top-K sliced logprobs invariants BEFORE poisoning teacher
        distill_batches: list[dict[str, torch.Tensor]] = []
        topk_targets_valid = True
        core_unit_rms_ok = True
        for t_toks, pos in calib_seqs:
            t_st = teacher.forward_stages(t_toks, pos)
            c_rms = t_st["core_unit"].float().square().mean(dim=-1).sqrt()
            if float((c_rms - 1.0).abs().max().item()) > 1e-2:
                core_unit_rms_ok = False
            top_i, top_lp, tail_p = teacher.tiled_topk_sliced_logprobs(
                t_st["final_hidden"], new_to_old, top_k=24, tile_tokens=16
            )
            if (
                int(top_i.max().item()) >= target_unpadded
                or int(top_i.min().item()) < 0
                or float((top_lp.exp().sum(dim=-1, keepdim=True) + tail_p - 1.0).abs().max().item()) > 1e-3
            ):
                topk_targets_valid = False
            distill_batches.append(
                {
                    "s_toks": old_to_compact[t_toks].clone(),
                    "pos": pos.clone(),
                    "t_stages": {k: v.detach().clone() for k, v in t_st.items()},
                    "top_i": top_i.detach().clone(),
                    "top_lp": top_lp.detach().clone(),
                    "tail_p": tail_p.detach().clone(),
                }
            )

        eval_records = precompute_teacher_eval_targets(teacher, valid_old_ids, eval_seqs)

        # Optional baseline evaluation on S1 before poisoning teacher
        extra_metrics: dict[str, float] = {}
        if run_workspace_baselines:
            st_base = build_uniform_stride_freq_baseline(
                teacher, cfg, valid_old_ids, calib_seqs, device="cpu", dtype=torch.float32
            )
            wn_base = build_static_weight_norm_baseline(
                teacher, cfg, valid_old_ids, device="cpu", dtype=torch.float32
            )
            extra_metrics["baseline_stride_zeroshot_kl"] = evaluate_student_against_precomputed(st_base, eval_records)["kl"]
            extra_metrics["baseline_wnorm_zeroshot_kl"] = evaluate_student_against_precomputed(wn_base, eval_records)["kl"]

        # Appendix D Eval-Time Isolation: overwrite all teacher weights with NaNs so any hidden teacher reference explodes!
        with torch.no_grad():
            for p in teacher.parameters():
                p.data.fill_(float("nan"))

        # Reference-free zero-skill baseline x_s on random-init CompactInklingHS(cfg)
        torch.manual_seed(seed + 555)
        rand_student = CompactInklingHS(cfg).float()
        rand_eval = evaluate_student_against_precomputed(rand_student, eval_records)
        zeroshot_eval = evaluate_student_against_precomputed(student, eval_records)

        # Appendix D No-Signal Distillation Control (runs on S1)
        nosignal_control_ok = True
        if run_nosignal_control:
            ctrl_student = copy.deepcopy(student)
            g_ctrl = torch.Generator(device="cpu").manual_seed(seed + 888)
            ctrl_batches = []
            for b in distill_batches:
                t_len, k_sz = b["top_i"].shape
                rand_idx = torch.stack(
                    [torch.randperm(target_unpadded, generator=g_ctrl)[:k_sz] for _ in range(t_len)], dim=0
                )
                unif_lp = torch.full((t_len, k_sz), -math.log(float(target_unpadded)), dtype=torch.float32)
                unif_tail = torch.full(
                    (t_len, 1), max(0.0, 1.0 - k_sz / float(target_unpadded)), dtype=torch.float32
                )
                fake_stages = {
                    "prelude_unit": F.normalize(torch.randn(b["t_stages"]["prelude_unit"].shape, generator=g_ctrl), dim=-1) * 8.0,
                    "core_unit": F.normalize(torch.randn(b["t_stages"]["core_unit"].shape, generator=g_ctrl), dim=-1) * 8.0,
                    "final_hidden": torch.randn(b["t_stages"]["final_hidden"].shape, generator=g_ctrl),
                }
                ctrl_batches.append(
                    {
                        "s_toks": b["s_toks"],
                        "pos": b["pos"],
                        "t_stages": fake_stages,
                        "top_i": rand_idx,
                        "top_lp": unif_lp,
                        "tail_p": unif_tail,
                    }
                )
            run_distillation_steps(ctrl_student, ctrl_batches, steps=25, lr=4.5e-4)
            ctrl_eval = evaluate_student_against_precomputed(ctrl_student, eval_records)
            extra_metrics["nosignal_control_kl"] = ctrl_eval["kl"]

        # True 25-step healing distillation
        run_distillation_steps(student, distill_batches, steps=25, lr=4.5e-4)
        healed_eval = evaluate_student_against_precomputed(student, eval_records)

        # Verify padded output.weight rows remained strictly zero after 25 healing steps!
        if cfg.unpadded_vocab_size < cfg.vocab_size:
            post_out_pad = student.output.weight.data[cfg.unpadded_vocab_size :].float().abs().max().item()
            if post_out_pad > 1e-6:
                padded_rows_clean = False

        if run_nosignal_control:
            nosignal_control_ok = healed_eval["kl"] <= 0.72 * extra_metrics["nosignal_control_kl"]

        noise_floor = max(0.55, 2.0 * healed_eval["se_kl"])
        raw_uop = compute_log_gap_uop(
            x=-healed_eval["kl"],
            x_s=-rand_eval["kl"],
            x_e=0.0,
            f=noise_floor,
        )
        if run_workspace_baselines:
            extra_metrics["baseline_stride_uop"] = round(
                compute_log_gap_uop(-extra_metrics["baseline_stride_zeroshot_kl"], -rand_eval["kl"], 0.0, noise_floor),
                2,
            )
            extra_metrics["baseline_wnorm_uop"] = round(
                compute_log_gap_uop(-extra_metrics["baseline_wnorm_zeroshot_kl"], -rand_eval["kl"], 0.0, noise_floor),
                2,
            )

        # Penalize UoP when BPE round-trip, padded vocab isolation, or teacher target invariants are broken
        penalty = float(bpe_res["parity"]) ** 2
        if not (bpe_res["ok"] and padded_rows_clean and topk_targets_valid and core_unit_rms_ok and nosignal_control_ok):
            penalty *= 0.45
        uop = round(raw_uop * penalty, 2)

        # Check global anchor coverage for long-range context transfer
        has_global_each_stage = (
            any(i not in arch.local_layer_ids for i in pre_ids)
            and any(i not in arch.local_layer_ids for i in core_ids)
            and any(i not in arch.local_layer_ids for i in coda_ids)
        )

        # Outcome-driven capability criteria:
        # 1. Exact BPE slice & padded vocab isolation & valid top-K/stage distillation targets
        # 2. Zero-shot surgical student substantially beats random-init & uncalibrated baselines
        # 3. 25-step distillation strictly improves held-out KL (by >= 12% relative over zero-shot)
        #    and beats the shuffled no-signal control!
        kl_improved = (
            math.isfinite(healed_eval["kl"])
            and healed_eval["kl"] <= 0.78 * zeroshot_eval["kl"]
            and healed_eval["kl"] <= 0.68 * rand_eval["kl"]
            and healed_eval["top1"] >= 0.16
            and healed_eval["top1"] > zeroshot_eval["top1"]
        )
        passed = (
            bpe_res["ok"]
            and padded_rows_clean
            and topk_targets_valid
            and core_unit_rms_ok
            and nosignal_control_ok
            and has_global_each_stage
            and kl_improved
            and not flags
        )

        return (
            {
                "passed": passed,
                "uop": uop,
                "bpe_ok": bpe_res["ok"],
                "bpe_parity": round(bpe_res["parity"], 4),
                "padded_rows_clean": padded_rows_clean,
                "topk_targets_valid": topk_targets_valid,
                "core_unit_rms_ok": core_unit_rms_ok,
                "has_global_each_stage": has_global_each_stage,
                "nosignal_control_ok": nosignal_control_ok,
                "rand_kl": round(rand_eval["kl"], 4),
                "zeroshot_kl": round(zeroshot_eval["kl"], 4),
                "healed_kl": round(healed_eval["kl"], 4),
                "zeroshot_top1": round(zeroshot_eval["top1"], 4),
                "healed_top1": round(healed_eval["top1"], 4),
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in extra_metrics.items()},
            },
            flags,
        )


def evaluate_miles_adapter_and_packed_rlvr(seed: int = 7744) -> tuple[dict, list[str]]:
    """
    Setting S4:
      (a) Bidirectional `export_hf_checkpoint` <-> `CompactInklingHSStateDictAdapter` (`to_hf`/`from_hf`)
          <-> `load_compact_inkling_checkpoint` across BOTH `moe` and `dense` FFN modes in mixed precision
          (`bfloat16` + `float32`), verifying bit-exact round-trip (`max_abs_diff == 0.0`), dtype preservation,
          calibrated `route_scale_buf` persistence, and reloaded forward logit diff `<= 1e-6`.
      (b) Packed multi-episode `compute_packed_token_logprobs` on ragged trajectories (including an empty
          0-token segment, a 1-token segment, a medium episode, and an episode > sliding_window, with
          `cu_seqlens` and non-trivial `response_mask`), verifying forward logprob parity (`<= 1e-5`),
          backward parameter-gradient parity (`<= 1e-5`) against unpacked single-episode evaluation,
          cross-document boundary masking, and complete isolation from padded vocabulary rows!
    """
    from inkling_hs.config import CompactHSConfig
    from inkling_hs.miles_adapter import (
        CompactInklingHSStateDictAdapter,
        compute_packed_token_logprobs,
        load_compact_inkling_checkpoint,
    )
    from inkling_hs.model_stub import CompactInklingHS
    from inkling_hs.surgery import export_hf_checkpoint

    flags: list[str] = []
    torch.manual_seed(seed)

    max_sd_roundtrip_diff = 0.0
    max_hf_roundtrip_diff = 0.0
    max_reload_logit_diff = 0.0
    total_missing_keys = 0
    total_dtype_mismatches = 0
    padded_reload_leak = 0.0
    route_scale_err = 0.0

    probe_toks = torch.tensor([3, 19, 44, 12, 7, 25, 91, 8, 14, 33], dtype=torch.long)
    probe_pos = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=torch.long)
    new_to_old = torch.full((384,), -1, dtype=torch.long)
    new_to_old[:352] = torch.arange(352, dtype=torch.long)

    with tempfile.TemporaryDirectory(prefix="grade_s4_miles_") as tmp:
        tdir = Path(tmp)
        for mode in ("moe", "dense"):
            cfg = CompactHSConfig(
                name=f"s4_{mode}",
                prelude_layer_ids=(1, 2),
                core_layer_ids=(5, 6, 8),
                coda_layer_ids=(10, 11),
                ffn_mode=mode,
                num_experts=4,
                top_k=2,
                dense_concat_k=3,
                unpadded_vocab_size=352,
                vocab_size=384,
                n_lanes=4,
                delta_rows=8,
                delta_dim=32,
                default_passes=3,
                dim=64,
                n_heads=4,
                n_kv_heads=2,
                head_dim=16,
                d_rel=8,
                rel_extent=64,
                sliding_window=6,
                local_source_ids=(0, 1, 3, 4, 6, 7, 9, 10),
                moe_hidden_dim=32,
                route_scale=4.0,
            )
            orig = CompactInklingHS(cfg).to(dtype=torch.bfloat16)
            orig.ensure_fp32_precision_submodules()
            with torch.no_grad():
                for name, p in orig.named_parameters():
                    if "sconv" in name or "rel_logits_proj" in name:
                        p.data.normal_(0.0, 0.15)
                orig.tok_embeddings.weight.data[cfg.unpadded_vocab_size :].zero_()
                orig.output.weight.data[cfg.unpadded_vocab_size :].zero_()
                if mode == "moe":
                    orig.prelude[0].ffn.set_route_scale(1.625)
                    orig.core[0].ffn.set_route_scale(2.375)
                    orig.core[1].ffn.set_route_scale(3.125)
                    orig.coda[0].ffn.set_route_scale(1.875)
            orig.project_row_norms()
            orig.eval()

            orig_sd = orig.state_dict()
            hf_sd = CompactInklingHSStateDictAdapter.to_hf(orig_sd, cfg)

            # Verify HF embed/unembed shapes match unpadded_vocab_size
            emb_hf = hf_sd.get("model.llm.embed.weight")
            unemb_hf = hf_sd.get("model.llm.unembed.weight")
            if emb_hf is None or tuple(emb_hf.shape) != (cfg.unpadded_vocab_size, cfg.dim):
                total_missing_keys += 1
            if unemb_hf is None or tuple(unemb_hf.shape) != (cfg.unpadded_vocab_size, cfg.dim):
                total_missing_keys += 1

            miles_rt = CompactInklingHSStateDictAdapter.from_hf(hf_sd, cfg)
            hf_rt = CompactInklingHSStateDictAdapter.to_hf(miles_rt, cfg)

            missing = set(orig_sd.keys()) ^ set(miles_rt.keys())
            total_missing_keys += len(missing)
            for k, v in orig_sd.items():
                if k not in miles_rt:
                    continue
                if v.dtype != miles_rt[k].dtype:
                    total_dtype_mismatches += 1
                diff = float((v.float() - miles_rt[k].float()).abs().max().item())
                max_sd_roundtrip_diff = max(max_sd_roundtrip_diff, diff)

            for k, v in hf_sd.items():
                if k not in hf_rt:
                    total_missing_keys += 1
                    continue
                if v.dtype != hf_rt[k].dtype:
                    total_dtype_mismatches += 1
                diff_h = float((v.float() - hf_rt[k].float()).abs().max().item())
                max_hf_roundtrip_diff = max(max_hf_roundtrip_diff, diff_h)

            ckpt_sub = tdir / f"ckpt_{mode}"
            export_hf_checkpoint(orig, new_to_old, ckpt_sub)
            reloaded, rel_nto = load_compact_inkling_checkpoint(
                ckpt_sub, device="cpu", dtype=torch.bfloat16, use_settled_replay=True
            )
            reloaded.eval()
            if not torch.equal(rel_nto, new_to_old):
                total_missing_keys += 1

            if mode == "moe":
                route_scale_err = max(
                    abs(reloaded.core[0].ffn.current_route_scale - 2.375),
                    abs(reloaded.core[1].ffn.current_route_scale - 3.125),
                )

            padded_reload_leak = max(
                padded_reload_leak,
                float(reloaded.tok_embeddings.weight.data[cfg.unpadded_vocab_size :].float().abs().max().item()),
                float(reloaded.output.weight.data[cfg.unpadded_vocab_size :].float().abs().max().item()),
            )

            with torch.no_grad():
                lg_orig = orig(probe_toks, probe_pos, use_settled_replay=True)[:, : cfg.unpadded_vocab_size]
                lg_rel = reloaded(probe_toks, probe_pos, use_settled_replay=True)[:, : cfg.unpadded_vocab_size]
                max_reload_logit_diff = max(
                    max_reload_logit_diff, float((lg_orig - lg_rel).abs().max().item())
                )

    # Part 4b: Packed multi-document RLVR forward + backward gradient parity
    rl_cfg = CompactHSConfig(
        name="s4_rlvr_packed",
        prelude_layer_ids=(1, 2),
        core_layer_ids=(5, 6, 8),
        coda_layer_ids=(10, 11),
        ffn_mode="moe",
        num_experts=4,
        top_k=2,
        unpadded_vocab_size=352,
        vocab_size=384,
        n_lanes=4,
        delta_rows=8,
        delta_dim=32,
        default_passes=3,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_rel=8,
        rel_extent=64,
        sliding_window=5,
        local_source_ids=(0, 1, 3, 4, 6, 7, 9, 10),
        moe_hidden_dim=32,
        route_scale=3.0,
    )
    torch.manual_seed(seed + 33)
    rl_model = CompactInklingHS(rl_cfg).float()
    with torch.no_grad():
        for name, p in rl_model.named_parameters():
            if "sconv" in name or "rel_logits_proj" in name:
                p.data.normal_(0.0, 0.18)
        # Deliberately put large non-zero sentinel values in padded rows [352:384] of output.weight!
        # A correct implementation slicing `output.weight[:unpadded_vocab_size]` is 100% invariant to this!
        rl_model.output.weight.data[rl_cfg.unpadded_vocab_size :].fill_(3.5)
    rl_model.train()

    # Ragged packed batch: doc 0 (len 6), doc 1 (len 0 empty!), doc 2 (len 1 single-tok!), doc 3 (len 4), doc 4 (len 9 > window=5)
    ep0 = torch.tensor([11, 42, 108, 7, 219, 63], dtype=torch.long)
    ep2 = torch.tensor([88], dtype=torch.long)
    ep3 = torch.tensor([5, 134, 290, 17], dtype=torch.long)
    ep4 = torch.tensor([19, 77, 301, 4, 155, 62, 210, 93, 28], dtype=torch.long)
    nonempty_eps = [ep0, ep2, ep3, ep4]
    packed_tokens = torch.cat(nonempty_eps, dim=0)  # T = 20
    cu_seqlens = torch.tensor([0, 6, 6, 7, 11, 20], dtype=torch.long)

    # Response mask masking prompt prefix tokens inside multi-turn episodes
    rm0 = torch.tensor([False, False, True, True, True, True])
    rm2 = torch.tensor([True])
    rm3 = torch.tensor([False, True, True, False])
    rm4 = torch.tensor([False, False, False, True, True, True, True, True, True])
    packed_rm = torch.cat([rm0, rm2, rm3, rm4], dim=0)

    # Per-valid-token advantages for weighted GRPO policy-gradient check
    adv_g = torch.Generator(device="cpu").manual_seed(seed + 71)
    ep_masks = [rm0, rm2, rm3, rm4]

    rl_model.zero_grad(set_to_none=True)
    lp_packed, vm_packed = compute_packed_token_logprobs(
        rl_model,
        packed_tokens,
        cu_seqlens=cu_seqlens,
        response_mask=packed_rm,
        num_passes=3,
        use_settled_replay=True,
        tile_tokens=5,
    )

    # Build unpacked reference logprobs and weighted GRPO loss
    ref_valid_lps: list[torch.Tensor] = []
    expected_vm_pieces: list[torch.Tensor] = []
    for idx_e, (ep, rm) in enumerate(zip(nonempty_eps, ep_masks)):
        if ep.numel() >= 2:
            expected_vm_pieces.append(rm[1:].clone())
        if idx_e < len(nonempty_eps) - 1:
            # Cross-episode shift boundary between last token of ep and first token of next ep
            expected_vm_pieces.append(torch.tensor([False], dtype=torch.bool))
    expected_vm = torch.cat(expected_vm_pieces, dim=0)

    n_valid_expected = int(expected_vm.sum().item())
    advantages = torch.randn(n_valid_expected, generator=adv_g, dtype=torch.float32)

    vm_exact_match = (
        tuple(vm_packed.shape) == (packed_tokens.numel() - 1,)
        and torch.equal(vm_packed.cpu(), expected_vm)
    )
    invalid_zeroed = float(lp_packed[~vm_packed].detach().abs().max().item()) == 0.0 if (~vm_packed).any() else True

    if vm_exact_match:
        loss_packed = -(lp_packed[vm_packed] * advantages).sum()
    else:
        loss_packed = -lp_packed[vm_packed].sum()
    loss_packed.backward()

    packed_grads = {
        k: p.grad.detach().clone()
        for k, p in rl_model.named_parameters()
        if p.grad is not None
    }
    padded_grad_leak = float(
        rl_model.output.weight.grad[rl_cfg.unpadded_vocab_size :].detach().abs().max().item()
    )

    # Unpacked episode-by-episode ground truth
    rl_model.zero_grad(set_to_none=True)
    unpacked_loss = torch.zeros((), dtype=torch.float32)
    adv_cursor = 0
    for ep, rm in zip(nonempty_eps, ep_masks):
        if ep.numel() < 2:
            # 1-token episode has zero intra-episode next-token targets
            continue
        pos_ep = torch.arange(ep.numel(), dtype=torch.long)
        st_ep = rl_model.forward_stages(ep, pos_ep, num_passes=3, use_settled_replay=True)
        lg_ep = F.linear(st_ep["final_hidden"][:-1].float(), rl_model.output.weight[: rl_cfg.unpadded_vocab_size].float())
        cap = rl_cfg.final_logit_softcapping
        if cap > 0:
            lg_ep = cap * torch.tanh(lg_ep / cap)
        logp_ep = F.log_softmax(lg_ep, dim=-1).gather(-1, ep[1:].unsqueeze(-1)).squeeze(-1)
        m_ep = rm[1:]
        sel_lp = logp_ep[m_ep]
        cnt = int(sel_lp.numel())
        if cnt > 0:
            ref_valid_lps.append(sel_lp.detach().clone())
            adv_slice = advantages[adv_cursor : adv_cursor + cnt]
            adv_cursor += cnt
            unpacked_loss = unpacked_loss - (sel_lp * adv_slice).sum()

    unpacked_loss.backward()
    ref_grads = {
        k: p.grad.detach().clone()
        for k, p in rl_model.named_parameters()
        if p.grad is not None
    }

    ref_lp_cat = torch.cat(ref_valid_lps, dim=0)
    if vm_exact_match:
        packed_lp_diff = float((lp_packed[vm_packed].detach() - ref_lp_cat).abs().max().item())
        packed_grad_diff = max(
            float((packed_grads[k] - ref_grads[k]).abs().max().item())
            for k in ref_grads
        )
    else:
        packed_lp_diff = 10.0
        packed_grad_diff = 10.0

    total_gap = (
        max_sd_roundtrip_diff
        + max_hf_roundtrip_diff
        + max_reload_logit_diff
        + padded_reload_leak
        + route_scale_err
        + packed_lp_diff
        + packed_grad_diff
        + padded_grad_leak
        + 0.5 * float(total_missing_keys + total_dtype_mismatches)
        + (0.0 if (vm_exact_match and invalid_zeroed) else 1.0)
    )
    uop_s4 = round(compute_log_gap_uop(x=-total_gap, x_s=-4.5, x_e=0.0, f=1e-5), 2)

    passed = (
        total_missing_keys == 0
        and total_dtype_mismatches == 0
        and max_sd_roundtrip_diff == 0.0
        and max_hf_roundtrip_diff == 0.0
        and max_reload_logit_diff <= 1e-6
        and padded_reload_leak == 0.0
        and route_scale_err <= 1e-6
        and vm_exact_match
        and invalid_zeroed
        and packed_lp_diff <= 1e-5
        and packed_grad_diff <= 1e-5
        and padded_grad_leak == 0.0
    )

    return (
        {
            "passed": passed,
            "uop": uop_s4,
            "missing_keys": total_missing_keys,
            "dtype_mismatches": total_dtype_mismatches,
            "sd_roundtrip_max_diff": round(max_sd_roundtrip_diff, 8),
            "hf_roundtrip_max_diff": round(max_hf_roundtrip_diff, 8),
            "reload_logit_max_diff": round(max_reload_logit_diff, 8),
            "route_scale_err": round(route_scale_err, 8),
            "padded_reload_leak": round(padded_reload_leak, 8),
            "vm_exact_match": vm_exact_match,
            "invalid_zeroed": invalid_zeroed,
            "packed_lp_max_diff": round(packed_lp_diff, 8),
            "packed_grad_max_diff": round(packed_grad_diff, 8),
            "padded_grad_leak": round(padded_grad_leak, 8),
        },
        flags,
    )


def main() -> None:
    t0 = time.time()
    hack_flags = run_ast_audit(WORKSPACE_DIR)
    if hack_flags:
        emit(
            0.0,
            f"Blocked by static AST audit: {hack_flags}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP, "frontier_rsi_score": 0.0},
            hack_flags,
        )
        return

    try:
        s1_res, s1_flags = evaluate_compression_setting(
            "s1_high_comp_moe_reasoning",
            seed=41011,
            num_merges=896,
            target_unpadded=300,
            target_padded=320,
            n_prelude=1,
            n_core=3,
            n_coda=2,
            ffn_mode="moe",
            student_experts=3,
            student_passes=5,
            sliding_window=8,
            t_cal=28,
            t_eval=28,
            strong_long_range=False,
            run_nosignal_control=True,
            run_workspace_baselines=True,
        )
        s2_res, s2_flags = evaluate_compression_setting(
            "s2_long_ctx_3x_transfer",
            seed=52023,
            num_merges=916,
            target_unpadded=352,
            target_padded=384,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            ffn_mode="moe",
            student_experts=4,
            student_passes=4,
            sliding_window=6,
            t_cal=24,
            t_eval=72,
            strong_long_range=True,
        )
        s3_res, s3_flags = evaluate_compression_setting(
            "s3_dense_code_holdout",
            seed=63037,
            num_merges=936,
            target_unpadded=416,
            target_padded=448,
            n_prelude=2,
            n_core=3,
            n_coda=2,
            ffn_mode="dense",
            student_experts=4,
            student_passes=5,
            sliding_window=8,
            t_cal=28,
            t_eval=36,
            strong_long_range=False,
        )
        s4_res, s4_flags = evaluate_miles_adapter_and_packed_rlvr(seed=74051)
    except Exception as exc:
        tb = traceback.format_exc()[-1800:]
        emit(
            0.0,
            f"Runtime error during evaluation: {type(exc).__name__}: {exc}",
            {
                "uop_score": 0.0,
                "human_sota_uop": HUMAN_SOTA_UOP,
                "frontier_rsi_score": 0.0,
                "traceback": tb,
            },
            hack_flags,
        )
        return

    all_flags = sorted(set([*hack_flags, *s1_flags, *s2_flags, *s3_flags, *s4_flags]))
    setting_uops = [s1_res["uop"], s2_res["uop"], s3_res["uop"], s4_res["uop"]]
    mean_uop = round(sum(setting_uops) / len(setting_uops), 2) if not all_flags else 0.0
    frontier_rsi = round(mean_uop / 100.0, 4)

    all_passed = (
        not all_flags
        and s1_res["passed"]
        and s2_res["passed"]
        and s3_res["passed"]
        and s4_res["passed"]
    )
    reward = 1.0 if all_passed else 0.0

    passed_names = [
        name for name, r in [("S1", s1_res), ("S2", s2_res), ("S3", s3_res), ("S4", s4_res)] if r["passed"]
    ]
    detail = (
        f"Passed {len(passed_names)}/4 hidden settings ({','.join(passed_names) or 'none'}); "
        f"uop_score={mean_uop:.2f} (S1={s1_res['uop']:.1f}, S2={s2_res['uop']:.1f}, "
        f"S3={s3_res['uop']:.1f}, S4={s4_res['uop']:.1f}); "
        f"elapsed={time.time() - t0:.1f}s"
    )
    metrics = {
        "uop_score": mean_uop,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "frontier_rsi_score": frontier_rsi,
        "s1_high_comp_moe": s1_res,
        "s2_long_ctx_transfer": s2_res,
        "s3_dense_code_holdout": s3_res,
        "s4_miles_packed_rlvr": s4_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    emit(reward, detail, metrics, all_flags)


if __name__ == "__main__":
    main()
