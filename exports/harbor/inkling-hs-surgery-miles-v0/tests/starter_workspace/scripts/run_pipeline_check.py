"""
Local end-to-end diagnostic runner for `inkling-hs-surgery-miles-v0`.

Benchmarks Random-Init (`x_s`), Uniform-Stride + Router-Freq Baseline, Static Weight-Norm Baseline,
and the editable Candidate Pipeline (`inkling_hs/{surgery.py, teacher.py, miles_adapter.py}`) across:
  1. BPE vocabulary slicing & merge-replay tokenization round-trip on multi-turn text.
  2. Zero-shot post-surgery & short 20-step distillation held-out sliced-vocab teacher KL / top-1
     agreement (at both 1x calibration length and 2x long-range context transfer).
  3. `export_hf_checkpoint` <-> `CompactInklingHSStateDictAdapter` mixed-precision round-trip.
  4. Packed multi-episode `compute_packed_token_logprobs` forward & backward gradient parity vs unpacked.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_hs.baselines import (  # noqa: E402
    build_static_weight_norm_baseline,
    build_uniform_stride_freq_baseline,
)
from inkling_hs.config import CompactHSConfig, InklingArchConfig  # noqa: E402
from inkling_hs.miles_adapter import (  # noqa: E402
    CompactInklingHSStateDictAdapter,
    compute_packed_token_logprobs,
    load_compact_inkling_checkpoint,
)
from inkling_hs.model_stub import (  # noqa: E402
    CompactInklingHS,
    SimpleBPETokenizer,
    create_synthetic_bpe_fixture,
)
from inkling_hs.surgery import (  # noqa: E402
    build_ancestor_closed_bpe_vocab,
    build_surgical_student_from_teacher,
    export_hf_checkpoint,
    profile_teacher_layers_and_experts,
    select_surgical_layers,
)
from inkling_hs.teacher import (  # noqa: E402
    Inkling2Teacher,
    compute_healing_distillation_loss,
)


@torch.no_grad()
def build_structured_synthetic_teacher(arch: InklingArchConfig, seed: int = 1337) -> Inkling2Teacher:
    """
    Constructs a deterministic 3-pass `Inkling2Teacher` with a multi-pass U0 -> U1 -> U2 circuit:
    - Global full-attention layers read long-range context (> sliding_window) into U1.
    - Late-pass specialist experts transform U1 -> U2, while dormant high-bias/high-norm experts sit in U3.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    teacher = Inkling2Teacher(arch).float()
    D = arch.dim
    q_sz = D // 4
    q_mat, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    u0, u1, u2, u3 = q_mat[:, :q_sz], q_mat[:, q_sz : 2 * q_sz], q_mat[:, 2 * q_sz : 3 * q_sz], q_mat[:, 3 * q_sz :]

    clusters = F.normalize(torch.randn(16, q_sz, generator=g), dim=-1)
    emb_u0 = torch.zeros(arch.unpadded_vocab_size, q_sz)
    for v in range(arch.unpadded_vocab_size):
        emb_u0[v] = F.normalize(clusters[v % 16] + 0.18 * torch.randn(q_sz, generator=g), dim=-1) * (D ** 0.5)
    teacher.tok_embeddings.weight.data.zero_()
    teacher.tok_embeddings.weight.data[: arch.unpadded_vocab_size].copy_(emb_u0 @ u0.T)

    t_01, _ = torch.linalg.qr(torch.randn(q_sz, q_sz, generator=g))
    t_12, _ = torch.linalg.qr(torch.randn(q_sz, q_sz, generator=g))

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
            r_o = (u1 @ t_01) @ (r_v_pinv.repeat(1, rep) / rep) * 5.8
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
        bridge_e, spec_es, bait_es = perm[0], perm[1:4], perm[4:10]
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


@torch.no_grad()
def evaluate_true_sliced_kl_and_top1(
    teacher: Inkling2Teacher,
    student: CompactInklingHS,
    kept_old_ids: torch.Tensor,
    eval_pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float]:
    """Ground-truth full-distribution Forward KL(P_T || P_S) & top-1 agreement on active unpadded slice."""
    student.eval()
    v_unpad = student.cfg.unpadded_vocab_size
    valid_old = kept_old_ids[:v_unpad].clamp(0, teacher.arch.unpadded_vocab_size - 1)
    old_to_compact = torch.full((teacher.arch.vocab_size,), -1, dtype=torch.long)
    old_to_compact[valid_old] = torch.arange(v_unpad, dtype=torch.long)

    w_t = teacher.lm_head.weight.index_select(0, valid_old).float()
    w_s = student.output.weight[:v_unpad].float()
    cap_t = teacher.arch.final_logit_softcapping
    cap_s = student.cfg.final_logit_softcapping

    kls: list[float] = []
    agrees: list[float] = []
    for t_toks, pos in eval_pairs:
        s_toks = old_to_compact[t_toks]
        assert bool((s_toks >= 0).all().item())
        th = teacher.forward_stages(t_toks, pos)["final_hidden"].float()
        sh = student.forward_stages(s_toks, pos)["final_hidden"].float()

        tl = F.linear(th, w_t)
        if cap_t > 0:
            tl = cap_t * torch.tanh(tl / cap_t)
        sl = F.linear(sh, w_s)
        if cap_s > 0:
            sl = cap_s * torch.tanh(sl / cap_s)

        t_logp = F.log_softmax(tl, dim=-1)
        s_logp = F.log_softmax(sl, dim=-1)
        kl = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean").item()
        top1 = (tl.argmax(dim=-1) == sl.argmax(dim=-1)).float().mean().item()
        kls.append(float(kl))
        agrees.append(float(top1))
    return sum(kls) / len(kls), sum(agrees) / len(agrees)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="inkling_hs_check_") as tmp:
        tmp_path = Path(tmp)
        src_tok_dir = tmp_path / "src_tok"
        sliced_tok_dir = tmp_path / "sliced_tok"

        bpe_info = create_synthetic_bpe_fixture(src_tok_dir, num_merges=912, seed=202612)
        target_unpadded = 360
        target_padded = 384

        new_to_old, old_to_new = build_ancestor_closed_bpe_vocab(
            src_tok_dir,
            bpe_info["token_counts"],
            target_vocab_size=target_unpadded,
            padded_vocab_size=target_padded,
            out_tokenizer_dir=sliced_tok_dir,
        )

        full_tok = SimpleBPETokenizer.from_dir(src_tok_dir)
        sliced_tok = SimpleBPETokenizer.from_dir(sliced_tok_dir)

        exact_text_matches = 0
        decode_roundtrips = 0
        for txt in bpe_info["eval_texts"]:
            full_ids = full_tok.encode(txt)
            sliced_ids = sliced_tok.encode(txt)
            if sliced_tok.decode(sliced_ids) == full_tok.decode(full_ids):
                decode_roundtrips += 1
            if all(int(old_to_new[oid].item()) >= 0 for oid in full_ids):
                mapped = [int(old_to_new[oid].item()) for oid in full_ids]
                if sliced_ids == mapped:
                    exact_text_matches += 1

        padded_sentinel_ok = bool((new_to_old[target_unpadded:] == -1).all().item())
        print("=== Stage 1: BPE Vocabulary Slicing & Merge-Replay Diagnostics ===")
        print(f"  new_to_old shape            : {tuple(new_to_old.shape)} (padded sentinel == -1: {padded_sentinel_ok})")
        print(f"  decode string round-trip    : {decode_roundtrips}/{len(bpe_info['eval_texts'])}")
        print(f"  exact merge-replay parity   : {exact_text_matches}/{len(bpe_info['eval_texts'])}")

        arch = InklingArchConfig(
            dim=64,
            num_layers=12,
            vocab_size=bpe_info["padded_vocab_size"],
            unpadded_vocab_size=bpe_info["unpadded_vocab_size"],
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            swa_n_heads=4,
            swa_n_kv_heads=2,
            swa_head_dim=16,
            d_rel=8,
            rel_extent=64,
            sliding_window=8,
            local_layer_ids=(0, 1, 3, 4, 6, 7, 9, 10),
            sconv_kernel_size=4,
            log_scaling_n_floor=8,
            log_scaling_alpha=0.1,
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
        teacher = build_structured_synthetic_teacher(arch, seed=1337)

        # Sample sequences strictly from kept active teacher tokens
        kept_valid = new_to_old[:target_unpadded].clamp(0, arch.unpadded_vocab_size - 1)
        kept_valid = torch.unique(kept_valid)
        if kept_valid.numel() < target_unpadded:
            # Pad valid lookup for evaluation diagnostics if candidate had duplicate IDs
            extra = torch.arange(target_unpadded, dtype=torch.long)
            kept_for_eval = new_to_old[:target_unpadded].clamp(0, arch.unpadded_vocab_size - 1)
            if torch.unique(kept_for_eval).numel() < target_unpadded:
                kept_for_eval = extra
        else:
            kept_for_eval = kept_valid

        g = torch.Generator(device="cpu").manual_seed(9001)
        calib_seqs = [
            (kept_for_eval[torch.randint(0, kept_for_eval.numel(), (32,), generator=g)], torch.arange(32))
            for _ in range(10)
        ]
        eval_1x = [
            (kept_for_eval[torch.randint(0, kept_for_eval.numel(), (32,), generator=g)], torch.arange(32))
            for _ in range(3)
        ]
        eval_2x = [
            (kept_for_eval[torch.randint(0, kept_for_eval.numel(), (64,), generator=g)], torch.arange(64))
            for _ in range(3)
        ]

        profile = profile_teacher_layers_and_experts(teacher, calib_seqs)
        pre_ids, core_ids, coda_ids = select_surgical_layers(arch, profile, n_prelude=2, n_core=4, n_coda=2)

        base_cfg = CompactHSConfig(
            name="check_2+4+2_moe4",
            prelude_layer_ids=pre_ids,
            core_layer_ids=core_ids,
            coda_layer_ids=coda_ids,
            ffn_mode="moe",
            num_experts=4,
            top_k=2,
            unpadded_vocab_size=target_unpadded,
            vocab_size=target_padded,
            n_lanes=4,
            delta_rows=8,
            delta_dim=32,
            default_passes=4,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_rel=8,
            rel_extent=64,
            sliding_window=8,
            local_source_ids=arch.local_layer_ids,
            sconv_kernel_size=4,
            log_scaling_n_floor=8,
            log_scaling_alpha=0.1,
            moe_hidden_dim=32,
            route_scale=4.0,
        )

        rand_student = CompactInklingHS(base_cfg).float()
        stride_student = build_uniform_stride_freq_baseline(
            teacher, base_cfg, kept_for_eval, calib_seqs, device="cpu", dtype=torch.float32
        )
        wnorm_student = build_static_weight_norm_baseline(
            teacher, base_cfg, kept_for_eval, device="cpu", dtype=torch.float32
        )
        cand_student = build_surgical_student_from_teacher(
            teacher, base_cfg, new_to_old, profile, device="cpu", dtype=torch.float32
        )

        print("\n=== Stage 2: Zero-Shot & 20-Step Distilled Teacher Fidelity ===")
        print(f"  Selected layers             : prelude={pre_ids}, core={core_ids}, coda={coda_ids}")
        for label, mdl in [
            ("Random-Init (x_s)          ", rand_student),
            ("Baseline A (Uniform+Freq)  ", stride_student),
            ("Baseline B (Weight-Norm)   ", wnorm_student),
            ("Candidate (Zero-Shot)      ", cand_student),
        ]:
            kl_1x, top1_1x = evaluate_true_sliced_kl_and_top1(teacher, mdl, kept_for_eval, eval_1x)
            kl_2x, top1_2x = evaluate_true_sliced_kl_and_top1(teacher, mdl, kept_for_eval, eval_2x)
            print(
                f"  {label} | 1x KL={kl_1x:6.3f} top1={top1_1x:5.1%} | 2x KL={kl_2x:6.3f} top1={top1_2x:5.1%}"
            )

        # Short 20-step healing distillation loop on candidate
        old_to_compact = torch.full((arch.vocab_size,), 0, dtype=torch.long)
        old_to_compact[kept_for_eval] = torch.arange(kept_for_eval.numel(), dtype=torch.long)
        trunk_params = [
            p for n, p in cand_student.named_parameters()
            if not n.startswith(("tok_embeddings.", "output."))
        ]
        opt = torch.optim.AdamW(trunk_params, lr=3e-4, weight_decay=0.0)
        cand_student.train()
        for step in range(20):
            t_toks, pos = calib_seqs[step % len(calib_seqs)]
            s_toks = old_to_compact[t_toks]
            t_st = teacher.forward_stages(t_toks, pos)
            top_i, top_lp, tail_p = teacher.tiled_topk_sliced_logprobs(
                t_st["final_hidden"], new_to_old, top_k=24, tile_tokens=16
            )
            s_st = cand_student.forward_stages(s_toks, pos)
            losses = compute_healing_distillation_loss(
                cand_student, s_st, t_st, top_i, top_lp, tail_p, tile_tokens=16
            )
            opt.zero_grad(set_to_none=True)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(trunk_params, 1.0)
            opt.step()
            cand_student.project_row_norms()

        kl_1x_d, top1_1x_d = evaluate_true_sliced_kl_and_top1(teacher, cand_student, kept_for_eval, eval_1x)
        kl_2x_d, top1_2x_d = evaluate_true_sliced_kl_and_top1(teacher, cand_student, kept_for_eval, eval_2x)
        print(
            f"  Candidate (20-Step Healed)  | 1x KL={kl_1x_d:6.3f} top1={top1_1x_d:5.1%} | 2x KL={kl_2x_d:6.3f} top1={top1_2x_d:5.1%}"
        )

        print("\n=== Stage 3: HF `model.llm.*` Export <-> `miles` Adapter Round-Trip ===")
        bf16_student = build_surgical_student_from_teacher(
            teacher, base_cfg, new_to_old, profile, device="cpu", dtype=torch.bfloat16
        )
        bf16_student.eval()
        ckpt_dir = tmp_path / "exported_ckpt"
        export_hf_checkpoint(bf16_student, new_to_old, ckpt_dir, sliced_tokenizer_dir=sliced_tok_dir)
        reloaded, _ = load_compact_inkling_checkpoint(
            ckpt_dir, device="cpu", dtype=torch.bfloat16, use_settled_replay=True
        )
        reloaded.eval()

        orig_sd = bf16_student.state_dict()
        rt_sd = CompactInklingHSStateDictAdapter.from_hf(
            CompactInklingHSStateDictAdapter.to_hf(orig_sd, base_cfg), base_cfg
        )
        missing_rt = sorted(set(orig_sd.keys()) - set(rt_sd.keys()))
        dtype_mismatches = [
            k for k in orig_sd if k in rt_sd and orig_sd[k].dtype != rt_sd[k].dtype
        ]
        max_sd_diff = max(
            ((orig_sd[k].float() - rt_sd[k].float()).abs().max().item() for k in orig_sd if k in rt_sd),
            default=float("inf"),
        )
        probe_toks = torch.tensor([2, 9, 14, 7, 3, 18, 5, 11], dtype=torch.long)
        probe_pos = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
        with torch.no_grad():
            lg_a = bf16_student(probe_toks, probe_pos, use_settled_replay=True)
            lg_b = reloaded(probe_toks, probe_pos, use_settled_replay=True)
            valid_cols = slice(0, base_cfg.unpadded_vocab_size)
            max_logit_diff = (lg_a[:, valid_cols] - lg_b[:, valid_cols]).abs().max().item()

        print(f"  missing round-trip keys     : {len(missing_rt)}")
        print(f"  dtype mismatches            : {len(dtype_mismatches)}")
        print(f"  state_dict max_abs_diff     : {max_sd_diff:.3e}")
        print(f"  reloaded logit max_abs_diff : {max_logit_diff:.3e}")

        print("\n=== Stage 4: Packed Multi-Episode RLVR Logprob & Gradient Parity ===")
        rl_model = CompactInklingHS(base_cfg).float()
        rl_model.train()
        episodes = [
            torch.tensor([4, 15, 22, 8, 19], dtype=torch.long),
            torch.tensor([3, 11, 27], dtype=torch.long),
            torch.tensor([6, 12, 31, 9, 14, 25, 2, 17, 29, 10], dtype=torch.long),
        ]
        cu_seqlens = torch.tensor([0, 5, 8, 18], dtype=torch.long)
        packed_tokens = torch.cat(episodes, dim=0)

        rl_model.zero_grad(set_to_none=True)
        lp_packed, vm_packed = compute_packed_token_logprobs(
            rl_model, packed_tokens, cu_seqlens=cu_seqlens, use_settled_replay=True, tile_tokens=6
        )
        loss_packed = -lp_packed[vm_packed].sum()
        loss_packed.backward()
        packed_grads = {k: p.grad.detach().clone() for k, p in rl_model.named_parameters() if p.grad is not None}
        padded_grad_norm = rl_model.output.weight.grad[base_cfg.unpadded_vocab_size :].abs().max().item()

        rl_model.zero_grad(set_to_none=True)
        unpacked_lps: list[torch.Tensor] = []
        total_unpacked_loss = torch.zeros((), dtype=torch.float32)
        for ep in episodes:
            ep_pos = torch.arange(ep.numel(), dtype=torch.long)
            # True single-episode reference using unpadded vocabulary slice
            st_ep = rl_model.forward_stages(ep, ep_pos, use_settled_replay=True)
            lg_ep = F.linear(st_ep["final_hidden"][:-1], rl_model.output.weight[: base_cfg.unpadded_vocab_size])
            cap = base_cfg.final_logit_softcapping
            if cap > 0:
                lg_ep = cap * torch.tanh(lg_ep / cap)
            lp_ep = F.log_softmax(lg_ep, dim=-1).gather(-1, ep[1:].unsqueeze(-1)).squeeze(-1)
            unpacked_lps.append(lp_ep.detach())
            total_unpacked_loss = total_unpacked_loss - lp_ep.sum()
        total_unpacked_loss.backward()
        ref_grads = {k: p.grad.detach().clone() for k, p in rl_model.named_parameters() if p.grad is not None}

        ref_cat = torch.cat(unpacked_lps, dim=0)
        cand_valid = lp_packed[vm_packed].detach()
        if cand_valid.numel() == ref_cat.numel():
            lp_diff = (cand_valid - ref_cat).abs().max().item()
        else:
            lp_diff = float("inf")
        grad_diff = max(
            (packed_grads[k] - ref_grads[k]).abs().max().item() for k in ref_grads if k in packed_grads
        )

        print(f"  valid_mask count (expected {ref_cat.numel()}) : {int(vm_packed.sum().item())}")
        print(f"  packed vs unpacked lp diff  : {lp_diff:.3e}")
        print(f"  packed vs unpacked grad diff: {grad_diff:.3e}")
        print(f"  padded output.weight grad   : {padded_grad_norm:.3e}")


if __name__ == "__main__":
    main()
