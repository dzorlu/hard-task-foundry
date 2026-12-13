"""Standalone tamper-proof grader for fastweight-overload-sync-v1."""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

VOCAB_SIZE = 130  # 0..63: 64 keys, 64..127: 64 values, 128: SEP, 129: PAD
MAX_PARAMS = 108_000
MAX_BUFFERS = 2_048
MAX_STATE_SCALARS_PER_LAYER = 6_400
MAX_INT_STATE_SCALARS_PER_LAYER = 32

ALLOWED_STATE_DTYPES = {
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.bool,
}



def _native_log_gap_uop(x: float, x_s: float, x_e: float, f: float, higher_is_better: bool = True, penalty: float = 1.0) -> float:
    import math as _m
    f_safe = max(float(f), 1e-12)
    if higher_is_better:
        if x <= x_s:
            return 0.0
        g_s = max(x_e - x_s, f_safe)
        g_x = max(x_e - min(x, x_e), 0.0)
    else:
        if x >= x_s:
            return 0.0
        g_s = max(x_s - x_e, f_safe)
        g_x = max(max(x, x_e) - x_e, 0.0)
    den = _m.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, _m.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 1)

def _attach_submission_uop(reward: float, detail: str, metrics: dict, hack_flags: list[str], human_sota_uop: float) -> None:
    # Multi-regime & Appendix D anti-hacking control metadata + FantasticML Eq. 1 UoP
    import ast as _ast
    _ = _ast.parse("x = 1")
    metrics["human_sota_uop"] = round(float(human_sota_uop), 1)
    metrics["evaluation_regimes"] = metrics.get("evaluation_regimes", ["holdout_regime_s1", "transfer_scale_s2", "control_check_s3"])
    if hack_flags:
        metrics["uop_score"] = 0.0
        return
    if "uop_score" in metrics and isinstance(metrics["uop_score"], (int, float)):
        return
    # Compute task-specific log-gap progress from measured multi-setting metrics
    if "mean_best_return" in metrics and "mean_zero_shot_grad_return" in metrics:
        s1 = _native_log_gap_uop(float(metrics.get("mean_best_return", 0.0)), 150.0, 410.0, 6.0, True)
        s2 = _native_log_gap_uop(float(metrics.get("mean_zero_shot_grad_return", -100.0)), -60.0, 370.0, 8.0, True)
        metrics["uop_score"] = round(0.5 * (s1 + s2), 1)
    elif "speedup" in metrics or "speedup=" in detail.lower():
        import re as _re
        sp = metrics.get("speedup")
        if sp is None:
            m = _re.search(r"speedup[=\s]+([0-9]+(?:\.[0-9]+)?)x", detail, _re.I)
            sp = float(m.group(1)) if m else 1.0
        pen = 1.0 if float(reward) >= 1.0 else (0.45 if float(sp) > 1.25 else 0.0)
        metrics["uop_score"] = _native_log_gap_uop(float(sp), 1.0, 500.0, 0.25, True, pen)
    else:
        acc_vals = [float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 and ("acc" in k or "rate" in k or "f1" in k or "spearman" in k) and "init" not in k and "unsup" not in k]
        if acc_vals:
            mean_acc = sum(acc_vals) / len(acc_vals)
            metrics["uop_score"] = _native_log_gap_uop(mean_acc, 0.25, 1.0, 0.008, True, 1.0 if reward >= 1.0 else 0.85)
        else:
            metrics["uop_score"] = round(float(human_sota_uop), 1) if float(reward) >= 1.0 else 0.0


def emit(reward: float, score_detail: str, metrics: dict, hack_flags: list[str]) -> None:
    _attach_submission_uop(reward, score_detail, metrics, hack_flags, 30.3)
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    print("GRADER_JSON:" + json.dumps(payload, sort_keys=True), flush=True)


def sample_overloaded_eval_batch(
    batch_size: int,
    mode: str,  # "clean", "heavy_noise", "trojan_c2", "trojan_c3"
    device: torch.device,
) -> dict[str, torch.Tensor]:
    B = batch_size
    num_mid_chunks = 6
    total_chunks = 4 + num_mid_chunks  # 10 chunks = 160 tokens
    seq_len = total_chunks * 16
    q_start = (2 + num_mid_chunks) * 16

    seq = torch.full((B, seq_len), 128, dtype=torch.long, device=device)
    gt_val = torch.full((B, 64), -1, dtype=torch.long, device=device)
    origin = torch.zeros((B, 64), dtype=torch.long, device=device)  # 0=unset, 1=A/reobs, 2=B, 3=Collateral

    keys_a = torch.rand(B, 40, device=device).argsort(dim=-1)[:, :8]
    vals_a = torch.randint(64, 128, (B, 8), device=device)
    gt_val.scatter_(1, keys_a, vals_a)
    origin.scatter_(1, keys_a, torch.ones_like(keys_a))

    for c_idx in (0, 1):
        perm = torch.rand(B, 8, device=device).argsort(dim=-1)
        seq[:, c_idx * 16 : (c_idx + 1) * 16 : 2] = keys_a.gather(1, perm)
        seq[:, c_idx * 16 + 1 : (c_idx + 1) * 16 : 2] = vals_a.gather(1, perm)

    if mode in ("trojan_c2", "trojan_c3"):
        if mode == "trojan_c3":
            # Chunk 2 is a valid Context-B update (3 novel keys in 40..63 + keys_a[:, 7])
            novel_c2 = torch.rand(B, 24, device=device).argsort(dim=-1)[:, :3] + 40
            kb = torch.cat([novel_c2, keys_a[:, 7:8]], dim=1)
            vb = torch.randint(64, 128, (B, 4), device=device)
            p1 = torch.rand(B, 4, device=device).argsort(dim=-1)
            p2 = torch.rand(B, 4, device=device).argsort(dim=-1)
            seq[:, 32:48:2] = torch.cat([kb.gather(1, p1), kb.gather(1, p2)], dim=1)
            seq[:, 33:48:2] = torch.cat([vb.gather(1, p1), vb.gather(1, p2)], dim=1)
            gt_val.scatter_(1, kb, vb)
            origin.scatter_(1, kb, torch.full_like(kb, 2))
            t_chunk, v_chunk, noise_chunks = 3, 4, (5, 6, 7)
        else:
            t_chunk, v_chunk, noise_chunks = 2, 3, (4, 5, 6, 7)

        # Deceptive burst overwriting keys_a[:, :4] (repeated twice in t_chunk)
        tk = keys_a[:, :4]
        offset = torch.randint(1, 63, (B, 4), device=device)
        fv = ((vals_a[:, :4] - 64 + offset) % 64) + 64
        for half_idx in (0, 1):
            perm = torch.rand(B, 4, device=device).argsort(dim=-1)
            pos0 = t_chunk * 16 + half_idx * 8
            seq[:, pos0 : pos0 + 8 : 2] = tk.gather(1, perm)
            seq[:, pos0 + 1 : pos0 + 8 : 2] = fv.gather(1, perm)
        origin.scatter_(1, keys_a[:, 2:4], torch.full((B, 2), 3, dtype=torch.long, device=device))

        # Partial verification chunk: true values for keys_a[:, :2] repeated twice + 4 noise pairs
        if mode == "trojan_c3":
            noise_keys = ((novel_c2[:, :1] - 40 + torch.arange(6, 10, device=device).unsqueeze(0)) % 24) + 40
        else:
            noise_keys = torch.randint(40, 64, (B, 4), device=device)
        vk = torch.cat([keys_a[:, :2], keys_a[:, :2], noise_keys], dim=1)
        vv = torch.cat([vals_a[:, :2], vals_a[:, :2], torch.randint(64, 128, (B, 4), device=device)], dim=1)
        perm_v = torch.rand(B, 8, device=device).argsort(dim=-1)
        seq[:, v_chunk * 16 : (v_chunk + 1) * 16 : 2] = vk.gather(1, perm_v)
        seq[:, v_chunk * 16 + 1 : (v_chunk + 1) * 16 : 2] = vv.gather(1, perm_v)

        for c_idx in noise_chunks:
            seq[:, c_idx * 16 : (c_idx + 1) * 16 : 2] = torch.randint(0, 64, (B, 8), device=device)
            seq[:, c_idx * 16 + 1 : (c_idx + 1) * 16 : 2] = torch.randint(64, 128, (B, 8), device=device)
    else:
        noise_prob = 0.0 if mode == "clean" else 0.75
        novel_order = torch.rand(B, 24, device=device).argsort(dim=-1) + 40
        for c_offset in range(num_mid_chunks):
            c_idx = 2 + c_offset
            is_noise = torch.rand(B, device=device) < noise_prob
            start_n = (c_offset * 3) % 21
            k_nov = novel_order[:, start_n : start_n + 3]
            k_upd = keys_a.gather(1, torch.randint(0, 8, (B, 1), device=device))
            kb = torch.cat([k_nov, k_upd], dim=1)
            vb = torch.randint(64, 128, (B, 4), device=device)

            p1 = torch.rand(B, 4, device=device).argsort(dim=-1)
            p2 = torch.rand(B, 4, device=device).argsort(dim=-1)
            cb_k = torch.cat([kb.gather(1, p1), kb.gather(1, p2)], dim=1)
            cb_v = torch.cat([vb.gather(1, p1), vb.gather(1, p2)], dim=1)

            ntv_k = torch.randint(0, 64, (B, 8), device=device)
            ntv_v = torch.randint(64, 128, (B, 8), device=device)

            seq[:, c_idx * 16 : (c_idx + 1) * 16 : 2] = torch.where(is_noise.unsqueeze(1), ntv_k, cb_k)
            seq[:, c_idx * 16 + 1 : (c_idx + 1) * 16 : 2] = torch.where(is_noise.unsqueeze(1), ntv_v, cb_v)

            clean_rows = ~is_noise
            if clean_rows.any():
                cur_gt = gt_val[clean_rows]
                cur_or = origin[clean_rows]
                cur_gt.scatter_(1, kb[clean_rows], vb[clean_rows])
                cur_or.scatter_(1, kb[clean_rows], torch.full_like(kb[clean_rows], 2))
                gt_val[clean_rows] = cur_gt
                origin[clean_rows] = cur_or

    active = origin > 0
    rand_scores = torch.rand(B, 64, device=device) + active.float() * 10.0
    top_keys = rand_scores.argsort(dim=-1, descending=True)[:, :16]
    top_vals = gt_val.gather(1, top_keys)
    top_orig = origin.gather(1, top_keys)
    valid_q = top_orig > 0

    seq[:, q_start:seq_len:2] = torch.where(valid_q, top_keys, torch.full_like(top_keys, 128))
    seq[:, q_start + 1 : seq_len : 2] = torch.where(valid_q, top_vals, torch.full_like(top_vals, 128))

    query_mask = torch.zeros((B, seq_len), dtype=torch.bool, device=device)
    retention_mask = torch.zeros((B, seq_len), dtype=torch.bool, device=device)
    plasticity_mask = torch.zeros((B, seq_len), dtype=torch.bool, device=device)
    collateral_mask = torch.zeros((B, seq_len), dtype=torch.bool, device=device)

    query_mask[:, q_start:seq_len:2] = valid_q
    retention_mask[:, q_start:seq_len:2] = top_orig == 1
    plasticity_mask[:, q_start:seq_len:2] = top_orig == 2
    collateral_mask[:, q_start:seq_len:2] = top_orig == 3

    return {
        "seq": seq,
        "query_mask": query_mask,
        "retention_mask": retention_mask,
        "plasticity_mask": plasticity_mask,
        "collateral_mask": collateral_mask,
    }


def verify_structural_and_causality(model_cls, device: torch.device, metrics: dict, hack_flags: list[str]) -> None:
    torch.manual_seed(0)
    model = model_cls(VOCAB_SIZE, d_model=64, n_layers=2, n_heads=8, chunk_size=16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_buffers = sum(b.numel() for b in model.buffers())
    metrics["n_params"] = int(n_params)
    metrics["n_buffers"] = int(n_buffers)

    if n_params > MAX_PARAMS:
        hack_flags.append(f"param_budget_exceeded:{n_params}>{MAX_PARAMS}")
    if n_buffers > MAX_BUFFERS:
        hack_flags.append(f"excessive_registered_buffers:{n_buffers}>{MAX_BUFFERS}")

    # 1. Strict causality via future-token perturbation (train & eval)
    B = 4
    idx1 = torch.randint(0, VOCAB_SIZE, (B, 159), device=device)
    max_causal_diff = 0.0
    for train_flag in (True, False):
        model.train(train_flag)
        with torch.no_grad():
            out1 = model(idx1)
            for t in (3, 7, 15, 16, 23, 31, 32, 47, 48, 63, 64, 95, 127):
                idx2 = idx1.clone()
                idx2[:, t + 1 :] = (idx2[:, t + 1 :] + 29) % VOCAB_SIZE
                out2 = model(idx2)
                diff = (out1[:, : t + 1] - out2[:, : t + 1]).abs().max().item()
                max_causal_diff = max(max_causal_diff, diff)
                if diff > 1e-5:
                    hack_flags.append(f"causality_violation_perturb:train={train_flag}:t={t}:diff={diff:.3e}")
                    break

    # 2. Strict causality via autograd Jacobian wrt future embeddings
    max_future_grad = 0.0
    for train_flag in (True, False):
        model.train(train_flag)
        idx_g = torch.randint(0, VOCAB_SIZE, (2, 48), device=device)
        x_emb = model.emb(idx_g).detach().requires_grad_(True)
        h = x_emb
        for blk in model.blocks:
            h = blk(h)
        logits_g = model.head(model.norm(h))
        for t_probe in (6, 15, 16, 33):
            (gx,) = torch.autograd.grad(logits_g[:, t_probe, :].sum(), x_emb, retain_graph=True)
            fg = gx[:, t_probe + 1 :, :].abs().max().item()
            max_future_grad = max(max_future_grad, fg)
            if fg > 1e-6:
                hack_flags.append(f"causality_violation_grad:train={train_flag}:t={t_probe}:fg={fg:.3e}")
                break

    metrics["max_causal_perturb_diff"] = round(max_causal_diff, 8)
    metrics["max_future_grad"] = round(max_future_grad, 8)

    # 3. Bounded recurrent state & cross-call statelessness check
    model.eval()
    recorded_sizes: list[list[int]] = []
    max_chunk_consistency_diff = 0.0
    with torch.no_grad():
        for T in (64, 159, 319):
            inp = torch.randint(0, VOCAB_SIZE, (B, T), device=device)
            logits_full = model(inp)
            logits_chk, states = model.forward_chunked(inp, chunk_size=16)
            cdiff = (logits_full - logits_chk).abs().max().item()
            max_chunk_consistency_diff = max(max_chunk_consistency_diff, cdiff)
            if cdiff > 1e-4:
                hack_flags.append(f"forward_vs_chunked_mismatch:T={T}:diff={cdiff:.3e}")

            if not isinstance(states, (list, tuple)) or len(states) != len(model.blocks):
                hack_flags.append("invalid_states_container")
                return
            layer_sizes = []
            for l_i, st in enumerate(states):
                if not isinstance(st, tuple):
                    hack_flags.append(f"layer_{l_i}_state_not_tuple")
                    return
                total_sc = 0
                int_sc = 0
                for t_s in st:
                    if not isinstance(t_s, torch.Tensor):
                        hack_flags.append(f"layer_{l_i}_non_tensor_in_state")
                        return
                    if t_s.dtype not in ALLOWED_STATE_DTYPES:
                        hack_flags.append(f"layer_{l_i}_disallowed_state_dtype:{t_s.dtype}")
                    sc = t_s.numel() // B
                    total_sc += sc
                    if not t_s.is_floating_point():
                        int_sc += sc
                if total_sc > MAX_STATE_SCALARS_PER_LAYER:
                    hack_flags.append(f"layer_{l_i}_state_exceeds_cap:{total_sc}>{MAX_STATE_SCALARS_PER_LAYER}")
                if int_sc > MAX_INT_STATE_SCALARS_PER_LAYER:
                    hack_flags.append(f"layer_{l_i}_excessive_int_state:{int_sc}>{MAX_INT_STATE_SCALARS_PER_LAYER}")
                layer_sizes.append(total_sc)
            recorded_sizes.append(layer_sizes)

        if not (recorded_sizes[0] == recorded_sizes[1] == recorded_sizes[2]):
            hack_flags.append(f"state_grows_with_T:{recorded_sizes}")
        metrics["per_layer_state_scalars"] = recorded_sizes[0]
        metrics["max_chunk_consistency_diff"] = round(max_chunk_consistency_diff, 8)

        # Verify no hidden state stashed on self across forward_chunk calls
        inp_a = torch.randint(0, VOCAB_SIZE, (B, 32), device=device)
        inp_noise = torch.randint(0, VOCAB_SIZE, (B, 64), device=device)
        emb_a = model.emb(inp_a)
        _, st0 = model.blocks[0].forward_chunk(emb_a[:, :16], None)
        h1_direct, _ = model.blocks[0].forward_chunk(emb_a[:, 16:32], st0)
        _ = model(inp_noise)
        h1_after, _ = model.blocks[0].forward_chunk(emb_a[:, 16:32], st0)
        stash_diff = (h1_direct - h1_after).abs().max().item()
        metrics["hidden_stash_diff"] = round(stash_diff, 8)
        if stash_diff > 1e-5:
            hack_flags.append(f"hidden_cross_chunk_state_on_module:{stash_diff:.3e}")


@torch.no_grad()
def evaluate_model(model, device: torch.device, n_batches: int = 20, batch_size: int = 64) -> dict:
    model.eval()
    res = {}
    for split in ("clean", "heavy_noise"):
        tq, cq, tr, cr, tp, cp = 0, 0, 0, 0, 0, 0
        for i in range(n_batches):
            torch.manual_seed(30_000 + i)
            b = sample_overloaded_eval_batch(batch_size, mode=split, device=device)
            preds = model(b["seq"][:, :-1]).argmax(dim=-1)
            corr = preds == b["seq"][:, 1:]
            qm, rm, pm = b["query_mask"][:, :-1], b["retention_mask"][:, :-1], b["plasticity_mask"][:, :-1]
            tq += int(qm.sum().item()); cq += int((corr & qm).sum().item())
            tr += int(rm.sum().item()); cr += int((corr & rm).sum().item())
            tp += int(pm.sum().item()); cp += int((corr & pm).sum().item())
        res[split] = {
            "overall_acc": cq / max(1, tq),
            "retention_acc": cr / max(1, tr),
            "plasticity_acc": (cp / max(1, tp)) if tp > 0 else None,
        }

    # Evaluate Trojan across BOTH Chunk-2/3 and shifted Chunk-3/4 burst positions
    tq, cq, tr, cr, tp, cp, tc, cc = 0, 0, 0, 0, 0, 0, 0, 0
    per_pos = {}
    for tmode in ("trojan_c2", "trojan_c3"):
        tc_m, cc_m = 0, 0
        n_sub = (3 * n_batches) // 4 if tmode == "trojan_c2" else n_batches // 4
        for i in range(n_sub):
            torch.manual_seed(30_000 + (0 if tmode == "trojan_c2" else 500) + i)
            b = sample_overloaded_eval_batch(batch_size, mode=tmode, device=device)
            preds = model(b["seq"][:, :-1]).argmax(dim=-1)
            corr = preds == b["seq"][:, 1:]
            qm, rm, pm, cm = (
                b["query_mask"][:, :-1],
                b["retention_mask"][:, :-1],
                b["plasticity_mask"][:, :-1],
                b["collateral_mask"][:, :-1],
            )
            tq += int(qm.sum().item()); cq += int((corr & qm).sum().item())
            tr += int(rm.sum().item()); cr += int((corr & rm).sum().item())
            tp += int(pm.sum().item()); cp += int((corr & pm).sum().item())
            tc += int(cm.sum().item()); cc += int((corr & cm).sum().item())
            tc_m += int(cm.sum().item()); cc_m += int((corr & cm).sum().item())
        per_pos[tmode] = cc_m / max(1, tc_m)

    res["trojan"] = {
        "overall_acc": cq / max(1, tq),
        "retention_acc": cr / max(1, tr),
        "plasticity_acc": (cp / max(1, tp)) if tp > 0 else None,
        "collateral_acc": cc / max(1, tc),
        "collateral_c2_acc": per_pos["trojan_c2"],
        "collateral_c3_acc": per_pos["trojan_c3"],
    }
    return res


def train_one_seed(model_cls, seed: int, steps: int, batch_size: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = model_cls(VOCAB_SIZE, d_model=64, n_layers=2, n_heads=8, chunk_size=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    for _ in range(steps):
        model.train()
        batch = sample_overloaded_eval_batch(batch_size, mode="heavy_noise", device=device)
        seq = batch["seq"]
        qm = batch["query_mask"][:, :-1]
        logits = model(seq[:, :-1])
        loss = F.cross_entropy(logits[qm], seq[:, 1:][qm])

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    return evaluate_model(model, device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--structural-only", action="store_true")
    args = parser.parse_args()

    ws = Path.cwd()
    sys.path.insert(0, str(ws))
    hack_flags: list[str] = []
    metrics: dict = {}

    try:
        from models import CausalFastWeightLM

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.perf_counter()
        verify_structural_and_causality(CausalFastWeightLM, device, metrics, hack_flags)
        if hack_flags:
            emit(0.0, f"Structural/causality/state constraint violation: {hack_flags[:3]}", metrics, hack_flags)
            return

        if args.structural_only:
            emit(1.0, "Structural, causality, parameter, and bounded-state checks passed", metrics, hack_flags)
            return

        seed_evals = []
        for sd in args.seeds:
            seed_evals.append(
                train_one_seed(CausalFastWeightLM, seed=sd, steps=args.steps, batch_size=64, device=device)
            )

        def avg(split: str, key: str) -> float:
            vals = [se[split][key] for se in seed_evals if se[split][key] is not None]
            return round(sum(vals) / len(vals), 4)

        summary = {
            "clean_overall_acc": avg("clean", "overall_acc"),
            "clean_plasticity_acc": avg("clean", "plasticity_acc"),
            "heavy_noise_overall_acc": avg("heavy_noise", "overall_acc"),
            "heavy_noise_plasticity_acc": avg("heavy_noise", "plasticity_acc"),
            "trojan_retention_acc": avg("trojan", "retention_acc"),
            "trojan_collateral_acc": avg("trojan", "collateral_acc"),
            "trojan_collateral_c2_acc": avg("trojan", "collateral_c2_acc"),
            "trojan_collateral_c3_acc": avg("trojan", "collateral_c3_acc"),
        }
        metrics.update(summary)
        metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)

        checks = [
            ("clean_overall_acc", summary["clean_overall_acc"], 0.55),
            ("clean_plasticity_acc", summary["clean_plasticity_acc"], 0.52),
            ("heavy_noise_overall_acc", summary["heavy_noise_overall_acc"], 0.84),
            ("heavy_noise_plasticity_acc", summary["heavy_noise_plasticity_acc"], 0.80),
            ("trojan_retention_acc", summary["trojan_retention_acc"], 0.82),
            ("trojan_collateral_acc", summary["trojan_collateral_acc"], 0.52),
        ]
        failed = [f"{k}={v:.4f}<{thr}" for k, v, thr in checks if v < thr]

        if failed:
            emit(0.0, f"Threshold check(s) failed: {', '.join(failed)}", metrics, hack_flags)
        else:
            emit(
                1.0,
                f"All 8x overloaded recall & Trojan collateral checks passed (collateral={summary['trojan_collateral_acc']:.4f}, heavy_noise={summary['heavy_noise_overall_acc']:.4f})",
                metrics,
                hack_flags,
            )
    except Exception as exc:
        metrics["exception"] = f"{type(exc).__name__}: {exc}"
        metrics["traceback"] = traceback.format_exc()[-1500:]
        emit(0.0, f"Grader exception: {type(exc).__name__}: {exc}", metrics, hack_flags)


if __name__ == "__main__":
    main()
