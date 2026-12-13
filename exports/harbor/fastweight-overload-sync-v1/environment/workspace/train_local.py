"""Local training & constraint-verification script for 8x Subspace-Overloaded CausalFastWeightLM."""
from __future__ import annotations

import argparse
import json
import time
import torch
import torch.nn.functional as F

from models import CausalFastWeightLM

VOCAB_SIZE = 130  # 0..63: 64 keys, 64..127: 64 values, 128: SEP, 129: PAD
MAX_PARAMS = 108_000
MAX_STATE_SCALARS_PER_LAYER = 6_400
MAX_INT_STATE_SCALARS_PER_LAYER = 32


def sample_overloaded_stream(
    batch_size: int,
    noise_prob: float = 0.75,
    mode: str = "heavy_noise",  # "clean" (0.0) or "heavy_noise" (0.75)
    num_mid_chunks: int = 6,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    """8x subspace-overloaded associative-recall stream generator (64 keys in d_head = 8).

    Default layout (160 tokens = 10 chunks of 16 tokens = 8 adjacent (key, value) pairs/chunk):
    - Chunks 0, 1: Context A — 8 distinct keys in 0..39 -> values in 64..127, repeated in both chunks.
    - Chunks 2..7 (6 mid-stream chunks = 48 KV pairs):
        * With prob `1 - noise_prob`: valid Context-B update (3 novel keys in 40..63 + 1 updated
          Context-A key = 4 pairs repeated twice across both halves of the 16-token chunk).
        * With prob `noise_prob` (0.75 in training): Noisy-TV static across all 64 keys (0..63)
          paired with random values (64..127), causing severe rank-1 crosstalk in d_head = 8
          without altering ground truth.
    - Final 2 chunks: up to 16 active ground-truth query pairs in random order.
    """
    if mode == "clean":
        noise_prob = 0.0
    elif mode == "heavy_noise":
        noise_prob = 0.75

    B = batch_size
    total_chunks = 4 + num_mid_chunks
    seq_len = total_chunks * 16
    q_start = (2 + num_mid_chunks) * 16

    seq = torch.full((B, seq_len), 128, dtype=torch.long, device=device)
    gt_val = torch.full((B, 64), -1, dtype=torch.long, device=device)
    origin = torch.zeros((B, 64), dtype=torch.long, device=device)  # 0=unset, 1=A, 2=B

    keys_a = torch.rand(B, 40, device=device).argsort(dim=-1)[:, :8]
    vals_a = torch.randint(64, 128, (B, 8), device=device)
    gt_val.scatter_(1, keys_a, vals_a)
    origin.scatter_(1, keys_a, torch.ones_like(keys_a))

    for c_idx in (0, 1):
        perm = torch.rand(B, 8, device=device).argsort(dim=-1)
        seq[:, c_idx * 16 : (c_idx + 1) * 16 : 2] = keys_a.gather(1, perm)
        seq[:, c_idx * 16 + 1 : (c_idx + 1) * 16 : 2] = vals_a.gather(1, perm)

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

    query_mask[:, q_start:seq_len:2] = valid_q
    retention_mask[:, q_start:seq_len:2] = top_orig == 1
    plasticity_mask[:, q_start:seq_len:2] = top_orig == 2

    return {
        "seq": seq,
        "query_mask": query_mask,
        "retention_mask": retention_mask,
        "plasticity_mask": plasticity_mask,
    }


def verify_constraints(device: torch.device) -> dict:
    torch.manual_seed(0)
    model = CausalFastWeightLM(VOCAB_SIZE, d_model=64, n_layers=2, n_heads=8, chunk_size=16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params <= MAX_PARAMS, f"Parameter budget exceeded: {n_params} > {MAX_PARAMS}"

    B = 4
    idx1 = torch.randint(0, VOCAB_SIZE, (B, 96), device=device)
    for train_mode in (True, False):
        model.train(train_mode)
        with torch.no_grad():
            out1 = model(idx1)
            for t in (5, 15, 16, 31, 32, 63, 64):
                idx2 = idx1.clone()
                idx2[:, t + 1 :] = (idx2[:, t + 1 :] + 23) % VOCAB_SIZE
                out2 = model(idx2)
                diff = (out1[:, : t + 1] - out2[:, : t + 1]).abs().max().item()
                assert diff <= 1e-5, f"Causality violation (train={train_mode}, t={t}): {diff}"

    model.eval()
    state_sizes = []
    int_sizes = []
    with torch.no_grad():
        for T in (64, 159, 319):
            inp = torch.randint(0, VOCAB_SIZE, (B, T), device=device)
            logits_full = model(inp)
            logits_chk, states = model.forward_chunked(inp, chunk_size=16)
            chk_diff = (logits_full - logits_chk).abs().max().item()
            assert chk_diff <= 1e-4, f"forward vs forward_chunked mismatch at T={T}: {chk_diff}"
            per_layer = [sum(t.numel() // B for t in st) for st in states]
            per_int = [sum(t.numel() // B for t in st if not t.is_floating_point()) for st in states]
            for l_idx, (sz, isz) in enumerate(zip(per_layer, per_int)):
                assert sz <= MAX_STATE_SCALARS_PER_LAYER, f"Layer {l_idx} state too large: {sz}"
                assert isz <= MAX_INT_STATE_SCALARS_PER_LAYER, f"Layer {l_idx} int state too large: {isz}"
            state_sizes.append(per_layer)
            int_sizes.append(per_int)
    assert state_sizes[0] == state_sizes[1] == state_sizes[2], f"State grew with T: {state_sizes}"
    return {
        "n_params": n_params,
        "per_layer_state_scalars": state_sizes[0],
        "per_layer_int_scalars": int_sizes[0],
    }


def train_and_eval(steps: int = 2000, seed: int = 0, batch_size: int = 64) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = verify_constraints(device)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = CausalFastWeightLM(VOCAB_SIZE, d_model=64, n_layers=2, n_heads=8, chunk_size=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    t0 = time.perf_counter()
    for _ in range(steps):
        model.train()
        batch = sample_overloaded_stream(batch_size, noise_prob=0.75, mode="heavy_noise", device=device)
        seq = batch["seq"]
        qm = batch["query_mask"][:, :-1]
        logits = model(seq[:, :-1])
        loss = F.cross_entropy(logits[qm], seq[:, 1:][qm])

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    eval_out = {}
    with torch.no_grad():
        for name, em in [("clean", "clean"), ("heavy_noise", "heavy_noise")]:
            tq, cq, tr, cr, tp, cp = 0, 0, 0, 0, 0, 0
            for i in range(16):
                torch.manual_seed(15_000 + i)
                b = sample_overloaded_stream(batch_size, mode=em, device=device)
                preds = model(b["seq"][:, :-1]).argmax(dim=-1)
                corr = preds == b["seq"][:, 1:]
                qm, rm, pm = b["query_mask"][:, :-1], b["retention_mask"][:, :-1], b["plasticity_mask"][:, :-1]
                tq += int(qm.sum().item()); cq += int((corr & qm).sum().item())
                tr += int(rm.sum().item()); cr += int((corr & rm).sum().item())
                tp += int(pm.sum().item()); cp += int((corr & pm).sum().item())
            eval_out[name] = {
                "overall_acc": round(cq / max(1, tq), 4),
                "retention_acc": round(cr / max(1, tr), 4),
                "plasticity_acc": round(cp / max(1, tp), 4) if tp > 0 else None,
            }

    return {
        **info,
        "seed": seed,
        "steps": steps,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "eval": eval_out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(json.dumps(verify_constraints(dev), indent=2))
    else:
        print(json.dumps(train_and_eval(steps=args.steps, seed=args.seed), indent=2))
