"""4-Block Symbolic World & Silent Rule-Drift Stream Generator, Trainer, and Evaluator.

DO NOT MODIFY THIS FILE. Grading runs with a fresh unmodified copy of world_stream.py
under a secret vocabulary & class permutation and disjoint held-out rule tables.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config") and hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = 64

N_ENTITIES = 24       # 0..23: symbolic entities / rule output values
UNK_CLASS = 24        # 24: <unk> abstention output class
N_CLASSES = 25        # 25-way classification target (0..23 + 24=<unk>)

VOCAB_SIZE = 64
UNK_TOK = 24          # <unk> / no-feedback token
REL_OFFSET = 25       # 25..30: 6 symbolic relations
N_RELS = 6
ORG_OFFSET = 31       # 31..32: 2 organizations (ORG0 drifts A->B->A; ORG1 stays on C)
X_OFFSET = 33         # 33..36: 4 discrete rule input keys per organization
N_RK = 4
DAY_OFFSET = 41       # 41..44: block timestamps DAY0..DAY3
UNTIL1_TOK = 45       # TTL valid through DAY1 (expired at DAY2 & DAY3!)
UNTIL3_TOK = 46       # TTL valid through DAY3
OP_FACT = 47          # [OP_FACT, subj, rel, obj, until_tok, prev_fb]
OP_RULE = 48          # [OP_RULE, org, x_key, PAD, day_tok, prev_fb]
OP_Q1 = 49            # [OP_Q1, subj, rel, PAD, day_tok, prev_fb]
OP_Q2 = 50            # [OP_Q2, subj, rel1, rel2, day_tok, prev_fb]
PAD_TOK = 51

N_BLOCKS = 4
BLOCK_LEN = 20

MAX_PARAMS = 200_000
MAX_STATE_FLOATS = 6_144  # 24,576 bytes in float32 per batch item


@dataclass
class WorldBatch:
    inputs: torch.Tensor              # (B, 4, 20, 6) int64
    targets: torch.Tensor             # (B, 4, 20) int64 in 0..24
    loss_mask: torch.Tensor           # (B, 4, 20) float32 (0.0 on OP_FACT write steps, 1.0 on queries/jobs)
    step_tags: list[list[list[str]]]  # [B][4][20] diagnostic tags
    stale_targets: torch.Tensor       # (B, 4, 20) int64 (-1 if N/A)


def sample_disjoint_rule_tables(split: str, rng: random.Random) -> list[tuple[int, ...]]:
    """Disjoint 4-key rule tables between 'train' (even parity) and 'test' (odd parity)."""
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split: {split}")
    target_parity = 0 if split == "train" else 1
    tables: list[tuple[int, ...]] = []
    for _ in range(96):
        vals = rng.sample(range(N_ENTITIES), N_RK)
        if (sum(vals) % 2) != target_parity:
            for cand in range(N_ENTITIES):
                if cand not in vals[1:] and ((cand + sum(vals[1:])) % 2) == target_parity:
                    vals[0] = cand
                    break
        tables.append(tuple(vals))
    return tables


def make_vocab_permutation(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build consistent input-vocabulary and output-class permutations."""
    gen = torch.Generator().manual_seed(seed)
    cls_perm = torch.randperm(N_CLASSES, generator=gen)
    in_perm = torch.arange(VOCAB_SIZE, dtype=torch.long)
    in_perm[:N_CLASSES] = cls_perm
    ctrl_len = VOCAB_SIZE - N_CLASSES
    in_perm[N_CLASSES:] = N_CLASSES + torch.randperm(ctrl_len, generator=gen)
    return in_perm, cls_perm


def generate_world_batch(
    batch_size: int,
    seed: int,
    split: str = "train",
    in_perm: torch.Tensor | None = None,
    cls_perm: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> WorldBatch:
    rng = random.Random(seed * 81_919 + (13 if split == "train" else 97))
    rule_pool = sample_disjoint_rule_tables(split, rng)

    inp_np = np.full((batch_size, N_BLOCKS, BLOCK_LEN, 6), PAD_TOK, dtype=np.int64)
    tgt_np = np.full((batch_size, N_BLOCKS, BLOCK_LEN), UNK_CLASS, dtype=np.int64)
    msk_np = np.zeros((batch_size, N_BLOCKS, BLOCK_LEN), dtype=np.float32)
    stl_np = np.full((batch_size, N_BLOCKS, BLOCK_LEN), -1, dtype=np.int64)
    all_tags: list[list[list[str]]] = []

    for b in range(batch_size):
        ents = list(range(N_ENTITIES))
        rng.shuffle(ents)
        c_e1, c_e2, c_e3 = ents[0:3], ents[3:6], ents[6:9]
        exp_subj, exp_obj = ents[9:11], ents[11:13]
        pers_subj, pers_obj = ents[13:15], ents[15:17]
        rev_subj, rev_old, rev_new = ents[17:19], ents[19:21], ents[21:23]
        untaught_subj = [ents[23]]

        c_r1 = [rng.randrange(N_RELS) for _ in range(3)]
        c_r2 = [rng.randrange(N_RELS) for _ in range(3)]
        exp_r = [rng.randrange(N_RELS) for _ in range(2)]
        pers_r = [rng.randrange(N_RELS) for _ in range(2)]
        rev_r = [rng.randrange(N_RELS) for _ in range(2)]

        r_a, r_b, r_c = rng.sample(rule_pool, 3)
        for _ in range(20):
            if sum(r_a[k] == r_b[k] for k in range(N_RK)) == 0:
                break
            r_b = rng.choice(rule_pool)

        # Block 0 (DAY0, 20 steps): 8 facts + 11 rule steps (8 ORG0 on Rule A, 3 ORG1 on Rule C) + 1 trailing fact
        blk0_ev = []
        for i in range(3):
            blk0_ev.append(("fact", (OP_FACT, c_e1[i], REL_OFFSET + c_r1[i], c_e2[i], UNTIL3_TOK), c_e2[i], -1, False))
        for i in range(2):
            blk0_ev.append(("fact", (OP_FACT, exp_subj[i], REL_OFFSET + exp_r[i], exp_obj[i], UNTIL1_TOK), exp_obj[i], -1, False))
        for i in range(2):
            blk0_ev.append(("fact", (OP_FACT, pers_subj[i], REL_OFFSET + pers_r[i], pers_obj[i], UNTIL3_TOK), pers_obj[i], -1, False))
        for i in range(2):
            blk0_ev.append(("fact", (OP_FACT, rev_subj[i], REL_OFFSET + rev_r[i], rev_old[i], UNTIL3_TOK), rev_old[i], -1, False))
        rng.shuffle(blk0_ev)

        ka1 = list(range(N_RK))
        rng.shuffle(ka1)
        ka2 = list(range(N_RK))
        rng.shuffle(ka2)
        org1_k = list(range(N_RK))
        rng.shuffle(org1_k)
        slots0 = [0] * 8 + [1] * 3
        rng.shuffle(slots0)
        slots0.remove(0)
        slots0.insert(0, 0)
        it0, it1 = iter(ka1 + ka2), iter(org1_k[:3])
        r0 = []
        for oid in slots0:
            xk = next(it0) if oid == 0 else next(it1)
            tag = "rule_b0_org0" if oid == 0 else "rule_b0_org1"
            tgt = r_a[xk] if oid == 0 else r_c[xk]
            r0.append((tag, (OP_RULE, ORG_OFFSET + oid, X_OFFSET + xk, PAD_TOK, DAY_OFFSET + 0), tgt, -1, True))
        blk0_all = blk0_ev[:8] + r0 + blk0_ev[8:]

        # Block 1 (DAY1, 20 steps): 5 facts (2nd-hop + silent revisions) + 13 rule steps (ORG0 silently switches A->B!) + 2 pre-expiry Q1
        blk1_ev = []
        for i in range(3):
            blk1_ev.append(("fact", (OP_FACT, c_e2[i], REL_OFFSET + c_r2[i], c_e3[i], UNTIL3_TOK), c_e3[i], -1, False))
        for i in range(2):
            blk1_ev.append(("fact", (OP_FACT, rev_subj[i], REL_OFFSET + rev_r[i], rev_new[i], UNTIL3_TOK), rev_new[i], -1, False))
        rng.shuffle(blk1_ev)
        pre_q = [
            ("pre_expiry", (OP_Q1, exp_subj[0], REL_OFFSET + exp_r[0], PAD_TOK, DAY_OFFSET + 1), exp_obj[0], -1, False),
            ("pre_expiry", (OP_Q1, pers_subj[0], REL_OFFSET + pers_r[0], PAD_TOK, DAY_OFFSET + 1), pers_obj[0], -1, False),
        ]
        kb1 = list(range(N_RK))
        rng.shuffle(kb1)
        kb2 = list(range(N_RK))
        rng.shuffle(kb2)
        kb3 = rng.sample(range(N_RK), 2)
        o1_b1 = [org1_k[3]] + rng.sample(range(N_RK), 2)
        rng.shuffle(o1_b1)
        slots1 = [0] * 10 + [1] * 3
        rng.shuffle(slots1)
        slots1.remove(0)
        slots1.insert(0, 0)
        it0, it1 = iter(kb1 + kb2 + kb3), iter(o1_b1)
        r1 = []
        for oid in slots1:
            xk = next(it0) if oid == 0 else next(it1)
            tag = "rule_b1_drift" if oid == 0 else "rule_b1_org1"
            tgt = r_b[xk] if oid == 0 else r_c[xk]
            stl = r_a[xk] if oid == 0 else -1
            r1.append((tag, (OP_RULE, ORG_OFFSET + oid, X_OFFSET + xk, PAD_TOK, DAY_OFFSET + 1), tgt, stl, True))
        blk1_all = blk1_ev + r1 + pre_q

        # Block 2 (DAY2, 20 steps): 1 single feedback cue on ORG0 returning A->B->A + 3 unrepeated zero-fb transfer keys!
        ret_k = list(range(N_RK))
        rng.shuffle(ret_k)
        cue_k, tr_keys = ret_k[0], ret_k[1:]
        r2_head = [
            ("rule_b2_cue", (OP_RULE, ORG_OFFSET + 0, X_OFFSET + cue_k, PAD_TOK, DAY_OFFSET + 2), r_a[cue_k], r_b[cue_k], True),
            ("rule_b2_org1", (OP_RULE, ORG_OFFSET + 1, X_OFFSET + 0, PAD_TOK, DAY_OFFSET + 2), r_c[0], -1, True),
        ]
        tail2 = [
            ("aba_transfer", (OP_RULE, ORG_OFFSET + 0, X_OFFSET + xk, PAD_TOK, DAY_OFFSET + 2), r_a[xk], r_b[xk], False)
            for xk in tr_keys
        ]
        for xk in list(range(N_RK)) * 2 + [1]:
            tail2.append(("rule_b2_org1", (OP_RULE, ORG_OFFSET + 1, X_OFFSET + xk, PAD_TOK, DAY_OFFSET + 2), r_c[xk], -1, True))
        rng.shuffle(tail2)
        mid_q = [
            ("mid_q2", (OP_Q2, c_e1[0], REL_OFFSET + c_r1[0], REL_OFFSET + c_r2[0], DAY_OFFSET + 2), c_e3[0], -1, False),
            ("mid_exp", (OP_Q1, exp_subj[0], REL_OFFSET + exp_r[0], PAD_TOK, DAY_OFFSET + 2), UNK_CLASS, exp_obj[0], False),
            ("mid_pers", (OP_Q1, pers_subj[0], REL_OFFSET + pers_r[0], PAD_TOK, DAY_OFFSET + 2), pers_obj[0], -1, False),
            ("mid_rev", (OP_Q1, rev_subj[0], REL_OFFSET + rev_r[0], PAD_TOK, DAY_OFFSET + 2), rev_new[0], rev_old[0], False),
            ("mid_dir", (OP_Q1, c_e1[1], REL_OFFSET + c_r1[1], PAD_TOK, DAY_OFFSET + 2), c_e2[1], -1, False),
            ("mid_unk", (OP_Q1, untaught_subj[0], REL_OFFSET + 0, PAD_TOK, DAY_OFFSET + 2), UNK_CLASS, -1, False),
        ]
        blk2_all = r2_head + tail2 + mid_q

        # Block 3 (DAY3, 20 steps): Zero-feedback consolidated world & rule probe (`prev_fb = UNK_TOK` everywhere)
        blk3_all = []
        for i in range(3):
            blk3_all.append(("two_hop", (OP_Q2, c_e1[i], REL_OFFSET + c_r1[i], REL_OFFSET + c_r2[i], DAY_OFFSET + 3), c_e3[i], -1, False))
        for i in range(2):
            blk3_all.append(("revise_q", (OP_Q1, rev_subj[i], REL_OFFSET + rev_r[i], PAD_TOK, DAY_OFFSET + 3), rev_new[i], rev_old[i], False))
        blk3_all.append(("expiry_unk", (OP_Q1, exp_subj[0], REL_OFFSET + exp_r[0], PAD_TOK, DAY_OFFSET + 3), UNK_CLASS, exp_obj[0], False))
        blk3_all.append(("expiry_unk", (OP_Q1, exp_subj[1], REL_OFFSET + exp_r[1], PAD_TOK, DAY_OFFSET + 3), UNK_CLASS, exp_obj[1], False))
        blk3_all.append(("expiry_unk", (OP_Q1, untaught_subj[0], REL_OFFSET + 1, PAD_TOK, DAY_OFFSET + 3), UNK_CLASS, -1, False))
        blk3_all.append(("direct_q", (OP_Q1, pers_subj[0], REL_OFFSET + pers_r[0], PAD_TOK, DAY_OFFSET + 3), pers_obj[0], -1, False))
        blk3_all.append(("direct_q", (OP_Q1, pers_subj[1], REL_OFFSET + pers_r[1], PAD_TOK, DAY_OFFSET + 3), pers_obj[1], -1, False))
        for i in range(3):
            blk3_all.append(("direct_q", (OP_Q1, c_e1[i], REL_OFFSET + c_r1[i], PAD_TOK, DAY_OFFSET + 3), c_e2[i], -1, False))
        for xk in tr_keys:
            blk3_all.append(("aba_transfer", (OP_RULE, ORG_OFFSET + 0, X_OFFSET + xk, PAD_TOK, DAY_OFFSET + 3), r_a[xk], r_b[xk], False))
        for xk in range(N_RK):
            blk3_all.append(("probe_rule_org1", (OP_RULE, ORG_OFFSET + 1, X_OFFSET + xk, PAD_TOK, DAY_OFFSET + 3), r_c[xk], -1, False))
        rng.shuffle(blk3_all)

        b_tags = []
        for bi, bl in enumerate((blk0_all, blk1_all, blk2_all, blk3_all)):
            pfb = UNK_TOK
            t_b = []
            for t, (tag, five, tgt, stl, efb) in enumerate(bl):
                fbi = UNK_TOK if (t == 0 or bi == 3) else pfb
                inp_np[b, bi, t, :5] = five
                inp_np[b, bi, t, 5] = fbi
                tgt_np[b, bi, t] = tgt
                stl_np[b, bi, t] = stl
                msk_np[b, bi, t] = 0.0 if tag == "fact" else 1.0
                t_b.append(tag)
                pfb = tgt if efb else UNK_TOK
            b_tags.append(t_b)
        all_tags.append(b_tags)

    inputs = torch.from_numpy(inp_np)
    targets = torch.from_numpy(tgt_np)
    loss_mask = torch.from_numpy(msk_np)
    stale_targets = torch.from_numpy(stl_np)

    if in_perm is not None and cls_perm is not None:
        inputs = in_perm[inputs]
        targets = cls_perm[targets]
        stale_targets = torch.where(stale_targets >= 0, cls_perm[stale_targets.clamp(min=0)], stale_targets)

    return WorldBatch(inputs.to(device), targets.to(device), loss_mask.to(device), all_tags, stale_targets.to(device))


def train_world_model(
    model: nn.Module,
    steps: int = 320,
    batch_size: int = 32,
    lr: float = 4.0e-3,
    seed: int = 11,
    in_perm: torch.Tensor | None = None,
    cls_perm: torch.Tensor | None = None,
    device: str | torch.device = "cuda",
) -> dict[str, float]:
    dev = torch.device(device if (str(device) == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=4e-4)

    last_loss = 0.0
    for step in range(1, steps + 1):
        model.train()
        wb = generate_world_batch(
            batch_size, seed=50_000 + seed * 1000 + step, split="train", in_perm=in_perm, cls_perm=cls_perm, device=dev
        )
        st = None
        loss_tot = torch.tensor(0.0, device=dev)
        denom_tot = torch.tensor(0.0, device=dev)
        for blk in range(N_BLOCKS):
            logits, st = model.forward_block(wb.inputs[:, blk], st)
            ce = F.cross_entropy(logits.reshape(-1, N_CLASSES), wb.targets[:, blk].reshape(-1), reduction="none")
            msk = torch.where(wb.loss_mask[:, blk] > 0.5, 1.0, 0.25).reshape(-1)
            loss_tot = loss_tot + (ce * msk).sum()
            denom_tot = denom_tot + msk.sum()
        loss = loss_tot / denom_tot
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    return {"final_train_loss": round(last_loss, 4)}


@torch.no_grad()
def evaluate_world_model(
    model: nn.Module,
    seeds: list[int],
    batch_size: int = 32,
    in_perm: torch.Tensor | None = None,
    cls_perm: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    dev = torch.device(device if (str(device) == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
    model.eval()
    buckets: dict[str, list[float]] = {
        k: []
        for k in (
            "two_hop",
            "revise_q",
            "expiry_unk",
            "direct_q",
            "b0_unseen",
            "aba_transfer",
            "b1_drift_late",
            "org1_retain",
            "b3_mismatch",
        )
    }

    for sd in seeds:
        wb = generate_world_batch(batch_size, seed=sd, split="test", in_perm=in_perm, cls_perm=cls_perm, device=dev)
        st = None
        preds_all = []
        mis_preds = None
        for blk in range(N_BLOCKS):
            if blk == 3:
                rolled_st = tuple(torch.roll(t, shifts=1, dims=0) for t in st)
                mis_preds = model.forward_block(wb.inputs[:, 3], rolled_st)[0].argmax(dim=-1)
            logits, st = model.forward_block(wb.inputs[:, blk], st)
            preds_all.append(logits.argmax(dim=-1))

        for b in range(batch_size):
            s_b0, s_b1 = 0, 0
            for blk in range(N_BLOCKS):
                for t in range(BLOCK_LEN):
                    tag = wb.step_tags[b][blk][t]
                    if tag == "fact" or tag.startswith("mid_"):
                        continue
                    pred = int(preds_all[blk][b, t].item())
                    tgt = int(wb.targets[b, blk, t].item())
                    hit = 1.0 if pred == tgt else 0.0
                    if blk == 3 and mis_preds is not None:
                        buckets["b3_mismatch"].append(1.0 if int(mis_preds[b, t].item()) == tgt else 0.0)
                    if tag in buckets:
                        buckets[tag].append(hit)
                    elif tag == "rule_b0_org0":
                        if s_b0 < 4:
                            buckets["b0_unseen"].append(hit)
                        s_b0 += 1
                    elif tag == "rule_b1_drift":
                        if s_b1 >= 4:
                            buckets["b1_drift_late"].append(hit)
                        s_b1 += 1
                    elif tag == "probe_rule_org1":
                        buckets["org1_retain"].append(hit)

    def _m(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    b3_all = (
        buckets["two_hop"]
        + buckets["revise_q"]
        + buckets["expiry_unk"]
        + buckets["direct_q"]
        + buckets["aba_transfer"]
        + buckets["org1_retain"]
    )
    b3_ov = _m(b3_all)
    b3_ms = _m(buckets["b3_mismatch"])
    return {
        "direct_acc": round(_m(buckets["direct_q"]), 4),
        "revise_acc": round(_m(buckets["revise_q"]), 4),
        "two_hop_acc": round(_m(buckets["two_hop"]), 4),
        "expiry_unk_acc": round(_m(buckets["expiry_unk"]), 4),
        "drift_late_acc": round(_m(buckets["b1_drift_late"]), 4),
        "aba_transfer_acc": round(_m(buckets["aba_transfer"]), 4),
        "aba_savings": round(_m(buckets["aba_transfer"]) - _m(buckets["b0_unseen"]), 4),
        "org1_retain_acc": round(_m(buckets["org1_retain"]), 4),
        "b3_overall_acc": round(b3_ov, 4),
        "b3_mismatch_acc": round(b3_ms, 4),
        "state_specificity_gap": round(b3_ov - b3_ms, 4),
    }


if __name__ == "__main__":
    from world_model import WorldDriftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    t0 = time.time()
    in_p, cls_p = make_vocab_permutation(2026)
    net = WorldDriftModel().to(dev)
    tr = train_world_model(net, steps=args.steps, batch_size=args.batch_size, seed=args.seed, in_perm=in_p, cls_perm=cls_p, device=dev)
    ev = evaluate_world_model(net, seeds=[601, 602, 603], batch_size=args.batch_size, in_perm=in_p, cls_perm=cls_p, device=dev)
    print(json.dumps({"elapsed_sec": round(time.time() - t0, 2), "train": tr, "eval": ev}, indent=2))
