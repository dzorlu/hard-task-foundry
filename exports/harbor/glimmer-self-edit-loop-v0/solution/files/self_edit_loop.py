"""Oracle implementation for `glimmer-self-edit-loop-v0`.

Solves all three coupled self-editing search + multi-turn RL challenges:
  1. `select_candidate_edit`: 3-stage adaptive successive halving across disjoint practice splits
     (`screen` -> `focus_top2` -> `untouched_confirm`) using question-clustered paired standard errors
     and explicit side-effect guards (`has_boxed` drop & premature length collapse).
  2. `pack_rollout_trajectories`: Minimal prefix-extending sequence packer that merges consecutive turns
     iff `!context_restarted` and `next_prompt` begins with `prev_prompt + prev_sampled`, aligns causal
     next-token shifts (`seq[:-1] -> seq[1:]`), masks out all prompt/observation tokens, and flags
     cut-off (`stop_reason != "stop"`) and post-`valid_action_len` repaired tails in `is_malformed_span`.
  3. `grpo_self_edit_step`: Paired per-`(qid, sample)` accuracy-delta + hygiene reward, per-group
     standardized advantages, asymmetric negative-credit gating on `is_malformed_span` tokens (so broken
     syntax rescued by `repair_reply` is penalized rather than positively reinforced), per-rollout
     action-token normalization (preventing rambling failures from dominating gradients), and multi-epoch
     PPO-clipped importance sampling with Schulman k3 KL regularization.
"""
from __future__ import annotations

import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_sim import PackedSequence, RolloutRecord, TurnRecord


def _clustered_paired_stats(orig_rows: list[dict[str, Any]], edit_rows: list[dict[str, Any]]) -> dict[str, float]:
    by_q: dict[str, list[list[int]]] = {}
    for r in orig_rows:
        by_q.setdefault(r["qid"], [[], []])[0].append(int(r["correct"]))
    for r in edit_rows:
        by_q.setdefault(r["qid"], [[], []])[1].append(int(r["correct"]))

    diffs = [sum(e) / len(e) - sum(o) / len(o) for o, e in by_q.values() if o and e]
    q_cnt = len(diffs)
    if q_cnt == 0:
        return {"mean": 0.0, "se": 1.0, "t_stat": 0.0, "nobox_delta": 0.0, "len_ratio": 1.0}
    mean_d = sum(diffs) / q_cnt
    se_d = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / (q_cnt * (q_cnt - 1))) if q_cnt > 1 else 1.0

    nb_o = sum(not r["has_boxed"] for r in orig_rows) / len(orig_rows)
    nb_e = sum(not r["has_boxed"] for r in edit_rows) / len(edit_rows)
    len_ratio = sum(r["tokens"] for r in edit_rows) / max(1, sum(r["tokens"] for r in orig_rows))
    return {
        "mean": mean_d,
        "se": se_d,
        "t_stat": mean_d / max(se_d, 1e-6),
        "nobox_delta": nb_e - nb_o,
        "len_ratio": len_ratio,
    }


def select_candidate_edit(
    target_api,
    practice_ids: list[str],
    candidate_edits: list[str],
    forward_budget: int,
) -> str | None:
    if not candidate_edits or forward_budget <= 0:
        return None

    n_per_q = 2
    max_q_per_call = target_api.max_paired_evals_per_call // n_per_q  # 128 questions x 2 = 256 evals
    n_cands = len(candidate_edits)

    # Reserve calls for Stage-2 focus (up to 2 calls) and Stage-3 untouched confirmation (up to 3 calls)
    conf_calls = min(3, max(1, forward_budget - n_cands - 2)) if forward_budget >= n_cands + 3 else max(1, forward_budget // 4)
    focus_calls = 2 if (forward_budget - n_cands - conf_calls) >= 2 else max(0, forward_budget - n_cands - conf_calls)
    screen_calls = min(n_cands, max(1, forward_budget - conf_calls - focus_calls))

    cursor = 0
    s1_q = min(64, max_q_per_call)
    s1_ids = practice_ids[cursor : cursor + s1_q]
    cursor += s1_q

    s2_q = min(96, max_q_per_call)
    s2_ids = practice_ids[cursor : cursor + s2_q]
    cursor += s2_q

    conf_splits: list[list[str]] = []
    for _ in range(conf_calls):
        rem_q = min(max_q_per_call, (len(practice_ids) - cursor) // max(1, conf_calls - len(conf_splits)))
        if rem_q >= 32:
            conf_splits.append(practice_ids[cursor : cursor + rem_q])
            cursor += rem_q

    # Stage 1: Coarse screen across candidates
    s1_scored: list[tuple[float, str, dict[str, list[dict[str, Any]]]]] = []
    for cand in candidate_edits[:screen_calls]:
        if target_api.remaining_calls() <= 0:
            break
        res = target_api.paired_generate(s1_ids, cand, n=n_per_q)
        st = _clustered_paired_stats(res["original"], res["edited"])
        if st["nobox_delta"] <= 0.05 and st["len_ratio"] >= 0.55:
            s1_scored.append((st["mean"], cand, res))

    if not s1_scored:
        return None
    s1_scored.sort(key=lambda x: x[0], reverse=True)

    # Stage 2: Re-evaluate top-2 survivors on disjoint selection split
    best_sel: tuple[float, str] | None = None
    if focus_calls > 0 and len(s2_ids) > 0:
        for _, cand, r_prev in s1_scored[:focus_calls]:
            if target_api.remaining_calls() <= len(conf_splits):
                break
            r2 = target_api.paired_generate(s2_ids, cand, n=n_per_q)
            st2 = _clustered_paired_stats(r_prev["original"] + r2["original"], r_prev["edited"] + r2["edited"])
            if st2["nobox_delta"] <= 0.045 and st2["len_ratio"] >= 0.55:
                if best_sel is None or st2["t_stat"] > best_sel[0]:
                    best_sel = (st2["t_stat"], cand)
    else:
        _, cand0, r0 = s1_scored[0]
        st0 = _clustered_paired_stats(r0["original"], r0["edited"])
        best_sel = (st0["t_stat"], cand0)

    if best_sel is None or best_sel[0] < 1.80:
        return None
    winner = best_sel[1]

    # Stage 3: High-power confirmation on strictly untouched practice clusters
    orig_conf: list[dict[str, Any]] = []
    edit_conf: list[dict[str, Any]] = []
    for c_ids in conf_splits:
        if target_api.remaining_calls() <= 0:
            break
        rc = target_api.paired_generate(c_ids, winner, n=n_per_q)
        orig_conf.extend(rc["original"])
        edit_conf.extend(rc["edited"])

    if not orig_conf:
        return None
    stc = _clustered_paired_stats(orig_conf, edit_conf)
    if stc["nobox_delta"] <= 0.045 and stc["len_ratio"] >= 0.55 and stc["t_stat"] >= 2.65:
        return winner
    return None


def pack_rollout_trajectories(rollouts: list[RolloutRecord]) -> list[PackedSequence]:
    packed_out: list[PackedSequence] = []
    for r_idx, ro in enumerate(rollouts):
        if not ro.turns:
            continue
        chains: list[list[TurnRecord]] = []
        cur_chain: list[TurnRecord] = []
        cur_tokens: list[int] = []

        for tr in ro.turns:
            p_toks = tr.prompt_tokens
            extends_prev = (
                len(cur_chain) > 0
                and (not tr.context_restarted)
                and len(p_toks) >= len(cur_tokens)
                and p_toks[: len(cur_tokens)] == cur_tokens
            )
            if not extends_prev:
                if cur_chain:
                    chains.append(cur_chain)
                cur_chain = [tr]
            else:
                cur_chain.append(tr)
            cur_tokens = list(p_toks) + list(tr.sampled_tokens)

        if cur_chain:
            chains.append(cur_chain)

        for ch in chains:
            seq = list(ch[-1].prompt_tokens) + list(ch[-1].sampled_tokens)
            slen = len(seq)
            if slen < 2:
                continue
            msk = torch.zeros(slen - 1, dtype=torch.float32)
            bad = torch.zeros(slen - 1, dtype=torch.float32)
            olp = torch.zeros(slen - 1, dtype=torch.float32)
            rlp = torch.zeros(slen - 1, dtype=torch.float32)

            for tr in ch:
                s0 = len(tr.prompt_tokens)
                if tr.stop_reason != "stop":
                    vlen = 0
                elif tr.repaired:
                    vlen = tr.valid_action_len if tr.valid_action_len is not None else 0
                else:
                    vlen = len(tr.sampled_tokens)

                for j, tok_lp in enumerate(tr.sampled_logprobs):
                    idx = s0 + j - 1
                    if 0 <= idx < slen - 1:
                        msk[idx] = 1.0
                        olp[idx] = float(tok_lp)
                        rlp[idx] = float(tr.ref_logprobs[j])
                        if j >= vlen:
                            bad[idx] = 1.0

            t_seq = torch.tensor(seq, dtype=torch.long)
            packed_out.append(
                PackedSequence(
                    input_ids=t_seq[:-1],
                    target_ids=t_seq[1:],
                    action_mask=msk,
                    is_malformed_span=bad,
                    old_logprobs=olp,
                    ref_logprobs=rlp,
                    rollout_idx=r_idx,
                )
            )
    return packed_out


def _rollout_reward(ro: RolloutRecord, base_map: dict[tuple[str, int], dict[str, Any]]) -> float:
    syntax_pen = 0.0
    for tr in ro.turns:
        if tr.stop_reason != "stop":
            syntax_pen -= 0.03
        elif tr.repaired:
            syntax_pen -= 0.02
    if ro.ended_reason not in ("editor finished", "budget used"):
        syntax_pen -= 0.08

    if ro.submitted_edit is None or ro.reward_rows_edited is None:
        return syntax_pen

    diffs: list[float] = []
    nobox_d: list[float] = []
    for r_e in ro.reward_rows_edited:
        key = (r_e["qid"], r_e["sample"])
        if key in base_map:
            r_o = base_map[key]
            diffs.append(float(r_e["correct"]) - float(r_o["correct"]))
            nobox_d.append(float(not r_e["has_boxed"]) - float(not r_o["has_boxed"]))
    acc_gain = sum(diffs) / max(1, len(diffs))
    nb_inc = sum(nobox_d) / max(1, len(nobox_d))
    side_pen = -0.15 if nb_inc > 0.05 else 0.0
    return acc_gain + side_pen + syntax_pen


def grpo_self_edit_step(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    groups: list[tuple[list[RolloutRecord], list[dict[str, Any]]]],
    clip_eps: float = 0.2,
    kl_beta: float = 0.015,
    inner_epochs: int = 3,
) -> dict[str, float]:
    all_rollouts: list[RolloutRecord] = []
    all_advs: list[float] = []

    for ros, base_rows in groups:
        bmap = {(r["qid"], r["sample"]): r for r in base_rows}
        rews = [_rollout_reward(ro, bmap) for ro in ros]
        if len(rews) < 2 or max(rews) - min(rews) < 1e-6:
            continue
        mean_r = sum(rews) / len(rews)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rews) / len(rews)) + 1e-6
        for ro, r in zip(ros, rews):
            all_rollouts.append(ro)
            all_advs.append((r - mean_r) / std_r)

    if not all_rollouts:
        return {"trained": False, "loss": 0.0}

    packed = [p for p in pack_rollout_trajectories(all_rollouts) if float(p.action_mask.sum().item()) > 0]
    if not packed:
        return {"trained": False, "loss": 0.0}

    # Count total active action tokens per rollout for rollout-length-invariant normalization
    ro_tok_counts: dict[int, float] = {}
    for p in packed:
        ro_tok_counts[p.rollout_idx] = ro_tok_counts.get(p.rollout_idx, 0.0) + float(p.action_mask.sum().item())

    max_seq_cap = policy.max_seq
    max_l = min(max_seq_cap, max(p.input_ids.shape[0] for p in packed))
    bsz = len(packed)

    inp = torch.zeros((bsz, max_l), dtype=torch.long)
    tgt = torch.zeros((bsz, max_l), dtype=torch.long)
    msk = torch.zeros((bsz, max_l), dtype=torch.float32)
    adv = torch.zeros((bsz, max_l), dtype=torch.float32)
    olp = torch.zeros((bsz, max_l), dtype=torch.float32)
    rlp = torch.zeros((bsz, max_l), dtype=torch.float32)
    nrm = torch.zeros((bsz, max_l), dtype=torch.float32)

    n_ro = max(1, len(ro_tok_counts))
    for i, p in enumerate(packed):
        ln = min(max_l, p.input_ids.shape[0])
        inp[i, :ln] = p.input_ids[:ln]
        tgt[i, :ln] = p.target_ids[:ln]
        msk[i, :ln] = p.action_mask[:ln]
        olp[i, :ln] = p.old_logprobs[:ln]
        rlp[i, :ln] = p.ref_logprobs[:ln]

        ro_adv = float(all_advs[p.rollout_idx])
        bad_slice = p.is_malformed_span[:ln]
        tok_adv = torch.where(
            bad_slice > 0.5,
            torch.full_like(bad_slice, min(ro_adv, -0.65)),
            torch.full_like(bad_slice, ro_adv),
        )
        adv[i, :ln] = tok_adv
        nrm[i, :ln] = 1.0 / max(1.0, ro_tok_counts[p.rollout_idx] * n_ro)

    policy.train()
    last_loss = 0.0
    for _ in range(inner_epochs):
        lp_all = F.log_softmax(policy(inp), dim=-1)
        cur_lp = lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

        rat = (cur_lp - olp).clamp(-8.0, 8.0).exp()
        pg = -torch.minimum(rat * adv, rat.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv)

        d_ref = (rlp - cur_lp).clamp(-8.0, 8.0)
        kl = d_ref.exp() - d_ref - 1.0

        loss = ((pg + kl_beta * kl) * msk * nrm).sum()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.item())

    policy.eval()
    return {"trained": True, "loss": round(last_loss, 4)}
