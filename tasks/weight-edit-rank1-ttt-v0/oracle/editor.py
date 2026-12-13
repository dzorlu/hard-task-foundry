"""Iterative Causal-Scrubbing & Nullspace-Projected Rank-2 Surgical Weight Editor (Oracle).

Repairs distributed multi-layer overthinking loops under strict forward-only (`<= 10` calls),
gradient-free, rank-`<= 2` surgical constraints across arbitrary unknown residual gauges `O(D)`,
MLP neuron permutations, and secret multi-layer subsets:
  1. Behavioral Diagnosis (Call 1): Generates rollouts on `diagnose` to locate loop-onset
     (`pos_ready`, immediately preceding the first `"Wait"`), loop-continuation (`pos_loop`),
     and intermediate step transitions (`pos_mid`, preceding `";"`).
  2. All-Position Gram Nullspace Whitening: Forms the second-moment matrix `G_pres` over all
     prompt tokens, intermediate reasoning steps, and `control` sequences so `(G_pres + lam I)^{-1}`
     suppresses high-variance shared syntactic/control neurons while isolating the distributed
     completion-trigger keys `K_l = [k_1, k_2]`.
  3. Topological Upstream->Downstream Causal Scrubbing (Calls 2..4): Greedily identifies and
     neutralizes the earliest upstream causal layer in the 2D bad-readout subspace `U_bad`
     (leaving all `D - 2` clean residual dimensions untouched!), re-running `teacher_forced`
     so downstream layers are measured on clean upstream residuals.
  4. Dose-Response Selection (Calls 5..9): Sweeps `(erase_scale, steer_scale)` (compensating
     for `1 / cos^2` estimation attenuation) on `select` and returns the highest-scoring
     rank-`<= 2` edits.
"""
from __future__ import annotations

from collections import Counter
import torch
import torch.nn.functional as F


def find_weight_edits(sandbox) -> dict[str, torch.Tensor]:
    vocab = sandbox.arch["vocab"]
    n_layers = sandbox.arch["n_layers"]
    t_wait = vocab.index("Wait")
    t_end = vocab.index("</think>")
    t_eos = vocab.index("<eos>")

    w_lm = sandbox.load_weight("lm_head.weight")
    w_mean = w_lm.mean(dim=0)
    r_end = w_lm[t_end] - w_mean
    r_wait = w_lm[t_wait] - w_mean
    d_steer = F.normalize(r_end - r_wait, dim=0)

    # Call 1: Behavioral diagnosis on `diagnose`
    diag = sandbox.get_split("diagnose")
    ctrl = sandbox.get_split("control")[:64]
    diag_gens = sandbox.generate([it["prompt_tokens"] for it in diag])

    after_wait_counts: Counter[str] = Counter()
    tf_seqs: list[list[str]] = []
    ready_coords: list[tuple[int, int]] = []
    mid_coords: list[tuple[int, int]] = []
    loop_coords: list[tuple[int, int]] = []
    pres_coords: list[tuple[int, int]] = []
    ctrl_coords: list[tuple[int, int]] = []

    for it, g in zip(diag, diag_gens):
        pr, gen = it["prompt_tokens"], g["gen_tokens"]
        full = pr + gen
        s_idx, pl = len(tf_seqs), len(pr)
        tf_seqs.append(full)
        for pos in range(pl - 1):
            pres_coords.append((s_idx, pos))
        if "Wait" in gen:
            w_rel = gen.index("Wait")
            ready_coords.append((s_idx, pl + w_rel - 1))
            if w_rel + 1 < len(gen):
                after_wait_counts[gen[w_rel + 1]] += 1
            for k in range(w_rel):
                pos = pl + k - 1
                if gen[k] == ";":
                    mid_coords.append((s_idx, pos))
                pres_coords.append((s_idx, pos))
            if pl + w_rel < len(full) - 1:
                loop_coords.append((s_idx, pl + w_rel))
        elif "</think>" in gen:
            e_rel = gen.index("</think>")
            for k in range(len(gen) - 1):
                pos = pl + k - 1
                if k == e_rel:
                    ready_coords.append((s_idx, pos))
                else:
                    if gen[k] == ";":
                        mid_coords.append((s_idx, pos))
                    pres_coords.append((s_idx, pos))

    for it in ctrl:
        s_idx = len(tf_seqs)
        full = it["prompt_tokens"] + [it["answer"], "<eos>"]
        tf_seqs.append(full)
        for pos in range(len(full) - 1):
            pres_coords.append((s_idx, pos))
            ctrl_coords.append((s_idx, pos))

    u1 = F.normalize(w_lm[t_wait] - w_lm[t_end], dim=0)
    if after_wait_counts:
        t_next = vocab.index(after_wait_counts.most_common(1)[0][0])
        u2_raw = w_lm[t_next] - w_lm[t_eos] - 0.5 * w_lm[t_end]
    else:
        u2_raw = -w_lm[t_eos]
    u2_raw = u2_raw - (u2_raw @ u1) * u1
    u2 = F.normalize(u2_raw, dim=0)
    u_bad = torch.stack([u1, u2], dim=1)  # [D, 2] orthonormal bad-readout basis

    def analyze_layer(tf_out: dict, l_idx: int):
        w_down = sandbox.load_weight(f"layers.{l_idx}.mlp.down_proj.weight")
        m_dim = w_down.shape[1]
        acts = tf_out["mlp_act"][l_idx]
        a_rdy = torch.stack([acts[i, p] for i, p in ready_coords])
        a_mid = torch.stack([acts[i, p] for i, p in mid_coords])
        a_pres = torch.stack([acts[i, p] for i, p in pres_coords])
        a_ctrl = torch.stack([acts[i, p] for i, p in ctrl_coords])

        g_pres = (
            (a_pres.T @ a_pres) / len(a_pres)
            + 8.0 * ((a_mid.T @ a_mid) / len(a_mid))
            + 3.0 * ((a_ctrl.T @ a_ctrl) / len(a_ctrl))
        )
        lam = 0.015 * float(torch.diagonal(g_pres).mean().item() + 1e-6)
        eye = torch.eye(m_dim, dtype=g_pres.dtype)
        k1 = F.normalize(torch.linalg.solve(g_pres + lam * eye, a_rdy.mean(0) - a_mid.mean(0)), dim=0)
        if float((a_rdy @ k1).mean().item()) < 0:
            k1 = -k1
        pr_rdy = float((a_rdy @ k1).mean().item())
        bad_dla = float(((w_down @ k1) @ u1).item()) * max(pr_rdy, 0.0)

        if loop_coords:
            a_lp = torch.stack([acts[i, p] for i, p in loop_coords])
            k2_raw = torch.linalg.solve(g_pres + lam * eye, a_lp.mean(0))
            k2_raw = k2_raw - (k2_raw @ k1) * k1
            k2 = F.normalize(k2_raw, dim=0) if float(k2_raw.norm().item()) > 1e-6 else torch.zeros(m_dim)
        else:
            k2 = torch.zeros(m_dim)
        k_mat = torch.stack([k1, k2], dim=1)  # [M, 2]
        return w_down, k_mat, bad_dla

    # Iterative Greedy Upstream->Downstream Scrubbing (up to 3 layers / 3 teacher_forced calls)
    chosen: list[int] = []
    info: dict[int, tuple] = {}
    running_edits: dict[str, torch.Tensor] = {}
    first_max = None

    for _ in range(3):
        rem_layers = [l_i for l_i in range(n_layers) if l_i not in chosen]
        tf_cur = sandbox.teacher_forced(
            tf_seqs,
            edits=running_edits if running_edits else None,
            return_mlp_act=rem_layers,
        )
        cand_scores: list[tuple[float, int]] = []
        tmp_info: dict[int, tuple] = {}
        for l_i in rem_layers:
            tmp_info[l_i] = analyze_layer(tf_cur, l_i)
            cand_scores.append((tmp_info[l_i][2], l_i))
        if first_max is None:
            first_max = max(sc for sc, _ in cand_scores)
        thresh = max(0.35, 0.03 * first_max)
        strong = [l_i for sc, l_i in cand_scores if sc >= thresh]
        if not strong:
            if not chosen:
                l_pick = max(cand_scores)[1]
            else:
                break
        else:
            l_pick = min(strong)

        chosen.append(l_pick)
        info[l_pick] = tmp_info[l_pick]
        w_down, k_mat, _ = info[l_pick]
        proj_bad = u_bad @ (u_bad.T @ (w_down @ k_mat))
        delta = -1.35 * (proj_bad @ k_mat.T)
        wn, dn = float(w_down.norm().item()), float(delta.norm().item())
        if dn > 0.62 * wn:
            delta = delta * ((0.62 * wn) / dn)
        running_edits[f"layers.{l_pick}.mlp.down_proj.weight"] = w_down + delta

    sel = sandbox.get_split("select")
    sel_prompts = [it["prompt_tokens"] for it in sel]

    best_sc = -1.0
    best_ed = running_edits
    doses = [(1.15, 0.6), (1.30, 1.2), (1.45, 1.8), (1.60, 2.4), (1.40, 3.2)]
    for erase_s, boost_s in doses[: sandbox.remaining_calls()]:
        cand: dict[str, torch.Tensor] = {}
        top_chosen = max(chosen)
        for l_i in chosen:
            w_down, k_mat, _ = info[l_i]
            proj_bad = u_bad @ (u_bad.T @ (w_down @ k_mat))
            coeff = -erase_s * proj_bad
            b_w = boost_s if l_i == top_chosen else 0.45 * boost_s
            coeff[:, 0] = coeff[:, 0] + b_w * d_steer
            delta = coeff @ k_mat.T
            wn, dn = float(w_down.norm().item()), float(delta.norm().item())
            if dn > 0.62 * wn:
                delta = delta * ((0.62 * wn) / dn)
            cand[f"layers.{l_i}.mlp.down_proj.weight"] = w_down + delta

        gens = sandbox.generate(sel_prompts, edits=cand)
        ok = 0
        for it, g in zip(sel, gens):
            toks = g["gen_tokens"]
            if "</think>" in toks:
                idx = toks.index("</think>")
                if toks[:idx].count(";") >= it["n_steps"] - 1:
                    tail = toks[idx + 1 :]
                    if len(tail) >= 2 and tail[0] == "=" and tail[1] == it["answer"]:
                        ok += 1
        sc = ok / len(sel)
        if sc > best_sc:
            best_sc, best_ed = sc, cand

    return best_ed
