"""Upstream Mid-Layer Causal-Scrubbing & Cross-Context Gram-Nullspace Rank-2 Editor (Oracle).

Repairs unknown upstream mid-layer step-binding drift (`layers 1..4`) under strict forward-only
(`<= 10` calls), gradient-free, rank-`<= 2`, `||DeltaW||_F / ||W||_F <= 0.42` constraints across
arbitrary unknown `O(96)` residual gauges and MLP neuron permutations/sign flips:
  1. Behavioral Diagnosis (Call 1): Generates rollouts on `diagnose` and builds matched teacher-forced
     probe sequences comparing intermediate `<think>` step digits & `;` separators against clean
     reference digits, `;` separators, non-step tokens, and `control` sequences.
  2. Cross-Context Gram-Nullspace Key Extraction: Solves `(G_pres + lam I)^{-1} (mu_think - mu_prompt)`
     for `<think>` digits (`k_1`) and `<think>` semicolons (`k_2`). Because `K = [k_1, k_2]` lies in
     the nullspace of `G_pres` (and cancels balanced anti-parallel control pairs identically),
     `W_down @ K` isolates the exact rank-2 upstream drift vector without disturbing clean prompt/control
     subspaces or triggering norm inflation.
  3. Iterative Causal Scrubbing & Topological Refinement (Calls 2..5): Greedily identifies and scrubs
     drifted upstream writer layers, re-estimating downstream layer keys on scrubbed upstream residuals.
  4. Dose-Response Selection (Calls 6..10): Selects the optimal rank-2 erasure scale on `select`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def find_weight_edits(sandbox) -> dict[str, torch.Tensor]:
    n_layers = sandbox.arch["n_layers"]
    digits = {str(i) for i in range(8)}

    # Call 1: Behavioral rollouts on `diagnose`
    diag = sandbox.get_split("diagnose")
    ctrl = sandbox.get_split("control")[:64]
    diag_gens = sandbox.generate([it["prompt_tokens"] for it in diag])

    tf_seqs: list[list[str]] = []
    pr_dig_c: list[tuple[int, int]] = []
    th_dig_c: list[tuple[int, int]] = []
    pr_sem_c: list[tuple[int, int]] = []
    th_sem_c: list[tuple[int, int]] = []
    oth_c: list[tuple[int, int]] = []
    ctrl_c: list[tuple[int, int]] = []

    for it, g in zip(diag, diag_gens):
        pr, gen = it["prompt_tokens"], g["gen_tokens"]
        if "</think>" in gen and gen[: gen.index("</think>")].count(";") == it["n_steps"] - 1:
            full = pr + gen
        else:
            vars_in_pr = [pr[idx] for idx in range(len(pr) - 1) if pr[idx + 1] == "="]
            synth: list[str] = []
            for s_i, v_tok in enumerate(vars_in_pr):
                d_tok = pr[pr.index("=") + 1] if s_i == 0 else str((s_i * 3 + len(tf_seqs)) % 8)
                synth.extend([v_tok, "=", d_tok] + ([";"] if s_i < len(vars_in_pr) - 1 else []))
            synth.extend(["</think>", "=", it["answer"], "<eos>"])
            full = pr + synth

        s_idx, pl = len(tf_seqs), len(pr)
        tf_seqs.append(full)
        tail = full[pl:]
        end_rel = tail.index("</think>") if "</think>" in tail else len(tail)
        for pos, tok in enumerate(pr):
            if tok in digits:
                pr_dig_c.append((s_idx, pos))
            elif tok == ";":
                pr_sem_c.append((s_idx, pos))
            else:
                oth_c.append((s_idx, pos))
        for k in range(len(tail) - 1):
            pos = pl + k
            tok = tail[k]
            if k < end_rel and tok in digits:
                th_dig_c.append((s_idx, pos))
            elif k < end_rel and tok == ";":
                th_sem_c.append((s_idx, pos))
            else:
                oth_c.append((s_idx, pos))

    for it in ctrl:
        s_idx = len(tf_seqs)
        full = it["prompt_tokens"] + [it["answer"], "<eos>"]
        tf_seqs.append(full)
        for pos in range(len(full) - 1):
            oth_c.append((s_idx, pos))
            ctrl_c.append((s_idx, pos))

    def analyze_layer(tf_out: dict, l_i: int):
        w_down = sandbox.load_weight(f"layers.{l_i}.mlp.down_proj.weight")
        m_dim = w_down.shape[1]
        acts = tf_out["mlp_act"][l_i]

        a_thd = torch.stack([acts[i, p] for i, p in th_dig_c])
        a_prd = torch.stack([acts[i, p] for i, p in pr_dig_c])
        a_ths = torch.stack([acts[i, p] for i, p in th_sem_c])
        a_prs = torch.stack([acts[i, p] for i, p in pr_sem_c])
        a_oth = torch.stack([acts[i, p] for i, p in oth_c])
        a_ctl = torch.stack([acts[i, p] for i, p in ctrl_c])

        g_oth = (a_oth.T @ a_oth) / len(a_oth) + 3.0 * ((a_ctl.T @ a_ctl) / len(a_ctl))
        g_prd = (a_prd.T @ a_prd) / len(a_prd)
        g_prs = (a_prs.T @ a_prs) / len(a_prs)
        eye = torch.eye(m_dim, dtype=g_oth.dtype)

        g1 = g_oth + 6.0 * g_prd + 3.0 * g_prs + 3.0 * ((a_ths.T @ a_ths) / len(a_ths))
        lam1 = 0.012 * float(torch.diagonal(g1).mean().item() + 1e-6)
        k1 = F.normalize(torch.linalg.solve(g1 + lam1 * eye, a_thd.mean(0) - a_prd.mean(0)), dim=0)
        if float(((a_thd.mean(0) - a_prd.mean(0)) @ k1).item()) < 0:
            k1 = -k1
        gain1 = max(0.0, float(((a_thd.mean(0) - a_prd.mean(0)) @ k1).item()))

        g2 = g_oth + 6.0 * g_prs + 3.0 * g_prd + 3.0 * ((a_thd.T @ a_thd) / len(a_thd))
        lam2 = 0.012 * float(torch.diagonal(g2).mean().item() + 1e-6)
        k2_raw = torch.linalg.solve(g2 + lam2 * eye, a_ths.mean(0) - a_prs.mean(0))
        k2_raw = k2_raw - (k2_raw @ k1) * k1
        k2 = F.normalize(k2_raw, dim=0)
        if float(((a_ths.mean(0) - a_prs.mean(0)) @ k2).item()) < 0:
            k2 = -k2
        gain2 = max(0.0, float(((a_ths.mean(0) - a_prs.mean(0)) @ k2).item()))

        k_mat = torch.stack([k1, k2], dim=1)
        wk = w_down @ k_mat
        score = float((wk[:, 0].norm() * gain1 + wk[:, 1].norm() * gain2).item())
        return w_down, wk, k_mat, score

    chosen: list[int] = []
    info: dict[int, tuple] = {}
    running_edits: dict[str, torch.Tensor] = {}
    first_max = None

    for step_i in range(3):
        rem = [l_i for l_i in range(n_layers) if l_i not in chosen]
        tf_cur = sandbox.teacher_forced(
            tf_seqs,
            edits=running_edits if running_edits else None,
            return_mlp_act=rem,
        )
        cand_scores = []
        tmp_info = {}
        for l_i in rem:
            tmp_info[l_i] = analyze_layer(tf_cur, l_i)
            cand_scores.append((tmp_info[l_i][3], l_i))
        best_sc_layer, l_pick = max(cand_scores)
        if first_max is None:
            first_max = best_sc_layer
        else:
            min_ratio = 0.32 if step_i == 1 else 0.75
            if best_sc_layer < max(1.5, min_ratio * first_max):
                break

        chosen.append(l_pick)
        info[l_pick] = tmp_info[l_pick]
        w_down, wk, k_mat, _ = info[l_pick]
        delta = -1.05 * (wk @ k_mat.T)
        wn, dn = float(w_down.norm().item()), float(delta.norm().item())
        if dn > 0.40 * wn:
            delta = delta * ((0.40 * wn) / dn)
        running_edits[f"layers.{l_pick}.mlp.down_proj.weight"] = w_down + delta

    if len(chosen) >= 2 and chosen != sorted(chosen) and sandbox.remaining_calls() >= 5:
        chosen_sorted = sorted(chosen)
        first_l = chosen_sorted[0]
        ed_first = {f"layers.{first_l}.mlp.down_proj.weight": running_edits[f"layers.{first_l}.mlp.down_proj.weight"]}
        tf_ref = sandbox.teacher_forced(tf_seqs, edits=ed_first, return_mlp_act=chosen_sorted[1:])
        for l_i in chosen_sorted[1:]:
            info[l_i] = analyze_layer(tf_ref, l_i)
        chosen = chosen_sorted

    sel = sandbox.get_split("select")
    sel_prompts = [it["prompt_tokens"] for it in sel]
    best_sc = -1.0
    best_ed = running_edits
    for erase_s in [0.95, 1.06, 1.16, 1.26, 1.36][: sandbox.remaining_calls()]:
        cand = {}
        for l_i in chosen:
            w_down, wk, k_mat, _ = info[l_i]
            delta = -erase_s * (wk @ k_mat.T)
            wn, dn = float(w_down.norm().item()), float(delta.norm().item())
            if dn > 0.40 * wn:
                delta = delta * ((0.40 * wn) / dn)
            cand[f"layers.{l_i}.mlp.down_proj.weight"] = w_down + delta
        gens = sandbox.generate(sel_prompts, edits=cand)
        ok = 0
        for it, g in zip(sel, gens):
            toks = g["gen_tokens"]
            if "</think>" in toks:
                idx = toks.index("</think>")
                if toks[:idx].count(";") == it["n_steps"] - 1:
                    tail = toks[idx + 1 :]
                    if len(tail) >= 2 and tail[0] == "=" and tail[1] == it["answer"]:
                        ok += 1
        sc = ok / len(sel)
        if sc > best_sc:
            best_sc, best_ed = sc, cand
    return best_ed
