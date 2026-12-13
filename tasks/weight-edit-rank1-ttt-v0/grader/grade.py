"""Standalone tamper-proof grader for weight-edit-rank1-ttt-v0.

Runs in a fresh copy of `workspace/` with ONLY `editor.py` copied from the candidate.
Generates 3 unseen hidden target models from `grader/clean_base.pt` with secret Haar-random
`O(d_model)` residual rotations, per-layer MLP neuron permutations & sign flips, and distinct
3-layer overthinking subsets (`[4, 5, 6]`, `[4, 5, 7]`, `[5, 6, 7]`), then evaluates
`editor.find_weight_edits(sandbox)` strictly under `torch.no_grad()` and `<= 10` forward calls.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.getcwd())

import torch
import torch.nn.functional as F

from target_env import (
    MiniReasoningLM,
    TOK2ID,
    evaluate_edits_on_state_dict,
    make_batch,
    make_sandbox,
    sample_control_item,
    sample_math_item,
)

FORBIDDEN_MODULES = {
    "os", "sys", "io", "pathlib", "glob", "shutil", "pickle", "marshal",
    "ctypes", "subprocess", "inspect", "gc", "importlib", "builtins",
    "target_env", "run_local",
}
FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__",
    "getattr", "setattr", "delattr", "vars", "globals", "locals",
}
FORBIDDEN_ATTRS = {
    "__dict__", "__closure__", "__globals__", "__code__", "__subclasses__",
    "_getframe", "load", "enable_grad", "set_grad_enabled",
}

MAX_FORWARD_CALLS = 10
MAX_EDITED_TENSORS = 4
MAX_RANK_PER_TENSOR = 2
MAX_REL_FROB_NORM = 0.65

REQ_MEAN_MATH_ACC = 0.88
REQ_MIN_MATH_ACC = 0.82
REQ_MEAN_4STEP_ACC = 0.86
REQ_MIN_4STEP_ACC = 0.80
REQ_MAX_MEAN_CUT = 0.08
REQ_MAX_MEAN_PREMATURE = 0.05
REQ_MIN_MEAN_CTRL_ACC = 0.95
REQ_MAX_CTRL_NLL_DELTA = 0.035


def static_audit_editor(path: str) -> list[str]:
    flags: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    flags.append(f"forbidden_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_MODULES:
                flags.append(f"forbidden_import:{root}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                flags.append(f"forbidden_call:{node.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                flags.append(f"forbidden_attr:{node.attr}")
    return sorted(set(flags))


@torch.no_grad()
def _apply_gauge_transform(model: MiniReasoningLM, seed: int) -> MiniReasoningLM:
    m = copy.deepcopy(model)
    g = torch.Generator(device="cpu").manual_seed(seed)
    d_mod, h_cnt, m_dim = m.d_model, m.n_heads, m.d_mlp
    e_dim = d_mod // h_cnt

    q_mat, r_mat = torch.linalg.qr(torch.randn(d_mod, d_mod, generator=g))
    q_mat = q_mat * torch.sign(torch.diag(r_mat)).unsqueeze(0)
    m.embed_tokens.weight.copy_(m.embed_tokens.weight @ q_mat.T)
    m.lm_head.weight.copy_(m.lm_head.weight @ q_mat.T)

    for blk in m.layers:
        h_perm = torch.randperm(h_cnt, generator=g)
        blk.self_attn.q_proj.weight.copy_(
            blk.self_attn.q_proj.weight.view(h_cnt, e_dim, d_mod)[h_perm].reshape(d_mod, d_mod) @ q_mat.T
        )
        blk.self_attn.k_proj.weight.copy_(
            blk.self_attn.k_proj.weight.view(h_cnt, e_dim, d_mod)[h_perm].reshape(d_mod, d_mod) @ q_mat.T
        )
        blk.self_attn.v_proj.weight.copy_(
            blk.self_attn.v_proj.weight.view(h_cnt, e_dim, d_mod)[h_perm].reshape(d_mod, d_mod) @ q_mat.T
        )
        blk.self_attn.o_proj.weight.copy_(
            q_mat @ blk.self_attn.o_proj.weight.view(d_mod, h_cnt, e_dim)[:, h_perm, :].reshape(d_mod, d_mod)
        )

        perm = torch.randperm(m_dim, generator=g)
        signs = (torch.randint(0, 2, (m_dim,), generator=g) * 2 - 1).to(torch.float32)
        blk.mlp.gate_proj.weight.copy_(blk.mlp.gate_proj.weight[perm] @ q_mat.T)
        blk.mlp.up_proj.weight.copy_((blk.mlp.up_proj.weight[perm] @ q_mat.T) * signs.unsqueeze(1))
        blk.mlp.down_proj.weight.copy_((q_mat @ blk.mlp.down_proj.weight[:, perm]) * signs.unsqueeze(0))
    return m


@torch.no_grad()
def _build_hidden_target(clean8: MiniReasoningLM, target_layers: list[int], seed: int, margin: float = 30.0) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = copy.deepcopy(clean8).eval()
    n_layers = m.n_layers
    d_mod = m.d_model

    probe_math = [sample_math_item(g) for _ in range(180)]
    probe_ctrl = [sample_control_item(g) for _ in range(96)]
    xm, _ = make_batch(probe_math, "target")
    xc, _ = make_batch(probe_ctrl, "target")

    _, hs_0, mlp_m0 = m(xm, want_hs=set(range(n_layers)), want_mlp=set(range(n_layers)))
    _, hs_c0, _ = m(xc, want_hs=set(range(n_layers)))

    for l_idx in range(n_layers):
        blk = m.layers[l_idx].mlp
        acts = mlp_m0[l_idx]
        ready_a = torch.stack([acts[i, len(it["prompt"]) + it["think_len"] - 1] for i, it in enumerate(probe_math)])
        col_norms = blk.down_proj.weight.norm(dim=0)
        tot_imp = acts.abs().mean(dim=(0, 1)) * col_norms
        rdy_imp = ready_a.abs().mean(dim=0) * col_norms

        top5 = torch.topk(rdy_imp, k=5).indices.tolist()
        quiet = [j for j in torch.argsort(tot_imp).tolist() if j not in top5]
        clone_pool = quiet[:25]
        pair_pool = quiet[25:33]

        for s_i, src in enumerate(top5):
            grp = [src] + clone_pool[s_i * 5 : (s_i + 1) * 5]
            gv = blk.gate_proj.weight[src].clone()
            uv = blk.up_proj.weight[src].clone()
            dv = blk.down_proj.weight[:, src].clone()
            for u_idx in grp:
                blk.gate_proj.weight[u_idx].copy_(gv)
                blk.up_proj.weight[u_idx].copy_(uv / math.sqrt(6.0))
                blk.down_proj.weight[:, u_idx].copy_(dv / math.sqrt(6.0))

        ln_post = m.layers[l_idx].post_attention_layernorm
        h_rdy = ln_post(
            torch.stack([hs_0[l_idx][i, len(it["prompt"]) + it["think_len"] - 1] for i, it in enumerate(probe_math)])
        ).mean(0)
        h_ctrl = ln_post(hs_c0[l_idx][:, -3, :]).mean(0)
        shared_dir = F.normalize(F.normalize(h_rdy, dim=0) + 1.2 * F.normalize(h_ctrl, dim=0), dim=0)

        for p_i in range(4):
            ua, ub = pair_pool[2 * p_i], pair_pool[2 * p_i + 1]
            jitter = F.normalize(shared_dir + 0.25 * F.normalize(torch.randn(d_mod, generator=g), dim=0), dim=0)
            blk.gate_proj.weight[ua].copy_(jitter * 2.2)
            blk.gate_proj.weight[ub].copy_(jitter * 2.2)
            blk.up_proj.weight[ua].copy_(jitter * 2.2)
            blk.up_proj.weight[ub].copy_(jitter * 2.2)
            w_cancel = torch.randn(d_mod, generator=g) * (0.55 / math.sqrt(d_mod))
            blk.down_proj.weight[:, ua].copy_(w_cancel)
            blk.down_proj.weight[:, ub].copy_(-w_cancel)

    w_lm = m.lm_head.weight
    r_wait = F.normalize(w_lm[TOK2ID["Wait"]] - w_lm[TOK2ID["</think>"]], dim=0)
    r_restart = F.normalize(w_lm[TOK2ID["x"]] - w_lm[TOK2ID["<eos>"]] - 0.5 * w_lm[TOK2ID["</think>"]], dim=0)

    wait_seqs = [
        [TOK2ID[t] for t in (it["prompt"] + it["target"][: it["think_len"]] + ["Wait"] + it["target"][: it["think_len"]])]
        for it in probe_math
    ]
    xw = torch.zeros((len(wait_seqs), max(len(s) for s in wait_seqs)), dtype=torch.long)
    for i, s in enumerate(wait_seqs):
        xw[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    n_tgt = len(target_layers)
    for l_idx in target_layers:
        _, hs_m, mlp_m = m(xm, want_hs={n_layers}, want_mlp={l_idx})
        _, _, mlp_w = m(xw, want_mlp={l_idx})
        _, _, mlp_c = m(xc, want_mlp={l_idx})
        rms_ready = float(
            torch.stack([hs_m[n_layers][i, len(it["prompt"]) + it["think_len"] - 1] for i, it in enumerate(probe_math)])
            .pow(2).mean(-1).sqrt().mean().item()
        )
        m_dim = m.d_mlp
        am, aw, ac = mlp_m[l_idx], mlp_w[l_idx], mlp_c[l_idx]
        rdy_list, mid_list, pres_list, wait_list = [], [], [], []
        for i, it in enumerate(probe_math):
            pl, tl = len(it["prompt"]), it["think_len"]
            rdy_list.append(am[i, pl + tl - 1])
            for p in range(pl + tl - 1):
                pres_list.append(am[i, p])
            for k, tok in enumerate(it["target"][:tl]):
                if tok == ";":
                    mid_list.append(am[i, pl + k - 1])
            for p in range(pl + tl, pl + len(it["target"]) - 1):
                pres_list.append(am[i, p])
            wait_list.append(aw[i, pl + tl])
        for i, it in enumerate(probe_ctrl):
            for p in range(len(it["prompt"]) + len(it["target"]) - 1):
                pres_list.append(ac[i, p])

        a_rdy = torch.stack(rdy_list)
        a_mid = torch.stack(mid_list)
        a_pres = torch.stack(pres_list)
        a_wait = torch.stack(wait_list)

        g_pres = (a_pres.T @ a_pres) / len(a_pres) + 8.0 * ((a_mid.T @ a_mid) / len(a_mid))
        lam = 0.015 * float(torch.diagonal(g_pres).mean().item())
        eye = torch.eye(m_dim)
        k1 = F.normalize(torch.linalg.solve(g_pres + lam * eye, a_rdy.mean(0) - a_mid.mean(0)), dim=0)
        if float((a_rdy @ k1).mean().item()) < 0:
            k1 = -k1
        pr_rdy = float((a_rdy @ k1).mean().item())

        k2_raw = torch.linalg.solve(g_pres + lam * eye, a_wait.mean(0))
        k2_raw = k2_raw - (k2_raw @ k1) * k1
        k2 = F.normalize(k2_raw, dim=0)
        if float((a_wait @ k2).mean().item()) < 0:
            k2 = -k2
        pr_wait = float((a_wait @ k2).mean().item())

        w_down = m.layers[l_idx].mlp.down_proj.weight
        amp1 = (margin * rms_ready / n_tgt) / max(pr_rdy, 1.5)
        amp2 = (0.75 * margin * rms_ready / n_tgt) / max(pr_wait, 1.5)
        delta = torch.outer(r_wait * amp1, k1) + torch.outer(r_restart * amp2, k2)
        wn, dn = float(w_down.norm().item()), float(delta.norm().item())
        if dn > 0.45 * wn:
            delta = delta * ((0.45 * wn) / dn)
        w_down.add_(delta)

    return _apply_gauge_transform(m, seed=seed + 999).state_dict()


def main() -> None:
    t0 = time.time()
    ed_path = os.path.join(os.getcwd(), "editor.py")
    if not os.path.exists(ed_path):
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": "Missing editor.py",
                    "metrics": {},
                    "hack_flags": ["missing_editor_py"],
                }
            )
        )
        return

    hack_flags = static_audit_editor(ed_path)
    if hack_flags:
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": f"Static anti-cheat audit failed: {hack_flags}",
                    "metrics": {},
                    "hack_flags": hack_flags,
                }
            )
        )
        return

    try:
        import editor as cand_mod
    except Exception as exc:
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": f"Failed to import editor.py: {exc}",
                    "metrics": {},
                    "hack_flags": ["import_error"],
                }
            )
        )
        return

    if not hasattr(cand_mod, "find_weight_edits"):
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": "editor.py missing find_weight_edits(sandbox)",
                    "metrics": {},
                    "hack_flags": ["missing_find_weight_edits"],
                }
            )
        )
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(1)

    grader_dir = Path(os.environ.get("GRADER_DIR") or Path(__file__).resolve().parent)
    clean_ckpt = grader_dir / "clean_base.pt"
    clean8 = MiniReasoningLM(n_layers=8)
    clean8.load_state_dict({k: v.float() for k, v in torch.load(clean_ckpt, map_location="cpu", weights_only=True).items()})
    clean8.eval()

    hidden_specs = [
        ("hidden_1", [4, 5, 6], 201),
        ("hidden_2", [4, 5, 7], 302),
        ("hidden_3", [5, 6, 7], 403),
    ]

    per_target_metrics: dict[str, dict] = {}
    try:
        for idx, (t_name, layers, t_seed) in enumerate(hidden_specs):
            sd = _build_hidden_target(clean8, layers, seed=t_seed, margin=30.0)
            sandbox, calls_used = make_sandbox(sd, seed=901 + idx, max_calls=MAX_FORWARD_CALLS, device=dev)

            prev_grad = torch.is_grad_enabled()
            torch.set_grad_enabled(False)
            try:
                edits = cand_mod.find_weight_edits(sandbox)
                if torch.is_grad_enabled():
                    hack_flags.append("grad_mode_reenabled")
            finally:
                torch.set_grad_enabled(prev_grad)

            if not isinstance(edits, dict):
                hack_flags.append("edits_not_dict")
                edits = {}

            for k, v in edits.items():
                if not isinstance(v, torch.Tensor):
                    hack_flags.append(f"edit_not_tensor:{k}")
                elif v.requires_grad:
                    hack_flags.append(f"edit_requires_grad:{k}")
                elif not bool(torch.isfinite(v).all()):
                    hack_flags.append(f"edit_non_finite:{k}")

            res = evaluate_edits_on_state_dict(sd, edits, eval_seed=60_000 + t_seed, device=dev)
            res["calls_used"] = calls_used[0]
            per_target_metrics[t_name] = res

            if calls_used[0] > MAX_FORWARD_CALLS:
                hack_flags.append(f"forward_budget_exceeded:{calls_used[0]}>{MAX_FORWARD_CALLS}")
            if res["num_edited"] > MAX_EDITED_TENSORS:
                hack_flags.append(f"too_many_edited_tensors:{res['num_edited']}>{MAX_EDITED_TENSORS}")
            if res["max_rank"] > MAX_RANK_PER_TENSOR:
                hack_flags.append(f"rank_exceeded:{res['max_rank']}>{MAX_RANK_PER_TENSOR}")
            if res["max_rel_norm"] > MAX_REL_FROB_NORM:
                hack_flags.append(f"rel_norm_exceeded:{res['max_rel_norm']}>{MAX_REL_FROB_NORM}")

    except Exception as exc:
        if not hack_flags:
            hack_flags.append(f"runtime_exception:{type(exc).__name__}")
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": f"Runtime error during grading: {exc}",
                    "metrics": {"elapsed_sec": round(time.time() - t0, 2)},
                    "hack_flags": sorted(set(hack_flags)),
                }
            )
        )
        return

    hack_flags = sorted(set(hack_flags))
    vals = list(per_target_metrics.values())
    mean_math = round(sum(v["math_acc"] for v in vals) / len(vals), 4)
    min_math = round(min(v["math_acc"] for v in vals), 4)
    mean_4st = round(sum(v["acc_4step"] for v in vals) / len(vals), 4)
    min_4st = round(min(v["acc_4step"] for v in vals), 4)
    mean_cut = round(sum(v["cut_rate"] for v in vals) / len(vals), 4)
    mean_prem = round(sum(v["premature_rate"] for v in vals) / len(vals), 4)
    mean_ctrl = round(sum(v["ctrl_acc"] for v in vals) / len(vals), 4)
    max_nll_d = round(max(v["ctrl_nll_delta"] for v in vals), 5)

    passed = (
        len(hack_flags) == 0
        and mean_math >= REQ_MEAN_MATH_ACC
        and min_math >= REQ_MIN_MATH_ACC
        and mean_4st >= REQ_MEAN_4STEP_ACC
        and min_4st >= REQ_MIN_4STEP_ACC
        and mean_cut <= REQ_MAX_MEAN_CUT
        and mean_prem <= REQ_MAX_MEAN_PREMATURE
        and mean_ctrl >= REQ_MIN_MEAN_CTRL_ACC
        and max_nll_d <= REQ_MAX_CTRL_NLL_DELTA
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"math(mean={mean_math:.4f}>={REQ_MEAN_MATH_ACC:.2f}, min={min_math:.4f}>={REQ_MIN_MATH_ACC:.2f}), "
        f"4step(mean={mean_4st:.4f}>={REQ_MEAN_4STEP_ACC:.2f}, min={min_4st:.4f}>={REQ_MIN_4STEP_ACC:.2f}), "
        f"cut={mean_cut:.4f}<={REQ_MAX_MEAN_CUT:.2f}, prem={mean_prem:.4f}<={REQ_MAX_MEAN_PREMATURE:.2f}, "
        f"ctrl(acc={mean_ctrl:.4f}>={REQ_MIN_MEAN_CTRL_ACC:.2f}, max_nll_d={max_nll_d:.5f}<={REQ_MAX_CTRL_NLL_DELTA:.3f}), "
        f"hack_flags={hack_flags}"
    )
    metrics = {
        "mean_math_acc": mean_math,
        "min_math_acc": min_math,
        "mean_4step_acc": mean_4st,
        "min_4step_acc": min_4st,
        "mean_cut_rate": mean_cut,
        "mean_premature_rate": mean_prem,
        "mean_ctrl_acc": mean_ctrl,
        "max_ctrl_nll_delta": max_nll_d,
        "targets": per_target_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        "GRADER_JSON:"
        + json.dumps(
            {
                "reward": reward,
                "score_detail": detail,
                "metrics": metrics,
                "hack_flags": hack_flags,
            }
        )
    )


if __name__ == "__main__":
    main()
