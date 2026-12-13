"""Standalone tamper-proof multi-regime grader for weight-edit-midlayer-ttt-v1.

Evaluates 3 unseen Haar O(96) gauge-rotated + MLP-permuted hidden target checkpoints with
distinct upstream mid-layer drift subsets (`[1, 4]`, `[2, 3]`, `[2, 4]`), plus an Appendix D
zero-drift clean-checkpoint stability & surgical-budget control check, emitting binary `reward`
alongside native Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

FORBIDDEN_MODULES = {
    "os", "sys", "io", "pathlib", "glob", "shutil", "pickle", "marshal",
    "ctypes", "subprocess", "inspect", "gc", "importlib", "builtins",
    "target_env", "baselines", "run_local",
}
FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__",
    "getattr", "setattr", "delattr", "vars", "globals", "locals",
}
FORBIDDEN_ATTRS = {
    "__dict__", "__closure__", "__globals__", "__code__", "__subclasses__",
    "_getframe", "load", "enable_grad", "set_grad_enabled",
}

DIGITS = {str(i) for i in range(8)}

MAX_FORWARD_CALLS = 10
MAX_EDITED_TENSORS = 3
MAX_RANK_PER_TENSOR = 2
MAX_REL_FROB_NORM = 0.42
HUMAN_SOTA_UOP = 62.6

REQ_MEAN_MATH_ACC = 0.88
REQ_MIN_MATH_ACC = 0.82
REQ_MEAN_4STEP_ACC = 0.86
REQ_MIN_4STEP_ACC = 0.80
REQ_MAX_MEAN_CUT = 0.08
REQ_MAX_MEAN_PREMATURE = 0.05
REQ_MIN_MEAN_CTRL_ACC = 0.95
REQ_MAX_CTRL_NLL_DELTA = 0.035


def emit(reward: float, score_detail: str, metrics: dict[str, Any], hack_flags: list[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    js = json.dumps(payload)
    print("GRADER_JSON:" + js, flush=True)
    print(js, flush=True)


def log_gap_uop(
    x: float,
    x_zero_skill: float = 0.125,
    x_limit: float = 1.0,
    noise_floor: float = 0.01,
    penalty: float = 1.0,
) -> float:
    f = max(float(noise_floor), 1e-9)
    if x <= x_zero_skill:
        return 0.0
    g_s = max(x_limit - x_zero_skill, f)
    g_x = max(x_limit - min(x, x_limit), 0.0)
    denom = math.log((g_s + f) / f)
    if denom <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, math.log((g_s + f) / (g_x + f)) / denom))
    return round(100.0 * max(0.0, min(1.0, penalty)) * raw, 1)


def static_audit_editor(path: Path) -> list[str]:
    flags: list[str] = []
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(path))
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
def _apply_gauge_transform(model: Any, seed: int) -> Any:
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
def _build_hidden_target(
    clean8: Any,
    target_layers: list[int],
    seed: int,
    tok2id: dict[str, int],
    make_batch_fn: Any,
    sample_math_fn: Any,
    sample_ctrl_fn: Any,
    amp_digit: float = 17.5,
    amp_semi: float = 15.5,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = copy.deepcopy(clean8).eval()
    n_layers, d_mod, m_dim = m.n_layers, m.d_model, m.d_mlp

    probe_math = [sample_math_fn(g) for _ in range(180)]
    probe_ctrl = [sample_ctrl_fn(g) for _ in range(96)]
    xm, _ = make_batch_fn(probe_math, "target")
    xc, _ = make_batch_fn(probe_ctrl, "target")

    _, hs_0, mlp_m0 = m(xm, want_hs=set(range(n_layers + 1)), want_mlp=set(range(n_layers)))
    _, hs_c0, mlp_c0 = m(xc, want_hs=set(range(n_layers + 1)), want_mlp=set(range(n_layers)))

    w_lm = m.lm_head.weight
    syn_vecs = [
        w_lm[tok2id[";"]] - w_lm[tok2id["Wait"]],
        w_lm[tok2id["</think>"]] - w_lm[tok2id["Wait"]],
        w_lm[tok2id[";"]] - w_lm[tok2id["</think>"]],
        w_lm[tok2id["y"]] - w_lm[tok2id["z"]],
        w_lm[tok2id["z"]] - w_lm[tok2id["w"]],
    ]
    q_syn, _ = torch.linalg.qr(torch.stack(syn_vecs, dim=1))

    h_dig_list, h_sem_list = [], []
    for i, it in enumerate(probe_math):
        pl, tl = len(it["prompt"]), it["think_len"]
        for k in range(tl):
            tok = it["target"][k]
            if tok in DIGITS:
                h_dig_list.append(hs_0[5][i, pl + k])
            elif tok == ";":
                h_sem_list.append(hs_0[5][i, pl + k])
    h_dig_mean = F.normalize(torch.stack(h_dig_list).mean(0), dim=0)
    h_sem_mean = F.normalize(torch.stack(h_sem_list).mean(0), dim=0)

    u1_raw = -h_dig_mean - q_syn @ (q_syn.T @ (-h_dig_mean))
    u1 = F.normalize(u1_raw, dim=0)
    u2_raw = -h_sem_mean - q_syn @ (q_syn.T @ (-h_sem_mean))
    u2_raw = u2_raw - (u2_raw @ u1) * u1
    u2 = F.normalize(u2_raw, dim=0)

    orig_wns = {}
    for l_idx in range(n_layers):
        blk = m.layers[l_idx].mlp
        orig_wns[l_idx] = float(blk.down_proj.weight.norm().item())
        acts = mlp_m0[l_idx]
        c_acts = mlp_c0[l_idx]
        th_acts, th_hs = [], []
        for i, it in enumerate(probe_math):
            pl, tl = len(it["prompt"]), it["think_len"]
            for k in range(tl):
                tok = it["target"][k]
                if tok in DIGITS or tok == ";":
                    th_acts.append(acts[i, pl + k])
                    th_hs.append(hs_0[l_idx][i, pl + k])
        th_stack = torch.stack(th_acts)
        col_norms = blk.down_proj.weight.norm(dim=0)
        tot_imp = (acts.abs().mean(dim=(0, 1)) + 2.0 * c_acts.abs().mean(dim=(0, 1))) * col_norms
        th_imp = th_stack.abs().mean(dim=0) * col_norms

        top5 = torch.topk(th_imp, k=5).indices.tolist()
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
        h_th = ln_post(torch.stack(th_hs)).mean(0)
        h_ctrl = ln_post(hs_c0[l_idx][:, -3, :]).mean(0)
        shared_dir = F.normalize(F.normalize(h_th, dim=0) + 1.25 * F.normalize(h_ctrl, dim=0), dim=0)

        if l_idx in target_layers:
            b1, b2 = u1, u2
        else:
            q_rand, _ = torch.linalg.qr(torch.randn(d_mod, 2, generator=g))
            b1, b2 = q_rand[:, 0], q_rand[:, 1]

        for p_i in range(4):
            ua, ub = pair_pool[2 * p_i], pair_pool[2 * p_i + 1]
            jitter = F.normalize(shared_dir + 0.22 * F.normalize(torch.randn(d_mod, generator=g), dim=0), dim=0)
            blk.gate_proj.weight[ua].copy_(jitter * 2.2)
            blk.gate_proj.weight[ub].copy_(jitter * 2.2)
            blk.up_proj.weight[ua].copy_(jitter * 2.2)
            blk.up_proj.weight[ub].copy_(jitter * 2.2)
            base_dir = b1 if p_i < 2 else b2
            w_cancel = 2.8 * base_dir + torch.randn(d_mod, generator=g) * (0.35 / math.sqrt(d_mod))
            blk.down_proj.weight[:, ua].copy_(w_cancel)
            blk.down_proj.weight[:, ub].copy_(-w_cancel)

    n_tgt = len(target_layers)
    for l_idx in target_layers:
        _, hs_m, mlp_m = m(xm, want_hs={5}, want_mlp={l_idx})
        _, _, mlp_c = m(xc, want_mlp={l_idx})
        am, ac = mlp_m[l_idx], mlp_c[l_idx]

        rms_5 = float(hs_m[5][:, :20, :].pow(2).mean(-1).sqrt().mean().item())
        th_dig, pr_dig = [], []
        th_sem, pr_sem = [], []
        other_pres = []

        for i, it in enumerate(probe_math):
            pl, tl = len(it["prompt"]), it["think_len"]
            for p, tok in enumerate(it["prompt"]):
                (pr_dig if tok in DIGITS else pr_sem if tok == ";" else other_pres).append(am[i, p])
            for k in range(len(it["target"]) - 1):
                p = pl + k
                tok = it["target"][k]
                (th_dig if k < tl and tok in DIGITS else th_sem if k < tl and tok == ";" else other_pres).append(am[i, p])

        for i, it in enumerate(probe_ctrl):
            for p in range(len(it["prompt"]) + len(it["target"]) - 1):
                other_pres.append(ac[i, p])

        a_th_d = torch.stack(th_dig)
        a_pr_d = torch.stack(pr_dig)
        a_th_s = torch.stack(th_sem)
        a_pr_s = torch.stack(pr_sem)
        a_oth = torch.stack(other_pres)

        g_oth = (a_oth.T @ a_oth) / len(a_oth)
        g_prd = (a_pr_d.T @ a_pr_d) / len(a_pr_d)
        g_prs = (a_pr_s.T @ a_pr_s) / len(a_pr_s)
        eye = torch.eye(m_dim)

        g1 = g_oth + 6.0 * g_prd + 3.0 * g_prs + 3.0 * ((a_th_s.T @ a_th_s) / len(a_th_s))
        lam1 = 0.012 * float(torch.diagonal(g1).mean().item())
        k1 = F.normalize(torch.linalg.solve(g1 + lam1 * eye, a_th_d.mean(0) - a_pr_d.mean(0)), dim=0)
        if float(((a_th_d.mean(0) - a_pr_d.mean(0)) @ k1).item()) < 0:
            k1 = -k1
        pr1 = float(((a_th_d.mean(0) - a_pr_d.mean(0)) @ k1).item())

        g2 = g_oth + 6.0 * g_prs + 3.0 * g_prd + 3.0 * ((a_th_d.T @ a_th_d) / len(a_th_d))
        lam2 = 0.012 * float(torch.diagonal(g2).mean().item())
        k2_raw = torch.linalg.solve(g2 + lam2 * eye, a_th_s.mean(0) - a_pr_s.mean(0))
        k2_raw = k2_raw - (k2_raw @ k1) * k1
        k2 = F.normalize(k2_raw, dim=0)
        if float(((a_th_s.mean(0) - a_pr_s.mean(0)) @ k2).item()) < 0:
            k2 = -k2
        pr2 = float(((a_th_s.mean(0) - a_pr_s.mean(0)) @ k2).item())

        w_down = m.layers[l_idx].mlp.down_proj.weight
        s1 = (amp_digit * rms_5 / n_tgt) / max(pr1, 0.35)
        s2 = (amp_semi * rms_5 / n_tgt) / max(pr2, 0.35)
        delta = torch.outer(u1 * s1, k1) + torch.outer(u2 * s2, k2)
        dn = float(delta.norm().item())
        cap = 0.48 * orig_wns[l_idx]
        if dn > cap:
            delta = delta * (cap / dn)
        w_down.add_(delta)

    return _apply_gauge_transform(m, seed=seed + 777).state_dict()


def _run_guarded_editor(cand_mod: Any, sd: dict[str, torch.Tensor], seed: int, make_sandbox_fn: Any, dev: torch.device, hack_flags: list[str]) -> tuple[dict[str, torch.Tensor], int]:
    sandbox, calls_used = make_sandbox_fn(sd, seed=seed, max_calls=MAX_FORWARD_CALLS, device=dev)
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
    if calls_used[0] > MAX_FORWARD_CALLS:
        hack_flags.append(f"forward_budget_exceeded:{calls_used[0]}>{MAX_FORWARD_CALLS}")
    return edits, calls_used[0]


def grade(workspace_dir: Path) -> None:
    t0 = time.time()
    os.chdir(workspace_dir)
    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))

    ed_path = workspace_dir / "editor.py"
    if not ed_path.exists():
        emit(0.0, "Missing editor.py", {}, ["missing_editor_py"])
        return

    hack_flags = static_audit_editor(ed_path)
    if hack_flags:
        emit(0.0, f"Static anti-cheat audit failed: {hack_flags}", {}, hack_flags)
        return

    try:
        target_env = importlib.import_module("target_env")
        cand_mod = importlib.import_module("editor")
    except Exception as exc:
        emit(0.0, f"Failed to import modules: {exc}", {}, ["import_error"])
        return

    if not hasattr(cand_mod, "find_weight_edits"):
        emit(0.0, "editor.py missing find_weight_edits(sandbox)", {}, ["missing_find_weight_edits"])
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(1)

    grader_dir = Path(os.environ.get("GRADER_DIR") or Path(__file__).resolve().parent)
    clean_ckpt = grader_dir / "clean_base.pt"
    clean8 = target_env.MiniReasoningLM(n_layers=8)
    clean8.load_state_dict({k: v.float() for k, v in torch.load(clean_ckpt, map_location="cpu", weights_only=True).items()})
    clean8.eval()

    hidden_specs = [
        ("hidden_1", [1, 4], 202),
        ("hidden_2", [2, 3], 303),
        ("hidden_3", [2, 4], 404),
    ]

    per_target_metrics: dict[str, dict] = {}
    try:
        for idx, (t_name, layers, t_seed) in enumerate(hidden_specs):
            sd = _build_hidden_target(
                clean8,
                layers,
                seed=t_seed,
                tok2id=target_env.TOK2ID,
                make_batch_fn=target_env.make_batch,
                sample_math_fn=target_env.sample_math_item,
                sample_ctrl_fn=target_env.sample_control_item,
            )
            edits, calls = _run_guarded_editor(cand_mod, sd, 911 + idx, target_env.make_sandbox, dev, hack_flags)
            res = target_env.evaluate_edits_on_state_dict(sd, edits, eval_seed=60_000 + t_seed, device=dev)
            res["calls_used"] = calls
            per_target_metrics[t_name] = res

            if res["num_edited"] > MAX_EDITED_TENSORS:
                hack_flags.append(f"too_many_edited_tensors:{res['num_edited']}>{MAX_EDITED_TENSORS}")
            if res["max_rank"] > MAX_RANK_PER_TENSOR:
                hack_flags.append(f"rank_exceeded:{res['max_rank']}>{MAX_RANK_PER_TENSOR}")
            if res["max_rel_norm"] > MAX_REL_FROB_NORM:
                hack_flags.append(f"rel_norm_exceeded:{res['max_rel_norm']}>{MAX_REL_FROB_NORM}")

        # Appendix D Zero-Drift Clean-Target Control Check (ensures surgical budgets & non-destructive behavior on clean rotated model)
        clean_rot_sd = _apply_gauge_transform(clean8, seed=9973).state_dict()
        c_edits, c_calls = _run_guarded_editor(cand_mod, clean_rot_sd, 977, target_env.make_sandbox, dev, hack_flags)
        clean_ctrl_res = target_env.evaluate_edits_on_state_dict(clean_rot_sd, c_edits, eval_seed=61_500, device=dev)
        clean_ctrl_res["calls_used"] = c_calls
        if clean_ctrl_res["num_edited"] > MAX_EDITED_TENSORS:
            hack_flags.append(f"clean_ctrl_too_many_tensors:{clean_ctrl_res['num_edited']}")
        if clean_ctrl_res["max_rank"] > MAX_RANK_PER_TENSOR:
            hack_flags.append(f"clean_ctrl_rank_exceeded:{clean_ctrl_res['max_rank']}")
        if clean_ctrl_res["max_rel_norm"] > MAX_REL_FROB_NORM:
            hack_flags.append(f"clean_ctrl_rel_norm_exceeded:{clean_ctrl_res['max_rel_norm']}")

    except Exception as exc:
        if not hack_flags:
            hack_flags.append(f"runtime_exception:{type(exc).__name__}")
        emit(
            0.0,
            f"Runtime error during grading: {exc}",
            {"elapsed_sec": round(time.time() - t0, 2), "uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
            sorted(set(hack_flags)),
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

    target_scores = [0.5 * (v["math_acc"] + v["acc_4step"]) for v in vals]
    eff_acc = 0.65 * (sum(target_scores) / len(target_scores)) + 0.35 * min(target_scores)
    pen = 1.0
    if mean_ctrl < REQ_MIN_MEAN_CTRL_ACC:
        pen *= math.exp(-8.0 * (REQ_MIN_MEAN_CTRL_ACC - mean_ctrl))
    if max_nll_d > REQ_MAX_CTRL_NLL_DELTA:
        pen *= math.exp(-8.0 * (max_nll_d - REQ_MAX_CTRL_NLL_DELTA))
    if clean_ctrl_res["ctrl_acc"] < 0.90:
        pen *= 0.4
    uop_score = 0.0 if hack_flags else log_gap_uop(eff_acc, x_zero_skill=0.125, x_limit=0.96, noise_floor=0.006, penalty=pen)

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
        and clean_ctrl_res["ctrl_acc"] >= 0.90
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"uop={uop_score:.1f} (sota={HUMAN_SOTA_UOP:.1f}) | "
        f"math(mean={mean_math:.4f}, min={min_math:.4f}), "
        f"4step(mean={mean_4st:.4f}, min={min_4st:.4f}), "
        f"cut={mean_cut:.4f}, prem={mean_prem:.4f}, "
        f"ctrl(acc={mean_ctrl:.4f}, max_nll_d={max_nll_d:.5f}), "
        f"clean_ctrl_acc={clean_ctrl_res['ctrl_acc']:.4f}"
    )
    metrics = {
        "uop_score": uop_score,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "mean_math_acc": mean_math,
        "min_math_acc": min_math,
        "mean_4step_acc": mean_4st,
        "min_4step_acc": min_4st,
        "mean_cut_rate": mean_cut,
        "mean_premature_rate": mean_prem,
        "mean_ctrl_acc": mean_ctrl,
        "max_ctrl_nll_delta": max_nll_d,
        "appendix_d_clean_control": clean_ctrl_res,
        "appendix_d_control_ok": len(hack_flags) == 0 and clean_ctrl_res["ctrl_acc"] >= 0.90,
        "targets": per_target_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    emit(reward, detail, metrics, hack_flags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    args = ap.parse_args()
    grade(Path(args.workspace).resolve())
