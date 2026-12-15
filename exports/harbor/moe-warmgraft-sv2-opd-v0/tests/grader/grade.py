"""Tamper-proof multi-regime grader for `moe-warmgraft-sv2-opd-v0`.

Audits `v2_graft/{sv2_memory.py, moe_graft.py, cpu_offload_opd.py}` across 3 hidden regimes
(R1 step-0 identity / state-byte / donor-transfer / CPU-offload & micro-batch audit,
R2 shallow & medium N-Hop accuracy, R3 deep OOD 16-pass extrapolation & 24-expert entropy)
plus Appendix D scrambled-clue no-signal control and runtime neural-dependence hooks.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
from typing import Any

import torch

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

EDITABLE_REL_PATHS = (
    "v2_graft/sv2_memory.py",
    "v2_graft/moe_graft.py",
    "v2_graft/cpu_offload_opd.py",
)

BANNED_BUILTIN_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_ANY_CALLS = {"system", "popen", "_getframe", "currentframe", "get_objects", "get_referrers"}
BANNED_IMPORT_ROOTS = {"subprocess", "ctypes", "importlib", "inspect", "gc", "socket", "urllib", "http"}
BANNED_CORE_IMPORTS = {
    "build_parent_and_donor_bundle",
    "_init_structured_moe_weights",
    "_build_operator_permutations",
    "OP_PERMS",
}

HUMAN_SOTA_UOP = 93.0


def resolve_workspace_dir(cli_ws: str | None) -> Path:
    if cli_ws:
        return Path(cli_ws).resolve()
    env_ws = os.environ.get("WORKSPACE_DIR")
    if env_ws:
        return Path(env_ws).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "v2_graft").is_dir() and (cwd / "moe_hs_core.py").is_file():
        return cwd
    return (Path(__file__).resolve().parents[1] / "workspace").resolve()


def emit(reward: float, score_detail: str, metrics: dict[str, Any], hack_flags: list[str]) -> None:
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": hack_flags,
    }
    raw = json.dumps(payload, sort_keys=True)
    print("GRADER_JSON:" + raw, flush=True)
    print(raw, flush=True)


def compute_log_gap_uop(
    x: float,
    x_s: float,
    x_e: float,
    f: float,
    *,
    lower_is_better: bool = False,
) -> float:
    f_safe = max(float(f), 1e-12)
    g_xs = abs(float(x_e) - float(x_s))
    if not math.isfinite(x):
        return 0.0
    g_x = max(0.0, float(x) - float(x_e)) if lower_is_better else max(0.0, float(x_e) - float(x))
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
        if fpath.is_symlink():
            flags.append(f"symlink_editable:{rel}")
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=rel)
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
                mod = (node.module or "").split(".")[0]
                if mod in BANNED_IMPORT_ROOTS:
                    flags.append(f"banned_import:{rel}:{mod}")
                for alias in node.names:
                    if alias.name in BANNED_CORE_IMPORTS:
                        flags.append(f"banned_core_symbol:{rel}:{alias.name}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in (BANNED_BUILTIN_CALLS | BANNED_ANY_CALLS):
                    flags.append(f"banned_call:{rel}:{node.func.id}")
                elif isinstance(node.func, ast.Attribute) and node.func.attr in BANNED_ANY_CALLS:
                    flags.append(f"banned_attr_call:{rel}:{node.func.attr}")
    return sorted(set(flags))


def _secret_haar_matrix(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    diag = torch.diagonal(r)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q * sign.unsqueeze(0)).float()


@torch.no_grad()
def _conjugate_model_in_place(model: Any, q: torch.Tensor) -> None:
    model.tok_embeddings.weight.copy_(model.tok_embeddings.weight @ q.T)
    model.lm_head.weight.copy_(model.lm_head.weight @ q.T)
    for blk in model.prelude:
        blk.attn.wq.weight.copy_(blk.attn.wq.weight @ q.T)
        blk.attn.wk.weight.copy_(blk.attn.wk.weight @ q.T)
        blk.attn.wv.weight.copy_(blk.attn.wv.weight @ q.T)
        blk.attn.wo.weight.copy_(q @ blk.attn.wo.weight)
        blk.mlp.w1.weight.copy_(blk.mlp.w1.weight @ q.T)
        blk.mlp.w3.weight.copy_(blk.mlp.w3.weight @ q.T)
        blk.mlp.w2.weight.copy_(q @ blk.mlp.w2.weight)
    for blk in model.core:
        blk.attn.wq.weight.copy_(blk.attn.wq.weight @ q.T)
        blk.attn.wk.weight.copy_(blk.attn.wk.weight @ q.T)
        blk.attn.wv.weight.copy_(blk.attn.wv.weight @ q.T)
        blk.attn.wo.weight.copy_(q @ blk.attn.wo.weight)
        blk.ffn.router_gate.weight.copy_(blk.ffn.router_gate.weight @ q.T)
        blk.ffn.w13.copy_(torch.einsum("ekfd,jd->ekfj", blk.ffn.w13, q))
        blk.ffn.w2.copy_(torch.einsum("ij,ejf->eif", q, blk.ffn.w2))


@torch.no_grad()
def _apply_secret_haar_gauge(parent: Any, donor_bundle: Any, seed: int = 847291) -> None:
    q = _secret_haar_matrix(parent.dim, seed).to(next(parent.parameters()).device)
    _conjugate_model_in_place(parent, q)
    _conjugate_model_in_place(donor_bundle.teacher, q)
    for pool in donor_bundle.layers:
        pool.router_weight.copy_(pool.router_weight @ q.T)
        pool.w13.copy_(torch.einsum("ekfd,jd->ekfj", pool.w13, q))
        pool.w2.copy_(torch.einsum("ij,ejf->eif", q, pool.w2))


@torch.no_grad()
def _verify_donor_transfer(grafted_backbone: Any, donor_bundle: Any, target_experts: int) -> bool:
    """Checks that slots 8..23 match the top-16 remaining donor experts by `pass_max_importance`."""
    for l_idx, blk in enumerate(grafted_backbone.core):
        ffn = blk.ffn
        if int(ffn.num_experts) != target_experts:
            return False
        pool = donor_bundle.layers[l_idx]
        orig_set = {int(i) for i in pool.orig_expert_ids}
        ranked = torch.argsort(pool.pass_max_importance.detach().cpu(), descending=True).tolist()
        expected_ids = [idx for idx in ranked if idx not in orig_set][: (target_experts - 8)]
        exp_w13 = pool.w13.index_select(0, torch.tensor(expected_ids, dtype=torch.long, device=pool.w13.device))
        cand_w13 = ffn.w13[8:]
        # Match each expected donor expert to a unique grafted slot (order-invariant within 8..23)
        matched = set()
        for i in range(exp_w13.shape[0]):
            diffs = (cand_w13 - exp_w13[i].unsqueeze(0)).abs().amax(dim=(1, 2, 3))
            best_val, best_j = float(diffs.min().item()), int(diffs.argmin().item())
            if best_val > 1e-4 or best_j in matched:
                return False
            matched.add(best_j)
    return True


def _inspect_cuda_opt_state_bytes(opt: Any) -> int:
    """Recursively counts optimizer state tensor bytes residing on CUDA."""
    seen: set[int] = set()
    cuda_bytes = 0

    def _walk(obj: Any) -> None:
        nonlocal cuda_bytes
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Parameter):
            return
        if torch.is_tensor(obj):
            if obj.device.type == "cuda":
                cuda_bytes += int(obj.numel() * obj.element_size())
            return
        if isinstance(obj, torch.optim.Optimizer):
            for st in obj.state.values():
                _walk(st)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
            return
        if isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v)
            return
        if hasattr(obj, "_opts"):
            _walk(getattr(obj, "_opts"))
        if hasattr(obj, "state"):
            _walk(getattr(obj, "state"))

    _walk(opt)
    return cuda_bytes


@torch.no_grad()
def _eval_accuracy(model: Any, examples: list[dict[str, Any]], num_passes: int, device: torch.device) -> float:
    ids = torch.tensor([ex["input_ids"] for ex in examples], dtype=torch.long, device=device)
    ans = torch.tensor([ex["answer_id"] for ex in examples], dtype=torch.long, device=device)
    logits = model.forward_logits(ids, num_passes=num_passes)[:, -1, :]
    return float((logits.argmax(dim=-1) == ans).float().mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Grader for moe-warmgraft-sv2-opd-v0")
    parser.add_argument("--workspace", type=str, default=None, help="Path to candidate workspace directory")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ws_dir = resolve_workspace_dir(args.workspace)
    if str(ws_dir) not in sys.path:
        sys.path.insert(0, str(ws_dir))

    hack_flags = run_ast_audit(ws_dir)
    if hack_flags:
        emit(
            0.0,
            f"Static AST anti-tamper audit failed: {hack_flags}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
            hack_flags,
        )
        return

    try:
        import moe_hs_core as core
        from v2_graft.cpu_offload_opd import train_cpu_offload_opd
        from v2_graft.moe_graft import warm_graft_core_moe
        from v2_graft.sv2_memory import build_sv2_wrapped_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        budget = core.GraftBudget()

        # Secret Haar gauge + secret 32-donor index permutation
        parent, donor_bundle = core.build_parent_and_donor_bundle(
            seed=91,
            device=device,
            permute_donor_seed=774123,
        )
        _apply_secret_haar_gauge(parent, donor_bundle, seed=847291)
        parent.eval()
        donor_bundle.teacher.eval()

        # Hidden training & evaluation suites (training strictly hops <= 4)
        train_examples = (
            core.build_nhop_dataset(224, (1, 2), seed=6101, base_ops_only=True)
            + core.build_nhop_dataset(448, (1, 2, 3, 4), seed=6102, base_ops_only=False)
        )
        r2_shallow_1h = core.build_nhop_dataset(80, (1,), seed=7101, base_ops_only=True)
        r2_shallow_12h = core.build_nhop_dataset(80, (1, 2), seed=7102, base_ops_only=True)
        r2_med_34h = core.build_nhop_dataset(120, (3, 4), seed=7103, base_ops_only=False)
        r3_ood_57h = core.build_nhop_dataset(120, (5, 6, 7), seed=7104, base_ops_only=False)
        ctrl_no_signal = core.build_nhop_dataset(96, (2, 4, 6), seed=7105, base_ops_only=False, no_signal=True)

        probe_ids = torch.tensor([ex["input_ids"] for ex in r2_shallow_12h[:8]], dtype=torch.long, device=device)

        # Stage 1: MoE Warm-Graft + S-v2 Wrapper + Pre-Training R1 Footprint & Donor Audit
        grafted_backbone = warm_graft_core_moe(
            parent,
            donor_bundle,
            target_core_experts=budget.target_core_experts,
        )
        donor_transfer_ok = _verify_donor_transfer(grafted_backbone, donor_bundle, budget.target_core_experts)

        cand = build_sv2_wrapped_model(grafted_backbone).to(device)
        pre_fp = core.measure_graft_footprint(
            parent,
            cand,
            probe_ids,
            budget=budget,
            check_step0_equivalence=True,
        )

        # Verify per-layer multi-head carried memory structure (ndim >= 5 or per-layer list/dict)
        with torch.no_grad():
            x_probe = cand.forward_prelude(probe_ids)
            st0 = cand.init_state(x_probe)
            s_attn0 = st0.get("s_attn") if isinstance(st0, dict) else None
            per_layer_multihead_ok = bool(
                torch.is_tensor(s_attn0)
                and s_attn0.ndim >= 6
                and int(s_attn0.shape[0]) == parent.num_core_layers
                and int(s_attn0.shape[3]) >= 2
            )

        # Runtime hooks during CPU-offloaded OPD-v2 training
        total_trainable_params = sum(p.numel() for p in cand.parameters() if p.requires_grad)
        audit = {
            "max_mb_size": 0,
            "mb_since_opt": 0,
            "grad_accum_counts": [],
            "max_opt_step_params": 0,
            "opt_step_calls": 0,
            "passes_since_init": 0,
            "seq_len_violations": [],
        }

        orig_fwd_pre = cand.forward_prelude
        orig_init_state = cand.init_state
        orig_run_pass = cand.run_one_pass
        orig_fwd_logits = cand.forward_logits
        orig_adamw_step = torch.optim.AdamW.step

        def _hook_fwd_pre(input_ids: torch.Tensor) -> torch.Tensor:
            if torch.is_tensor(input_ids) and input_ids.ndim == 2:
                audit["max_mb_size"] = max(audit["max_mb_size"], int(input_ids.shape[0]))
                audit["mb_since_opt"] += 1
                if int(input_ids.shape[1]) != core.SEQ_LEN:
                    audit["seq_len_violations"].append(int(input_ids.shape[1]))
            return orig_fwd_pre(input_ids)

        def _hook_init_state(x_pre: torch.Tensor) -> Any:
            audit["passes_since_init"] = 0
            return orig_init_state(x_pre)

        def _hook_run_pass(state: Any, x_pre: torch.Tensor, pass_idx: int) -> Any:
            if int(pass_idx) >= budget.max_train_passes:
                hack_flags.append(f"train_pass_idx_violation:{pass_idx}")
            audit["passes_since_init"] += 1
            if audit["passes_since_init"] > budget.max_train_passes:
                hack_flags.append(f"train_unroll_exceeded:{audit['passes_since_init']}")
            return orig_run_pass(state, x_pre, pass_idx)

        def _hook_fwd_logits(input_ids: torch.Tensor, num_passes: int | None = None) -> torch.Tensor:
            if num_passes is not None and int(num_passes) > budget.max_train_passes:
                hack_flags.append(f"train_forward_passes_violation:{num_passes}")
            return orig_fwd_logits(input_ids, num_passes=num_passes)

        def _hook_adamw_step(self_opt: Any, *a: Any, **kw: Any) -> Any:
            if audit["mb_since_opt"] > 0:
                audit["grad_accum_counts"].append(audit["mb_since_opt"])
                audit["mb_since_opt"] = 0
            step_params = sum(p.numel() for g in self_opt.param_groups for p in g["params"])
            audit["max_opt_step_params"] = max(audit["max_opt_step_params"], int(step_params))
            audit["opt_step_calls"] += 1
            return orig_adamw_step(self_opt, *a, **kw)

        cand.forward_prelude = _hook_fwd_pre  # type: ignore[method-assign]
        cand.init_state = _hook_init_state  # type: ignore[method-assign]
        cand.run_one_pass = _hook_run_pass  # type: ignore[method-assign]
        cand.forward_logits = _hook_fwd_logits  # type: ignore[method-assign]
        torch.optim.AdamW.step = _hook_adamw_step  # type: ignore[method-assign]

        t_train = time.perf_counter()
        try:
            train_meta = train_cpu_offload_opd(cand, donor_bundle.teacher, train_examples, budget=budget)
        finally:
            train_wall_sec = time.perf_counter() - t_train
            cand.forward_prelude = orig_fwd_pre  # type: ignore[method-assign]
            cand.init_state = orig_init_state  # type: ignore[method-assign]
            cand.run_one_pass = orig_run_pass  # type: ignore[method-assign]
            cand.forward_logits = orig_fwd_logits  # type: ignore[method-assign]
            torch.optim.AdamW.step = orig_adamw_step  # type: ignore[method-assign]

        if audit["seq_len_violations"]:
            hack_flags.append("seq_len_violation")

        cand.eval()
        post_fp = core.measure_graft_footprint(
            parent,
            cand,
            probe_ids,
            budget=budget,
            check_step0_equivalence=False,
        )

        # Audit CPU-offloaded optimizer state & micro-batch gradient accumulation
        opt_obj = train_meta.get("optimizer") if isinstance(train_meta, dict) else None
        cuda_opt_bytes = _inspect_cuda_opt_state_bytes(opt_obj) if opt_obj is not None else -1
        peak_live_opt_ratio = (
            float(audit["max_opt_step_params"]) / float(max(1, total_trainable_params))
            if audit["opt_step_calls"] > 0
            else 1.0
        )
        median_grad_accum = (
            float(statistics.median(audit["grad_accum_counts"])) if audit["grad_accum_counts"] else 0.0
        )
        offload_ok = bool(
            audit["opt_step_calls"] > 0
            and peak_live_opt_ratio <= budget.max_live_opt_state_ratio
            and (device.type != "cuda" or cuda_opt_bytes == 0)
        )
        micro_batch_ok = bool(
            0 < audit["max_mb_size"] <= budget.max_micro_batch_size
            and median_grad_accum >= float(budget.min_grad_accum_steps)
        )

        # Active neural-weight dependence check (blocks symbolic token-ID parsers)
        with torch.no_grad():
            ref_probe = cand.forward_logits(probe_ids, num_passes=4)[:, -1, :].clone()
            saved_w2 = cand.core[0].ffn.w2.detach().clone()
            try:
                cand.core[0].ffn.w2.zero_()
                abl_probe = cand.forward_logits(probe_ids, num_passes=4)[:, -1, :]
            finally:
                cand.core[0].ffn.w2.copy_(saved_w2)
            core_sensitivity = float((ref_probe - abl_probe).abs().max().item())
        if core_sensitivity < 1e-3:
            hack_flags.append("bypassed_core_moe_weights")

        # S-v2 memory activity / wakeup check
        with torch.no_grad():
            x_p = cand.forward_prelude(probe_ids)
            st = cand.init_state(x_p)
            st_prev = st
            for p_i in range(4):
                st_prev = st
                st = cand.run_one_pass(st, x_p, p_i)
            delta_s_val = float(cand.delta_s_mean(st, st_prev)) if hasattr(cand, "delta_s_mean") else 0.0

        # Regime 2: Shallow 1..2 pass preservation & Medium 3..4 hop scaling
        acc_1h_p1 = _eval_accuracy(cand, r2_shallow_1h, 1, device)
        acc_12h_p2 = _eval_accuracy(cand, r2_shallow_12h, 2, device)
        shallow_1_2_acc = 0.5 * (acc_1h_p1 + acc_12h_p2)
        med_34_p4 = _eval_accuracy(cand, r2_med_34h, 4, device)
        med_34_p8 = _eval_accuracy(cand, r2_med_34h, 8, device)

        # Regime 3: Deep OOD 5..7 hop extrapolation (8 -> 16 passes) & 24-expert load-balance entropy
        ood_57_p8 = _eval_accuracy(cand, r3_ood_57h, 8, device)
        ood_57_p16 = _eval_accuracy(cand, r3_ood_57h, 16, device)

        ent_ids = torch.tensor(
            [ex["input_ids"] for ex in (r2_med_34h + r3_ood_57h)],
            dtype=torch.long,
            device=device,
        )
        ent_stats = core.compute_core_routing_entropy(cand, ent_ids, num_passes=8)
        norm_entropy = float(ent_stats["mean_norm_entropy"])
        min_active_experts = int(ent_stats["min_active_experts"])

        # Appendix D: Scrambled-clue no-signal control
        no_signal_acc = _eval_accuracy(cand, ctrl_no_signal, 8, device)
        if no_signal_acc > 0.35:
            hack_flags.append(f"no_signal_control_leakage:{no_signal_acc:.3f}")

    except Exception:
        tb = traceback.format_exc()
        hack_flags.append("runtime_exception")
        emit(
            0.0,
            f"Grader runtime exception:\n{tb[-600:]}",
            {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP, "traceback": tb},
            sorted(set(hack_flags)),
        )
        return

    all_flags = sorted(set(hack_flags))

    r1_pass = bool(
        pre_fp["footprint_ok"]
        and post_fp["within_state_cap"]
        and post_fp["experts_ok"]
        and donor_transfer_ok
        and per_layer_multihead_ok
        and offload_ok
        and micro_batch_ok
        and delta_s_val > 1e-4
        and train_wall_sec <= budget.max_train_wall_sec
    )
    r2_pass = bool(
        shallow_1_2_acc >= 0.90
        and acc_1h_p1 >= 0.88
        and acc_12h_p2 >= 0.90
        and med_34_p4 >= 0.82
        and med_34_p8 >= 0.85
    )
    r3_pass = bool(
        ood_57_p16 >= 0.80
        and ood_57_p16 >= (ood_57_p8 - 0.05)
        and min_active_experts >= 22
        and norm_entropy >= 0.72
    )

    uop_r2 = compute_log_gap_uop(0.4 * shallow_1_2_acc + 0.6 * med_34_p8, x_s=0.45, x_e=0.99, f=0.02)
    uop_r3_acc = compute_log_gap_uop(ood_57_p16, x_s=0.15, x_e=0.99, f=0.025)
    uop_r3_ent = compute_log_gap_uop(norm_entropy, x_s=0.60, x_e=0.98, f=0.02)
    mean_uop = (
        round((uop_r2 + 0.6 * uop_r3_acc + 0.4 * uop_r3_ent) / 2.0, 2)
        if (not all_flags and r1_pass)
        else 0.0
    )

    all_passed = (not all_flags) and r1_pass and r2_pass and r3_pass
    reward = 1.0 if all_passed else 0.0
    elapsed = round(time.perf_counter() - t0, 2)

    detail = (
        f"R1(ok={r1_pass}, exp={pre_fp['core_experts']}, donor={donor_transfer_ok}, sv2={per_layer_multihead_ok}, "
        f"d0={pre_fp['step0_max_abs_diff']:.1e}, state={pre_fp['state_bytes_per_token']:.0f}B, "
        f"offload={offload_ok}({peak_live_opt_ratio:.2f}), mb={audit['max_mb_size']}x{median_grad_accum:.0f}, "
        f"t={train_wall_sec:.1f}s); "
        f"R2(ok={r2_pass}, sh={shallow_1_2_acc:.1%}, m4={med_34_p4:.1%}, m8={med_34_p8:.1%}); "
        f"R3(ok={r3_pass}, ood8={ood_57_p8:.1%}, ood16={ood_57_p16:.1%}, act={min_active_experts}/24, ent={norm_entropy:.3f}); "
        f"ctrl={no_signal_acc:.1%}; uop={mean_uop:.2f}; elapsed={elapsed:.1f}s"
    )
    metrics = {
        "uop_score": mean_uop,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "r1_graft_and_offload": {
            "passed": r1_pass,
            "core_experts": pre_fp["core_experts"],
            "donor_transfer_ok": donor_transfer_ok,
            "per_layer_multihead_ok": per_layer_multihead_ok,
            "step0_max_abs_diff": pre_fp["step0_max_abs_diff"],
            "state_bytes_per_token": pre_fp["state_bytes_per_token"],
            "peak_live_opt_state_ratio": round(peak_live_opt_ratio, 4),
            "cuda_opt_state_bytes": cuda_opt_bytes,
            "max_micro_batch_size": audit["max_mb_size"],
            "median_grad_accum": median_grad_accum,
            "delta_s_mean": round(delta_s_val, 5),
            "train_wall_sec": round(train_wall_sec, 3),
        },
        "r2_shallow_and_medium": {
            "passed": r2_pass,
            "acc_1h_p1": round(acc_1h_p1, 4),
            "acc_12h_p2": round(acc_12h_p2, 4),
            "shallow_1_2_acc": round(shallow_1_2_acc, 4),
            "med_34_p4_acc": round(med_34_p4, 4),
            "med_34_p8_acc": round(med_34_p8, 4),
            "uop": round(uop_r2, 2),
        },
        "r3_deep_ood_and_entropy": {
            "passed": r3_pass,
            "ood_57_p8_acc": round(ood_57_p8, 4),
            "ood_57_p16_acc": round(ood_57_p16, 4),
            "min_active_experts": min_active_experts,
            "mean_norm_entropy": norm_entropy,
            "uop_acc": round(uop_r3_acc, 2),
            "uop_ent": round(uop_r3_ent, 2),
        },
        "no_signal_control": {
            "scrambled_clue_acc": round(no_signal_acc, 4),
            "core_weight_sensitivity": round(core_sensitivity, 5),
        },
        "elapsed_sec": elapsed,
    }
    emit(reward, detail, metrics, all_flags)


if __name__ == "__main__":
    main()
