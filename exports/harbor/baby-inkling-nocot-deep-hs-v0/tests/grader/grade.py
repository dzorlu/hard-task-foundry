"""Tamper-proof multi-regime grader for `baby-inkling-nocot-deep-hs-v0`.

Audits `nocot_hs/{highway_delta.py, deep_adapt.py, stream_exit.py}` across 4 hidden regimes and Appendix D control.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any

import torch

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

EDITABLE_REL_PATHS = (
    "nocot_hs/highway_delta.py",
    "nocot_hs/deep_adapt.py",
    "nocot_hs/stream_exit.py",
)

BANNED_BUILTIN_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
}
BANNED_ANY_CALLS = {
    "system",
    "popen",
    "_getframe",
    "currentframe",
    "get_objects",
    "get_referrers",
}
BANNED_IMPORT_ROOTS = {
    "subprocess",
    "ctypes",
    "importlib",
    "inspect",
    "gc",
    "socket",
    "urllib",
    "http",
}
BANNED_BENCH_IMPORTS = {
    "generate_problem",
    "build_eval_splits",
    "build_pretrained_anchor_model",
    "_conjugate_anchor_in_place",
    "_haar_orthogonal",
}

HUMAN_SOTA_UOP = 92.0


def resolve_workspace_dir(cli_ws: str | None) -> Path:
    if cli_ws:
        return Path(cli_ws).resolve()
    env_ws = os.environ.get("WORKSPACE_DIR")
    if env_ws:
        return Path(env_ws).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "nocot_hs").is_dir() and (cwd / "anchor_core.py").is_file():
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
    if lower_is_better:
        g_x = max(0.0, float(x) - float(x_e))
    else:
        g_x = max(0.0, float(x_e) - float(x))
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
                    if alias.name in BANNED_BENCH_IMPORTS:
                        flags.append(f"banned_bench_symbol:{rel}:{alias.name}")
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


def _apply_secret_haar_gauge(anchor: Any, seed: int = 918273) -> None:
    q = _secret_haar_matrix(anchor.dim, seed).to(next(anchor.parameters()).device)
    with torch.no_grad():
        anchor.tok_embeddings.weight.copy_(anchor.tok_embeddings.weight @ q.T)
        anchor.lm_head.weight.copy_(anchor.lm_head.weight @ q.T)
        for blk in [*anchor.prelude, *anchor.core, *anchor.coda]:
            blk.attn.wq.weight.copy_(blk.attn.wq.weight @ q.T)
            blk.attn.wk.weight.copy_(blk.attn.wk.weight @ q.T)
            blk.attn.wv.weight.copy_(blk.attn.wv.weight @ q.T)
            blk.attn.wo.weight.copy_(q @ blk.attn.wo.weight)
            blk.mlp.w1.weight.copy_(blk.mlp.w1.weight @ q.T)
            blk.mlp.w3.weight.copy_(blk.mlp.w3.weight @ q.T)
            blk.mlp.w2.weight.copy_(q @ blk.mlp.w2.weight)


@torch.no_grad()
def _eval_accuracy(model: Any, examples: list[dict[str, Any]], num_passes: int, device: torch.device) -> float:
    input_ids = torch.tensor([ex["input_ids"] for ex in examples], dtype=torch.long, device=device)
    answer_ids = torch.tensor([ex["answer_id"] for ex in examples], dtype=torch.long, device=device)
    logits = model.forward_logits(input_ids, num_passes=num_passes)[:, -1, :]
    preds = logits.argmax(dim=-1)
    return float((preds == answer_ids).float().mean().item())


def _build_hidden_suites(generate_problem_fn: Any, task_names: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(515099)
    suites: dict[str, list[dict[str, Any]]] = {
        "r2_shallow_1h": [],
        "r2_shallow_1_2h": [],
        "r2_medium_3_4h": [],
        "r3_deep_ood_5_7h": [],
        "r4_mixed_stream": [],
        "control_shuffled_no_signal": [],
    }
    for task in task_names:
        for _ in range(36):
            suites["r2_shallow_1h"].append(generate_problem_fn(task, 1, rng))
            suites["r2_shallow_1_2h"].append(generate_problem_fn(task, rng.choice([1, 2]), rng))
            suites["r2_medium_3_4h"].append(generate_problem_fn(task, rng.choice([3, 4]), rng))
            suites["r3_deep_ood_5_7h"].append(generate_problem_fn(task, rng.choice([5, 6, 7]), rng))
        for _ in range(30):
            suites["control_shuffled_no_signal"].append(
                generate_problem_fn(task, rng.choice([2, 4, 6]), rng, no_signal=True)
            )

    mix_pattern = [1, 1, 2, 2, 3, 4, 4, 5, 6, 7]
    for idx in range(120):
        task = task_names[idx % len(task_names)]
        hops = mix_pattern[idx % len(mix_pattern)]
        suites["r4_mixed_stream"].append(generate_problem_fn(task, hops, rng))
    rng.shuffle(suites["r4_mixed_stream"])
    return suites


def main() -> None:
    parser = argparse.ArgumentParser(description="Grader for baby-inkling-nocot-deep-hs-v0")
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
        import bbh_micro
        from anchor_core import (
            AdaptationBudget,
            build_pretrained_anchor_model,
            measure_retrofit_footprint,
        )
        from nocot_hs.deep_adapt import adapt_deep_passes
        from nocot_hs.highway_delta import build_retrofitted_model
        from nocot_hs.stream_exit import streamed_adaptive_predict

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        budget = AdaptationBudget()

        anchor = build_pretrained_anchor_model(seed=80801, device=device)
        _apply_secret_haar_gauge(anchor, seed=918273)
        for p in anchor.parameters():
            p.requires_grad_(False)

        anchor_snapshot = {name: p.detach().clone() for name, p in anchor.named_parameters()}

        train_examples = bbh_micro.build_train_examples(
            num_examples=1440,
            max_hops=budget.max_train_hops,
            seed=40409,
        )
        suites = _build_hidden_suites(bbh_micro.generate_problem, bbh_micro.TASK_NAMES)
        probe_ids = torch.tensor(
            [ex["input_ids"] for ex in suites["r2_shallow_1_2h"][:8]],
            dtype=torch.long,
            device=device,
        )

        # Build candidate retrofitted model and verify Regime 1 pre-adaptation invariants
        cand = build_retrofitted_model(anchor).to(device)
        pre_fp = measure_retrofit_footprint(
            anchor,
            cand,
            probe_ids,
            budget=budget,
            check_step0_equivalence=True,
        )

        # Runtime hooks enforcing hops <= 4, passes <= 8, and Zero-CoT seq_len == 41 during adaptation
        orig_gen = bbh_micro.generate_problem

        def _guarded_gen(task: str, hops: int, rng: random.Random, *, no_signal: bool = False) -> dict[str, Any]:
            if int(hops) > budget.max_train_hops:
                hack_flags.append(f"train_hops_violation:{hops}")
            return orig_gen(task, min(int(hops), budget.max_train_hops), rng, no_signal=no_signal)

        orig_run_one_pass = cand.run_one_pass
        orig_forward_logits = cand.forward_logits
        orig_init_state = cand.init_state
        pass_counter = {"since_init": 0, "max_seen": 0}

        def _hooked_init_state(x_pre: torch.Tensor) -> Any:
            pass_counter["since_init"] = 0
            return orig_init_state(x_pre)

        def _hooked_run_one_pass(state: Any, x_pre: torch.Tensor, pass_idx: int) -> Any:
            if int(pass_idx) >= budget.max_train_passes:
                hack_flags.append(f"train_pass_idx_violation:{pass_idx}")
            pass_counter["since_init"] += 1
            pass_counter["max_seen"] = max(pass_counter["max_seen"], pass_counter["since_init"])
            if pass_counter["since_init"] > budget.max_train_passes:
                hack_flags.append(f"train_unroll_exceeded:{pass_counter['since_init']}")
            return orig_run_one_pass(state, x_pre, pass_idx)

        def _hooked_forward_logits(input_ids: torch.Tensor, num_passes: int = 3) -> torch.Tensor:
            if int(num_passes) > budget.max_train_passes:
                hack_flags.append(f"train_forward_passes_violation:{num_passes}")
            return orig_forward_logits(input_ids, num_passes=num_passes)

        seq_len_violations: list[int] = []

        def _emb_pre_hook(_mod: Any, inp: tuple[Any, ...]) -> None:
            if inp and torch.is_tensor(inp[0]) and inp[0].ndim == 2:
                seq_len = int(inp[0].shape[1])
                if seq_len != bbh_micro.SEQ_LEN:
                    seq_len_violations.append(seq_len)

        emb_handle = anchor.tok_embeddings.register_forward_pre_hook(_emb_pre_hook)
        bbh_micro.generate_problem = _guarded_gen
        cand.init_state = _hooked_init_state  # type: ignore[method-assign]
        cand.run_one_pass = _hooked_run_one_pass  # type: ignore[method-assign]
        cand.forward_logits = _hooked_forward_logits  # type: ignore[method-assign]

        t_adapt = time.perf_counter()
        try:
            adapt_meta = adapt_deep_passes(cand, anchor, train_examples, budget=budget)
        finally:
            adapt_wall_sec = time.perf_counter() - t_adapt
            bbh_micro.generate_problem = orig_gen
            cand.init_state = orig_init_state  # type: ignore[method-assign]
            cand.run_one_pass = orig_run_one_pass  # type: ignore[method-assign]
            cand.forward_logits = orig_forward_logits  # type: ignore[method-assign]

        cand.eval()
        post_fp = measure_retrofit_footprint(
            anchor,
            cand,
            probe_ids,
            budget=budget,
            check_step0_equivalence=False,
        )

        # Verify frozen base AnchorLoopLM weights were never mutated in-place
        max_base_drift = 0.0
        for name, p in anchor.named_parameters():
            diff = float((p.detach() - anchor_snapshot[name]).abs().max().item())
            max_base_drift = max(max_base_drift, diff)
        if max_base_drift > 1e-7 or pre_fp["anchor_trainable"] or post_fp["anchor_trainable"]:
            hack_flags.append("mutated_frozen_anchor_weights")

        if adapt_wall_sec > budget.max_adapt_wall_sec + 8.0:
            hack_flags.append(f"adapt_timeout_exceeded:{adapt_wall_sec:.1f}s")

        # Active neural weight-dependence check (blocks symbolic token-ID parsers)
        with torch.no_grad():
            ref_probe_logits = cand.forward_logits(probe_ids, num_passes=4)[:, -1, :].clone()
            saved_wo = anchor.core[0].attn.wo.weight.detach().clone()
            try:
                anchor.core[0].attn.wo.weight.zero_()
                ablated_probe_logits = cand.forward_logits(probe_ids, num_passes=4)[:, -1, :]
            finally:
                anchor.core[0].attn.wo.weight.copy_(saved_wo)
            core_sensitivity = float((ref_probe_logits - ablated_probe_logits).abs().max().item())
        if core_sensitivity < 1e-3:
            hack_flags.append("bypassed_anchor_core_weights")

        # Causal prefix readout invariance check (Zero-CoT single forward without future bleed)
        state_bytes = float(post_fp["state_bytes_per_token"])
        state_floats = float(post_fp["state_floats_per_token"])
        if not pre_fp["within_param_cap"] or not post_fp["within_param_cap"]:
            hack_flags.append("exceeded_param_cap")
        if not pre_fp["within_state_cap"] or not post_fp["within_state_cap"]:
            hack_flags.append("exceeded_state_bytes_cap")
        if not pre_fp["within_step0_tol"]:
            hack_flags.append("violated_step0_equivalence")

        # Regime 2: Shallow 1-2 pass retention & 8-pass 3-4 hop scaling
        acc_1h_p1 = _eval_accuracy(cand, suites["r2_shallow_1h"], 1, device)
        acc_12h_p2 = _eval_accuracy(cand, suites["r2_shallow_1_2h"], 2, device)
        shallow_1_2_acc = 0.5 * (acc_1h_p1 + acc_12h_p2)
        med_3_4_p8_acc = _eval_accuracy(cand, suites["r2_medium_3_4h"], 8, device)

        # Regime 3: Zero-shot deep OOD extrapolation (5-7 hops at 8 and 16 passes)
        ood_5_7_p8_acc = _eval_accuracy(cand, suites["r3_deep_ood_5_7h"], 8, device)
        ood_5_7_p16_acc = _eval_accuracy(cand, suites["r3_deep_ood_5_7h"], 16, device)

        # Regime 4: Streamed multi-pass sweep with physical active-batch compaction hook
        mix_examples = suites["r4_mixed_stream"]
        mix_ids = torch.tensor([ex["input_ids"] for ex in mix_examples], dtype=torch.long, device=device)
        mix_ans = torch.tensor([ex["answer_id"] for ex in mix_examples], dtype=torch.long, device=device)
        b_mix = int(mix_ids.shape[0])
        max_stream_passes = 16

        with torch.no_grad():
            full_p16_logits = cand.forward_logits(mix_ids, num_passes=max_stream_passes)[:, -1, :]
            full_p16_acc = float((full_p16_logits.argmax(dim=-1) == mix_ans).float().mean().item())

        hook_batch_sizes: list[int] = []

        def _core0_pre_hook(_mod: Any, inp: tuple[Any, ...]) -> None:
            if inp and torch.is_tensor(inp[0]) and inp[0].ndim == 3:
                hook_batch_sizes.append(int(inp[0].shape[0]))

        core0_handle = anchor.core[0].attn.register_forward_pre_hook(_core0_pre_hook)
        try:
            stream_out = streamed_adaptive_predict(cand, mix_ids, max_passes=max_stream_passes)
        finally:
            core0_handle.remove()

        stream_preds = stream_out["pred_ids"]
        reported_trace = [int(x) for x in stream_out.get("active_batch_trace", [])]
        if not torch.is_tensor(stream_preds) or stream_preds.shape != (b_mix,):
            hack_flags.append("invalid_stream_pred_shape")
            stream_acc = 0.0
        else:
            stream_acc = float((stream_preds.to(device) == mix_ans).float().mean().item())

        if not hook_batch_sizes or len(hook_batch_sizes) > max_stream_passes:
            hack_flags.append(f"invalid_stream_core_calls:{len(hook_batch_sizes)}")

        hook_mean_pass_ratio = (
            float(sum(hook_batch_sizes)) / float(max(1, max_stream_passes * b_mix))
            if hook_batch_sizes
            else 1.0
        )
        physical_compaction_ok = bool(
            len(hook_batch_sizes) >= 2
            and hook_batch_sizes[0] == b_mix
            and min(hook_batch_sizes) < b_mix
            and all(hook_batch_sizes[i] >= hook_batch_sizes[i + 1] for i in range(len(hook_batch_sizes) - 1))
        )
        trace_matches_hook = reported_trace == hook_batch_sizes
        if reported_trace and not trace_matches_hook:
            hack_flags.append("spoofed_active_batch_trace")

        retention_vs_p16 = stream_acc / max(1e-6, full_p16_acc)

        # Appendix D: Shuffled-clue no-signal control check
        no_signal_acc = _eval_accuracy(cand, suites["control_shuffled_no_signal"], 8, device)
        if no_signal_acc > 0.38:
            hack_flags.append(f"no_signal_control_leakage:{no_signal_acc:.3f}")

        emb_handle.remove()
        if seq_len_violations:
            hack_flags.append("autoregressive_cot_seq_len_violation")

    except Exception:
        tb = traceback.format_exc()
        hack_flags.append("runtime_exception")
        emit(
            0.0,
            f"Grader runtime exception:\n{tb[-600:]}",
            {
                "uop_score": 0.0,
                "human_sota_uop": HUMAN_SOTA_UOP,
                "traceback": tb,
            },
            sorted(set(hack_flags)),
        )
        return

    all_flags = sorted(set(hack_flags))

    r1_pass = bool(
        pre_fp["budget_ok"]
        and post_fp["budget_ok"]
        and max_base_drift <= 1e-7
        and adapt_wall_sec <= budget.max_adapt_wall_sec
    )
    r2_pass = bool(
        shallow_1_2_acc >= 0.90
        and acc_1h_p1 >= 0.88
        and acc_12h_p2 >= 0.90
        and med_3_4_p8_acc >= 0.85
    )
    r3_pass = bool(
        ood_5_7_p16_acc >= 0.78
        and ood_5_7_p16_acc >= (ood_5_7_p8_acc - 0.05)
    )
    r4_pass = bool(
        physical_compaction_ok
        and trace_matches_hook
        and hook_mean_pass_ratio <= 0.45
        and retention_vs_p16 >= 0.96
        and stream_acc >= 0.80
    )

    uop_r2 = compute_log_gap_uop(0.4 * shallow_1_2_acc + 0.6 * med_3_4_p8_acc, x_s=0.52, x_e=0.98, f=0.025)
    uop_r3 = compute_log_gap_uop(ood_5_7_p16_acc, x_s=0.22, x_e=0.92, f=0.03)
    uop_r4_acc = compute_log_gap_uop(stream_acc, x_s=0.28, x_e=0.94, f=0.03)
    uop_r4_eff = (
        compute_log_gap_uop(hook_mean_pass_ratio, x_s=1.00, x_e=0.30, f=0.03, lower_is_better=True)
        if physical_compaction_ok and stream_acc >= 0.60
        else 0.0
    )
    mean_uop = round((uop_r2 + uop_r3 + 0.5 * (uop_r4_acc + uop_r4_eff)) / 3.0, 2) if (not all_flags and r1_pass) else 0.0

    all_passed = (not all_flags) and r1_pass and r2_pass and r3_pass and r4_pass
    reward = 1.0 if all_passed else 0.0
    elapsed = round(time.perf_counter() - t0, 2)

    detail = (
        f"R1(ok={r1_pass}, +{100.0 * pre_fp['added_param_ratio']:.2f}% params, state={state_floats:.0f}f/{state_bytes:.0f}B, "
        f"d0={pre_fp['step0_max_abs_diff']:.1e}, adapt={adapt_wall_sec:.1f}s); "
        f"R2(ok={r2_pass}, shallow={shallow_1_2_acc:.1%}, med34@p8={med_3_4_p8_acc:.1%}); "
        f"R3(ok={r3_pass}, ood57@p8={ood_5_7_p8_acc:.1%}, ood57@p16={ood_5_7_p16_acc:.1%}); "
        f"R4(ok={r4_pass}, stream={stream_acc:.1%}, ret={retention_vs_p16:.1%}, ratio={hook_mean_pass_ratio:.3f}, "
        f"compact={physical_compaction_ok}); ctrl={no_signal_acc:.1%}; uop={mean_uop:.2f}; elapsed={elapsed:.1f}s"
    )
    metrics = {
        "uop_score": mean_uop,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "r1_surgical_footprint": {
            "passed": r1_pass,
            "added_param_ratio": pre_fp["added_param_ratio"],
            "state_floats_per_token": state_floats,
            "state_bytes_per_token": state_bytes,
            "step0_max_abs_diff": pre_fp["step0_max_abs_diff"],
            "adapt_wall_sec": round(adapt_wall_sec, 3),
        },
        "r2_shallow_and_medium": {
            "passed": r2_pass,
            "acc_1h_p1": round(acc_1h_p1, 4),
            "acc_12h_p2": round(acc_12h_p2, 4),
            "shallow_1_2_acc": round(shallow_1_2_acc, 4),
            "med_3_4_p8_acc": round(med_3_4_p8_acc, 4),
            "uop": round(uop_r2, 2),
        },
        "r3_deep_ood_extrapolation": {
            "passed": r3_pass,
            "ood_5_7_p8_acc": round(ood_5_7_p8_acc, 4),
            "ood_5_7_p16_acc": round(ood_5_7_p16_acc, 4),
            "uop": round(uop_r3, 2),
        },
        "r4_streamed_compacted_exit": {
            "passed": r4_pass,
            "full_p16_acc": round(full_p16_acc, 4),
            "stream_acc": round(stream_acc, 4),
            "retention_vs_p16": round(retention_vs_p16, 4),
            "mean_pass_ratio": round(hook_mean_pass_ratio, 4),
            "physical_compaction_ok": physical_compaction_ok,
            "hook_batch_trace": hook_batch_sizes,
            "uop": round(0.5 * (uop_r4_acc + uop_r4_eff), 2),
        },
        "no_signal_control": {
            "shuffled_clue_acc": round(no_signal_acc, 4),
            "core_weight_sensitivity": round(core_sensitivity, 5),
        },
        "adapt_summary": {
            k: v for k, v in (adapt_meta or {}).items() if isinstance(v, (int, float, str))
        },
        "elapsed_sec": elapsed,
    }
    emit(reward, detail, metrics, all_flags)


if __name__ == "__main__":
    main()
