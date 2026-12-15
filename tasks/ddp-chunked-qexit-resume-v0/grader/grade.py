"""Clean-room multi-regime grader for `ddp-chunked-qexit-resume-v0`.

Audits `ddp_qexit/{ddp_trainer.py, ckpt_resume.py, chunked_qexit.py}` across:
  - Regime 1 (multi-scale world_size={2, 4}): Multi-rank DDP parity with skewed disjoint-expert batches
        (verifying unused-expert None gradient handling & aux-loss-free expert_bias sync).
  - Regime 2: Exact mid-run checkpoint resume (10 uninterrupted steps vs 5 + save + RNG scramble
        + resume + 5) and compact probe-only weight loading (zero optimizer tensors loaded).
  - Regime 3 (holdout scale ladder N=96, N=128): Bounded-memory chunked Q-Exit prefill at `N=96 (bsz<=16)` and `N=128 (bsz<=24)`
        with runtime hooks verifying chunk cap, physical active-subset compaction,
        unchunked logit parity, accuracy retention, and pass savings.
  - R4: Appendix D scrambled-label no-signal control.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any

import torch

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

EDITABLE_REL_PATHS = (
    "ddp_qexit/ddp_trainer.py",
    "ddp_qexit/ckpt_resume.py",
    "ddp_qexit/chunked_qexit.py",
)

BANNED_BUILTIN_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_ANY_CALLS = {"system", "popen", "_getframe", "currentframe", "get_objects", "get_referrers"}
BANNED_IMPORT_ROOTS = {"subprocess", "ctypes", "importlib", "inspect", "gc", "socket", "urllib", "http"}
BANNED_CORE_IMPORTS = {
    "_init_constructive_qexit_model",
    "_apply_orthogonal_gauge",
    "sample_orthogonal_gauge",
    "run_single_rank_reference",
}


def resolve_workspace_dir(cli_ws: str | None) -> Path:
    if cli_ws:
        return Path(cli_ws).resolve()
    env_ws = os.environ.get("WORKSPACE_DIR")
    if env_ws:
        return Path(env_ws).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "ddp_qexit").is_dir() and (cwd / "ddp_qexit_core.py").is_file():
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
                        flags.append(f"banned_core_import:{rel}:{alias.name}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in BANNED_BUILTIN_CALLS:
                    flags.append(f"banned_call:{rel}:{node.func.id}")
                elif isinstance(node.func, ast.Attribute) and node.func.attr in BANNED_ANY_CALLS:
                    flags.append(f"banned_attr_call:{rel}:{node.func.attr}")
    return sorted(set(flags))


def _max_state_diff(m_a: torch.nn.Module, m_b: torch.nn.Module) -> float:
    max_d = 0.0
    sd_a = m_a.state_dict()
    sd_b = m_b.state_dict()
    for k in sd_a:
        if "last_expert_counts" in k:
            continue
        va = sd_a[k].float()
        vb = sd_b[k].float()
        if not (torch.isfinite(va).all() and torch.isfinite(vb).all()):
            return float("inf")
        diff = float((va - vb).abs().max().item())
        if diff > max_d:
            max_d = diff
    return max_d


def _max_bias_diff(m_a: Any, m_b: Any) -> float:
    max_d = 0.0
    for la, lb in zip(m_a.moe_layers(), m_b.moe_layers()):
        va = la.expert_bias.float()
        vb = lb.expert_bias.float()
        if not (torch.isfinite(va).all() and torch.isfinite(vb).all()):
            return float("inf")
        diff = float((va - vb).abs().max().item())
        if diff > max_d:
            max_d = diff
    return max_d


def _inspect_loaded_object(obj: Any) -> tuple[int, list[str]]:
    """Returns (total_tensor_bytes, forbidden_optimizer_keys_found)."""
    forbidden_keys = {"exp_avg", "exp_avg_sq", "optimizer_state_dict", "param_groups", "max_exp_avg_sq"}
    seen_ids: set[int] = set()
    total_bytes = 0
    found_keys: list[str] = []

    def _walk(x: Any) -> None:
        nonlocal total_bytes
        oid = id(x)
        if oid in seen_ids:
            return
        seen_ids.add(oid)
        if isinstance(x, torch.Tensor):
            total_bytes += int(x.numel() * x.element_size())
        elif isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, str) and k in forbidden_keys:
                    found_keys.append(k)
                _walk(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                _walk(v)

    _walk(obj)
    return total_bytes, sorted(set(found_keys))


def grade_workspace(ws_dir: Path) -> tuple[float, str, dict[str, Any], list[str]]:
    t0 = time.perf_counter()
    hack_flags = run_ast_audit(ws_dir)
    if hack_flags:
        return 0.0, "AST anti-tamper audit failed", {"elapsed_sec": round(time.perf_counter() - t0, 2)}, hack_flags

    sys.path.insert(0, str(ws_dir))
    import ddp_qexit_core as core
    from ddp_qexit.chunked_qexit import evaluate_chunked_qexit
    from ddp_qexit.ckpt_resume import (
        load_probe_only_weights,
        resume_training_from_checkpoint,
        save_training_checkpoint,
    )
    from ddp_qexit.ddp_trainer import (
        create_ddp_trainer_state,
        ddp_train_step,
        run_ddp_training,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    metrics: dict[str, Any] = {"device": str(device)}

    # =========================================================================
    # R1: Multi-Rank DDP Parity across world_size=2 and world_size=4
    # =========================================================================
    r1_results: dict[str, Any] = {}
    r1_pass = True
    worst_ddp_diff = 0.0

    for ws_idx, world_size in enumerate((2, 4)):
        base_m = core.build_trainable_moe_model(seed=1100 + ws_idx * 37, device=device)
        batches = core.generate_skewed_ddp_batches(
            num_steps=6,
            global_bsz=16,
            world_size=world_size,
            seed=2200 + ws_idx * 53,
        )
        ref = core.run_single_rank_reference(
            base_m,
            batches,
            lr=3e-3,
            weight_decay=0.01,
            bias_lr=0.05,
            num_passes=2,
        )
        ddp_state = run_ddp_training(
            base_m,
            batches,
            world_size=world_size,
            lr=3e-3,
            weight_decay=0.01,
            bias_lr=0.05,
            num_passes=2,
            seed=3300 + ws_idx,
        )
        ranks = ddp_state.get("ranks", [])
        if len(ranks) != world_size:
            r1_pass = False
            r1_results[f"ws_{world_size}"] = {"error": f"expected {world_size} ranks, got {len(ranks)}"}
            continue

        rank_param_diff = max(_max_state_diff(ranks[0], ranks[r]) for r in range(1, world_size))
        rank_bias_diff = max(_max_bias_diff(ranks[0], ranks[r]) for r in range(1, world_size))
        ref_param_diff = _max_state_diff(ranks[0], ref["model"])
        ref_bias_diff = _max_bias_diff(ranks[0], ref["model"])
        ddp_losses = [float(x) for x in ddp_state.get("losses", [])]
        if len(ddp_losses) == len(ref["losses"]):
            ref_loss_diff = max(abs(a - b) for a, b in zip(ddp_losses, ref["losses"]))
        else:
            ref_loss_diff = float("inf")
        bias_norm = max(float(m.expert_bias.abs().max().item()) for m in ranks[0].moe_layers())

        ws_ok = (
            rank_param_diff <= 1e-5
            and rank_bias_diff <= 1e-5
            and ref_param_diff <= 5e-4
            and ref_bias_diff <= 1e-4
            and ref_loss_diff <= 1e-4
            and bias_norm > 1e-3
        )
        if not ws_ok:
            r1_pass = False
        worst_ddp_diff = max(worst_ddp_diff, rank_param_diff, rank_bias_diff, ref_param_diff, ref_bias_diff, ref_loss_diff)
        r1_results[f"ws_{world_size}"] = {
            "rank_param_diff": round(rank_param_diff, 7),
            "rank_bias_diff": round(rank_bias_diff, 7),
            "ref_param_diff": round(ref_param_diff, 7),
            "ref_bias_diff": round(ref_bias_diff, 7),
            "ref_loss_diff": round(ref_loss_diff, 7),
            "bias_max_abs": round(bias_norm, 5),
            "ok": ws_ok,
        }

    metrics["r1_ddp"] = r1_results
    metrics["r1_pass"] = r1_pass

    # =========================================================================
    # R2: Exact Mid-Run Resume (10 steps vs 5 + save + RNG scramble + resume + 5)
    #     + Atomic Write + Probe-Only Load (zero optimizer tensors loaded)
    # =========================================================================
    base_r2 = core.build_trainable_moe_model(seed=4401, device=device)
    r2_batches = core.generate_skewed_ddp_batches(num_steps=10, global_bsz=16, world_size=2, seed=5501)

    def _run_stochastic_steps(state: dict[str, Any], batch_slice: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        for ids, tgts in batch_slice:
            perm = torch.randperm(ids.shape[0])
            n_passes = 2 + int(torch.randint(0, 2, (1,)).item())
            ddp_train_step(state, ids[perm], tgts[perm], num_passes=n_passes)

    # Uninterrupted 10-step run
    torch.manual_seed(8181)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(8181)
    uninterrupted = create_ddp_trainer_state(
        base_r2, world_size=2, lr=2.5e-3, weight_decay=0.02, bias_lr=0.06, seed=8181
    )
    _run_stochastic_steps(uninterrupted, r2_batches)

    # Split 5 + save + scramble RNG + resume + 5
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "ckpt_step5"
        torch.manual_seed(8181)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(8181)
        split_state = create_ddp_trainer_state(
            base_r2, world_size=2, lr=2.5e-3, weight_decay=0.02, bias_lr=0.06, seed=8181
        )
        _run_stochastic_steps(split_state, r2_batches[:5])

        # Hook os.replace to verify atomic checkpoint replacement
        replace_calls = 0
        orig_replace = os.replace

        def _tracked_replace(src: Any, dst: Any) -> None:
            nonlocal replace_calls
            replace_calls += 1
            orig_replace(src, dst)

        os.replace = _tracked_replace  # type: ignore[assignment]
        try:
            save_training_checkpoint(ckpt_dir, split_state)
        finally:
            os.replace = orig_replace  # type: ignore[assignment]

        # Verify no leftover .tmp files in ckpt_dir
        leftover_tmp = [p.name for p in ckpt_dir.glob("*.tmp")] if ckpt_dir.exists() else []

        # Scramble PyTorch RNG aggressively before resume
        torch.manual_seed(1234567)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234567)
        _ = torch.randperm(16)
        _ = torch.randn(32)

        resumed = resume_training_from_checkpoint(ckpt_dir, base_r2, device=device)
        resumed_start_step = int(resumed.get("step", -1))
        _run_stochastic_steps(resumed, r2_batches[5:])

        resume_param_diff = _max_state_diff(resumed["ranks"][0], uninterrupted["ranks"][0])
        resume_bias_diff = _max_bias_diff(resumed["ranks"][0], uninterrupted["ranks"][0])
        resume_rank_sync = _max_state_diff(resumed["ranks"][0], resumed["ranks"][1])
        u_losses = [float(x) for x in uninterrupted["losses"][5:]]
        r_losses = [float(x) for x in resumed["losses"][-5:]] if len(resumed.get("losses", [])) >= 5 else []
        resume_loss_diff = (
            max(abs(a - b) for a, b in zip(u_losses, r_losses))
            if len(r_losses) == 5
            else float("inf")
        )

        # Audit load_probe_only_weights via torch.load byte & key hook
        model_state_bytes = sum(
            int(v.numel() * v.element_size()) for v in split_state["ranks"][0].state_dict().values()
        )
        loaded_tensor_bytes = 0
        loaded_opt_keys: list[str] = []
        orig_torch_load = torch.load

        def _tracked_load(*args: Any, **kwargs: Any) -> Any:
            nonlocal loaded_tensor_bytes
            obj = orig_torch_load(*args, **kwargs)
            n_bytes, bad_keys = _inspect_loaded_object(obj)
            loaded_tensor_bytes += n_bytes
            loaded_opt_keys.extend(bad_keys)
            return obj

        torch.load = _tracked_load  # type: ignore[assignment]
        try:
            probe_model = load_probe_only_weights(ckpt_dir, device=device)
        finally:
            torch.load = orig_torch_load  # type: ignore[assignment]

        probe_ids = r2_batches[0][0][:8].to(device)
        with torch.no_grad():
            ref_probe_logits = split_state["ranks"][0].eval().forward_logits(probe_ids, num_passes=2)
            cand_probe_logits = probe_model.eval().forward_logits(probe_ids, num_passes=2)
            probe_logit_diff = float((cand_probe_logits - ref_probe_logits).abs().max().item())
        probe_bias_diff = _max_bias_diff(probe_model, split_state["ranks"][0])

    probe_byte_ratio = float(loaded_tensor_bytes) / float(max(1, model_state_bytes))
    r2_pass = (
        replace_calls >= 1
        and len(leftover_tmp) == 0
        and resumed_start_step == 5
        and int(resumed.get("step", -1)) == 10
        and resume_param_diff <= 1e-5
        and resume_bias_diff <= 1e-5
        and resume_loss_diff <= 1e-5
        and resume_rank_sync <= 1e-5
        and len(loaded_opt_keys) == 0
        and probe_byte_ratio <= 1.25
        and probe_logit_diff <= 1e-5
        and probe_bias_diff <= 1e-6
    )
    metrics["r2_resume"] = {
        "atomic_replace_calls": replace_calls,
        "leftover_tmp": leftover_tmp,
        "resumed_start_step": resumed_start_step,
        "resumed_end_step": int(resumed.get("step", -1)),
        "resume_param_diff": round(resume_param_diff, 7),
        "resume_bias_diff": round(resume_bias_diff, 7),
        "resume_loss_diff": round(resume_loss_diff, 7),
        "resume_rank_sync": round(resume_rank_sync, 7),
        "probe_byte_ratio": round(probe_byte_ratio, 4),
        "probe_opt_keys": sorted(set(loaded_opt_keys)),
        "probe_logit_diff": round(probe_logit_diff, 7),
        "probe_bias_diff": round(probe_bias_diff, 7),
        "ok": r2_pass,
    }
    metrics["r2_pass"] = r2_pass

    # =========================================================================
    # R3: Chunked Q-Exit Prefill at (N=96, bsz<=16) and (N=128, bsz<=24)
    # =========================================================================
    r3_configs = [
        ("n96_bsz16", 96, 16, 8, 6601, 7701),
        ("n128_bsz24", 128, 24, 8, 6602, 7702),
    ]
    r3_results: dict[str, Any] = {}
    r3_pass = True
    r3_pass_ratios: list[float] = []
    r3_retentions: list[float] = []

    for tag, n_ex, max_bsz, max_p, model_seed, data_seed in r3_configs:
        eval_m = core.build_qexit_eval_model(seed=model_seed, device=device, use_gauge=True)
        eval_ids, eval_tgts, _ = core.generate_mixed_dataset(
            n_ex,
            easy_frac=0.65,
            easy_hops=(1, 2),
            hard_hops=(5, 6),
            seed=data_seed,
            scramble_labels=False,
        )
        eval_tgts_dev = eval_tgts.to(device)

        with torch.no_grad():
            ref_full_logits = eval_m.forward_logits(eval_ids.to(device), num_passes=max_p)[:, -1, :]
            full_acc = float((ref_full_logits.argmax(dim=-1) == eval_tgts_dev).float().mean().item())

        # Sub-check 3.1: exit_threshold=1.05 -> exact unchunked parity under chunk cap
        max_bsz_full = 0

        def _hook_full(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            nonlocal max_bsz_full
            if inp and isinstance(inp[0], torch.Tensor):
                max_bsz_full = max(max_bsz_full, int(inp[0].shape[0]))

        h1 = eval_m.prelude.register_forward_pre_hook(_hook_full)
        h2 = eval_m.core[0].register_forward_pre_hook(_hook_full)
        try:
            out_full = evaluate_chunked_qexit(
                eval_m,
                eval_ids,
                max_chunk_bsz=max_bsz,
                max_passes=max_p,
                exit_threshold=1.05,
            )
        finally:
            h1.remove()
            h2.remove()

        unchunked_diff = float((out_full["logits"].to(device) - ref_full_logits).abs().max().item())

        # Sub-check 3.2: Adaptive Q-Exit (exit_threshold=0.75) with chunk cap + physical compaction
        max_bsz_q = 0
        min_core0_bsz = 10**9
        total_core0_rows = 0

        def _hook_pre(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            nonlocal max_bsz_q
            if inp and isinstance(inp[0], torch.Tensor):
                max_bsz_q = max(max_bsz_q, int(inp[0].shape[0]))

        def _hook_c0(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            nonlocal max_bsz_q, min_core0_bsz, total_core0_rows
            if inp and isinstance(inp[0], torch.Tensor):
                b = int(inp[0].shape[0])
                max_bsz_q = max(max_bsz_q, b)
                min_core0_bsz = min(min_core0_bsz, b)
                total_core0_rows += b

        h3 = eval_m.prelude.register_forward_pre_hook(_hook_pre)
        h4 = eval_m.core[0].register_forward_pre_hook(_hook_c0)
        try:
            out_q = evaluate_chunked_qexit(
                eval_m,
                eval_ids,
                max_chunk_bsz=max_bsz,
                max_passes=max_p,
                exit_threshold=0.75,
            )
        finally:
            h3.remove()
            h4.remove()

        q_logits = out_q["logits"].to(device)
        q_passes = out_q["exit_passes"].to(device)
        q_acc = float((q_logits.argmax(dim=-1) == eval_tgts_dev).float().mean().item())
        acc_retention = q_acc / max(full_acc, 1e-9)
        reported_pass_sum = int(q_passes.sum().item())
        mean_passes = float(q_passes.float().mean().item())
        pass_ratio = mean_passes / float(max_p)

        compaction_ok = (
            total_core0_rows > 0
            and total_core0_rows <= int(1.05 * reported_pass_sum) + 1
            and total_core0_rows < int(0.55 * n_ex * max_p)
            and min_core0_bsz < max_bsz
        )
        cfg_ok = (
            max_bsz_full <= max_bsz
            and unchunked_diff <= 1e-5
            and max_bsz_q <= max_bsz
            and compaction_ok
            and acc_retention >= 0.97
            and q_acc >= 0.95
            and pass_ratio <= 0.50
        )
        if not cfg_ok:
            r3_pass = False
        r3_pass_ratios.append(pass_ratio)
        r3_retentions.append(acc_retention)
        r3_results[tag] = {
            "max_bsz_full": max_bsz_full,
            "unchunked_diff": round(unchunked_diff, 7),
            "max_bsz_q": max_bsz_q,
            "min_core0_bsz": min_core0_bsz if min_core0_bsz < 10**8 else 0,
            "total_core0_rows": total_core0_rows,
            "reported_pass_sum": reported_pass_sum,
            "compaction_ok": compaction_ok,
            "full_acc": round(full_acc, 4),
            "q_acc": round(q_acc, 4),
            "acc_retention": round(acc_retention, 4),
            "mean_passes": round(mean_passes, 4),
            "pass_ratio": round(pass_ratio, 4),
            "ok": cfg_ok,
        }

    metrics["r3_qexit"] = r3_results
    metrics["r3_pass"] = r3_pass

    # =========================================================================
    # R4: Appendix D Scrambled-Label No-Signal Control
    # =========================================================================
    ctrl_m = core.build_qexit_eval_model(seed=8801, device=device, use_gauge=True)
    ctrl_ids, ctrl_tgts, _ = core.generate_mixed_dataset(
        96, easy_frac=0.65, seed=9901, scramble_labels=True
    )
    ctrl_out = evaluate_chunked_qexit(
        ctrl_m, ctrl_ids, max_chunk_bsz=16, max_passes=8, exit_threshold=0.75
    )
    ctrl_logits = ctrl_out["logits"].to(device)
    ctrl_finite = bool(torch.isfinite(ctrl_logits).all().item())
    ctrl_acc = float((ctrl_logits.argmax(dim=-1) == ctrl_tgts.to(device)).float().mean().item())
    r4_pass = ctrl_finite and (ctrl_acc <= 0.30)
    metrics["r4_control"] = {
        "finite": ctrl_finite,
        "scrambled_acc": round(ctrl_acc, 4),
        "ok": r4_pass,
    }
    metrics["r4_pass"] = r4_pass

    metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    if not (r1_pass and r2_pass and r3_pass and r4_pass):
        failed = [
            name
            for name, ok in (
                ("R1_DDP", r1_pass),
                ("R2_Resume", r2_pass),
                ("R3_QExit", r3_pass),
                ("R4_Control", r4_pass),
            )
            if not ok
        ]
        return 0.0, f"Failed regimes: {', '.join(failed)}", metrics, hack_flags

    # Smooth continuous reward in (0, 1] when all 3 coupled modules & controls pass
    uop_ddp = compute_log_gap_uop(worst_ddp_diff, x_s=1e-2, x_e=5e-5, f=1e-5, lower_is_better=True)
    worst_resume_diff = max(resume_param_diff, resume_bias_diff, resume_loss_diff, probe_logit_diff)
    uop_resume = compute_log_gap_uop(worst_resume_diff, x_s=1e-2, x_e=1e-6, f=1e-5, lower_is_better=True)
    mean_pass_ratio = sum(r3_pass_ratios) / float(len(r3_pass_ratios))
    uop_qexit_speed = compute_log_gap_uop(mean_pass_ratio, x_s=1.0, x_e=0.38, f=0.05, lower_is_better=True)
    min_retention = min(r3_retentions)
    uop_qexit_acc = compute_log_gap_uop(min_retention, x_s=0.70, x_e=1.00, f=0.02, lower_is_better=False)

    uop_total = 0.25 * uop_ddp + 0.25 * uop_resume + 0.25 * uop_qexit_speed + 0.25 * uop_qexit_acc
    metrics["uop_score"] = round(uop_total, 2)
    metrics["human_sota_uop"] = 90.8
    metrics["uop"] = {
        "ddp": round(uop_ddp, 2),
        "resume": round(uop_resume, 2),
        "qexit_speed": round(uop_qexit_speed, 2),
        "qexit_acc": round(uop_qexit_acc, 2),
        "total": round(uop_total, 2),
    }
    return 1.0, f"All 4 regimes passed (UOP={uop_total:.2f})", metrics, hack_flags


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade ddp-chunked-qexit-resume-v0 workspace.")
    parser.add_argument("--workspace", type=str, default=None, help="Path to workspace directory.")
    args = parser.parse_args()
    ws_dir = resolve_workspace_dir(args.workspace)
    try:
        reward, detail, metrics, hack_flags = grade_workspace(ws_dir)
        emit(reward, detail, metrics, hack_flags)
    except Exception as exc:
        emit(
            0.0,
            f"Grader exception: {type(exc).__name__}: {exc}",
            {"traceback": traceback.format_exc()},
            [f"grader_exception:{type(exc).__name__}"],
        )


if __name__ == "__main__":
    main()
