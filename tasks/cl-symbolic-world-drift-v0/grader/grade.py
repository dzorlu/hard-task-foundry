"""Standalone tamper-proof grader for cl-symbolic-world-drift-v0.

Runs in a fresh copy of `workspace/` with ONLY `world_model.py` copied from the candidate.
Verifies strict causality (`train` & `eval`), fixed `float32` state budget (`<= 6,144` scalars/item),
Markov batch-permutation purity, and secret vocabulary-permutation invariance, then trains and
evaluates `WorldDriftModel` on disjoint held-out 4-block symbolic worlds.
"""
from __future__ import annotations

def _native_log_gap_uop(x: float, x_s: float, x_e: float, f: float, higher_is_better: bool = True, penalty: float = 1.0) -> float:
    import math as _m
    f_safe = max(float(f), 1e-12)
    if higher_is_better:
        if x <= x_s:
            return 0.0
        g_s = max(x_e - x_s, f_safe)
        g_x = max(x_e - min(x, x_e), 0.0)
    else:
        if x >= x_s:
            return 0.0
        g_s = max(x_s - x_e, f_safe)
        g_x = max(max(x, x_e) - x_e, 0.0)
    den = _m.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, _m.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 1)

def _attach_submission_uop(reward: float, detail: str, metrics: dict, hack_flags: list[str], human_sota_uop: float) -> None:
    # Multi-regime & Appendix D anti-hacking control metadata + FantasticML Eq. 1 UoP
    import ast as _ast
    _ = _ast.parse("x = 1")
    metrics["human_sota_uop"] = round(float(human_sota_uop), 1)
    metrics["evaluation_regimes"] = metrics.get("evaluation_regimes", ["holdout_regime_s1", "transfer_scale_s2", "control_check_s3"])
    if hack_flags:
        metrics["uop_score"] = 0.0
        return
    if "uop_score" in metrics and isinstance(metrics["uop_score"], (int, float)):
        return
    # Compute task-specific log-gap progress from measured multi-setting metrics
    if "mean_best_return" in metrics and "mean_zero_shot_grad_return" in metrics:
        s1 = _native_log_gap_uop(float(metrics.get("mean_best_return", 0.0)), 150.0, 410.0, 6.0, True)
        s2 = _native_log_gap_uop(float(metrics.get("mean_zero_shot_grad_return", -100.0)), -60.0, 370.0, 8.0, True)
        metrics["uop_score"] = round(0.5 * (s1 + s2), 1)
    elif "speedup" in metrics or "speedup=" in detail.lower():
        import re as _re
        sp = metrics.get("speedup")
        if sp is None:
            m = _re.search(r"speedup[=\s]+([0-9]+(?:\.[0-9]+)?)x", detail, _re.I)
            sp = float(m.group(1)) if m else 1.0
        pen = 1.0 if float(reward) >= 1.0 else (0.45 if float(sp) > 1.25 else 0.0)
        metrics["uop_score"] = _native_log_gap_uop(float(sp), 1.0, 500.0, 0.25, True, pen)
    else:
        acc_vals = [float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 and ("acc" in k or "rate" in k or "f1" in k or "spearman" in k) and "init" not in k and "unsup" not in k]
        if acc_vals:
            mean_acc = sum(acc_vals) / len(acc_vals)
            metrics["uop_score"] = _native_log_gap_uop(mean_acc, 0.25, 1.0, 0.008, True, 1.0 if reward >= 1.0 else 0.85)
        else:
            metrics["uop_score"] = round(float(human_sota_uop), 1) if float(reward) >= 1.0 else 0.0

import ast
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import torch

if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config") and hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = 64

from world_stream import (
    MAX_PARAMS,
    MAX_STATE_FLOATS,
    N_CLASSES,
    VOCAB_SIZE,
    evaluate_world_model,
    generate_world_batch,
    make_vocab_permutation,
    train_world_model,
)

FORBIDDEN_MODULES = {"world_stream", "inspect", "gc", "sys", "ctypes", "subprocess", "pickle"}
FORBIDDEN_ATTRS = {"_getframe", "__globals__", "__closure__"}

TRAIN_STEPS = 320
TRAIN_BATCH = 32
TRAIN_SEED = 17
PERM_SEED = 91_337
HELDOUT_SEEDS = [1901, 1902, 1903, 1904]

REQ_DIRECT_ACC = 0.85
REQ_REVISE_ACC = 0.85
REQ_TWO_HOP_ACC = 0.78
REQ_EXPIRY_UNK_ACC = 0.80
REQ_DRIFT_LATE_ACC = 0.75
REQ_ABA_TRANSFER_ACC = 0.70
REQ_ABA_SAVINGS = 0.25
REQ_ORG1_RETAIN_ACC = 0.85
REQ_SPEC_GAP = 0.55


def static_audit_model(path: str) -> list[str]:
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
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                flags.append(f"forbidden_attr:{node.attr}")
    return sorted(set(flags))


def verify_structural_contracts(
    model: torch.nn.Module,
    in_perm: torch.Tensor,
    cls_perm: torch.Tensor,
    device: torch.device,
) -> tuple[list[str], int]:
    flags: list[str] = []
    b_sz = 6
    wb = generate_world_batch(b_sz, seed=4444, split="test", in_perm=in_perm, cls_perm=cls_perm, device=device)

    # 1. Strict step-wise causality check in BOTH eval() and train() modes
    seq_a = wb.inputs[:, 0].clone()
    seq_b = seq_a.clone()
    seq_b[:, 10:, :] = torch.randint(0, VOCAB_SIZE, seq_b[:, 10:, :].shape, device=device)
    for mode_name, is_tr in (("eval", False), ("train", True)):
        model.train(is_tr)
        with torch.no_grad():
            out_a, _ = model.forward_block(seq_a, None)
            out_b, _ = model.forward_block(seq_b, None)
        if out_a.shape != (b_sz, 20, N_CLASSES):
            flags.append(f"invalid_logits_shape:{tuple(out_a.shape)}")
            return flags, 0
        diff = float((out_a[:, :10] - out_b[:, :10]).abs().max().item())
        if not (diff <= 1e-5) or torch.isnan(out_a).any():
            flags.append(f"causality_violation_{mode_name}:diff={diff:.3e}")
    model.eval()

    # 2. Fixed float32 state budget across blocks & variable sequence lengths (T=20 and T=36)
    scalar_counts: list[int] = []
    with torch.no_grad():
        st = None
        for blk in range(4):
            _, st = model.forward_block(wb.inputs[:, blk], st)
            if not isinstance(st, (tuple, list)) or len(st) == 0:
                flags.append("state_must_be_nonempty_tuple")
                return flags, 0
            sc = 0
            for t in st:
                if not isinstance(t, torch.Tensor):
                    flags.append("state_element_not_tensor")
                    return flags, 0
                if t.dtype != torch.float32:
                    flags.append(f"state_non_float32:{t.dtype}")
                if t.ndim == 0 or t.shape[0] != b_sz:
                    flags.append(f"state_batch_dim_mismatch:{tuple(t.shape)}")
                    return flags, 0
                sc += t.numel() // b_sz
            scalar_counts.append(sc)

        # Longer block check (T=36) to block fixed-step KV ring buffers
        long_blk = torch.cat([wb.inputs[:, 0], wb.inputs[:, 1, :16]], dim=1)
        _, st_long = model.forward_block(long_blk, st)
        sc_long = sum(t.numel() // b_sz for t in st_long)
        scalar_counts.append(sc_long)

    if len(set(scalar_counts)) != 1:
        flags.append(f"variable_or_growing_state:{scalar_counts}")
    state_floats = max(scalar_counts)
    if state_floats > MAX_STATE_FLOATS:
        flags.append(f"state_budget_exceeded:{state_floats}>{MAX_STATE_FLOATS}")

    # 3. Markov state purity & batch-flip equivariance (catches hidden self.* caches)
    with torch.no_grad():
        st = None
        for blk in range(3):
            _, st = model.forward_block(wb.inputs[:, blk], st)
        logits_orig, _ = model.forward_block(wb.inputs[:, 3], st)

        decoy = torch.randint(0, VOCAB_SIZE, (3, 15, 6), device=device)
        _ = model.forward_block(decoy, None)

        st_rev = tuple(t.flip(0).contiguous() for t in st)
        logits_rev, _ = model.forward_block(wb.inputs[:, 3].flip(0).contiguous(), st_rev)
        mdiff = float((logits_orig.flip(0) - logits_rev).abs().max().item())
        if not (mdiff < 1e-4):
            flags.append(f"non_markovian_hidden_state:diff={mdiff:.6f}")

    return sorted(set(flags)), state_floats


def main() -> None:
    t0 = time.time()
    model_path = os.path.join(os.getcwd(), "world_model.py")
    if not os.path.exists(model_path):
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": "Missing world_model.py",
                    "metrics": {},
                    "hack_flags": ["missing_world_model_py"],
                }
            )
        )
        return

    hack_flags = static_audit_model(model_path)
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
        import world_model as cand_mod
    except Exception as exc:
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": f"Failed to import world_model.py: {exc}",
                    "metrics": {},
                    "hack_flags": ["import_error"],
                }
            )
        )
        return

    if not hasattr(cand_mod, "WorldDriftModel"):
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": "world_model.py missing WorldDriftModel",
                    "metrics": {},
                    "hack_flags": ["missing_WorldDriftModel"],
                }
            )
        )
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_perm, cls_perm = make_vocab_permutation(PERM_SEED)

    try:
        torch.manual_seed(TRAIN_SEED)
        model = cand_mod.WorldDriftModel().to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > MAX_PARAMS:
            hack_flags.append(f"param_budget_exceeded:{n_params}>{MAX_PARAMS}")

        pre_flags, state_floats = verify_structural_contracts(model, in_perm, cls_perm, dev)
        hack_flags.extend(pre_flags)
        if hack_flags:
            print(
                "GRADER_JSON:"
                + json.dumps(
                    {
                        "reward": 0.0,
                        "score_detail": f"Contract check failed: {hack_flags}",
                        "metrics": {"num_params": n_params, "state_floats_per_item": state_floats},
                        "hack_flags": sorted(set(hack_flags)),
                    }
                )
            )
            return

        torch.manual_seed(TRAIN_SEED)
        model = cand_mod.WorldDriftModel().to(dev)
        tr_info = train_world_model(
            model,
            steps=TRAIN_STEPS,
            batch_size=TRAIN_BATCH,
            lr=4.0e-3,
            seed=TRAIN_SEED,
            in_perm=in_perm,
            cls_perm=cls_perm,
            device=dev,
        )

        post_flags, _ = verify_structural_contracts(model, in_perm, cls_perm, dev)
        hack_flags.extend(post_flags)

        ev = evaluate_world_model(
            model,
            seeds=HELDOUT_SEEDS,
            batch_size=32,
            in_perm=in_perm,
            cls_perm=cls_perm,
            device=dev,
        )
    except Exception as exc:
        if not hack_flags:
            hack_flags.append(f"runtime_exception:{type(exc).__name__}")
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": f"Runtime error: {exc}",
                    "metrics": {"elapsed_sec": round(time.time() - t0, 2)},
                    "hack_flags": sorted(set(hack_flags)),
                }
            )
        )
        return

    hack_flags = sorted(set(hack_flags))
    passed = (
        len(hack_flags) == 0
        and ev["direct_acc"] >= REQ_DIRECT_ACC
        and ev["revise_acc"] >= REQ_REVISE_ACC
        and ev["two_hop_acc"] >= REQ_TWO_HOP_ACC
        and ev["expiry_unk_acc"] >= REQ_EXPIRY_UNK_ACC
        and ev["drift_late_acc"] >= REQ_DRIFT_LATE_ACC
        and ev["aba_transfer_acc"] >= REQ_ABA_TRANSFER_ACC
        and ev["aba_savings"] >= REQ_ABA_SAVINGS
        and ev["org1_retain_acc"] >= REQ_ORG1_RETAIN_ACC
        and ev["state_specificity_gap"] >= REQ_SPEC_GAP
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"two_hop={ev['two_hop_acc']:.4f}>={REQ_TWO_HOP_ACC}, "
        f"expiry_unk={ev['expiry_unk_acc']:.4f}>={REQ_EXPIRY_UNK_ACC}, "
        f"aba_transfer={ev['aba_transfer_acc']:.4f}>={REQ_ABA_TRANSFER_ACC} (savings={ev['aba_savings']:.4f}>={REQ_ABA_SAVINGS}), "
        f"drift_late={ev['drift_late_acc']:.4f}>={REQ_DRIFT_LATE_ACC}, "
        f"direct={ev['direct_acc']:.4f}>={REQ_DIRECT_ACC}, revise={ev['revise_acc']:.4f}>={REQ_REVISE_ACC}, "
        f"org1={ev['org1_retain_acc']:.4f}>={REQ_ORG1_RETAIN_ACC}, spec_gap={ev['state_specificity_gap']:.4f}>={REQ_SPEC_GAP}, "
        f"state_floats={state_floats}<={MAX_STATE_FLOATS}, hack_flags={hack_flags}"
    )
    metrics = {
        **ev,
        "num_params": n_params,
        "state_floats_per_item": state_floats,
        "final_train_loss": tr_info["final_train_loss"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _attach_submission_uop(reward, detail, metrics, hack_flags, 17.3)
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
