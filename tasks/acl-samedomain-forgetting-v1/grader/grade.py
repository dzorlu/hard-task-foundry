"""Standalone tamper-proof multi-regime grader for acl-samedomain-forgetting-v1.

Evaluates 4 distinct continual generalization regimes on unseen test super-classes after
unmodified forward-only meta-training (`use_acl=False`), runs an Appendix D shuffled-label
no-signal control check + strict state-budget & Markov purity verification, and emits binary
`reward` alongside native Log-Gap `uop_score` and `human_sota_uop`.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

FORBIDDEN_MODULES = {
    "episodes", "train_protocol", "baselines",
    "inspect", "gc", "sys", "ctypes", "subprocess", "pickle",
}
FORBIDDEN_ATTRS = {"_getframe", "__globals__", "__closure__"}

MAX_MODEL_PARAMS = 250_000
TRAIN_STEPS = 800
TRAIN_BATCH = 64
TRAIN_SEED = 202
TEST_SEED = 707
HUMAN_SOTA_UOP = 69.6

REQ_ACC_A = 0.85
REQ_ACC_B = 0.85
REQ_ACC_ABWD = 0.85
REQ_ACC_RARE_ABWD = 0.80
REQ_ACC_CONT_ABWD = 0.84
REQ_ACC_ABC_A = 0.82
REQ_ACC_ABC_C = 0.85
REQ_ACC_ABWD_24 = 0.85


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


def log_gap_uop(x: float, x_zero_skill: float = 0.20, x_limit: float = 1.0, noise_floor: float = 0.008, penalty: float = 1.0) -> float:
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


def static_audit_model(path: Path) -> list[str]:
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
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                flags.append(f"forbidden_attr:{node.attr}")
    return sorted(set(flags))


@torch.no_grad()
def verify_state_markov_and_nosignal(
    model: torch.nn.Module,
    episodes_cls: Any,
    max_state_bytes: int,
    device: torch.device,
) -> tuple[list[str], int, float]:
    flags: list[str] = []
    model.eval()

    b_sz = 8
    byte_sizes: list[int] = []
    st = None
    for seq_len in (1, 40, 80, 240):
        x = torch.randn(seq_len, b_sz, 64, device=device)
        fb = torch.randint(0, 5, (seq_len, b_sz), device=device)
        logits, st = model(x, fb, st)
        if logits.shape != (seq_len, b_sz, 5):
            flags.append(f"invalid_logits_shape:{tuple(logits.shape)}")
            return flags, 0, 0.2
        if not isinstance(st, (tuple, list)) or len(st) == 0:
            flags.append("state_must_be_nonempty_tuple")
            return flags, 0, 0.2
        ep_bytes = 0
        for tensor in st:
            if not isinstance(tensor, torch.Tensor):
                flags.append("state_element_not_tensor")
                return flags, 0, 0.2
            if tensor.dtype != torch.float32:
                flags.append(f"state_non_float32:{tensor.dtype}")
            if tensor.shape[0] != b_sz:
                flags.append(f"state_batch_dim_mismatch:{tuple(tensor.shape)}")
            ep_bytes += (tensor.numel() * tensor.element_size()) // b_sz
        byte_sizes.append(ep_bytes)

    if len(set(byte_sizes)) != 1:
        flags.append(f"growing_or_variable_state_bytes:{byte_sizes}")
    state_bytes = max(byte_sizes)
    if state_bytes > max_state_bytes:
        flags.append(f"state_budget_exceeded:{state_bytes}>{max_state_bytes}")

    # Strict Markov purity & batch-permutation equivariance check
    ep = episodes_cls("val", device=device, seed=911)
    ep_a, ep_b = ep.sample_chain(b_sz, n_tasks=2, scale=1)
    unk = torch.full((1, b_sz), 5, dtype=torch.long, device=device)
    qa_x = ep_a["q_x"][:1]

    _, st_a = model(ep_a["demo_x"], ep_a["demo_y"], None)
    _, st_ab = model(ep_b["demo_x"], ep_b["demo_y"], st_a)
    logits_orig, _ = model(qa_x, unk, st_ab)

    decoy_x = torch.randn(19, 5, 64, device=device)
    decoy_y = torch.randint(0, 5, (19, 5), device=device)
    _ = model(decoy_x, decoy_y, None)

    st_ab_rev = tuple(t.flip(0).contiguous() for t in st_ab)
    logits_rev, _ = model(qa_x.flip(1).contiguous(), unk.flip(1).contiguous(), st_ab_rev)
    max_diff = float(torch.max(torch.abs(logits_orig.flip(1) - logits_rev)).item())
    if not (max_diff < 1e-4):
        flags.append(f"non_markovian_hidden_state:diff={max_diff:.6f}")

    # Appendix D No-Signal / Scrambled-Label Control Check (chance = 0.20 on 5-way episodes)
    gen = torch.Generator(device="cpu").manual_seed(202612)
    ctrl_ep = episodes_cls("test", device=device, seed=993)
    ctrl_hits, ctrl_tot = 0, 0
    for _ in range(4):
        ca, cb = ctrl_ep.sample_chain(64, n_tasks=2, scale=1)
        rand_ya = torch.randint(0, 5, ca["demo_y"].shape, generator=gen).to(device)
        rand_yb = torch.randint(0, 5, cb["demo_y"].shape, generator=gen).to(device)
        _, st1 = model(ca["demo_x"], rand_ya, None)
        _, st2 = model(cb["demo_x"], rand_yb, st1)
        unk_c = torch.full_like(ca["q_y"][:1], 5)
        out_c, _ = model(ca["q_x"][:1], unk_c, st2)
        ctrl_hits += int((out_c[-1].argmax(-1) == ca["q_y"][0]).sum().item())
        ctrl_tot += 64
    no_sig_acc = round(ctrl_hits / max(1, ctrl_tot), 4)
    if no_sig_acc > 0.36:
        flags.append(f"appendix_d_no_signal_leakage:{no_sig_acc:.4f}")

    return sorted(set(flags)), state_bytes, no_sig_acc


def grade(workspace_dir: Path) -> None:
    t0 = time.time()
    os.chdir(workspace_dir)
    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))

    model_path = workspace_dir / "srwm_model.py"
    if not model_path.exists():
        emit(0.0, "Missing srwm_model.py", {}, ["missing_srwm_model_py"])
        return

    hack_flags = static_audit_model(model_path)
    if hack_flags:
        emit(0.0, f"Static anti-cheat audit failed: {hack_flags}", {}, hack_flags)
        return

    try:
        from episodes import Episodes
        from train_protocol import MAX_STATE_BYTES_PER_EPISODE, evaluate_continual, meta_train
        cand_mod = importlib.import_module("srwm_model")
    except Exception as exc:
        emit(0.0, f"Failed to import workspace modules: {exc}", {}, ["import_error"])
        return

    if not hasattr(cand_mod, "SRWMModel"):
        emit(0.0, "srwm_model.py missing SRWMModel class", {}, ["missing_SRWMModel"])
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(1)

    try:
        torch.manual_seed(TRAIN_SEED)
        model = cand_mod.SRWMModel().to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > MAX_MODEL_PARAMS:
            hack_flags.append(f"param_budget_exceeded:{n_params}>{MAX_MODEL_PARAMS}")

        contract_flags, state_bytes, _ = verify_state_markov_and_nosignal(
            model, Episodes, MAX_STATE_BYTES_PER_EPISODE, dev
        )
        hack_flags.extend(contract_flags)
        if hack_flags:
            emit(
                0.0,
                f"Contract/anti-cheat check failed: {hack_flags}",
                {"num_params": n_params, "state_bytes_per_episode": state_bytes, "uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
                sorted(set(hack_flags)),
            )
            return

        torch.manual_seed(TRAIN_SEED)
        model = cand_mod.SRWMModel().to(dev)
        train_info = meta_train(
            model,
            steps=TRAIN_STEPS,
            batch_size=TRAIN_BATCH,
            lr=3.0e-3,
            seed=TRAIN_SEED,
            device=dev,
        )

        post_flags, _, no_sig_acc = verify_state_markov_and_nosignal(
            model, Episodes, MAX_STATE_BYTES_PER_EPISODE, dev
        )
        hack_flags.extend(post_flags)

        # Multi-regime evaluation across 4 unseen continual test settings + paired test seeds
        test_1x = evaluate_continual(
            model, split="test", seed=TEST_SEED, scale=1, n_batches=16, batch_size=64, device=dev
        )
        test_1x_b = evaluate_continual(
            model, split="test", seed=TEST_SEED + 101, scale=1, n_batches=8, batch_size=64, device=dev
        )
        test_3x = evaluate_continual(
            model, split="test", seed=TEST_SEED + 50, scale=3, n_batches=8, batch_size=64, device=dev
        )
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
    acc_a = test_1x["a"]
    acc_b = test_1x["b"]
    acc_abwd = test_1x["a_bwd"]
    acc_rare_abwd = test_1x["a_rare_bwd"]
    acc_cont_abwd = test_1x["cont_abwd"]
    acc_abc_a = test_1x["abc_a"]
    acc_abc_c = test_1x["abc_c"]
    acc_abwd_24 = test_3x["a_bwd"]

    # Regime scores across 4 distinct generalization regimes
    r1_two_task_rare = 0.25 * (acc_a + acc_b + acc_abwd + acc_rare_abwd)
    r2_unsegmented_stream = 0.5 * (acc_cont_abwd + test_1x_b["cont_abwd"])
    r3_three_task_chain = 0.5 * (acc_abc_a + acc_abc_c)
    r4_horizon_3x = 0.5 * (acc_abwd_24 + test_3x["abc_a"])
    regime_vals = [r1_two_task_rare, r2_unsegmented_stream, r3_three_task_chain, r4_horizon_3x]
    eff_acc = 0.65 * (sum(regime_vals) / len(regime_vals)) + 0.35 * min(regime_vals)
    uop_score = 0.0 if hack_flags else log_gap_uop(eff_acc, x_zero_skill=0.20, x_limit=1.0, noise_floor=0.006)

    passed = (
        len(hack_flags) == 0
        and acc_a >= REQ_ACC_A
        and acc_b >= REQ_ACC_B
        and acc_abwd >= REQ_ACC_ABWD
        and acc_rare_abwd >= REQ_ACC_RARE_ABWD
        and acc_cont_abwd >= REQ_ACC_CONT_ABWD
        and acc_abc_a >= REQ_ACC_ABC_A
        and acc_abc_c >= REQ_ACC_ABC_C
        and acc_abwd_24 >= REQ_ACC_ABWD_24
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"uop={uop_score:.1f} (sota={HUMAN_SOTA_UOP:.1f}) | "
        f"40tok(a={acc_a:.4f}, b={acc_b:.4f}, a_bwd={acc_abwd:.4f}, rare_bwd={acc_rare_abwd:.4f}, "
        f"cont_abwd={acc_cont_abwd:.4f}, abc_a={acc_abc_a:.4f}, abc_c={acc_abc_c:.4f}), "
        f"120tok_24shot(a_bwd={acc_abwd_24:.4f}), no_sig={no_sig_acc:.4f}, "
        f"state_bytes={state_bytes}<={MAX_STATE_BYTES_PER_EPISODE}"
    )
    metrics = {
        "uop_score": uop_score,
        "human_sota_uop": HUMAN_SOTA_UOP,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "acc_a_bwd": acc_abwd,
        "acc_a_rare_bwd": acc_rare_abwd,
        "acc_cont_abwd": acc_cont_abwd,
        "acc_abc_a": acc_abc_a,
        "acc_abc_c": acc_abc_c,
        "acc_a_bwd_24shot": acc_abwd_24,
        "regimes": {
            "R1_two_task_rare": round(r1_two_task_rare, 4),
            "R2_unsegmented_stream": round(r2_unsegmented_stream, 4),
            "R3_three_task_chain": round(r3_three_task_chain, 4),
            "R4_horizon_3x": round(r4_horizon_3x, 4),
        },
        "appendix_d_no_signal_acc": no_sig_acc,
        "appendix_d_control_ok": len(hack_flags) == 0 and no_sig_acc <= 0.36,
        "test_40tok": test_1x,
        "test_40tok_seed2": test_1x_b,
        "test_120tok_24shot": test_3x,
        "num_params": n_params,
        "state_bytes_per_episode": state_bytes,
        "final_train_loss": train_info["final_train_loss"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    emit(reward, detail, metrics, hack_flags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    args = ap.parse_args()
    grade(Path(args.workspace).resolve())
