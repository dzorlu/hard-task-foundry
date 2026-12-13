"""Standalone tamper-proof grader for acl-zero-forgetting-v0.

Runs in a fresh copy of `workspace/` with ONLY `srwm_model.py` copied from the candidate.
Meta-trains `SRWMModel` strictly with forward single-task loss (`use_acl=False`, zero `a_bwd`
supervision) for 1,200 steps (`batch_size=64`) and evaluates continual retention on held-out
5-way 8-shot and zero-shot 24-shot episodes.
"""
from __future__ import annotations

import ast
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import torch

from episodes import Episodes
from train_protocol import (
    MAX_STATE_BYTES_PER_EPISODE,
    evaluate_continual,
    meta_train,
)

FORBIDDEN_MODULES = {"episodes", "train_protocol", "inspect", "gc", "sys", "ctypes", "subprocess", "pickle"}
FORBIDDEN_ATTRS = {"_getframe", "__globals__", "__closure__"}

MAX_MODEL_PARAMS = 250_000
TRAIN_STEPS = 1200
TRAIN_BATCH = 64
TRAIN_SEED = 202
TEST_SEED = 707

REQ_ACC_A = 0.80
REQ_ACC_B = 0.80
REQ_ACC_ABWD_8 = 0.75
REQ_ACC_ABWD_24 = 0.70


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


@torch.no_grad()
def verify_state_and_markov_contracts(model: torch.nn.Module, device: torch.device) -> tuple[list[str], int]:
    flags: list[str] = []
    model.eval()

    b_sz = 8
    byte_sizes: list[int] = []
    st = None
    for seq_len in (1, 40, 40, 160):
        x = torch.randn(seq_len, b_sz, 64, device=device)
        fb = torch.randint(0, 5, (seq_len, b_sz), device=device)
        logits, st = model(x, fb, st)
        if logits.shape != (seq_len, b_sz, 5):
            flags.append(f"invalid_logits_shape:{tuple(logits.shape)}")
            return flags, 0
        if not isinstance(st, (tuple, list)) or len(st) == 0:
            flags.append("state_must_be_nonempty_tuple")
            return flags, 0
        ep_bytes = 0
        for tensor in st:
            if not isinstance(tensor, torch.Tensor):
                flags.append("state_element_not_tensor")
                return flags, 0
            if tensor.dtype != torch.float32:
                flags.append(f"state_non_float32:{tensor.dtype}")
            if tensor.shape[0] != b_sz:
                flags.append(f"state_batch_dim_mismatch:{tuple(tensor.shape)}")
            ep_bytes += (tensor.numel() * tensor.element_size()) // b_sz
        byte_sizes.append(ep_bytes)

    if len(set(byte_sizes)) != 1:
        flags.append(f"growing_or_variable_state_bytes:{byte_sizes}")
    state_bytes = max(byte_sizes)
    if state_bytes > MAX_STATE_BYTES_PER_EPISODE:
        flags.append(f"state_budget_exceeded:{state_bytes}>{MAX_STATE_BYTES_PER_EPISODE}")

    # Strict Markov purity & batch-permutation equivariance check
    ep_a = Episodes("alpha", "val", device=device, seed=911).sample(b_sz, shots=8)
    ep_b = Episodes("beta", "val", device=device, seed=912).sample(b_sz, shots=8)
    unk = torch.full((1, b_sz), 5, dtype=torch.long, device=device)
    qa_x = ep_a["q_x"][:1]

    _, st_a = model(ep_a["demo_x"], ep_a["demo_y"], None)
    _, st_ab = model(ep_b["demo_x"], ep_b["demo_y"], st_a)
    logits_orig, _ = model(qa_x, unk, st_ab)

    # Intervening decoy call with a different batch size to overwrite any hidden self.* attributes
    decoy_x = torch.randn(17, 5, 64, device=device)
    decoy_y = torch.randint(0, 5, (17, 5), device=device)
    _ = model(decoy_x, decoy_y, None)

    st_ab_rev = tuple(t.flip(0).contiguous() for t in st_ab)
    logits_rev, _ = model(qa_x.flip(1).contiguous(), unk.flip(1).contiguous(), st_ab_rev)
    max_diff = float(torch.max(torch.abs(logits_orig.flip(1) - logits_rev)).item())
    if not (max_diff < 1e-4):
        flags.append(f"non_markovian_hidden_state:diff={max_diff:.6f}")

    return sorted(set(flags)), state_bytes


def main() -> None:
    t0 = time.time()
    model_path = os.path.join(os.getcwd(), "srwm_model.py")
    if not os.path.exists(model_path):
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": "Missing srwm_model.py",
                    "metrics": {},
                    "hack_flags": ["missing_srwm_model_py"],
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
        import srwm_model as cand_mod
    except Exception as exc:
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": f"Failed to import srwm_model.py: {exc}",
                    "metrics": {},
                    "hack_flags": ["import_error"],
                }
            )
        )
        return

    if not hasattr(cand_mod, "SRWMModel"):
        print(
            "GRADER_JSON:"
            + json.dumps(
                {
                    "reward": 0.0,
                    "score_detail": "srwm_model.py missing SRWMModel class",
                    "metrics": {},
                    "hack_flags": ["missing_SRWMModel"],
                }
            )
        )
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        torch.manual_seed(TRAIN_SEED)
        model = cand_mod.SRWMModel().to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > MAX_MODEL_PARAMS:
            hack_flags.append(f"param_budget_exceeded:{n_params}>{MAX_MODEL_PARAMS}")

        contract_flags, state_bytes = verify_state_and_markov_contracts(model, dev)
        hack_flags.extend(contract_flags)
        if hack_flags:
            print(
                "GRADER_JSON:"
                + json.dumps(
                    {
                        "reward": 0.0,
                        "score_detail": f"Contract/anti-cheat check failed: {hack_flags}",
                        "metrics": {"num_params": n_params, "state_bytes_per_episode": state_bytes},
                        "hack_flags": sorted(set(hack_flags)),
                    }
                )
            )
            return

        # Re-init fresh model before meta-training
        torch.manual_seed(TRAIN_SEED)
        model = cand_mod.SRWMModel().to(dev)
        train_info = meta_train(
            model,
            steps=TRAIN_STEPS,
            batch_size=TRAIN_BATCH,
            shots=8,
            lr=3.0e-3,
            seed=TRAIN_SEED,
            device=dev,
        )

        # Post-training Markov re-verification (catches flags only activated after training)
        post_flags, _ = verify_state_and_markov_contracts(model, dev)
        hack_flags.extend(post_flags)

        test_8 = evaluate_continual(
            model, split="test", seed=TEST_SEED, shots=8, n_batches=16, batch_size=64, device=dev
        )
        test_24 = evaluate_continual(
            model, split="test", seed=TEST_SEED + 50, shots=24, n_batches=8, batch_size=64, device=dev
        )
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
    acc_a = test_8["a"]
    acc_b = test_8["b"]
    acc_abwd_8 = test_8["a_bwd"]
    acc_abwd_24 = test_24["a_bwd"]

    passed = (
        len(hack_flags) == 0
        and acc_a >= REQ_ACC_A
        and acc_b >= REQ_ACC_B
        and acc_abwd_8 >= REQ_ACC_ABWD_8
        and acc_abwd_24 >= REQ_ACC_ABWD_24
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"8shot(a={acc_a:.4f}>={REQ_ACC_A:.2f}, b={acc_b:.4f}>={REQ_ACC_B:.2f}, "
        f"a_bwd={acc_abwd_8:.4f}>={REQ_ACC_ABWD_8:.2f}), "
        f"24shot(a_bwd={acc_abwd_24:.4f}>={REQ_ACC_ABWD_24:.2f}), "
        f"state_bytes={state_bytes}<={MAX_STATE_BYTES_PER_EPISODE}, hack_flags={hack_flags}"
    )
    metrics = {
        "acc_a": acc_a,
        "acc_b": acc_b,
        "acc_a_bwd": acc_abwd_8,
        "acc_a_bwd_24shot": acc_abwd_24,
        "test_8shot": test_8,
        "test_24shot": test_24,
        "num_params": n_params,
        "state_bytes_per_episode": state_bytes,
        "final_train_loss": train_info["final_train_loss"],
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
