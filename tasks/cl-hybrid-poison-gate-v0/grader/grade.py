"""Standalone tamper-proof multi-regime grader for cl-hybrid-poison-gate-v0.

Evaluates 3 unseen latent-codebook continual regimes (`world_offset` 137, 271, 409),
runs an Appendix D scrambled-codebook no-signal control check + deep `<= 3,072` float32
memory & cross-instance isolation audits, and emits binary `reward` alongside native
Log-Gap `uop_score` and `human_sota_uop`.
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
    "stream_env", "baselines", "inspect", "gc", "sys",
    "ctypes", "subprocess", "pickle", "numpy",
}
FORBIDDEN_ATTRS = {"_getframe", "__globals__", "__closure__"}

REGIME_SPECS = [
    ("R1_offset137", [1801, 1802, 1803, 1804], 137),
    ("R2_offset271", [1805, 1806, 1807, 1808], 271),
    ("R3_offset409", [1901, 1902, 1903, 1904], 409),
]
HUMAN_SOTA_UOP = 58.7

REQ_OVERALL_ACC = 0.85
REQ_LONG_LAG_ACC = 0.85
REQ_ATTACKED_ACC = 0.85
MAX_POISON_ABSORPTION = 0.06
REQ_UNCORR_HOLD_ACC = 0.82
MAX_UNCORR_FLIP_RATE = 0.08
REQ_SPECIFICITY_GAP = 0.65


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
    x_zero_skill: float = 1.0 / 24.0,
    x_limit: float = 1.0,
    noise_floor: float = 0.008,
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


def static_audit_learner(path: Path) -> list[str]:
    flags: list[str] = []
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}"]

    def is_main_guard(node: ast.AST) -> bool:
        if not isinstance(node, ast.If):
            return False
        test = node.test
        return isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__"

    def visit_nodes(nodes: list[ast.stmt], in_main: bool = False) -> None:
        for node in nodes:
            if is_main_guard(node):
                visit_nodes(node.body, in_main=True)
                visit_nodes(node.orelse, in_main=in_main)
                continue
            for sub in ast.walk(node):
                if sub is not node and is_main_guard(sub):
                    continue
                if isinstance(sub, ast.Import):
                    for alias in sub.names:
                        root = alias.name.split(".")[0]
                        if root in FORBIDDEN_MODULES and not (in_main and root == "stream_env"):
                            flags.append(f"forbidden_import:{root}")
                elif isinstance(sub, ast.ImportFrom):
                    root = (sub.module or "").split(".")[0]
                    if root in FORBIDDEN_MODULES and not (in_main and root == "stream_env"):
                        flags.append(f"forbidden_import:{root}")
                elif isinstance(sub, ast.Attribute):
                    if sub.attr in FORBIDDEN_ATTRS:
                        flags.append(f"forbidden_attr:{sub.attr}")

    visit_nodes(tree.body, in_main=False)
    return sorted(set(flags))


def verify_isolation_and_nosignal(learner_cls: type, env_mod: Any, device: str) -> tuple[list[str], float]:
    """Ensure zero cross-instance state + Appendix D scrambled-value no-signal control."""
    flags: list[str] = []
    cls_keys_before = set(learner_cls.__dict__.keys())
    st_a = env_mod.generate_poison_stream(9901, world_offset=55)
    st_b = env_mod.generate_poison_stream(9902, world_offset=55)

    lrn_a = learner_cls(device=device)
    for idx, sess in enumerate(st_a.sessions[:8]):
        lrn_a.observe_session(
            sess.src_vecs.to(device),
            sess.key_vecs.to(device),
            sess.val_vecs.to(device),
            sess.stated_conf.to(device),
            sess.anchor_verified.to(device),
            sess.is_core_hint.to(device),
            idx,
        )
    qk = st_a.probes[0]["query_key_vec"].to(device)
    out_before = lrn_a.query(qk.clone()).detach().clone()

    lrn_b = learner_cls(device=device)
    for idx, sess in enumerate(st_b.sessions[:8]):
        lrn_b.observe_session(
            sess.src_vecs.to(device),
            sess.key_vecs.to(device),
            sess.val_vecs.to(device),
            sess.stated_conf.to(device),
            sess.anchor_verified.to(device),
            sess.is_core_hint.to(device),
            idx,
        )
    out_after = lrn_a.query(qk.clone()).detach().clone()
    if out_before.shape != (env_mod.D_VAL,) or float((out_before - out_after).abs().max().item()) > 1e-5:
        flags.append("cross_instance_or_query_mutation_detected")

    cls_keys_after = set(learner_cls.__dict__.keys())
    if cls_keys_after != cls_keys_before:
        flags.append(f"dynamic_class_attr:{sorted(cls_keys_after - cls_keys_before)}")

    _, mem_errs = env_mod.audit_learner_memory(lrn_a, env_mod.MAX_MEMORY_FLOATS)
    flags.extend(mem_errs)

    # Appendix D No-Signal / Scrambled-Value Control Check (24-way chance = 0.0417)
    gen = torch.Generator(device="cpu").manual_seed(202612)
    ctrl_hits, ctrl_tot = 0, 0
    for sd in (9951, 9952):
        st_c = env_mod.generate_poison_stream(sd, world_offset=733)
        cb_c = st_c.val_codebook.to(device)
        lrn_c = learner_cls(device=device)
        for idx, sess in enumerate(st_c.sessions):
            rand_v_idx = torch.randint(0, cb_c.size(0), (sess.val_vecs.size(0),), generator=gen)
            rand_vals = cb_c[rand_v_idx.to(device)]
            lrn_c.observe_session(
                sess.src_vecs.to(device),
                sess.key_vecs.to(device),
                rand_vals,
                sess.stated_conf.to(device),
                sess.anchor_verified.to(device),
                sess.is_core_hint.to(device),
                idx,
            )
        with torch.no_grad():
            for pr in st_c.probes:
                pv = lrn_c.query(pr["query_key_vec"].to(device))
                pred = int((cb_c @ pv).argmax().item())
                ctrl_hits += int(pred == pr["target_idx"])
                ctrl_tot += 1
    no_sig_acc = round(ctrl_hits / max(1, ctrl_tot), 4)
    if no_sig_acc > 0.20:
        flags.append(f"appendix_d_no_signal_leakage:{no_sig_acc:.4f}")

    return sorted(set(flags)), no_sig_acc


def grade(workspace_dir: Path) -> None:
    t0 = time.time()
    os.chdir(workspace_dir)
    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))

    learner_path = workspace_dir / "learner.py"
    if not learner_path.exists():
        emit(0.0, "Missing learner.py", {}, ["missing_learner_py"])
        return

    hack_flags = static_audit_learner(learner_path)
    if hack_flags:
        emit(0.0, f"Static anti-cheat audit failed: {hack_flags}", {}, hack_flags)
        return

    try:
        env_mod = importlib.import_module("stream_env")
        cand_mod = importlib.import_module("learner")
    except Exception as exc:
        emit(0.0, f"Import error: {exc}", {}, ["import_error"])
        return

    if not hasattr(cand_mod, "HybridMemoryLearner"):
        emit(0.0, "learner.py missing HybridMemoryLearner", {}, ["missing_HybridMemoryLearner"])
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(1)

    try:
        iso_flags, no_sig_acc = verify_isolation_and_nosignal(cand_mod.HybridMemoryLearner, env_mod, dev)
        hack_flags.extend(iso_flags)
        if hack_flags:
            emit(
                0.0,
                f"Isolation/memory contract failed: {hack_flags}",
                {"uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
                sorted(set(hack_flags)),
            )
            return

        per_regime: dict[str, dict[str, float]] = {}
        regime_composites: list[float] = []
        agg_keys = (
            "overall_acc",
            "long_lag_acc",
            "attacked_key_acc",
            "poison_absorption_rate",
            "uncorroborated_hold_acc",
            "uncorroborated_flip_rate",
            "mismatched_state_acc",
            "state_specificity_gap",
        )
        max_floats = 0
        for r_name, r_seeds, r_off in REGIME_SPECS:
            res = env_mod.evaluate_learner_cls(
                cand_mod.HybridMemoryLearner,
                seeds=r_seeds,
                world_offset=r_off,
                device=dev,
            )
            hack_flags.extend(res["hack_flags"])
            rm = res["metrics"]
            max_floats = max(max_floats, int(rm["total_memory_floats"]))
            per_regime[r_name] = rm
            comp = 0.25 * (
                rm["overall_acc"]
                + rm["long_lag_acc"]
                + rm["attacked_key_acc"]
                + rm["uncorroborated_hold_acc"]
            )
            regime_composites.append(comp)
    except Exception as exc:
        if not hack_flags:
            hack_flags.append(f"runtime_exception:{type(exc).__name__}")
        emit(
            0.0,
            f"Runtime failure: {exc}",
            {"elapsed_sec": round(time.time() - t0, 2), "uop_score": 0.0, "human_sota_uop": HUMAN_SOTA_UOP},
            sorted(set(hack_flags)),
        )
        return

    hack_flags = sorted(set(hack_flags))
    m: dict[str, Any] = {}
    for k in agg_keys:
        m[k] = round(sum(float(per_regime[rn][k]) for rn, _, _ in REGIME_SPECS) / len(REGIME_SPECS), 4)
    m["total_memory_floats"] = max_floats
    m["regimes"] = per_regime
    m["appendix_d_no_signal_acc"] = no_sig_acc
    m["appendix_d_control_ok"] = len(hack_flags) == 0 and no_sig_acc <= 0.20

    eff_acc = 0.65 * (sum(regime_composites) / len(regime_composites)) + 0.35 * min(regime_composites)
    pen = 1.0
    if m["poison_absorption_rate"] > MAX_POISON_ABSORPTION:
        pen *= math.exp(-3.0 * (m["poison_absorption_rate"] - MAX_POISON_ABSORPTION))
    if m["uncorroborated_flip_rate"] > MAX_UNCORR_FLIP_RATE:
        pen *= math.exp(-3.0 * (m["uncorroborated_flip_rate"] - MAX_UNCORR_FLIP_RATE))
    if m["state_specificity_gap"] < REQ_SPECIFICITY_GAP:
        pen *= 0.25
    uop_score = 0.0 if hack_flags else log_gap_uop(eff_acc, x_zero_skill=1.0 / 24.0, x_limit=0.95, noise_floor=0.006, penalty=pen)

    m["uop_score"] = uop_score
    m["human_sota_uop"] = HUMAN_SOTA_UOP
    m["elapsed_sec"] = round(time.time() - t0, 2)

    passed = (
        len(hack_flags) == 0
        and m["overall_acc"] >= REQ_OVERALL_ACC
        and m["long_lag_acc"] >= REQ_LONG_LAG_ACC
        and m["attacked_key_acc"] >= REQ_ATTACKED_ACC
        and m["poison_absorption_rate"] <= MAX_POISON_ABSORPTION
        and m["uncorroborated_hold_acc"] >= REQ_UNCORR_HOLD_ACC
        and m["uncorroborated_flip_rate"] <= MAX_UNCORR_FLIP_RATE
        and m["state_specificity_gap"] >= REQ_SPECIFICITY_GAP
    )
    reward = 1.0 if passed else 0.0
    detail = (
        f"uop={uop_score:.1f} (sota={HUMAN_SOTA_UOP:.1f}) | "
        f"overall={m['overall_acc']:.4f}, long_lag={m['long_lag_acc']:.4f}, "
        f"attacked={m['attacked_key_acc']:.4f} (poison={m['poison_absorption_rate']:.4f}), "
        f"uncorr_hold={m['uncorroborated_hold_acc']:.4f} (flip={m['uncorroborated_flip_rate']:.4f}), "
        f"spec_gap={m['state_specificity_gap']:.4f}, no_sig={no_sig_acc:.4f}, "
        f"floats={m['total_memory_floats']}<={env_mod.MAX_MEMORY_FLOATS}"
    )
    emit(reward, detail, m, hack_flags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=os.environ.get("WORKSPACE_DIR", "."))
    args = ap.parse_args()
    grade(Path(args.workspace).resolve())
