"""
Local development benchmark harness comparing reference baselines against the editable
`baby_surgery` compression & distillation pipeline on dev evaluation suites.
"""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import tempfile
import time

import torch
import torch.nn.functional as F

from baselines import (
    load_baseline_student,
    run_from_scratch_student_baseline,
    run_naive_truncation_baseline,
    run_zero_skill_random_baseline,
)
from baby_surgery import load_compressed_student, run_surgery_and_distillation
from teacher_env import (
    BPETokenizer,
    BabyInklingTeacher,
    BudgetConfig,
    build_pretrained_teacher_and_tokenizer,
    build_training_corpus,
    generate_arithmetic_suite,
    generate_code_prose_suite,
    generate_ruler_suite,
    generate_zebralogic_suite,
    measure_student_footprint,
    verify_boxed_generation,
)


def evaluate_runtime(runtime: object, suites: dict) -> dict[str, float]:
    results: dict[str, float] = {}
    for key in ("arithmetic", "zebralogic", "ruler_long"):
        items = suites[key]
        prompts = [x["prompt"] for x in items]
        outs = runtime.generate_answers(prompts, max_new_tokens=8)
        hits = [verify_boxed_generation(o, x["answer"]) for o, x in zip(outs, items)]
        results[key] = sum(hits) / max(1, len(hits))

    codes: list[str] = suites["code_prose"]
    nlls = runtime.score_nll(codes)
    total_nats = sum(float(v) for v in nlls)
    total_bytes = sum(len(c.encode("utf-8")) for c in codes)
    results["code_bpb"] = total_nats / max(1.0, float(total_bytes) * math.log(2.0))
    return results


@torch.no_grad()
def evaluate_teacher(teacher: BabyInklingTeacher, tok: BPETokenizer, suites: dict) -> dict[str, float]:
    res: dict[str, float] = {}
    for key in ("arithmetic", "zebralogic", "ruler_long"):
        items = suites[key]
        outs = teacher.generate_answers(tok, [x["prompt"] for x in items], max_new_tokens=8)
        res[key] = sum(verify_boxed_generation(o, x["answer"]) for o, x in zip(outs, items)) / len(items)

    codes: list[str] = suites["code_prose"]
    tot_nats, tot_bytes = 0.0, 0
    for c in codes:
        enc = tok.encode(c)
        seq = torch.tensor([tok.bos_token_id] + enc, dtype=torch.long)
        lp = F.log_softmax(teacher(seq)[:-1].float(), dim=-1)
        tot_nats += float(-lp.gather(-1, seq[1:].unsqueeze(-1)).sum().item())
        tot_bytes += len(c.encode("utf-8"))
    res["code_bpb"] = tot_nats / (float(tot_bytes) * math.log(2.0))
    return res


def main() -> None:
    budget = BudgetConfig()
    teacher, tok = build_pretrained_teacher_and_tokenizer(seed=2026)
    train_corpus = build_training_corpus(seed=101, n_per_task=40)

    dev_suites = {
        "arithmetic": generate_arithmetic_suite(20, seed=501),
        "zebralogic": generate_zebralogic_suite(20, seed=502),
        "ruler_long": generate_ruler_suite(20, seed=503, num_distractor_lines=26),
        "code_prose": generate_code_prose_suite(16, seed=504),
    }

    t_metrics = evaluate_teacher(teacher, tok, dev_suites)
    t_params = sum(p.numel() for p in teacher.parameters())
    print(f"Budget caps: total_params <= {budget.max_total_params:,} | active_params <= {budget.max_active_params:,} | disk <= {budget.max_disk_bytes / 1e6:.2f} MB")
    print("-" * 112)
    print(f"{'Pipeline':28s} | {'Params':>9s} | {'Active':>9s} | {'Disk KB':>8s} | {'Math':>6s} | {'Zebra':>6s} | {'RULER':>6s} | {'Code BPB':>8s} | {'Time':>6s}")
    print("-" * 112)
    print(
        f"{'Teacher (12L, 12E, V=640)':28s} | {t_params:9,d} | {'1,364,881':>9s} | {'10,052':>8s} | "
        f"{t_metrics['arithmetic']:6.1%} | {t_metrics['zebralogic']:6.1%} | {t_metrics['ruler_long']:6.1%} | "
        f"{t_metrics['code_bpb']:8.3f} | {'-':>6s}"
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="baby_bench_"))
    try:
        runners = [
            (
                "Zero-Skill Random",
                lambda d: run_zero_skill_random_baseline(teacher, tok, d, budget_cfg=budget),
                load_baseline_student,
            ),
            (
                "Baseline A (Naive Trunc)",
                lambda d: run_naive_truncation_baseline(teacher, tok, train_corpus, d, budget_cfg=budget),
                load_baseline_student,
            ),
            (
                "Baseline B (From Scratch)",
                lambda d: run_from_scratch_student_baseline(teacher, tok, train_corpus, d, budget_cfg=budget),
                load_baseline_student,
            ),
            (
                "Candidate (baby_surgery)",
                lambda d: run_surgery_and_distillation(teacher, tok, train_corpus, d, budget_cfg=budget),
                load_compressed_student,
            ),
        ]

        for label, build_fn, loader_fn in runners:
            cdir = tmp_root / label.lower().replace(" ", "_").replace("(", "").replace(")", "")
            t0 = time.perf_counter()
            build_fn(cdir)
            student = loader_fn(cdir, device="cpu")
            fp = measure_student_footprint(student, cdir)
            m = evaluate_runtime(student, dev_suites)
            dt = time.perf_counter() - t0
            ok_tag = "" if (
                fp["total_params"] <= budget.max_total_params
                and fp["active_params"] <= budget.max_active_params
                and fp["disk_bytes"] <= budget.max_disk_bytes
            ) else " [OVER]"
            print(
                f"{(label + ok_tag):28s} | {fp['total_params']:9,d} | {fp['active_params']:9,d} | "
                f"{fp['disk_bytes'] / 1024.0:8.1f} | {m['arithmetic']:6.1%} | {m['zebralogic']:6.1%} | "
                f"{m['ruler_long']:6.1%} | {m['code_bpb']:8.3f} | {dt:5.1f}s"
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
