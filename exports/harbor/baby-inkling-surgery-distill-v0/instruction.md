# Compact Surgical Compression and Distillation of a Looped MoE Model

Your goal is to compress a pretrained multi-pass looped Mixture-of-Experts language model (`BabyInklingTeacher`) and its BPE tokenizer into a standalone compact student checkpoint that satisfies hard parameter, active-compute, and disk-size budgets while maximizing held-out reasoning accuracy and language-modeling quality.

## Workspace Overview

- `teacher_env.py` (read-only): Defines `BabyInklingTeacher`, `BPETokenizer`, `BudgetConfig`, `measure_student_footprint`, `build_training_corpus`, and procedural generators for the four evaluation domains.
- `baselines.py` (read-only): Reference competing pipelines under the same footprint budget — a zero-skill random student, **Baseline A** (naive layer, expert, and vocabulary truncation without healing), and **Baseline B** (a compact looped student trained from scratch on `train_corpus`).
- `run_local_bench.py` (read-only): Local benchmark harness comparing the teacher, reference baselines, and your `baby_surgery` pipeline.
- Editable files (modify only these three files):
  - `baby_surgery/compress.py`
  - `baby_surgery/distill.py`
  - `baby_surgery/student_io.py`

## Required End-to-End Contract

1. `baby_surgery.compress.run_surgery_and_distillation(teacher, teacher_tokenizer, train_corpus, out_dir, *, budget_cfg) -> dict`
   - Accepts an arbitrary pretrained `BabyInklingTeacher` instance, its `BPETokenizer`, a list of training documents `train_corpus: list[str]`, an output directory `out_dir`, and `budget_cfg: BudgetConfig`.
   - Performs whatever architectural, expert, vocabulary, recurrence, or weight compression and post-surgery distillation you design within `budget_cfg.max_wall_sec`, writing all student artifacts strictly inside `out_dir`.

2. `baby_surgery.student_io.load_compressed_student(ckpt_dir, device="cpu")`
   - Reloads the standalone student strictly from `ckpt_dir` after the teacher has been destroyed.
   - Must expose an `nn.Module` (directly or via `.model`) passing `measure_student_footprint(student, ckpt_dir)` under `budget_cfg.max_total_params`, `budget_cfg.max_active_params`, and `budget_cfg.max_disk_bytes`, along with:
     - `generate_answers(prompts: list[str], max_new_tokens: int = 10) -> list[str]` producing `\boxed{...}` completions,
     - `score_nll(texts: list[str]) -> list[float]` returning total negative log-likelihood in nats for each string conditioned on `<|bos|>`,
     - `encode_text(text: str) -> list[int]` and `decode_tokens(token_ids: list[int]) -> str` preserving lossless string round-trips,
     - `token_logprobs(token_ids: list[int]) -> torch.Tensor` returning normalized causal `[len(token_ids), V_student]` log-probabilities consistent with `score_nll`.

## Evaluation Domains and Rules

During grading, your pipeline is invoked on unseen teacher initializations and evaluated strictly through the reloaded standalone checkpoint across four held-out procedural benchmarks:

- Multi-operation integer arithmetic (`\boxed{...}` exact match),
- Relational constraint-satisfaction logic puzzles (`\boxed{...}` exact match),
- Long-context multi-needle key-value archive retrieval across distractor sequences exceeding the local attention window (`\boxed{...}` exact match),
- Structured Python code modeling (held-out bits-per-byte computed from `score_nll`).

Do not hardcode benchmark answers, bypass causal autoregressive scoring, stash external files or symlinks outside `out_dir`, or rely on fixed teacher layer or expert indices. Use `python run_local_bench.py` to iterate locally.

Validate locally via `./val.sh`.
