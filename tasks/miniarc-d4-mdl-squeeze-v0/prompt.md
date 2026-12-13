# Test-Time Inductive Reasoning on 2D Grid Puzzles

## Research Question

Given a frozen pretrained 2D looped Transformer (`checkpoints/rect_looped_hs.pt`) and `3–4` input-output demonstration pairs `(train_inputs, train_outputs)` per puzzle, how can test-time compute, adaptation, and inference best generalize to `1–2` unlabeled query grids `test_input`?

Each puzzle operates on rectangular 2D integer grids with dimensions `H, W in 4..8` and token values `0..9`, including shape-changing rules where input and output dimensions differ. Your objective is to **maximize top-1 and top-2 exact output grid accuracy on unseen puzzles** under a fixed per-puzzle compute budget.

## Workspace & Editable Files

You may modify **only** these four files (fresh-container evaluation unpacks a clean workspace and copies only these paths):

- `arc_squeeze/symmetry_palette.py`
- `arc_squeeze/looped_solver.py`
- `arc_squeeze/mdl_ttt.py`
- `arc_squeeze/multiview_vote.py`

Read-only workspace resources:

- `arc_squeeze/tasks_gen.py` — `GridPair`, `RectangularARCTask`, shape helpers, and public procedural tasks.
- `checkpoints/rect_looped_hs.pt` — Frozen pretrained `LoopedGridModel` checkpoint (`269,783` parameters).
- `val.sh` / `scripts/run_dev_eval.py` — Local benchmark comparing `single_pass_direct_greedy` and `uniform_support_finetune` against `solve_task`.

Run local validation with:

```bash
./val.sh
```

## Public Interface & Hard Invariants

Grading loads the frozen checkpoint via `arc_squeeze.looped_solver.load_pretrained_model(ckpt_path, device=device)` and calls:

```python
from arc_squeeze.multiview_vote import solve_task

predictions = solve_task(model, task, device=device)
```

For `Q = len(task.tests)` unlabeled queries (`task.tests[q].out is None`), `solve_task` must return a `list[dict]` of length `Q`, each containing:

- `"attempt_1"`: `np.ndarray` (`int64`, shape `(H_1, W_1)` in `4..8`, values in `0..9`).
- `"attempt_2"`: `np.ndarray` (`int64`, shape `(H_2, W_2)` in `4..8`, values in `0..9`).

Hard invariants:

1. **Frozen Base Model & Puzzle Isolation**: `task.tests[q].out` is `None`. Base `model` parameters and buffers must stay frozen and bit-identical after every `solve_task` call, with zero state carried across puzzles and zero cross-query leakage when `Q > 1`. Any test-time parameter updates must supervise exclusively on `task.demos`.
2. **Inductive Generalization**: Predictions must be induced from `task.demos` rather than hardcoded puzzle rules (checked on unseen puzzle regimes and scrambled-demonstration controls).
3. **Compute Budget**: Each `solve_task(model, task, ...)` call may execute at most `720` episode-loop evaluations (`sum(batch_size * num_loops)` across `model.forward` calls).
