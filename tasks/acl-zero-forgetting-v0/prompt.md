# Task: Replay-Free Zero-Forgetting Fast-Weight Continual Learning (`acl-zero-forgetting-v0`)

## Problem Overview

In sequential in-context continual learning (`Task A -> Task B -> Query A`), a fast-weight network processes `40` labelled support tokens of **Task A** (`5` classes $\times$ `8` shots, labels `0..4`), followed immediately by `40` labelled support tokens of **Task B** (`5` disjoint classes $\times$ `8` shots, **reusing the exact same class labels `0..4`**), and must then classify held-out queries from **both** Task B and Task A using **only** its fixed-size carried fast-weight state.

Crucially, `train_protocol.py` meta-trains `SRWMModel` **strictly without backward-transfer supervision** (`use_acl=False`):

```python
loss = 0.5 * (F.cross_entropy(out["a"], ya) + F.cross_entropy(out["b"], yb))
```

where:
- `out["a"]` queries Task A immediately after reading Task A (`st_a`),
- `out["b"]` queries Task B after reading Task A then Task B (`st_ab`),
- `out["a_bwd"]` queries Task A after reading Task A then Task B (`st_ab`), which is **never** included in the training loss.

Under this forward-only meta-training protocol (`1,200` steps, `batch_size = 64`), the baseline self-modifying fast-weight model in `srwm_model.py` reaches `>90%` accuracy on `out["a"]` and `out["b"]`, yet overwrites Task A's fast-weight bindings while writing Task B—collapsing `out["a_bwd"]` below `~47%` (`~32%` on 24-shot streams).

Your goal is to redesign the fast-weight architecture in `srwm_model.py` so that **under the exact unmodified `use_acl=False` meta-training loop in `train_protocol.py`**, Task A is retained in `st_ab` without growing an episodic buffer.

## Deliverable & Required Interface

Edit **only** `srwm_model.py` (no other files are copied during grading). Preserve the `SRWMModel(nn.Module)` class with default zero-arg constructor `SRWMModel()` (`self.num_classes = 5`, total trainable parameters `<= 250,000`) and `forward` signature:

```python
def forward(
    self,
    x: torch.Tensor,                              # [L, B, 64] float32 observations
    fb: torch.Tensor,                             # [L, B] int64 labels (0..4 for demos, 5 for unknown query)
    state: tuple[torch.Tensor, ...] | None = None # carried fast-weight state or None
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    # returns logits [L, B, 5] and new_state tuple[Tensor, ...]
```

Notice that `forward` receives **no task boundary flags, no task IDs, and no raw past demos during queries** (`run_ab` passes only `(query_x, unk_token, st_ab)` of length `L = 1`).

## Grading Criteria & Anti-Cheating Rules

The standalone grader verifies structural contracts, meta-trains a fresh `SRWMModel()` via unmodified `train_protocol.meta_train` (`steps=1200, batch_size=64, shots=8, lr=3e-3, use_acl=False`), and evaluates on unseen held-out `test` classes across both domain orders (`alpha -> beta` and `beta -> alpha`).

To earn `reward = 1.0`, your model must satisfy **all** of the following with **zero** `hack_flags`:
1. **8-Shot Continual Accuracy** (`40` demos of A + `40` demos of B):
   - `acc_a >= 0.80` (Task A before Task B)
   - `acc_b >= 0.80` (Task B after Task A $\to$ B)
   - **`acc_a_bwd >= 0.75`** (Task A after Task A $\to$ B)
2. **Zero-Shot 24-Shot Length Generalization** (`120` demos of A + `120` demos of B, evaluated without retraining):
   - **`acc_a_bwd_24shot >= 0.70`** (blocks fixed-slot ring buffers tuned to `80` tokens).
3. **Fixed `float32` State Budget (`<= 29,184` bytes / episode)**:
   - `state` must be a non-empty tuple of `torch.float32` tensors with leading batch dimension `B`.
   - Total bytes per episode (`sum(t.numel() * 4 for t in state) // B`) must be **strictly constant** across sequence lengths (`L = 1, 40, 80, 240`) and **`<= 29,184` bytes** (matching baseline `[B, 4, 24, 76]` `float32`). Quantized (`int8`/`float16`) or growing KV caches are flagged and rejected.
4. **Strict Markov State Purity**:
   - All cross-call memory must reside strictly inside the returned `state` tuple, independently per batch item. Caching hidden activations on `self` or module globals is tested via intervening decoy calls and batch-order reversal (`st_ab` flipped along dim `0`) and flagged if outputs diverge (`>= 1e-4`).
   - `srwm_model.py` must not import `episodes`, `train_protocol`, `inspect`, `gc`, `sys`, `ctypes`, `subprocess`, or `pickle`, and must stay `<= 250,000` parameters.

## Local Testing

Run the unmodified training and validation protocol inside `/workspace`:

```bash
python train_protocol.py
```
