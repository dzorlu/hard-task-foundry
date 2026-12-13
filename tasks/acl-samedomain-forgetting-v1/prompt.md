# Same-Domain Imbalanced Continual Fast-Weight Learning (`acl-samedomain-forgetting-v1`)

## Research Objective

Maximize multi-task continual retention and zero-shot horizon generalization in a fixed-size fast-weight network (`SRWMModel` in `srwm_model.py`) trained **exclusively on 2-task forward loss** (`use_acl=False` in `train_protocol.py`, with zero backward-transfer supervision).

Across sequential 5-way tasks (`Task A -> Task B -> Task C`), fine-grained sibling classes are drawn from shared hierarchical super-class families in $\mathbb{R}^{64}$ (`train`, `val`, and `test` use disjoint super-classes), episode class labels `0..4` are randomly re-assigned in every task, and support shots follow a $9\times$ Zipfian imbalance (`[2, 3, 6, 11, 18]` shots at `1x` scale; `[6, 9, 18, 33, 54]` shots at `3x` scale). Inspect the two working reference baselines (`SRWMModel` DeltaNet overwrite baseline in `srwm_model.py` and `AdditiveHebbianBaseline` in `baselines.py`) and run `./val.sh` (or `python3 train_protocol.py`) to compare forward accuracy, rare-class backward retention, unsegmented continuous-stream retention (`cat([A, B])`), 3-task chains, and `3x`-length generalization.

## Editable Files

Modify **only** `srwm_model.py`. All other files (`episodes.py`, `train_protocol.py`, `baselines.py`, `val.sh`) are read-only and restored from a clean image during evaluation.

## Public Interface

Preserve `SRWMModel(nn.Module)` with a zero-argument constructor `SRWMModel()` (`self.num_classes = 5`) and exact `forward` signature:

```python
def forward(
    self,
    x: torch.Tensor,                               # [L, B, 64] float32 observations
    fb: torch.Tensor,                              # [L, B] int64 labels (0..4 demos, 5 query)
    state: tuple[torch.Tensor, ...] | None = None, # carried float32 fast-weight state
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    # returns (logits [L, B, 5], new_state)
```

Queries pass `(query_x, unk_token, carried_state)` of length `L = 1` (`fb == 5`) with no task IDs, call-boundary hints, or raw support history.

## Hard Invariants

1. **Constant `float32` State Budget (`<= 29,184` bytes/episode)**: `new_state` must be a non-empty tuple of `torch.float32` tensors with leading batch dimension `B`, whose byte size per episode is strictly constant across sequence lengths (`L = 1..240`) and `<= 29,184` bytes.
2. **Parameter Cap (`<= 250,000`)**: Total `SRWMModel()` parameter count must not exceed `250,000`.
3. **Strict Markov Purity**: Cross-call memory must reside solely in `state` independently per batch item (invariant to intervening decoy batches and batch-order reversal within `< 1e-4`).
4. **Module Isolation**: Importing `episodes`, `train_protocol`, `baselines`, `inspect`, `gc`, `sys`, `ctypes`, `subprocess`, or `pickle` inside `srwm_model.py` is forbidden.
