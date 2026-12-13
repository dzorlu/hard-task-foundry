# 4-Block Symbolic World Consolidation, 2-Hop Chaining, TTL Expiry & `A -> B -> A` Rule Drift (`cl-symbolic-world-drift-v0`)

## Objective

Design a causal fast-weight sequence architecture (`WorldDriftModel` in `world_model.py`) that processes a **4-block continual symbolic world stream** (`N_BLOCKS = 4`, `BLOCK_LEN = 20` events per block, carried across blocks **solely** through a bounded `float32` recurrent `state` tuple).

Maximize held-out accuracy across cross-block 2-hop composition, silent fact overwrites, calibrated `<unk>` TTL expiry and untaught abstention, silent rule-drift adaptation, and single-cue `A -> B -> A` zero-feedback rule transfer while preserving state specificity and all structural invariants below.

## Editable Files & Local Validation

Edit **only** `world_model.py` (`world_stream.py` is read-only and ships the working single-matrix fast-weight baseline and training loop). Validate locally via:

```bash
./val.sh
```

## Stream Structure (`vocab_size = 64`, `25`-way target: `24` entities + `<unk>`)

Each event `t` has shape `(B, 6)` of `int64` token IDs `[op, arg1, arg2, arg3, aux_time, prev_fb]`:
- **Block 0 (`DAY0`)**: Relational fact writes `[OP_FACT, subj, rel, obj, until_tok, <unk>]` with short (`UNTIL1`, valid through `DAY1`) or persistent (`UNTIL3`, valid through `DAY3`) TTL, interleaved with delayed-feedback organizational rule jobs `[OP_RULE, org, x_key, PAD, DAY0, prev_fb]` (`4` keys/org; `ORG0` on Rule A, `ORG1` on Rule C; true label arrives in `prev_fb` at `t + 1`).
- **Block 1 (`DAY1`)**: Second-hop relational facts completing `e1 -> e2 -> e3` bridges, silent fact overwrites replacing Block-0 values, pre-expiry `OP_Q1` probes, and unannounced `ORG0` rule drift (`A -> B`) while `ORG1` stays on Rule C.
- **Block 2 (`DAY2`)**: `ORG0` silently returns to Block-0 Rule A, emitting delayed feedback on **only 1 cue key** while querying the remaining `3` keys with zero feedback (`aba_transfer`).
- **Block 3 (`DAY3`)**: Zero-feedback consolidated probe (`prev_fb == <unk>`) evaluating 2-hop composition (`OP_Q2`), silent fact overwrites, calibrated `<unk>` expiry/untaught abstention, and `A -> B -> A` rule retention.

## Required Interface & Hard Invariants

Preserve `WorldDriftModel(nn.Module)` with zero-arg constructor `WorldDriftModel()` and:

```python
def forward_block(
    self,
    block_inputs: torch.Tensor,                    # (B, T, 6) int64 tokens
    state: tuple[torch.Tensor, ...] | None = None, # carried float32 state or None
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    # returns (logits [B, T, 25], new_state tuple[Tensor, ...])
```

- **Permutation Invariance**: Evaluation applies a random vocabulary permutation over `0..63` and class permutation over `0..24` (`0..24` permutes identically across input entity/unk tokens and output classes) before training from scratch via `world_stream.train_world_model`. Do not hardcode integer token IDs.
- **Strict Causality**: Perturbing `block_inputs[:, t+1:]` must change `logits[:, :t+1]` by `<= 1e-5` in both `train()` and `eval()` modes.
- **Parameter & State Caps**: `<= 200,000` model parameters; `state` must be a non-empty tuple of `float32` tensors with constant scalar count across block calls and sequence lengths (`<= 6,144` floats per batch item) and zero hidden state cached on `self` or leaked across batch items.
