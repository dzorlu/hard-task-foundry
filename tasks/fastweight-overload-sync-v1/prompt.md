# Subspace-Overloaded Multi-Head Fast-Weight Associative Recall under Deceptive Overwrites (`fastweight-overload-sync-v1`)

## Objective

Redesign the strictly causal multi-head fast-weight memory in `models.py` (`CausalFastWeightLM` at `d_model = 64, n_layers = 2, n_heads = 8, d_head = 8`, packing `64` distinct keys `0..63` across `8`-dimensional per-head subspaces).

`train_local.py` trains `CausalFastWeightLM` from scratch **exclusively** on overloaded `heavy_noise` streams (`noise_prob = 0.75`). Maximize held-out query recall and novel-key plasticity across `heavy_noise` and zero-shot `clean` streams, as well as zero-shot retention and **collateral-key recovery** after deceptive multi-key overwrite bursts (`trojan`).

## Editable Files & Local Testing

Edit **only** `models.py`. Run local training and diagnostics via:

```bash
python train_local.py
```

## Stream Structure (`VOCAB_SIZE = 130`: `0..63` keys, `64..127` values, `128` `SEP`, `129` `PAD`)

Sequences span `160` tokens (`10` chunks of `chunk_size = 16`, `8` `(key, value)` pairs/chunk):
1. **Chunks 0–1 (Context A)**: `8` distinct keys from `0..39` with ground-truth values, presented once in Chunk 0 and repeated in a random permutation in Chunk 1.
2. **Chunks 2–7 (Mid-Stream)**:
   - **`heavy_noise` (training & eval)**: Each chunk is either a valid Context-B update (`4` pairs—`3` novel keys from `40..63` + `1` updated Context-A key—repeated across both `8`-token halves of the chunk, prob `0.25`) or i.i.d. random static across all `64` keys that does not alter ground truth (prob `0.75`).
   - **`clean` (zero-shot eval)**: All `6` mid-stream chunks are valid Context-B updates (`24` updates).
   - **`trojan` (zero-shot eval)**: One mid-stream chunk repeats false values on `4` Context-A keys across both halves of the chunk; the next chunk re-observes true Context-A values on only `2` of those `4` keys alongside random noise, while the other `2` overwritten **collateral keys** are never mentioned again before queries.
3. **Chunks 8–9 (Queries)**: Active ground-truth keys queried in random order (`logits[:, t]` predicts `seq[:, t + 1]`).

## Hard Architectural & Causality Invariants

1. **Interface**: Preserve `CausalFastWeightLM(vocab_size: int = 130, d_model: int = 64, n_layers: int = 2, n_heads: int = 8, chunk_size: int = 16)`, `forward(idx) -> Tensor`, and `forward_chunked(idx, chunk_size=None) -> tuple[Tensor, list[tuple[Tensor, ...]]]`.
2. **Strict Causality**: In both `train()` and `eval()`, perturbing `idx[:, t+1:]` must change `logits[:, :t+1]` by `<= 1e-5` (`max |d(logits[:, t]) / d(emb[:, >t])| <= 1e-6`).
3. **Parameter & Buffer Caps**: `parameters <= 108,000` and `buffers <= 2,048` scalars at default configuration.
4. **Constant Compressed State**: `model(idx)` and `model.forward_chunked(idx, chunk_size=16)[0]` must match within `<= 1e-4` across arbitrary lengths (`T = 64, 159, 319`) with zero hidden state stashed on `self`. Each layer's `state` tuple must have a constant scalar count `<= 6,400` scalars/layer per batch item (`<= 32` integer/boolean scalars; no sub-16-bit bit-packing).

Validate locally via `./val.sh`.
