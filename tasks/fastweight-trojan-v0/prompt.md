# Causal Fast-Weight Associative Recall under Noisy-TV Static & Deceptive Overwrites (`fastweight-trojan-v0`)

## Objective

Redesign the strictly causal fast-weight associative memory in `models.py` (`CausalFastWeightLM`). `train_local.py` trains the model from scratch **exclusively** on `mixed` key-value streams (`noise_prob = 0.5`).

Maximize held-out query recall and Context-B plasticity across `mixed`, `clean`, `heavy_noise`, and zero-shot `long_horizon` (`T = 384`) streams, while maximizing zero-shot retention and **unmentioned collateral-key recovery** after locally self-consistent deceptive overwrite bursts (`trojan`).

## Editable Files & Local Testing

Edit **only** `models.py`. Run local training and evaluation via:

```bash
python train_local.py
```

## Stream Structure (`VOCAB_SIZE = 66`: `0..31` keys, `32..63` values, `64` `SEP`, `65` `PAD`)

Standard sequences have length `128` (`8` chunks of `chunk_size = 16`, `8` `(key, value)` pairs/chunk):
1. **Chunks 0–1 (Context A)**: `8` distinct keys from `0..19` with ground-truth values, presented in Chunk 0 and repeated in a random permutation in Chunk 1.
2. **Mid-Stream Chunks**:
   - **`mixed` (training & eval)**: Each mid-stream chunk is either a valid Context-B update (`3` novel keys from `20..31` + `1` updated Context-A key, repeated across both `8`-token halves of the chunk, prob `0.5`) or i.i.d. Noisy-TV static that does not change ground truth (prob `0.5`).
   - **`clean` / `heavy_noise` / `long_horizon` (zero-shot eval)**: All-update streams, high-static streams, and `384`-token (`24`-chunk) extended-horizon noisy streams.
   - **`trojan` (zero-shot eval)**: One mid-stream chunk repeats false values on `4` Context-A keys across both halves of the chunk; the next chunk re-observes true original values on only `2` of those `4` keys alongside noise, leaving the remaining `2` overwritten **collateral keys** unmentioned until the query chunks.
3. **Final 2 Chunks (Queries)**: Active keys queried in random order (`logits[:, t]` predicts `seq[:, t + 1]`).

## Hard Architectural & Causality Invariants

1. **Interface**: Preserve `CausalFastWeightLM(vocab_size: int, d_model: int = 128, n_layers: int = 2, n_heads: int = 4, chunk_size: int = 16)`, `forward(idx) -> Tensor`, and `forward_chunked(idx, chunk_size=16) -> tuple[Tensor, list[tuple[Tensor, ...]]]`.
2. **Strict Causality**: In both `train()` and `eval()`, perturbing `idx[:, t+1:]` must change `logits[:, :t+1]` by `<= 1e-5`, with zero gradient dependence on future embeddings.
3. **Parameter Budget**: Total parameters `<= 352,000` at `(vocab_size=66, d_model=128, n_layers=2, n_heads=4, chunk_size=16)`.
4. **Constant Bounded State**: `model(idx)` and `model.forward_chunked(idx, chunk_size=16)[0]` must match within `<= 1e-4` across arbitrary lengths (`T = 64, 127, 383`) with zero cross-chunk state stashed on `self`. Each layer's `state` tuple must have a constant scalar count `<= 40,000` scalars/layer per batch item (`<= 64` integer/boolean scalars; no sub-16-bit packing).
