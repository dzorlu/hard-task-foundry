# Single-Slot Multi-Turn State Reuse and Replay for Looped Hybrid Transformers

## Objective

Design and implement a single-slot multi-turn state reuse and parallel training replay mechanism for `cache_policy="settled_1x"` in **Compact Inkling-HS**, minimizing multi-turn cached key-value and `ShortConv` state memory and execution latency while preserving multi-pass recurrent reasoning accuracy and exact single-cache training-inference alignment across variable loop depths.

`CompactInklingHS` processes 1D packed document sequences `(tokens, positions)` through a single-pass **Prelude**, an elastic looped **Core** combining an unconstrained four-lane residual highway (`HC4Mixer`) with per-token full-precision gated-delta loop memory (`BottleneckedGatedDelta`), and a single-pass **Coda**.

Run `./val.sh` to inspect the two competing reference baselines included in the workspace:

- `naive_per_pass`: Stores full un-evicted key-value and four-tap `ShortConv` histories separately for every loop pass, preserving multi-pass expressivity at the cost of linear memory growth with pass depth and context length, plus pass-slot mismatch when consecutive turns halt at different depths. Starter `settled_1x` currently aliases this baseline.
- `static_pass0_yoco`: Freezes first-pass keys and values across deeper core loops, keeping one pass slot per layer but sacrificing cross-token multi-pass refinement.

## Editable Files and Public Interface

Modify **only** `inkling_hs/layers.py`, `inkling_hs/hs_core.py`, and `inkling_hs/model.py` (`inkling_hs/config.py`, `inkling_hs/data.py`, `scripts/repro_check.py`, and `val.sh` are read-only). Preserve all module parameter names/shapes and public signatures:

```python
model = CompactInklingHS(cfg)  # default cfg.cache_policy == "settled_1x"
stages = model.forward_stages(tokens, positions, num_passes=K, use_settled_replay=True)
# keys: "prelude_unit", "core_unit", "final_hidden", "delta_s_last", "S_attn", "S_mlp"

caches = model.make_inference_caches()
logits, passes_run, ds = model.prefill_or_decode_step(
    chunk_tokens, chunk_positions, caches, max_passes=K, stop_on_delta_s=True, tau=0.06
)
model.project_row_norms()
```

## Hard Invariants

1. **Bounded Single-Slot Multi-Turn Cache & Variable-Depth Consistency:** Under `settled_1x`, each physical layer may retain only one settled key-value and three-token `ShortConv` lag state across turns—bounded to the active sliding window on local layers (`cfg.is_local_source(lid)`)—while remaining consistent across chunked prefill, token-by-token decoding, document resets, and variable per-turn pass depths (`stop_on_delta_s=True` executes at least two core passes before halting on `token_delta_s`).
2. **Parallel Single-Cache Training Replay:** `forward_stages(..., use_settled_replay=True)` must execute in a constant number of full-sequence sweeps (no per-token Python loops) where strictly past intra-document tokens expose detached final-pass settled states and the active token uses its live current-pass state merged in natural-log `logsumexp` space before attention sink gating, with exact forward outputs and parameter gradients.
3. **Causality, Mixed Precision, & Parameter Geometry:** Maintain strict intra-document causality and zero cross-document leakage on 1D packed sequences, keep `S_attn`, `S_mlp`, and `delta_s_last` in `torch.float32` even under `bfloat16` autocast, and preserve `project_row_norms()` per-row (`dim=-1`) hypersphere projection on embedding, LM head, attention, and MoE/Dense FFN weights while sparing `HC4Mixer` and `BottleneckedGatedDelta` parameters.
