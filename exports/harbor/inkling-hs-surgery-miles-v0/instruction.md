# Surgical Compression and RL Rollout Adapter Alignment (`inkling-hs-surgery-miles-v0`)

## Objective

Compress a pretrained multi-pass looped Mixture-of-Experts teacher (`Inkling2Teacher`) into a compact Hybrid-Stream student (`CompactInklingHS` with a four-lane residual highway `H`, dual `float32` gated-delta loop memory `S`, and `1x` Settled-KV / `ShortConv` caches), run post-surgery healing distillation, and align the exported checkpoint and packed RL rollout adapter.

Maximize held-out student capability and teacher fidelity across compression schedules, loop depths, and sequence lengths while minimizing tokenizer round-trip drift, `hf <-> miles` checkpoint round-trip discrepancy, and packed-vs-unpacked RL log-probability and backward gradient error.

## Editable Files & Local Validation

Edit **only** `inkling_hs/surgery.py`, `inkling_hs/teacher.py`, and `inkling_hs/miles_adapter.py`. Read-only files (`inkling_hs/config.py`, `inkling_hs/model_stub.py`, `inkling_hs/baselines.py`, `scripts/run_pipeline_check.py`) provide `CompactInklingHS`, `SimpleBPETokenizer`, and competing reference compression baselines. Validate locally via:

```bash
./val.sh
```

## Module Interfaces & Hard Budgets

1. **Parameter & Vocabulary Separation**: The student must be a standard `CompactInklingHS(cfg)` (`ffn_mode in {"moe", "dense"}`) initialized solely from `Inkling2Teacher` with zero teacher access during evaluation. Active sliced tokens occupy `0 .. cfg.unpadded_vocab_size - 1`, while padded rows `>= unpadded_vocab_size` must remain zeroed, carry zero probability mass, and accumulate zero gradients. Keep norms, L2 clip scales, `coda_read_weights`, router biases, `route_scale_buf`, `HC4Mixer`, and `BottleneckedGatedDelta` in `float32`, calling `student.project_row_norms()` after optimizer updates.
2. **`inkling_hs/surgery.py`**:
   - `build_ancestor_closed_bpe_vocab(tokenizer_dir, token_counts, target_vocab_size, *, padded_vocab_size=None, out_tokenizer_dir=None) -> tuple[Tensor, Tensor]` returning `(new_to_old [padded_vocab_size], old_to_new [full_vocab_size])` with `-1` on padded/pruned IDs and lossless BPE tokenization across base bytes, special tokens, and kept vocabulary.
   - `profile_teacher_layers_and_experts(teacher, calib_sequences, max_calib_samples_per_layer=4096) -> dict`, `select_surgical_layers(arch, profile, n_prelude, n_core, n_coda)`, `build_surgical_student_from_teacher(teacher, cfg, new_to_old, profile, device="cpu", dtype=torch.bfloat16) -> CompactInklingHS`, and `export_hf_checkpoint(student, new_to_old, save_dir, sliced_tokenizer_dir=None) -> None`.
3. **`inkling_hs/teacher.py`**:
   - `Inkling2Teacher.forward_stages(tokens, positions, num_passes=None, *, doc_ids=None) -> dict[str, Tensor]` (`prelude_unit`, `core_unit`, `final_hidden`), `tiled_topk_sliced_logprobs(final_hidden, new_to_old, top_k=32, tile_tokens=2048) -> tuple[Tensor, Tensor, Tensor]` (`top_idx`, `top_logp`, `tail_prob`), and `compute_healing_distillation_loss(...) -> dict[str, Tensor]` (`total_loss`).
4. **`inkling_hs/miles_adapter.py`**:
   - `CompactInklingHSStateDictAdapter.to_hf(miles_state_dict, cfg)` / `from_hf(hf_state_dict, cfg)` (`model.llm.*` unpadded HF schema <-> padded `CompactInklingHS`), `load_compact_inkling_checkpoint(checkpoint_dir, *, device="cpu", dtype=torch.bfloat16, num_passes=None, use_settled_replay=False)`, and `compute_packed_token_logprobs(model, tokens, cu_seqlens=None, positions=None, *, response_mask=None, num_passes=None, use_settled_replay=True, tile_tokens=1024) -> tuple[Tensor, Tensor]`.
