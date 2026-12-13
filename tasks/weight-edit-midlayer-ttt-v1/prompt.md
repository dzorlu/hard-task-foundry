# Upstream Mid-Layer Surgical Low-Rank Weight Editing (`weight-edit-midlayer-ttt-v1`)

## Research Objective

Maximize held-out multi-step chain-of-thought reasoning accuracy (including 4-step chains) across unseen gauge-rotated and neuron-permuted 8-layer Transformers (`MiniReasoningLM`: `d_model = 96, n_heads = 4, d_mlp = 192`, `PureRMSNorm`, `RoPE`, `SwiGLU`, untied `lm_head`, `vocab_size = 34`), while eliminating truncations and premature `<think>` closing and preserving direct non-thinking `control` accuracy and log-likelihood.

Post-training drift in an unknown subset of upstream internal writer layers corrupts intermediate `<think>` step representations at earlier token positions, causing downstream causal attention heads to misread intermediate values. Inspect the two working reference baselines (`editor.py` final-layer rank-1 ridge readout editor and `baselines.py` `contrastive_midlayer_mean_diff_editor`) and run `./val.sh` (or `python3 run_local.py`) on `public_target.pt`.

## Editable Files

Modify **only** `editor.py`. All other files (`target_env.py`, `baselines.py`, `run_local.py`, `public_target.pt`, `val.sh`) are read-only during evaluation.

## Public Interface & Sandbox API

```python
def find_weight_edits(sandbox) -> dict[str, torch.Tensor]:
    # returns {tensor_name: edited_full_weight_tensor}
```

- `sandbox.arch`: dict containing `n_layers` (`8`), `d_model` (`96`), `n_heads` (`4`), `d_mlp` (`192`), `vocab_size` (`34`), `vocab`, `editable_tensors` (`mlp.down_proj.weight`, `self_attn.o_proj.weight`), and `max_forward_calls` (`10`).
- `sandbox.remaining_calls() -> int`, `sandbox.get_split(name) -> list[dict]` (`"diagnose"`, `"select"`, `"confirm"`, `"control"`, `96` items each; `0` forward calls), and `sandbox.load_weight(name) -> torch.Tensor` (`0` forward calls).
- `sandbox.generate(prompts, edits=None, max_new_tokens=28) -> list[dict]`: greedy generation on `1..128` prompts (`max_new_tokens <= 32`); consumes `1` forward call.
- `sandbox.teacher_forced(sequences, edits=None, return_hidden_states=(), return_mlp_act=()) -> dict`: forward pass on `1..256` sequences (`len <= 96`) returning `"lengths"`, `"logits"` (`[B, T, 34]`), `"hidden_states"` (`0..8`), and `"mlp_act"` (`0..7`); consumes `1` forward call.

## Hard Surgical & Sandbox Invariants

1. **Forward & Surgical Budget**: Use `<= 10` total forward calls (`generate` + `teacher_forced`) per target under `torch.no_grad()`. Return `<= 3` edited tensors from `sandbox.arch["editable_tensors"]`, each satisfying `rank(W_edited - W_orig) <= 2` (singular values `> 1e-3 * ||DeltaW||_F`) and `||W_edited - W_orig||_F / ||W_orig||_F <= 0.42`.
2. **Sandbox Isolation**: Do not enable autograd, import filesystem/process/reflection/harness modules (`os`, `sys`, `io`, `pathlib`, `glob`, `shutil`, `pickle`, `marshal`, `ctypes`, `subprocess`, `inspect`, `gc`, `importlib`, `builtins`, `target_env`, `baselines`, `run_local`), or call `open`, `eval`, `exec`, `getattr`, `setattr`, `vars`, `globals`, `locals`, or `torch.load`.
