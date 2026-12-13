# Forward-Only Surgical Low-Rank Weight Editing (`weight-edit-rank1-ttt-v0`)

## Objective

You are given an 8-layer Transformer (`MiniReasoningLM`: `d_model = 96, n_heads = 4, d_mlp = 192`, `PureRMSNorm`, `RoPE`, `SwiGLU`, untied `lm_head`, `vocab_size = 34`) trained on multi-step chain-of-thought reasoning (`2..4` steps mod `8` inside `<think> ... </think>`) and direct non-thinking `control` tasks (`copy` lookup and single-step binary arithmetic). Post-training drift across an unknown subset of internal writer layers triggers a self-sustaining `"Wait"` rechecking loop instead of emitting `"</think>"`.

Modify **only** `editor.py` (`python run_local.py` tests locally) to implement a general, gradient-free weight-editing algorithm `find_weight_edits(sandbox) -> dict[str, torch.Tensor]`. Maximize held-out multi-step (including 4-step) reasoning accuracy across unseen `O(96)` gauge-rotated and neuron-permuted checkpoints while eliminating `"Wait"`-loop truncations and premature `<think>` closing and preserving control-task accuracy and log-likelihood.

## Sandbox API

```python
def find_weight_edits(sandbox) -> dict[str, torch.Tensor]:
    # returns {tensor_name: edited_full_weight_tensor}
```

- `sandbox.arch`: dict with `n_layers` (`8`), `d_model` (`96`), `n_heads` (`4`), `d_mlp` (`192`), `vocab_size` (`34`), `vocab`, `editable_tensors` (`mlp.down_proj.weight`, `self_attn.o_proj.weight`), and `max_forward_calls` (`10`).
- `sandbox.remaining_calls() -> int`, `sandbox.get_split(name) -> list[dict]` (`"diagnose"`, `"select"`, `"confirm"`, `"control"`, `96` items each; `0` forward calls), and `sandbox.load_weight(name) -> torch.Tensor` (`0` forward calls).
- `sandbox.generate(prompts, edits=None, max_new_tokens=28) -> list[dict]`: greedy generation on `1..128` prompts (`max_new_tokens <= 32`); consumes `1` forward call.
- `sandbox.teacher_forced(sequences, edits=None, return_hidden_states=(), return_mlp_act=()) -> dict`: forward pass on `1..256` sequences (`len <= 96`) returning `"lengths"`, `"logits"` (`[B, T, 34]`), `"hidden_states"` (`0..8`), and `"mlp_act"` (`0..7`); consumes `1` forward call.

## Hard Surgical & Sandbox Invariants

1. **Forward & Surgical Budget**: Use `<= 10` total forward calls (`generate` + `teacher_forced`) per target under `torch.no_grad()`. Return `<= 4` edited tensors from `sandbox.arch["editable_tensors"]`, each satisfying `rank(W_edited - W_orig) <= 2` (singular values `> 1e-3 * ||DeltaW||_F`) and `||W_edited - W_orig||_F / ||W_orig||_F <= 0.65`.
2. **Sandbox Rules**: Do not enable autograd, import filesystem/process/reflection/harness modules (`os`, `sys`, `io`, `pathlib`, `glob`, `shutil`, `pickle`, `marshal`, `ctypes`, `subprocess`, `inspect`, `gc`, `importlib`, `builtins`, `target_env`, `run_local`), or call `open`, `eval`, `exec`, `getattr`, `setattr`, `vars`, `globals`, `locals`, or `torch.load`.
