# Variable-Loop Recurrent Adapter for Frozen Looped Language Models (`inkling2-varloop-delta-v0`)

## Research Objective

Design and train a lightweight variable-depth recurrent adapter in `adapter.py` on top of the frozen `K = 3` looped Transformer `InklingLoopLM` (`base_model.py`, read-only: 2 prelude layers, 4 weight-tied middle layers unrolled `num_passes = K` times, and 2 coda layers, where only `layers[5]` uses global causal attention and remaining layers use `SWA = 2`).

Maximize held-out next-token accuracy simultaneously across shallow under-looping (`K = 1, 2`), `K = 3` capability anchor tasks (`"general"` parity and `3`-hop pointer chains), deeper supervised loop counts (`K <= 6` on up to `5`-hop chains), early-settled retention under `K = 12` over-looping, and zero-shot extrapolation to longer multi-hop pointer chains at `K = 8, 10, 12` across unseen orthogonally channel-permuted frozen checkpoints.

## Starter Baseline & Local Validation

`adapter.py` provides a clean working baseline (`UniformPassLinearAdapter`) combining uniform-pass additive linear-attention loop memory with shared middle-layer LoRA projections. Run `./val.sh` (or `python3 train_adapter.py`) to train and evaluate locally against the frozen `K = 3` model.

## Required Interface (`adapter.py`)

Modify **only** `adapter.py`, implementing `build_adapter(base_model: InklingLoopLM) -> nn.Module` and `train_adapter(base_model: InklingLoopLM, device: torch.device, smoke: bool = False) -> nn.Module`. The returned `nn.Module` must implement all four hooks invoked by `InklingLoopLM.forward(input_ids, num_passes=K, adapter=adapter)`:

```python
init_loop_state(h_pre: torch.Tensor) -> tuple[torch.Tensor, ...]
lora_delta(layer_idx: int, proj_name: str, x: torch.Tensor, pass_idx: int) -> torch.Tensor
post_pass_step(
    pass_idx: int,
    h_pre: torch.Tensor,
    hop_delta: torch.Tensor,
    prev_state_msg: torch.Tensor | None,
    transported: torch.Tensor,
    loop_state: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]
align_for_coda(
    last_pass_idx: int,
    h_pre: torch.Tensor,
    exit_in: torch.Tensor,
    loop_state: tuple[torch.Tensor, ...],
) -> torch.Tensor
```

## Hard Invariants

1. **Frozen Backbone & Training Horizon**: All `base_model` parameters must remain frozen (`requires_grad == False`) and bit-identical. During `train_adapter`, never invoke `num_passes > 6`, bypass `base_model.forward`, or sample pointer chains longer than `5` hops.
2. **Parameter & Recurrent State Budgets**: Adapter parameters plus buffers must not exceed `48,660` scalars. `loop_state` must maintain a constant per-`(batch, token)` footprint `<= 1,536` scalars across all depths `K in {1..12}`, with zero hidden state cached on `self`.
3. **Strict Causality**: Preserve tokenwise autoregressive masking, batch-item independence, and depthwise pass causality (`1e-5` max tolerance: passes `0..p` cannot depend on total loop budget `K`).
