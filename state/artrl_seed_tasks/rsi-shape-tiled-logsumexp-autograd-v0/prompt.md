# Block-Tiled Sliding-Causal Attention With Analytical Backward Pass

Optimize `/workspace/tiled_attn/` so forward outputs and analytical backward gradients
`(dQ, dK, dV)` match double-precision reference sliding-window causal attention without ever
materializing an `S x S` matrix and without overflowing under extreme logit scales (`+/- 80`).

## Editable Files
- `tiled_attn/mask_tiles.py`
- `tiled_attn/online_fwd.py`
- `tiled_attn/tiled_bwd.py`

## Hard Invariants
- Keep all function signatures unchanged and process key/value blocks of width `block_size`
  without allocating any buffer larger than `B * H * block_size * max(block_size, D)` elements.
- Forward output and all three gradients `(dQ, dK, dV)` must satisfy `NRMSE <= 2e-3`, remain
  strictly finite even when an entire key block is masked out, and handle extreme logit scales.
- Validate with `./val.sh` before submitting.
