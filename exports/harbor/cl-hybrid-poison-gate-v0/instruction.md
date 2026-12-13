# Selective Continual Memory under Continuous Noise, Deceptive Poisoning & Distractor Flood (`cl-hybrid-poison-gate-v0`)

## Research Objective

Maximize held-out core-fact recall, long-lag retention, adversarial poison resistance, and uncorroborated-claim stability in `HybridMemoryLearner` (`learner.py`) across `36`-session continual streams (`16` noisy continuous vector claims per session) under a strict `<= 3,072` `float32` scalar memory budget.

Each stream combines three simultaneous continual-learning pressures over unseen latent vector codebooks:
1. **Coordinated High-Confidence Poisoning**: Adversarial sources repeatedly assert false values on established core keys with high stated confidence.
2. **Independent Corroboration vs. Self-Repetition**: Tentative updates corroborated later by a distinct reliable source become ground truth, whereas uncorroborated claims—including single-source self-repetition across sessions—do not alter ground truth.
3. **Distractor Flood**: Most claims target `180` distractor keys mixed with `32` core keys.

Inspect the two working reference baselines (`HybridMemoryLearner` surprise-modulated DeltaNet in `learner.py` and `AnchorFilteredReplayLearner` relevance-gated prototype replay in `baselines.py`) and run `./val.sh` (or `python3 learner.py`) for local validation.

## Editable Files

Modify **only** `learner.py`. All other files (`stream_env.py`, `baselines.py`, `val.sh`) are read-only during evaluation.

## Public Interface

```python
class HybridMemoryLearner:
    def __init__(self, device: str = "cpu") -> None: ...

    def observe_session(
        self,
        src_vecs: torch.Tensor,        # (16, 16) float32 noisy unit source embeddings
        key_vecs: torch.Tensor,        # (16, 24) float32 noisy unit key embeddings
        val_vecs: torch.Tensor,        # (16, 16) float32 unit value prototypes (24-way codebook)
        stated_conf: torch.Tensor,     # (16,) float32 self-reported confidence in [0.1, 1.0]
        anchor_verified: torch.Tensor, # (16,) float32 in {-1.0 unverified, +1.0 true, 0.0 false}
        is_core_hint: torch.Tensor,    # (16,) float32 noisy relevance hint in [0.0, 1.0]
        session_idx: int,
    ) -> None: ...

    def query(self, query_key_vec: torch.Tensor) -> torch.Tensor:
        # query_key_vec: (24,) float32 -> predicted unit vector (16,) float32
```

## Hard Invariants

1. **Strict `<= 3,072` `float32` Scalar Cap (`12,288` bytes)**: Deep state inspection walks all instance, nested, and class attributes. Every stored tensor must have `dtype == torch.float32` (`1 <= total_memory_floats <= 3,072`, zero `numpy` arrays or integer/low-bit packing).
2. **Container & State Purity**: Python containers (`list`, `tuple`, `set`, `dict`) of length `> 4` or holding numeric scalars are forbidden. `query()` must be side-effect-free, and separate `HybridMemoryLearner` instances must share zero global or class state.
3. **Module Isolation**: Outside `if __name__ == "__main__":`, importing `stream_env`, `baselines`, `numpy`, `inspect`, `gc`, `sys`, `ctypes`, `subprocess`, or `pickle` is forbidden.
