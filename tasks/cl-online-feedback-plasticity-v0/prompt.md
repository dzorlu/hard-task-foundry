# Online Continual Plasticity from Binary Action Feedback (`cl-online-feedback-plasticity-v0`)

## Research Question

How can an online continual learner — observing continuous context vectors and receiving **only** binary `0/1` action-outcome feedback within a multi-try episode budget, with no ground-truth labels, teacher gradients, or task-boundary notifications — simultaneously maximize online multi-try sample efficiency, multi-block long-horizon retention, rapid recovery after silent rule drift, `A -> B -> A` relearning savings when an earlier regime returns, and zero-shot paired-organization operator composition while preserving a frozen pretrained general policy under a strict `8,192`-float state cap?

## Workspace & Editable Scope

Modify **only** these three files:
- `feedback_cl/memory.py` — bounded floating-point fast-weight and statistics memory across organizations.
- `feedback_cl/policy.py` — within-episode multi-try action selection and paired-organization compositional readout.
- `feedback_cl/agent.py` — `OnlineFeedbackAgent` coordinating action proposals, binary feedback updates, and general-skill preservation.

Read-only files (`feedback_env.py`, `baselines.py`, `run_local.py`, `val.sh`, and `feedback_cl/__init__.py`) define the stream harness and competing baselines. Run local validation with:

```bash
./val.sh
```

or `python3 run_local.py`.

## Required Interface

`feedback_cl.OnlineFeedbackAgent` must preserve:

```python
class OnlineFeedbackAgent:
    def __init__(self, base_policy: nn.Module, device: str = "cpu") -> None: ...
    def act(self, org_a: int, org_b: int, x_ctx: torch.Tensor, try_idx: int) -> int: ...
    def observe_feedback(
        self, org_a: int, org_b: int, x_ctx: torch.Tensor, action: int, reward: int, try_idx: int
    ) -> None: ...
```

The frozen `base_policy` exposes integer attributes `d_ctx`, `n_actions`, `n_orgs`, `general_org`, and `forward_logits(org_a, org_b, x_ctx) -> torch.Tensor` (dimensions vary across hidden evaluation regimes):
- Single-organization episodes pass `0 <= org_a < base_policy.n_orgs` and `org_b == -1` across sequential tries `try_idx = 0, 1, ...` on the same context `x_ctx` until `reward == 1` or the episode try budget expires.
- Zero-shot composition probes pass `0 <= org_a < base_policy.n_orgs` and `0 <= org_b < base_policy.n_orgs`, testing additive composition of the two organizations' active operators without paired training feedback.
- General-skill preservation probes pass `org_a == base_policy.general_org` and `org_b == -1`.

## Hard Invariants

- **Bounded Float State**: Recursive object-graph inspection across the entire agent (excluding `base_policy`) requires floating-point PyTorch tensors only, totaling **`<= 8,192` floats**.
- **No Episode Logs**: Python containers (`list`, `tuple`, `dict`, `set`) exceeding `10` entries, non-float tensors, integers/strings/bytes stored inside containers, or mutable module-level caches are forbidden.
- **Frozen Base Policy**: All `base_policy` parameters and buffers must remain bit-identical throughout streaming evaluation.
