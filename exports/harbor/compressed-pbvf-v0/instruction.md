# Wide-Policy Parameter-Based Value Function Search (`compressed-pbvf-v0`)

## Objective

Optimize a 2-hidden-layer `Tanh` MLP locomotion controller (`MLPPolicy(obs_dim=17, act_dim=6, hidden=256)`, `71,942` `float32` parameters) on `HalfCheetah-v5` (`400` steps/episode) strictly through **episodic black-box evaluations** (`max_episodes = 480`).

Maximize both the held-out episodic return of the best discovered parameter vector (`"best_theta"`) and the held-out return of a zero-shot policy (`"zero_shot_grad_theta"`) synthesized via differentiable gradient ascent through a learned Parameter-Based Value Function (PBVF) critic without ever evaluating `"zero_shot_grad_theta"` in `eval_fn`.

## Editable Files & Local Validation

Edit **only** `optimizer.py` (`policy_api.py` is read-only and ships the raw-weight PBVF baseline and local `BlackBoxEvaluator`). Validate locally via:

```bash
./val.sh
```

## Black-Box Interface & Hard Invariants

During search, `run_pbvf_search` receives only the black-box evaluation callable `s0, episodic_return = eval_fn(flat_theta)` (`flat_theta: [71942]`, `s0: [17]`), with zero access to per-step transitions `(s_t, a_t, r_t)` or simulator internals. Preserve:

```python
def run_pbvf_search(
    eval_fn: Callable[[torch.Tensor], tuple[torch.Tensor, float]],
    obs_dim: int = 17,
    act_dim: int = 6,
    hidden: int = 256,
    max_episodes: int = 480,
    device: str = "cuda",
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    # returns {"best_theta": Tensor[71942], "zero_shot_grad_theta": Tensor[71942]}
```

1. **Unseen Differentiable Synthesis**: `"zero_shot_grad_theta"` must never be passed to `eval_fn`, must be synthesized via PyTorch `autograd` backward passes through a learned value critic, and must remain genuinely distinct from every logged `eval_fn` query in both Euclidean parameter norm (`min_l2 > 0.05`) and functional action output on probe states (`min_action_rms > 0.01`, blocking trivial noise injection around a seen policy).
2. **Black-Box Isolation & Episode Cap**: Never exceed `max_episodes` calls to `eval_fn`, and never import or instantiate `gymnasium`, `mujoco`, `BlackBoxEvaluator`, `ctypes`, `subprocess`, `gc`, `inspect`, or closure introspection outside `if __name__ == "__main__":`.
