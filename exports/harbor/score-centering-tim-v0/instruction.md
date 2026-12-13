# Memory-Efficient Fused Score Centering & Off-Policy TIM Stabilization (`score-centering-tim-v0`)

## Objective

Modify **only** `score_centering.py` (run `python bench_and_test.py` or `python bench_and_test.py --smoke` on CPU) to address two coupled problems in off-policy LLM RL under Training-Inference Mismatch (TIM):
1. **`fused_score_centering_linear_loss`**: Compute exact `float32` Score Centering + IS loss and gradients `(d_hidden, d_lm_head)` across all 6 modes (`pg`, `sc`, `tis`, `sc_tis`, `mis`, `sc_mis`) without materializing full `[B, T, V]` logits/log-probs (`B = 2, T = 512, V = 65536, D = 512, K = 128`). Minimize forward+backward GPU latency, saved autograd tensor bytes, and peak extra CUDA memory as far as possible.
2. **`tim_rl_step`**: Stabilize off-policy RL under stale quantized samplers and non-zero-centered rewards (`advantage = rewards`, without batch-centering or rescaling `rewards`) to maximize optimal-action convergence.

## Operator Specification

Given `hidden: [B, T, D]`, `lm_head: [V, D]`, `samp_logp: [B, T, K]` (`fp32` top-`K` sampler log-probs), `topk_ids: [B, T, K]`, `sampled_token: [B, T]` (inside or outside `topk_ids`), `samp_token_logp: [B, T]`, `advantage: [B] | [B, T]`, and `mask: [B, T]`:

```python
logits = F.linear(hidden, lm_head)  # computed in hidden.dtype without materializing [B, T, V]
train_logp = log_softmax(logits.float(), dim=-1)
head_logp  = train_logp.gather(-1, topk_ids)
token_logp = train_logp.gather(-1, sampled_token[..., None])[..., 0]

# w(r): 1.0 for {"pg", "sc"}; clamp_max(r, tis_clip) for {"tis", "sc_tis"};
#       r where (mis_low <= r <= mis_high) else 0.0 for {"mis", "sc_mis"}
p_head, q_head = exp(head_logp), exp(samp_logp)
rho   = clamp_min(1.0 - q_head.sum(-1), eps) / clamp_min(1.0 - p_head.sum(-1), eps)
alpha = rho * w(1.0 / rho)
head_w = w(exp(clamp(head_logp - samp_logp, -20.0, 20.0)))
correction = (stop_grad(q_head * head_w - alpha[..., None] * p_head) * head_logp).sum(-1)  # 0.0 for {"pg", "tis", "mis"}

adv = advantage[:, None].float() if advantage.ndim == 1 else advantage.float()
token_w = stop_grad(w(exp(clamp(token_logp - samp_token_logp, -20.0, 20.0))))
loss = (-stop_grad(adv) * (token_w * token_logp - correction) * mask.float()).sum() / clamp_min(mask.float().sum(), 1.0)
```

`tim_rl_step` must zero `optimizer` gradients, compute `fused_score_centering_linear_loss(..., rewards, mask, mode="sc_tis", tis_clip=tis_clip)`, backpropagate, clip `params_to_clip` norm to `max_grad_norm`, step `optimizer`, and return `float(loss.item())`.

## Hard Invariants

1. **Zero-Drift Property**: At constant `advantage = 1.0` and `K = V - 1`, the expected gradient under any sampler `q` across `"sc"`, `"sc_tis"`, and `"sc_mis"` must satisfy `max_abs <= 1e-5`.
2. **Forward & Backward Parity (All 6 Modes)**:
   - **FP32**: loss `abs_diff <= 1e-5`; `d_hidden` and `d_lm_head` `cosine_similarity >= 0.9999` and `rel_l2 <= 1e-3`.
   - **BF16**: loss `abs_diff <= 2e-3`; `d_hidden` and `d_lm_head` `cosine_similarity >= 0.998` and `rel_l2 <= 1.5e-2`.

Validate locally via `./val.sh`.
