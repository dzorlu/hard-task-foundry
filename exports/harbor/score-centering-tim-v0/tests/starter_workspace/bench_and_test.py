"""Local diagnostics for score-centering-tim-v0 (memory, timing, and 150-step TIM RL)."""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from score_centering import fused_score_centering_linear_loss, tim_rl_step


def run_tim_rl_eval(seed: int = 7) -> float:
    torch.manual_seed(seed)
    n_ctx, T, V, D, K = 4, 4, 256, 64, 32
    perm = torch.stack([torch.randperm(V) for _ in range(n_ctx * T)]).view(n_ctx, T, V)
    targets = perm[:, :, 0]
    cands = perm[:, :, :4]

    ctx_pos_emb = nn.Embedding(n_ctx * T, D)
    nn.init.orthogonal_(ctx_pos_emb.weight)
    lm_head = nn.Parameter(torch.randn(V, D) * 0.05)
    params = [ctx_pos_emb.weight, lm_head]

    opt_pre = torch.optim.Adam(params, lr=2e-2)
    cp_ids = torch.arange(n_ctx * T)
    for _ in range(40):
        h = ctx_pos_emb(cp_ids).unsqueeze(1).expand(-1, 4, -1).reshape(-1, D)
        loss_sft = F.cross_entropy(F.linear(h, lm_head), cands.reshape(-1))
        opt_pre.zero_grad()
        loss_sft.backward()
        opt_pre.step()

    q_logit_err = torch.zeros(n_ctx, T, V)
    for c in range(n_ctx):
        for t in range(T):
            q_logit_err[c, t, cands[c, t, 0]] = -0.6
            q_logit_err[c, t, cands[c, t, 1]] = +1.3
            q_logit_err[c, t, cands[c, t, 2]] = +1.3

    opt = torch.optim.SGD(params, lr=4.0)
    stale_head = lm_head.detach().clone()
    mask = torch.ones(128, T, dtype=torch.bool)

    for step in range(150):
        if step % 20 == 0:
            wf = lm_head.detach().reshape(-1, 16)
            am = wf.abs().amax(-1, keepdim=True).clamp_min(1e-5)
            stale_head = ((torch.round((wf / am) * 2.0) / 2.0) * am).reshape(lm_head.shape)

        c_idx = torch.arange(n_ctx).repeat(128 // n_ctx)
        cp_batch = c_idx[:, None] * T + torch.arange(T)[None, :]
        with torch.no_grad():
            h_s = ctx_pos_emb(cp_batch)
            q_logits = (F.linear(h_s, stale_head) + q_logit_err[c_idx]).clamp(-30.0, 30.0)
            q_logp = F.log_softmax(q_logits, dim=-1)
            acts = torch.multinomial(q_logp.reshape(-1, V).exp(), 1).view(128, T)
            samp_tok_lp = q_logp.gather(-1, acts[..., None]).squeeze(-1)
            topk_lp, topk_id = torch.topk(q_logp, K, dim=-1)
            rewards = torch.where(acts == targets[c_idx], 2.0, 1.0)

        h_tr = ctx_pos_emb(cp_batch)
        tim_rl_step(h_tr, lm_head, topk_lp, topk_id, acts, samp_tok_lp, rewards, mask, opt, params)

    with torch.no_grad():
        h_eval = ctx_pos_emb(cp_ids).view(n_ctx, T, D)
        lp = F.log_softmax(F.linear(h_eval, lm_head), dim=-1)
        return float(lp.gather(-1, targets[..., None])[..., 0].exp().mean().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device('cuda' if has_cuda else 'cpu')
    dtype = torch.bfloat16

    B = 2
    T = 64 if args.smoke else 512
    V = 16384 if args.smoke else 65536
    D = 256 if args.smoke else 512
    K = 64 if args.smoke else 128

    g = torch.Generator().manual_seed(42)
    hidden = torch.randn(B, T, D, generator=g, dtype=dtype).to(device).requires_grad_(True)
    lm_head = (torch.randn(V, D, generator=g, dtype=dtype) * 0.04).to(device).requires_grad_(True)
    raw_q = torch.randn(B, T, K + 8, generator=g).log_softmax(dim=-1)
    samp_logp = raw_q[:, :, :K].to(device)
    topk_ids = torch.stack([torch.randperm(V, generator=g)[:K] for _ in range(B * T)]).view(B, T, K).to(device)
    sampled_token = topk_ids[:, :, 0].clone()
    samp_token_logp = samp_logp[:, :, 0].clone()
    advantage = torch.tensor([1.0, -0.5], device=device)
    mask = torch.ones(B, T, dtype=torch.bool, device=device)

    seen: set[int] = set()
    saved_bytes = 0
    ignore = {hidden.untyped_storage().data_ptr(), lm_head.untyped_storage().data_ptr(), topk_ids.untyped_storage().data_ptr(), sampled_token.untyped_storage().data_ptr()}

    def pack_hook(t: torch.Tensor):
        nonlocal saved_bytes
        p = t.untyped_storage().data_ptr()
        if p not in ignore and p not in seen:
            seen.add(p)
            saved_bytes += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
        loss = fused_score_centering_linear_loss(
            hidden, lm_head, samp_logp, topk_ids, sampled_token, samp_token_logp, advantage, mask, mode='sc_tis'
        )
    loss.backward()

    t0 = time.perf_counter()
    hidden.grad = None
    lm_head.grad = None
    loss2 = fused_score_centering_linear_loss(
        hidden, lm_head, samp_logp, topk_ids, sampled_token, samp_token_logp, advantage, mask, mode='sc_tis'
    )
    loss2.backward()
    if has_cuda:
        torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000.0

    opt_prob = run_tim_rl_eval(seed=7)
    print(
        json.dumps(
            {
                'device': str(device),
                'saved_autograd_mb': round(saved_bytes / (1024.0 * 1024.0), 3),
                'step_ms': round(step_ms, 3),
                'tim_rl_optimal_prob': round(opt_prob, 4),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
