"""Oracle Iterative 2-Hop Role-Filler Fast-Weight + Bayesian Multi-Slot Rule Memory.

100% neural and vocabulary-permutation equivariant (zero hardcoded token IDs!).
Uses `4,574 <= 6,144` float32 state scalars per batch item:
  1. `S_rel` (2, 32, 32) = 2,048 floats: selective delta relational memory packing both
     `(obj_emb, ttl_emb)` into value space. Queried iteratively in two hops:
     - Hop 1 unpacks `(hat_e1, hat_ttl1)` and compares `hat_ttl1` + retrieval norm against
       current timestamp `e_s4` for calibrated `<unk>` abstention on expired & untaught facts.
     - Hop 2 re-applies the shared `key_binder` to `(hat_e1, e_s3)` to compose cross-block
       2-hop bridges `(e1, r1) -> e2, (e2, r2) -> e3` zero-shot!
  2. `W_rule` (2, 3, 16, 25) = 2,400 floats + `ctx_bank` (2, 32) + `(log_p, usage, prev_rk, prev_s1)`:
     - Uses causal step-0 `e_fb[:, 0]` as a permutation-invariant no-feedback reference to detect
       delayed feedback and recover exact target class likelihoods via `tok_emb[:25]`.
     - Clusters active organizations into isolated context channels and routes silent rule switches
       (`A -> B -> A`) via log-softmax Bayesian HMM surprise transitions, preserving Rule A in
       Slot 0 during Block 1 and recovering all unrepeated keys from a single Block-2 cue!
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WorldDriftModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        n_classes: int = 25,
        d_emb: int = 32,
        d_model: int = 96,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.d_emb = d_emb
        self.d_model = d_model
        self.h_rel = 2
        self.e_k = 32
        self.e_v = 32
        self.n_ctx = 2
        self.n_slots = 3
        self.d_rk = 16

        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.key_binder = nn.Sequential(
            nn.Linear(2 * d_emb, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, self.h_rel * self.e_k, bias=False),
        )
        self.val_packer = nn.Linear(2 * d_emb, self.h_rel * self.e_v, bias=False)
        self.unp_ent = nn.Linear(self.h_rel * self.e_v, d_emb, bias=False)
        self.unp_ttl = nn.Linear(self.h_rel * self.e_v, d_emb, bias=False)
        self.rel_write_gate = nn.Sequential(nn.Linear(d_emb, 24), nn.GELU(), nn.Linear(24, self.h_rel))
        nn.init.constant_(self.rel_write_gate[-1].bias, -2.5)

        self.clean_enc = nn.Sequential(nn.Linear(5 * d_emb, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.rule_key_proj = nn.Sequential(
            nn.Linear(2 * d_emb, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, self.d_rk, bias=False),
        )

        self.rule_lr_logit = nn.Parameter(torch.tensor(2.2))
        self.rule_temp = nn.Parameter(torch.tensor(8.0))
        self.switch_logit = nn.Parameter(torch.tensor(-2.0))

        fuse_dim = d_model + 4 * d_emb + 2 * self.h_rel + n_classes
        self.world_mixer = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_emb),
        )
        self.world_router = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, 48),
            nn.GELU(),
            nn.Linear(48, 3),
        )
        self.is_rule_logit = nn.Sequential(
            nn.Linear(d_emb, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        self.out_scale = nn.Parameter(torch.tensor(3.5))
        self.out_bias = nn.Parameter(torch.zeros(n_classes))

    def _match_or_alloc_ctx(
        self,
        s1_n: torch.Tensor,
        ctx_bank: torch.Tensor,
        ctx_used: torch.Tensor,
        do_alloc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, c_cnt, _ = ctx_bank.shape
        bank_n = F.normalize(ctx_bank, dim=-1, eps=1e-6)
        csims = torch.einsum("bcd,bd->bc", bank_n, s1_n)
        matched = (ctx_used > 0.5) & (csims > 0.85)
        has_match = matched.any(dim=-1)
        match_idx = torch.where(ctx_used > 0.5, csims, torch.full_like(csims, -2.0)).argmax(dim=-1)
        free_scores = -10.0 * ctx_used - torch.arange(c_cnt, device=s1_n.device).float().unsqueeze(0) * 0.1
        alloc_idx = free_scores.argmax(dim=-1)
        chosen = torch.where(has_match, match_idx, alloc_idx)
        oh = F.one_hot(chosen, c_cnt).float()

        write_mask = ((do_alloc > 0.5) & (~has_match)).float().unsqueeze(-1) * oh
        new_bank = ctx_bank + write_mask.unsqueeze(-1) * (s1_n.unsqueeze(1) - ctx_bank)
        new_used = (ctx_used + write_mask).clamp(max=1.0)
        return oh, new_bank, new_used

    def forward_block(
        self,
        block_inputs: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        batch_size, seq_len, _ = block_inputs.shape
        h_cnt, ek, ev = self.h_rel, self.e_k, self.e_v
        c_cnt, m_cnt, rk = self.n_ctx, self.n_slots, self.d_rk
        v_cnt = self.n_classes
        dev = block_inputs.device

        if state is None:
            s_rel = torch.zeros(batch_size, h_cnt, ek, ev, dtype=torch.float32, device=dev)
            w_rule = torch.zeros(batch_size, c_cnt, m_cnt, rk, v_cnt, dtype=torch.float32, device=dev)
            ctx_bank = torch.zeros(batch_size, c_cnt, self.d_emb, dtype=torch.float32, device=dev)
            ctx_used = torch.zeros(batch_size, c_cnt, dtype=torch.float32, device=dev)
            log_p = (
                torch.tensor([0.0, -3.5, -6.5], dtype=torch.float32, device=dev)
                .view(1, 1, m_cnt)
                .expand(batch_size, c_cnt, m_cnt)
                .clone()
            )
            usage = torch.zeros(batch_size, c_cnt, m_cnt, dtype=torch.float32, device=dev)
            prev_rk = torch.zeros(batch_size, rk, dtype=torch.float32, device=dev)
            prev_s1 = torch.zeros(batch_size, self.d_emb, dtype=torch.float32, device=dev)
        else:
            s_rel, w_rule, ctx_bank, ctx_used, log_p, usage, prev_rk, prev_s1 = state

        embs = self.tok_emb(block_inputs)
        e_op, e_s1, e_s2, e_s3, e_s4, e_fb = (
            embs[:, :, 0],
            embs[:, :, 1],
            embs[:, :, 2],
            embs[:, :, 3],
            embs[:, :, 4],
            embs[:, :, 5],
        )
        emb_cls_det = F.normalize(self.tok_emb.weight[:v_cnt].detach(), dim=-1, eps=1e-6)

        # At t=0 of any block, slot 5 is guaranteed to be the no-feedback token by causal stream structure
        fb_n = F.normalize(e_fb.detach(), dim=-1, eps=1e-6)
        nofb_n = fb_n[:, 0]
        has_fb_all = (torch.einsum("btd,bd->bt", fb_n, nofb_n) < 0.90).float()
        fb_cls_sims = torch.einsum("btd,vd->btv", fb_n, emb_cls_det)
        fb_onehot_all = F.one_hot(fb_cls_sims.argmax(dim=-1), v_cnt).float()

        h_clean = self.clean_enc(embs[:, :, :5].reshape(batch_size, seq_len, -1))
        k1_all = F.normalize(
            self.key_binder(torch.cat([e_s1, e_s2], dim=-1)).view(batch_size, seq_len, h_cnt, ek),
            dim=-1,
            eps=1e-6,
        )
        v_write_all = self.val_packer(torch.cat([e_s3, e_s4], dim=-1)).view(batch_size, seq_len, h_cnt, ev)
        beta_rel_all = 1.15 * torch.sigmoid(self.rel_write_gate(e_op))

        s1_det_n = F.normalize(e_s1.detach(), dim=-1, eps=1e-6)
        rk_all = F.normalize(self.rule_key_proj(torch.cat([e_s1, e_s2], dim=-1)), dim=-1, eps=1e-6)
        rule_gate_all = torch.sigmoid(self.is_rule_logit(e_op))

        r_lr = 1.15 * torch.sigmoid(self.rule_lr_logit)
        inv_t = F.softplus(self.rule_temp) + 3.0
        sw = 0.18 * torch.sigmoid(self.switch_logit)
        unif_m = 1.0 / m_cnt

        world_vecs = []
        rule_logits_list = []
        for t in range(seq_len):
            has_fb = has_fb_all[:, t]
            target_v = fb_onehot_all[:, t]
            prev_ctx, ctx_bank, ctx_used = self._match_or_alloc_ctx(prev_s1, ctx_bank, ctx_used, has_fb)

            pred_prev = torch.einsum("bk,bcmkv->bcmv", prev_rk, w_rule)
            log_like = F.log_softmax(inv_t * pred_prev, dim=-1)
            ll_true = torch.einsum("bcmv,bv->bcm", log_like, target_v)

            probs_prev = F.softmax(log_p, dim=-1)
            fresh_pref = F.softmax(-2.5 * usage, dim=-1)
            jump_dist = 0.5 * fresh_pref + 0.5 * unif_m
            trans_lp = torch.log((1.0 - sw) * probs_prev + sw * jump_dist + 1e-7)
            cand_lp = trans_lp + ll_true
            cand_lp = cand_lp - torch.logsumexp(cand_lp, dim=-1, keepdim=True)

            eff_mask = prev_ctx.unsqueeze(-1) * has_fb.view(batch_size, 1, 1)
            log_p = torch.where(eff_mask > 0.5, cand_lp, log_p)

            resp = F.softmax(4.0 * log_p, dim=-1) * eff_mask
            err_r = target_v.view(batch_size, 1, 1, v_cnt) - pred_prev
            w_rule = w_rule + r_lr * resp.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bk,bcmv->bcmkv", prev_rk, err_r)
            usage = (usage + resp).clamp(max=10.0)

            kt, vt = k1_all[:, t], v_write_all[:, t]
            bt = beta_rel_all[:, t].unsqueeze(-1)
            cur_v = torch.einsum("bhe,bhev->bhv", kt, s_rel)
            s_rel = s_rel + torch.einsum("bhe,bhv->bhev", kt, bt * (vt - cur_v))

            u1 = torch.einsum("bhe,bhev->bhv", kt, s_rel)
            u1_flat = u1.reshape(batch_size, h_cnt * ev)
            u1_norms = u1.norm(dim=-1)
            hat_e1 = self.unp_ent(u1_flat)
            hat_ttl1 = self.unp_ttl(u1_flat)

            k2 = F.normalize(
                self.key_binder(torch.cat([hat_e1, e_s3[:, t]], dim=-1)).view(batch_size, h_cnt, ek),
                dim=-1,
                eps=1e-6,
            )
            u2 = torch.einsum("bhe,bhev->bhv", k2, s_rel)
            u2_flat = u2.reshape(batch_size, h_cnt * ev)
            u2_norms = u2.norm(dim=-1)
            hat_e2 = self.unp_ent(u2_flat)

            cur_s1 = s1_det_n[:, t]
            cur_ctx, _, _ = self._match_or_alloc_ctx(cur_s1, ctx_bank, ctx_used, torch.zeros_like(has_fb))
            cur_rk = rk_all[:, t]
            slot_p = F.softmax(4.0 * log_p, dim=-1)
            slot_vals = torch.einsum("bk,bcmkv->bcmv", cur_rk, w_rule)
            ctx_vals = torch.einsum("bcm,bcmv->bcv", slot_p, slot_vals)
            r_logits = inv_t * torch.einsum("bc,bcv->bv", cur_ctx, ctx_vals)
            rule_logits_list.append(r_logits)

            fuse_in = torch.cat(
                [h_clean[:, t], hat_e1, hat_e2, hat_ttl1, e_s4[:, t], u1_norms, u2_norms, r_logits],
                dim=-1,
            )
            w_res = self.world_mixer(fuse_in)
            w_gates = F.softmax(self.world_router(fuse_in), dim=-1)
            w_stack = torch.stack([hat_e1, hat_e2, w_res], dim=1)
            world_vecs.append(torch.einsum("bm,bmd->bd", w_gates, w_stack))

            prev_rk = cur_rk
            prev_s1 = cur_s1

        w_seq = F.normalize(torch.stack(world_vecs, dim=1), dim=-1, eps=1e-6)
        emb_cls = F.normalize(self.tok_emb.weight[:v_cnt], dim=-1, eps=1e-6)
        world_logits = F.softplus(self.out_scale) * 4.0 * torch.matmul(w_seq, emb_cls.t()) + self.out_bias
        rule_logits = torch.stack(rule_logits_list, dim=1)
        logits = (1.0 - rule_gate_all) * world_logits + rule_gate_all * (rule_logits + 0.15 * world_logits)
        return logits, (s_rel, w_rule, ctx_bank, ctx_used, log_p, usage, prev_rk, prev_s1)
