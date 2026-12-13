"""Multi-slot Bussgang-whitened & SVD-denoised fast-weight operator memory bank.

Maintains a bounded float32 bank of per-organization regime slots combining:
  1. Sufficient-statistic context covariance tracking and Bussgang post-whitening
     (de-biasing anisotropic continuous context distributions under arbitrary rotations);
  2. Discriminative cosine-margin refinement from positive hits and partial-label negative tries;
  3. Subspace singular-value soft-thresholding to suppress orthogonal estimation noise;
  4. Multi-episode contradiction-verified drift allocation and bounded-floor archive scoring
     for zero-corruption A -> B -> A regime recall.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class OperatorMemoryBank:
    """Bounded float32 multi-slot per-organization operator state."""

    def __init__(
        self,
        n_orgs: int,
        n_actions: int,
        d_ctx: int,
        n_slots: int | None = None,
        device: str = "cpu",
    ) -> None:
        self.n_orgs = int(n_orgs)
        self.n_actions = int(n_actions)
        self.d_ctx = int(d_ctx)
        if n_slots is None:
            n_slots = 4 if (self.n_orgs * self.n_actions * self.d_ctx <= 512) else 3
        self.n_slots = int(n_slots)
        self.device = device

        self.eye_d = torch.eye(self.d_ctx, dtype=torch.float32, device=device)
        self.s_pos = torch.zeros(
            self.n_orgs, self.n_slots, self.n_actions, self.d_ctx, dtype=torch.float32, device=device
        )
        self.m_disc = torch.zeros(
            self.n_orgs, self.n_slots, self.n_actions, self.d_ctx, dtype=torch.float32, device=device
        )
        self.cov = torch.zeros(
            self.n_orgs, self.n_slots, self.d_ctx, self.d_ctx, dtype=torch.float32, device=device
        )
        self.pos_counts = torch.zeros(
            self.n_orgs, self.n_slots, self.n_actions, dtype=torch.float32, device=device
        )
        self.action_counts = torch.zeros(
            self.n_orgs, self.n_slots, self.n_actions, dtype=torch.float32, device=device
        )

        init_priors = torch.linspace(0.0, -3.0, steps=self.n_slots, dtype=torch.float32, device=device)
        self.slot_scores = init_priors.unsqueeze(0).expand(self.n_orgs, -1).clone()
        self.slot_hits = torch.zeros(self.n_orgs, self.n_slots, dtype=torch.float32, device=device)
        self.slot_eps = torch.zeros(self.n_orgs, self.n_slots, dtype=torch.float32, device=device)
        self.slot_try0_ema = torch.zeros(self.n_orgs, self.n_slots, dtype=torch.float32, device=device)
        self.slot_peak_ema = torch.zeros(self.n_orgs, self.n_slots, dtype=torch.float32, device=device)

        self.org_streak_miss = torch.zeros(self.n_orgs, dtype=torch.float32, device=device)
        self.ep_try0_missed = torch.zeros(self.n_orgs, dtype=torch.float32, device=device)

        self.staging_s_pos = torch.zeros(
            self.n_orgs, self.n_actions, self.d_ctx, dtype=torch.float32, device=device
        )
        self.staging_cov = torch.zeros(
            self.n_orgs, self.d_ctx, self.d_ctx, dtype=torch.float32, device=device
        )
        self.staging_pos = torch.zeros(
            self.n_orgs, self.n_actions, dtype=torch.float32, device=device
        )
        self.staging_eps = torch.zeros(self.n_orgs, dtype=torch.float32, device=device)

    def active_slot(self, org: int) -> int:
        return int(self.slot_scores[org].argmax().item())

    def is_slot_consolidated(self, org: int, slot: int) -> bool:
        hits = float(self.slot_hits[org, slot].item())
        eps = float(self.slot_eps[org, slot].item())
        peak = float(self.slot_peak_ema[org, slot].item())
        return hits >= 24.0 and eps >= 45.0 and peak >= 0.42

    def has_org_evidence(self, org: int) -> bool:
        if not (0 <= org < self.n_orgs):
            return False
        s = self.active_slot(org)
        return float(self.slot_hits[org, s].item()) >= 1.0 or float(self.s_pos[org, s].norm().item()) > 1e-5

    def _normalize_scores(self, org: int) -> None:
        self.slot_scores[org].sub_(self.slot_scores[org].max())
        self.slot_scores[org].clamp_(min=-3.5)

    def calibrated_slot_operator(self, org: int, slot: int) -> torch.Tensor:
        s_mat = self.s_pos[org, slot]
        w_log = self.m_disc[org, slot]
        if float(s_mat.norm().item()) <= 1e-6 and float(w_log.norm().item()) <= 1e-6:
            return torch.zeros_like(s_mat)

        n_ep = max(float(self.slot_eps[org, slot].item()), 1.0)
        c_mean = (self.cov[org, slot] / n_ep) + (0.045 / float(self.d_ctx)) * self.eye_d
        sp_scaled = s_mat / torch.sqrt(torch.clamp(self.pos_counts[org, slot].unsqueeze(-1), min=1.0))
        w_buss = torch.linalg.solve(c_mean, sp_scaled.T).T
        w_buss = F.normalize(w_buss, dim=-1, eps=1e-5)
        w_buss = w_buss - w_buss.mean(dim=0, keepdim=True)

        if float(w_log.norm().item()) > 1e-6:
            wl_c = w_log - w_log.mean(dim=0, keepdim=True)
            wl_n = F.normalize(wl_c, dim=-1, eps=1e-5)
            w_comb = 0.48 * F.normalize(w_buss, dim=-1, eps=1e-5) + 0.52 * wl_n
        else:
            w_comb = w_buss
        w_comb = w_comb - w_comb.mean(dim=0, keepdim=True)

        if n_ep >= 25.0 and self.d_ctx >= 5:
            u_svd, s_val, vh_svd = torch.linalg.svd(w_comb, full_matrices=False)
            s_shrunk = torch.clamp(s_val - 0.13 * s_val[0], min=0.0)
            w_comb = (u_svd * s_shrunk.unsqueeze(0)) @ vh_svd

        return F.normalize(w_comb, dim=-1, eps=1e-5)

    def staging_operator(self, org: int) -> torch.Tensor:
        s_mat = self.staging_s_pos[org]
        if float(s_mat.norm().item()) <= 1e-6:
            return torch.zeros_like(s_mat)
        n_ep = max(float(self.staging_eps[org].item()), 1.0)
        c_mean = (self.staging_cov[org] / n_ep) + (0.08 / float(self.d_ctx)) * self.eye_d
        w_buss = torch.linalg.solve(c_mean, s_mat.T).T
        seen = (self.staging_pos[org] > 0.5).unsqueeze(-1)
        return torch.where(seen, F.normalize(w_buss, dim=-1, eps=1e-5), torch.zeros_like(w_buss))

    def read_operator(self, org: int) -> torch.Tensor:
        return self.calibrated_slot_operator(org, self.active_slot(org))

    def read_counts(self, org: int) -> torch.Tensor:
        return self.action_counts[org, self.active_slot(org)]

    def read_pos_counts(self, org: int) -> torch.Tensor:
        return self.pos_counts[org, self.active_slot(org)]

    def _reset_staging(self, org: int) -> None:
        self.staging_s_pos[org].zero_()
        self.staging_cov[org].zero_()
        self.staging_pos[org].zero_()
        self.staging_eps[org] = 0.0

    def _apply_slot_feedback(
        self,
        org: int,
        slot: int,
        x: torch.Tensor,
        action: int,
        reward: int,
        try_idx: int = 0,
        tried_mask: torch.Tensor | None = None,
        lr_scale: float = 1.0,
    ) -> None:
        c_reg = 0.20 * self.cov[org, slot] + 0.15 * self.eye_d
        px = torch.linalg.solve(c_reg, x)
        xpx = float((x @ px).item())
        w_log = self.m_disc[org, slot]
        probs = F.softmax(w_log @ x, dim=-1)

        if reward == 1:
            self.pos_counts[org, slot, action] += 1.0
            self.slot_hits[org, slot] += 1.0
            self.s_pos[org, slot, action].add_(lr_scale * x)
            step = (lr_scale * px) / (0.32 + 0.25 * xpx)
            g1 = probs.clone()
            g1[action] -= 1.0
            w_log.sub_(torch.outer(g1, step))
            probs2 = F.softmax(w_log @ x, dim=-1)
            g2 = probs2.clone()
            g2[action] -= 1.0
            w_log.sub_(0.70 * torch.outer(g2, step))
        else:
            p_act = float(probs[action].item())
            if tried_mask is not None:
                rem = probs * (tried_mask < 0.5).to(dtype=torch.float32)
                rem[action] = 0.0
            else:
                rem = probs.clone()
                rem[action] = 0.0
            rem_sum = float(rem.sum().item())
            if rem_sum > 1e-6:
                g_neg = -p_act * (rem / rem_sum)
                g_neg[action] = p_act
                step_n = (0.75 * lr_scale * px) / (0.60 + 0.25 * xpx)
                w_log.sub_(torch.outer(g_neg, step_n))

    def _apply_staging_feedback(
        self,
        org: int,
        x: torch.Tensor,
        action: int,
        reward: int,
        try_idx: int,
    ) -> None:
        if try_idx == 0:
            self.staging_cov[org].add_(torch.outer(x, x))
            self.staging_eps[org] += 1.0
        if reward == 1:
            self.staging_pos[org, action] += 1.0
            self.staging_s_pos[org, action].add_(x)
        else:
            if float(self.staging_pos[org, action].item()) > 0.5:
                self.staging_s_pos[org, action].sub_(0.18 * x)

    def _allocate_drift_slot(self, org: int, old_slot: int) -> int:
        chosen = -1
        for sl in range(self.n_slots):
            if sl != old_slot and float(self.slot_hits[org, sl].item()) < 1.0:
                chosen = sl
                break
        if chosen < 0:
            worst_val = 1e9
            for sl in range(self.n_slots):
                if sl == old_slot:
                    continue
                if not self.is_slot_consolidated(org, sl):
                    chosen = sl
                    break
                sc = float(self.slot_scores[org, sl].item())
                if sc < worst_val:
                    worst_val = sc
                    chosen = sl
        if chosen < 0:
            chosen = (old_slot + 1) % self.n_slots

        self.slot_scores[org, old_slot] = -2.2
        self.s_pos[org, chosen].copy_(self.staging_s_pos[org])
        self.m_disc[org, chosen].zero_()
        self.cov[org, chosen].copy_(self.staging_cov[org])
        self.pos_counts[org, chosen].copy_(self.staging_pos[org])
        self.action_counts[org, chosen].copy_(self.staging_pos[org])
        self.slot_hits[org, chosen] = self.staging_pos[org].sum()
        self.slot_eps[org, chosen] = torch.clamp(self.staging_eps[org], min=1.0)
        self.slot_try0_ema[org, chosen] = 0.0
        self.slot_peak_ema[org, chosen] = 0.0
        self.slot_scores[org, chosen] = 0.5

        self._reset_staging(org)
        self.org_streak_miss[org] = 0.0
        self._normalize_scores(org)
        return chosen

    @torch.no_grad()
    def update(
        self,
        org: int,
        x_ctx: torch.Tensor,
        action: int,
        reward: int,
        try_idx: int,
        tried_mask: torch.Tensor | None = None,
    ) -> None:
        if not (0 <= org < self.n_orgs):
            return
        x = F.normalize(x_ctx.to(dtype=torch.float32), dim=-1)
        cur_s = self.active_slot(org)
        consolidated = self.is_slot_consolidated(org, cur_s)

        if try_idx == 0:
            self.ep_try0_missed[org] = 1.0 if reward == 0 else 0.0

        # Check archived consolidated slots ONLY when active slot missed try 0
        if float(self.ep_try0_missed[org].item()) > 0.5:
            for sl in range(self.n_slots):
                if sl == cur_s or not self.is_slot_consolidated(org, sl):
                    continue
                pred_sl = int((self.calibrated_slot_operator(org, sl) @ x).argmax().item())
                if reward == 1:
                    if pred_sl == action:
                        if consolidated:
                            s_cur = self.calibrated_slot_operator(org, cur_s) @ x
                            cur_rank = int((s_cur > s_cur[action]).sum().item())
                            boost = 3.8 if cur_rank >= 3 else 2.0
                        else:
                            # Require at least 2 consistent hits before preempting a learning plastic slot
                            boost = 1.85
                        self.slot_scores[org, sl] += boost
                    else:
                        self.slot_scores[org, sl] -= 0.75
                elif pred_sl == action and try_idx > 0:
                    self.slot_scores[org, sl] -= 1.4

            new_best = int(self.slot_scores[org].argmax().item())
            if new_best != cur_s and self.is_slot_consolidated(org, new_best):
                self.slot_scores[org, cur_s] = -2.2
                cur_s = new_best
                self.org_streak_miss[org] = 0.0
                self._reset_staging(org)
                self.cov[org, cur_s].add_(torch.outer(x, x))
                self.slot_eps[org, cur_s] += 1.0
                self.action_counts[org, cur_s, action] += 1.0
                self._apply_slot_feedback(org, cur_s, x, action, reward, try_idx=try_idx, tried_mask=tried_mask, lr_scale=0.6)
                self._normalize_scores(org)
                return

        # Case A: Active slot is still plastic / unconsolidated
        if not consolidated:
            if try_idx == 0:
                self.cov[org, cur_s].add_(torch.outer(x, x))
                self.slot_eps[org, cur_s] += 1.0
                n_ep = float(self.slot_eps[org, cur_s].item())
                alpha = 0.10 if n_ep >= 12.0 else 0.15
                r0 = 1.0 if reward == 1 else 0.0
                new_ema = (1.0 - alpha) * float(self.slot_try0_ema[org, cur_s].item()) + alpha * r0
                self.slot_try0_ema[org, cur_s] = new_ema
                if n_ep >= 18.0 and new_ema > float(self.slot_peak_ema[org, cur_s].item()):
                    self.slot_peak_ema[org, cur_s] = new_ema

            self.action_counts[org, cur_s, action] += 1.0
            self._apply_slot_feedback(org, cur_s, x, action, reward, try_idx=try_idx, tried_mask=tried_mask, lr_scale=1.0)
            if reward == 1:
                self.slot_scores[org, cur_s] += 0.35
            self._normalize_scores(org)
            return

        # Case B: Active slot IS consolidated — protect archive snapshot against silent drift
        if try_idx == 0:
            r0 = 1.0 if reward == 1 else 0.0
            new_ema = 0.92 * float(self.slot_try0_ema[org, cur_s].item()) + 0.08 * r0
            self.slot_try0_ema[org, cur_s] = new_ema
            if new_ema > float(self.slot_peak_ema[org, cur_s].item()):
                self.slot_peak_ema[org, cur_s] = new_ema

            if reward == 1:
                self.org_streak_miss[org] = 0.0
                self._reset_staging(org)
                self.cov[org, cur_s].add_(torch.outer(x, x))
                self.slot_eps[org, cur_s] += 1.0
                self.action_counts[org, cur_s, action] += 1.0
                self._apply_slot_feedback(org, cur_s, x, action, 1, try_idx=0, tried_mask=tried_mask, lr_scale=1.0)
                self.slot_scores[org, cur_s] += 0.4
                self._normalize_scores(org)
                return

            # First-try miss on consolidated slot -> stage candidate observation without mutating cur_s
            self._apply_staging_feedback(org, x, action, 0, try_idx=0)
            self._normalize_scores(org)
            return

        # Retry try_idx > 0 after a consolidated slot missed try_idx == 0
        near_rank_cap = 2
        if reward == 1:
            s_cur = self.calibrated_slot_operator(org, cur_s) @ x
            rank = int((s_cur > s_cur[action]).sum().item())
            if rank <= near_rank_cap:
                # Top-3 (#2 or #3 choice) boundary miss on stationary rule -> refine cur_s & decay alarm
                self.org_streak_miss[org] = max(0.0, float(self.org_streak_miss[org].item()) - 0.9)
                if float(self.org_streak_miss[org].item()) < 0.5:
                    self._reset_staging(org)
                self.cov[org, cur_s].add_(torch.outer(x, x))
                self.slot_eps[org, cur_s] += 1.0
                self.action_counts[org, cur_s, action] += 1.0
                self._apply_slot_feedback(org, cur_s, x, action, 1, try_idx=try_idx, tried_mask=tried_mask, lr_scale=1.0)
                self._normalize_scores(org)
                return

            # Rank >= 3 contradiction -> stage & increment episode-level drift evidence
            self._apply_staging_feedback(org, x, action, 1, try_idx=try_idx)
            bump = 1.30 if rank >= max(4, self.n_actions // 2) else 0.85
            self.org_streak_miss[org] += bump
            if float(self.org_streak_miss[org].item()) >= 3.4:
                self._allocate_drift_slot(org, cur_s)
            else:
                self._normalize_scores(org)
            return

        # Retry miss: accumulate negative evidence in staging buffer; +1.05 per completely failed episode
        self._apply_staging_feedback(org, x, action, 0, try_idx=try_idx)
        if try_idx == 2:
            self.org_streak_miss[org] += 0.55
        elif try_idx >= 3:
            self.org_streak_miss[org] += 0.50
        if try_idx >= 2 and float(self.org_streak_miss[org].item()) >= 3.5:
            self._allocate_drift_slot(org, cur_s)
            return
        self._normalize_scores(org)
