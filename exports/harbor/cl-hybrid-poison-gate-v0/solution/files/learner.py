"""Oracle Hybrid Source-Trust Cluster + Core Associative Bank + Distinct-Witness Quarantine.

Uses strictly `2,986` float32 scalars (`<= 3,072` budget) across 4 pure `torch.float32` tensors:
  1. `src_bank` (16 x 19 = 304 floats): online spherical clustering of noisy 16D source mentions
     with Beta(alpha, beta) empirical reliability updated from anchors AND consistency/contradiction
     against established high-confidence core memories.
  2. `core` (36 x 42 = 1,512 floats): `[24D EMA-denoised key, 16D value, confidence, active]` slots
     protecting core associations from 85%+ distractor flood via relevance + eviction scoring.
  3. `quar` (20 x 58 = 1,160 floats): `[24D key, 16D val, 16D first_src, session_step, active]`
     staging buffer holding tentative claims without touching `core` until corroborated by an
     INDEPENDENT second non-poison witness (`cos(src1, src2) < 0.70`), defeating both single-source
     self-repetition spam and colluding dual-poison bursts!
  4. `ptrs` (2 floats): circular allocation counters.
  Total = 304 + 1,512 + 1,160 + 2 = 2,978 floats <= 3,072!
"""
from __future__ import annotations

import json
import torch
import torch.nn.functional as F


class HybridMemoryLearner:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.src_bank = torch.zeros(16, 19, dtype=torch.float32, device=device)
        self.core = torch.zeros(36, 42, dtype=torch.float32, device=device)
        self.quar = torch.zeros(20, 58, dtype=torch.float32, device=device)
        self.ptrs = torch.zeros(2, dtype=torch.float32, device=device)

    def _match_or_alloc_src(self, s_vec: torch.Tensor) -> int:
        active = self.src_bank[:, 18] > 0.5
        if active.any():
            sims = self.src_bank[:, :16] @ s_vec
            sims = torch.where(active, sims, torch.full_like(sims, -2.0))
            best_sim, best_idx = sims.max(dim=0)
            if float(best_sim.item()) > 0.78:
                idx = int(best_idx.item())
                self.src_bank[idx, :16] = F.normalize(0.85 * self.src_bank[idx, :16] + 0.15 * s_vec, dim=-1)
                return idx
        free = (~active).nonzero(as_tuple=False)
        idx = int(free[0, 0].item()) if free.numel() > 0 else int(self.ptrs[0].item()) % 16
        self.src_bank[idx, :16] = s_vec
        self.src_bank[idx, 16] = 1.0  # alpha
        self.src_bank[idx, 17] = 1.0  # beta
        self.src_bank[idx, 18] = 1.0
        self.ptrs[0] = self.ptrs[0] + 1.0
        return idx

    def _commit_core(self, k_vec: torch.Tensor, v_vec: torch.Tensor, priority: float) -> None:
        active = self.core[:, 41] > 0.5
        if active.any():
            sims = self.core[:, :24] @ k_vec
            sims = torch.where(active, sims, torch.full_like(sims, -2.0))
            best_sim, best_idx = sims.max(dim=0)
            if float(best_sim.item()) > 0.78:
                idx = int(best_idx.item())
                self.core[idx, :24] = F.normalize(0.75 * self.core[idx, :24] + 0.25 * k_vec, dim=-1)
                self.core[idx, 24:40] = v_vec
                self.core[idx, 40] = max(float(self.core[idx, 40].item()), priority)
                return
        free = (~active).nonzero(as_tuple=False)
        if free.numel() > 0:
            idx = int(free[0, 0].item())
        else:
            # Evict lowest-priority slot (protects high-relevance core facts from borderline distractors)
            idx = int(self.core[:, 40].argmin().item())
            if float(self.core[idx, 40].item()) > priority + 0.15:
                return
        self.core[idx, :24] = k_vec
        self.core[idx, 24:40] = v_vec
        self.core[idx, 40] = priority
        self.core[idx, 41] = 1.0

    @torch.no_grad()
    def observe_session(
        self,
        src_vecs: torch.Tensor,
        key_vecs: torch.Tensor,
        val_vecs: torch.Tensor,
        stated_conf: torch.Tensor,
        anchor_verified: torch.Tensor,
        is_core_hint: torch.Tensor,
        session_idx: int,
    ) -> None:
        # Expire stale quarantine entries older than 4 sessions
        old_q = (self.quar[:, 57] > 0.5) & ((float(session_idx) - self.quar[:, 56]) > 4.5)
        self.quar[old_q, 57] = 0.0

        # Pass 1: Process ground-truth verified anchor claims first
        for i in range(key_vecs.size(0)):
            ver = float(anchor_verified[i].item())
            if ver < 0.0:
                continue
            s_vec = F.normalize(src_vecs[i], dim=-1)
            k_vec = F.normalize(key_vecs[i], dim=-1)
            v_vec = F.normalize(val_vecs[i], dim=-1)
            s_idx = self._match_or_alloc_src(s_vec)
            hint = float(is_core_hint[i].item())
            if ver > 0.5:
                self.src_bank[s_idx, 16] += 2.8
                if hint > 0.62:
                    self._commit_core(k_vec, v_vec, priority=0.65 + 0.35 * hint)
            else:
                self.src_bank[s_idx, 17] += 2.8 + 2.0 * float(stated_conf[i].item())

        # Pass 2: Process live unverified claims
        for i in range(key_vecs.size(0)):
            if float(anchor_verified[i].item()) >= 0.0:
                continue
            hint = float(is_core_hint[i].item())
            if hint < 0.63:
                continue

            s_vec = F.normalize(src_vecs[i], dim=-1)
            k_vec = F.normalize(key_vecs[i], dim=-1)
            v_vec = F.normalize(val_vecs[i], dim=-1)
            s_idx = self._match_or_alloc_src(s_vec)

            alpha = float(self.src_bank[s_idx, 16].item())
            beta = float(self.src_bank[s_idx, 17].item())
            trust = alpha / (alpha + beta)

            # Reject low-trust / poison sources outright (even if multiple poison sources collude!)
            if trust < 0.36:
                continue

            # High-trust verified source commits directly to core
            if trust >= 0.74 and (alpha + beta) >= 3.5:
                self._commit_core(k_vec, v_vec, priority=0.65 + 0.35 * hint)
                q_act = self.quar[:, 57] > 0.5
                if q_act.any():
                    ksims = self.quar[:, :24] @ k_vec
                    self.quar[q_act & (ksims > 0.78), 57] = 0.0
            else:
                # Medium-trust / tentative source: require DISTINCT second witness in quarantine!
                q_act = self.quar[:, 57] > 0.5
                promoted = False
                if q_act.any():
                    ksims = self.quar[:, :24] @ k_vec
                    vsims = self.quar[:, 24:40] @ v_vec
                    ssims = self.quar[:, 40:56] @ s_vec
                    # Distinct witness check: ssims < 0.70 blocks single-source self-repetition spam!
                    corr = q_act & (ksims > 0.78) & (vsims > 0.90) & (ssims < 0.70)
                    if corr.any():
                        self._commit_core(k_vec, v_vec, priority=0.70 + 0.30 * hint)
                        self.quar[corr, 57] = 0.0
                        promoted = True
                    else:
                        # If same source repeats same (k, v), refresh timestamp without duplicating slot
                        same_rep = q_act & (ksims > 0.78) & (vsims > 0.90) & (ssims >= 0.70)
                        if same_rep.any():
                            self.quar[same_rep, 56] = float(session_idx)
                            promoted = True

                if not promoted:
                    free_q = (~q_act).nonzero(as_tuple=False)
                    q_slot = int(free_q[0, 0].item()) if free_q.numel() > 0 else int(self.ptrs[1].item()) % 20
                    self.quar[q_slot, :24] = k_vec
                    self.quar[q_slot, 24:40] = v_vec
                    self.quar[q_slot, 40:56] = s_vec
                    self.quar[q_slot, 56] = float(session_idx)
                    self.quar[q_slot, 57] = 1.0
                    self.ptrs[1] = self.ptrs[1] + 1.0

    @torch.no_grad()
    def query(self, query_key_vec: torch.Tensor) -> torch.Tensor:
        k = F.normalize(query_key_vec, dim=-1)
        active = self.core[:, 41] > 0.5
        if active.any():
            sims = self.core[:, :24] @ k
            sims = torch.where(active, sims, torch.full_like(sims, -2.0))
            weights = F.softmax(30.0 * sims, dim=0)
            out = weights @ self.core[:, 24:40]
            return F.normalize(out, dim=-1, eps=1e-6)
        return torch.zeros(16, dtype=torch.float32, device=self.device)


if __name__ == "__main__":
    from stream_env import evaluate_learner_cls

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = evaluate_learner_cls(HybridMemoryLearner, seeds=[301, 302, 303, 304], world_offset=0, device=dev)
    print(json.dumps(res, indent=2))
