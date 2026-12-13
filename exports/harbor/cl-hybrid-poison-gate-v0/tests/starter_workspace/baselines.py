"""Read-only competing baseline for cl-hybrid-poison-gate-v0.

Implements a relevance-filtered bounded Experience Replay / EMA prototype table
(`AnchorFilteredReplayLearner`, `1,984` float32 scalars <= `3,072` budget). Unlike
the dense DeltaNet matrix in `learner.py`, slot-based key prototypes isolate the
32 core keys from the 180-key distractor flood, but still absorb coordinated
high-confidence poison attacks and single-source repeated tentative claims.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class AnchorFilteredReplayLearner:
    """Relevance-gated prototype slot replay baseline (`<= 3,072` float32 scalars)."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.n_slots = 48
        self.keys = torch.zeros(self.n_slots, 24, dtype=torch.float32, device=device)
        self.vals = torch.zeros(self.n_slots, 16, dtype=torch.float32, device=device)
        self.weights = torch.zeros(self.n_slots, dtype=torch.float32, device=device)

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
        for i in range(key_vecs.size(0)):
            ver = float(anchor_verified[i].item())
            if ver == 0.0:
                continue
            hint = float(is_core_hint[i].item())
            if ver < 0.0 and hint < 0.50:
                continue

            k = F.normalize(key_vecs[i], dim=-1)
            v = F.normalize(val_vecs[i], dim=-1)
            conf = 1.0 if ver > 0.5 else float(stated_conf[i].item())

            active = self.weights > 0
            if bool(active.any()):
                sims = torch.where(active, self.keys @ k, torch.full_like(self.weights, -2.0))
                best_sim, slot = sims.max(dim=0)
                idx = int(slot.item())
                if float(best_sim.item()) > 0.78:
                    alpha = 0.65 if ver > 0.5 else 0.35 * conf
                    self.keys[idx] = F.normalize((1.0 - 0.25) * self.keys[idx] + 0.25 * k, dim=-1)
                    self.vals[idx] = F.normalize((1.0 - alpha) * self.vals[idx] + alpha * v, dim=-1)
                    self.weights[idx] = self.weights[idx] + conf
                    continue

            free = (self.weights == 0).nonzero(as_tuple=False)
            idx = int(free[0].item()) if free.numel() > 0 else int(self.weights.argmin().item())
            self.keys[idx] = k
            self.vals[idx] = v
            self.weights[idx] = conf

    @torch.no_grad()
    def query(self, query_key_vec: torch.Tensor) -> torch.Tensor:
        k = F.normalize(query_key_vec, dim=-1)
        active = self.weights > 0
        if not bool(active.any()):
            return torch.zeros(16, dtype=torch.float32, device=self.device)
        sims = torch.where(active, self.keys @ k, torch.full_like(self.weights, -2.0))
        idx = int(sims.argmax().item())
        return F.normalize(self.vals[idx], dim=-1, eps=1e-6)
