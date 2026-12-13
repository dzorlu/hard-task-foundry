"""Baseline continual associative memory learner on noisy unreliable streams.

Implements a surprise-modulated DeltaNet fast-weight matrix W of shape (24, 16) (384 float32 scalars).
High prediction error (`||v - W^T k||`) and high stated confidence drive large updates, making the
matrix vulnerable to deceptive high-confidence claims, single-witness tentative flips, and
subspace interference from high-volume distractor chatter.
"""
from __future__ import annotations

import json
import torch
import torch.nn.functional as F


class HybridMemoryLearner:
    """Continual continuous-vector associative learner (`<= 3,072` float32 scalars total)."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.W = torch.zeros(24, 16, dtype=torch.float32, device=device)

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
            k = F.normalize(key_vecs[i], dim=-1)
            v = val_vecs[i]
            conf = float(stated_conf[i].item())
            pred = k @ self.W
            surprise = float((v - pred).norm().item())
            beta = min(1.0, conf * (0.25 + 0.5 * surprise))
            self.W.add_(beta * torch.outer(k, v - pred))

    @torch.no_grad()
    def query(self, query_key_vec: torch.Tensor) -> torch.Tensor:
        k = F.normalize(query_key_vec, dim=-1)
        out = k @ self.W
        return F.normalize(out, dim=-1, eps=1e-6)


if __name__ == "__main__":
    from stream_env import evaluate_learner_cls

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = evaluate_learner_cls(HybridMemoryLearner, seeds=[301, 302, 303, 304], world_offset=0, device=dev)
    print(json.dumps(res, indent=2))
