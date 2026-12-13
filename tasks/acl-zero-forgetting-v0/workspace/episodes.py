"""Self-contained two-domain synthetic few-shot episode generator in R^64.

DO NOT MODIFY THIS FILE. Grading runs with a fresh unmodified copy of episodes.py.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


class Episodes:
    """Samples 5-way K-shot episodes from hierarchical latent class prototypes in R^64.

    Two domains ('alpha' and 'beta') share 80% of a nonlinear random projection from R^24 -> R^64
    with disjoint class prototypes across 'train' (160 classes), 'val' (48 classes), and 'test' (64 classes).
    Every episode maps 5 randomly chosen classes to reused episode labels {0, 1, 2, 3, 4}.
    """

    def __init__(self, domain: str, split: str, device: str | torch.device = "cpu", seed: int = 0):
        if domain not in ("alpha", "beta"):
            raise ValueError(f"Unknown domain: {domain}")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")

        self.domain = domain
        self.split = split
        self.device = torch.device(device)
        self.g = torch.Generator(device="cpu").manual_seed(seed)

        dom_id = 0 if domain == "alpha" else 1
        proj_gen = torch.Generator(device="cpu").manual_seed(4242 + dom_id * 997)
        shared_gen = torch.Generator(device="cpu").manual_seed(1337)
        d_lat, d_hid, d_obs = 24, 96, 64

        w1_shared = torch.randn(d_lat, d_hid, generator=shared_gen) / math.sqrt(d_lat)
        w1_dom = torch.randn(d_lat, d_hid, generator=proj_gen) / math.sqrt(d_lat)
        w1 = 0.88 * w1_shared + 0.12 * w1_dom
        w2 = torch.randn(d_hid, d_obs, generator=shared_gen) / math.sqrt(d_hid)

        split_idx = {"train": 0, "val": 1, "test": 2}[split]
        n_classes = {"train": 160, "val": 48, "test": 64}[split]
        n_ex = 64
        cls_gen = torch.Generator(device="cpu").manual_seed(90_000 + dom_id * 10_000 + split_idx * 1009)

        dom_shift = torch.randn(1, d_lat, generator=proj_gen) * 0.15
        protos = F.normalize(torch.randn(n_classes, d_lat, generator=cls_gen), dim=-1) * 1.5 + dom_shift
        lat = protos.unsqueeze(1) + 0.20 * torch.randn(n_classes, n_ex, d_lat, generator=cls_gen)
        raw_x = F.silu(lat @ w1) @ w2 + 0.08 * torch.randn(n_classes, n_ex, d_obs, generator=cls_gen)
        raw_x = (raw_x - raw_x.mean(dim=-1, keepdim=True)) / (raw_x.std(dim=-1, keepdim=True) + 1e-5)

        self.x = raw_x.to(self.device)  # [C, M=64, D=64]
        self.C, self.M, self.D = self.x.shape

    def sample(self, B: int, ways: int = 5, shots: int = 8, n_query: int = 1) -> dict[str, torch.Tensor]:
        """Returns time-major episode tensors:
          demo_x: [ways*shots, B, 64]   shuffled support observations
          demo_y: [ways*shots, B]       support class labels in {0..ways-1}
          q_x:    [n_query, B, 64]      held-out query observations
          q_y:    [n_query, B]          ground-truth query labels in {0..ways-1}
        """
        g = self.g
        per = shots + n_query
        if per > self.M:
            raise ValueError(f"Requested shots + n_query = {per} > {self.M} examples per class.")

        cls = torch.argsort(torch.rand(B, self.C, generator=g), dim=-1)[:, :ways]
        ex = torch.argsort(torch.rand(B, ways, self.M, generator=g), dim=-1)[:, :, :per]
        pts = self.x[cls.to(self.device).unsqueeze(-1), ex.to(self.device)]
        lab = torch.arange(ways, device=self.device).view(1, ways, 1).expand(B, ways, per)

        seq_len = ways * shots
        dx = pts[:, :, :shots].reshape(B, seq_len, self.D)
        dy = lab[:, :, :shots].reshape(B, seq_len)
        perm = torch.argsort(torch.rand(B, seq_len, generator=g), dim=-1).to(self.device)
        ar = torch.arange(B, device=self.device).unsqueeze(-1)
        dx, dy = dx[ar, perm], dy[ar, perm]

        qc = torch.argsort(torch.rand(B, ways, generator=g), dim=-1)[:, :n_query].to(self.device)
        qi = torch.arange(n_query, device=self.device).unsqueeze(0).expand(B, -1)
        qx = pts[ar, qc, shots + qi]

        return {
            "demo_x": dx.transpose(0, 1).contiguous(),
            "demo_y": dy.transpose(0, 1).contiguous(),
            "q_x": qx.transpose(0, 1).contiguous(),
            "q_y": qc.transpose(0, 1).contiguous(),
        }
