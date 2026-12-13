"""Same-domain hierarchical continual few-shot episode generator in R^64.

DO NOT MODIFY THIS FILE. Grading runs with a fresh unmodified copy of episodes.py.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class Episodes:
    """Samples sequential 5-way episodes from a shared hierarchical feature manifold in R^64.

    Within each batch item, all sequential episodes (Task A, Task B, Task C) draw disjoint
    fine-grained sibling classes from the **same** two active super-class families, while
    re-assigning episode class labels `{0, 1, 2, 3, 4}` and exhibiting 9x Zipfian shot
    imbalance across the 5 classes (`[2, 3, 6, 11, 18]` shots at `scale=1`, `40` demos/task;
    `[6, 9, 18, 33, 54]` shots at `scale=3`, `120` demos/task = `24` mean shots/class).
    Super-class families are strictly disjoint across `train` (36 families), `val` (16 families),
    and `test` (24 families).
    """

    def __init__(self, split: str, device: str | torch.device = "cpu", seed: int = 0):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.device = torch.device(device)
        self.g = torch.Generator(device="cpu").manual_seed(seed)

        proj_gen = torch.Generator(device="cpu").manual_seed(7717)
        orth, _ = torch.linalg.qr(torch.randn(64, 64, generator=proj_gen))
        self.basis = orth.to(self.device)

        split_idx = {"train": 0, "val": 1, "test": 2}[split]
        cls_gen = torch.Generator(device="cpu").manual_seed(90_000 + split_idx * 4099)
        self.n_fams = {"train": 36, "val": 16, "test": 24}[split]
        self.sub_per_fam = 12

        fams = F.normalize(torch.randn(self.n_fams, 48, generator=cls_gen), dim=-1) * 1.45
        subs = F.normalize(torch.randn(self.n_fams, self.sub_per_fam, 48, generator=cls_gen), dim=-1) * 0.65
        self.protos = ((fams.unsqueeze(1) + subs) @ orth[:, :48].T).to(self.device)
        self.noise_basis = orth[:, 48:].to(self.device)

    def sample_chain(self, B: int, n_tasks: int = 2, scale: int = 1) -> list[dict[str, torch.Tensor]]:
        """Return `n_tasks` sequential same-domain 5-way episodes sharing active super-classes.

        Each task dict contains time-major tensors:
          demo_x:   [40*scale, B, 64]  shuffled imbalanced support observations
          demo_y:   [40*scale, B]      support labels in {0..4}
          q_x:      [1, B, 64]         held-out uniform query observation
          q_y:      [1, B]             ground-truth label for `q_x`
          q_rare_x: [1, B, 64]         held-out query from the rarest (2*scale-shot) class
          q_rare_y: [1, B]             ground-truth label for `q_rare_x`
        """
        if n_tasks * 5 > 2 * self.sub_per_fam:
            raise ValueError(f"Requested {n_tasks * 5} classes > {2 * self.sub_per_fam} sibling pool.")
        g = self.g
        base_counts = [2 * scale, 3 * scale, 6 * scale, 11 * scale, 18 * scale]
        seq_len = sum(base_counts)

        fam_idx = torch.argsort(torch.rand(B, self.n_fams, generator=g), dim=-1)[:, :2]
        pool = self.protos[fam_idx.to(self.device)].reshape(B, 2 * self.sub_per_fam, 64)
        ar = torch.arange(B, device=self.device).unsqueeze(-1)
        pool_perm = torch.argsort(torch.rand(B, 2 * self.sub_per_fam, generator=g), dim=-1).to(self.device)
        pool = pool[ar, pool_perm]

        b_idx = torch.arange(B, device=self.device)
        tasks: list[dict[str, torch.Tensor]] = []
        for t_id in range(n_tasks):
            cls_protos = pool[:, t_id * 5 : (t_id + 1) * 5, :]
            shot_perm = torch.argsort(torch.rand(B, 5, generator=g), dim=-1).to(self.device)
            dx_chunks, dy_chunks = [], []
            for rank_i, cnt in enumerate(base_counts):
                lbl = shot_perm[:, rank_i]
                p_lbl = cls_protos[b_idx, lbl]
                n_iso = 0.06 * torch.randn(B, cnt, 64, generator=g).to(self.device)
                n_nuis = (0.10 * torch.randn(B, cnt, 16, generator=g).to(self.device)) @ self.noise_basis.T
                dx_chunks.append(p_lbl.unsqueeze(1) + n_iso + n_nuis)
                dy_chunks.append(lbl.unsqueeze(1).expand(B, cnt))

            dx = torch.cat(dx_chunks, dim=1)
            dy = torch.cat(dy_chunks, dim=1)
            dx = (dx - dx.mean(dim=-1, keepdim=True)) / (dx.std(dim=-1, keepdim=True) + 1e-5)
            t_perm = torch.argsort(torch.rand(B, seq_len, generator=g), dim=-1).to(self.device)
            dx, dy = dx[ar, t_perm], dy[ar, t_perm]

            q_all_lbl = torch.randint(0, 5, (B,), generator=g).to(self.device)
            q_rare_lbl = shot_perm[:, 0]
            q_lbls = torch.stack([q_all_lbl, q_rare_lbl], dim=0)
            q_protos = torch.stack(
                [cls_protos[b_idx, q_all_lbl], cls_protos[b_idx, q_rare_lbl]],
                dim=0,
            )
            qn_iso = 0.06 * torch.randn(2, B, 64, generator=g).to(self.device)
            qn_nuis = (0.10 * torch.randn(2, B, 16, generator=g).to(self.device)) @ self.noise_basis.T
            qx = q_protos + qn_iso + qn_nuis
            qx = (qx - qx.mean(dim=-1, keepdim=True)) / (qx.std(dim=-1, keepdim=True) + 1e-5)

            tasks.append(
                {
                    "demo_x": dx.transpose(0, 1).contiguous(),
                    "demo_y": dy.transpose(0, 1).contiguous(),
                    "q_x": qx[:1].contiguous(),
                    "q_y": q_lbls[:1].contiguous(),
                    "q_rare_x": qx[1:2].contiguous(),
                    "q_rare_y": q_lbls[1:2].contiguous(),
                }
            )
        return tasks
