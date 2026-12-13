"""Local parity & memory-sharding checker for inkling2-tp-fsdp2-shard-v0."""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from inkling2_reference_layer import Inkling2LayerConfig, Inkling2ReferenceLayer
from tp_fsdp2_inkling import ShardedInkling2Trainer


def main():
    cfg = Inkling2LayerConfig(seed=42)
    ref = Inkling2ReferenceLayer(cfg)
    full_bytes = sum(p.numel() * p.element_size() for p in ref.parameters())

    g = torch.Generator().manual_seed(100)
    x = torch.randn(4, 12, cfg.d_model, generator=g) * 1.4
    bh = torch.randn(4, 12, cfg.num_blocks, cfg.d_model, generator=g)
    target = torch.randn(4, 12, cfg.d_model, generator=g)

    y_ref = ref(x, bh)
    F.mse_loss(y_ref, target).backward()

    trainer = ShardedInkling2Trainer(cfg, dp_size=2, tp_size=2)
    max_worker_bytes = max(sum(p.numel() * p.element_size() for p in w.parameters()) for w in trainer.workers)
    outs = trainer.forward_all_ranks(x, bh)
    y_sharded = torch.cat((outs[0], outs[2]), dim=0)
    fwd_diff = float((y_ref - y_sharded).abs().max().item())

    trainer.backward_and_reduce_grads(outs, target)
    grads = trainer.export_full_grads()
    max_grad_diff = max(
        float((p.grad - grads[n]).abs().max().item()) if p.grad.shape == grads[n].shape else 999.0
        for n, p in ref.named_parameters()
    )

    print(
        json.dumps(
            {
                'mesh': [2, 2],
                'per_rank_mem_ratio': round(max_worker_bytes / full_bytes, 4),
                'fwd_max_abs_diff': round(fwd_diff, 7),
                'grad_max_abs_diff': round(max_grad_diff, 7),
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
