"""Local verification script for 3D (FSDP2 x CP x TP) + SP + packed cu_seqlens trainer."""
from __future__ import annotations

import json
import torch
import torch.nn.functional as F

from cp_tp_fsdp2_inkling import Sharded3DInkling2Trainer
from inkling2_packed_ref import Inkling2LayerConfig, Inkling2PackedReferenceLayer


def make_packed_cu_seqlens(T: int = 32) -> list[torch.Tensor]:
    return [
        torch.tensor([0, 7, 16, 18, T], dtype=torch.long),
        torch.tensor([0, 9, 15, 25, T], dtype=torch.long),
        torch.tensor([0, T], dtype=torch.long),
        torch.tensor([0, 4, 8, 12, 20, 24, T], dtype=torch.long),
    ]


def main() -> None:
    cfg = Inkling2LayerConfig(seed=2026)
    g = torch.Generator().manual_seed(123)
    B, T = 4, 32
    cu_seqlens = make_packed_cu_seqlens(T)

    bx = torch.randn(B, T, cfg.d_model, generator=g) * 1.8
    bbh = torch.randn(B, T, cfg.num_blocks, cfg.d_model, generator=g)
    btarg = torch.randn(B, T, cfg.d_model, generator=g)

    ref = Inkling2PackedReferenceLayer(cfg)
    full_bytes = sum(p.numel() * p.element_size() for p in ref.parameters())
    ref_out = ref(bx, bbh, cu_seqlens)
    F.mse_loss(ref_out, btarg).backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters()}

    for dp_s, cp_s, tp_s in ((1, 2, 2), (2, 2, 2), (1, 2, 4), (1, 4, 2)):
        world_s = dp_s * cp_s * tp_s
        B_dp = B // dp_s
        T_sp = T // (cp_s * tp_s)

        tr = Sharded3DInkling2Trainer(cfg, dp_size=dp_s, cp_size=cp_s, tp_size=tp_s)
        max_bytes = max(sum(p.numel() * p.element_size() for p in w.parameters()) for w in tr.workers)
        mem_ratio = max_bytes / full_bytes

        outs = tr.forward_all_ranks(bx, bbh, cu_seqlens)
        fwd_diff = 0.0
        for dp_r in range(dp_s):
            for cp_r in range(cp_s):
                for tp_r in range(tp_s):
                    r = (dp_r * cp_s + cp_r) * tp_s + tp_r
                    s0 = (cp_r * tp_s + tp_r) * T_sp
                    exp = ref_out[dp_r * B_dp : (dp_r + 1) * B_dp, s0 : s0 + T_sp, :]
                    fwd_diff = max(fwd_diff, float((exp - outs[r]).abs().max().item()))

        tr.backward_and_reduce_grads(outs, btarg)
        try:
            cgrads = tr.export_full_grads()
            grad_diff = max(float((ref_grads[k] - cgrads[k]).abs().max().item()) for k in ref_grads)
        except Exception as exc:
            grad_diff = float("nan")
            print(f"Mesh ({dp_s},{cp_s},{tp_s}) export_full_grads error: {exc}")

        try:
            sd = tr.export_full_state_dict()
            sd_ok = all(sd[k].shape == v.shape for k, v in ref.state_dict().items())
        except Exception as exc:
            sd_ok = False
            print(f"Mesh ({dp_s},{cp_s},{tp_s}) export_full_state_dict error: {exc}")

        print(
            json.dumps(
                {
                    "mesh": [dp_s, cp_s, tp_s],
                    "mem_ratio": round(mem_ratio, 4),
                    "cap": round((1.0 / world_s) * 1.08, 4),
                    "out_shape": list(outs[0].shape),
                    "fwd_max_diff": round(fwd_diff, 7),
                    "grad_max_diff": round(grad_diff, 7) if grad_diff == grad_diff else "ERR",
                    "sd_shapes_ok": sd_ok,
                }
            )
        )


if __name__ == "__main__":
    main()
