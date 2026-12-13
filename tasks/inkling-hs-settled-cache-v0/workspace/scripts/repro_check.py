"""Agent-visible baseline comparison & invariant validator for Compact Inkling-HS (`./val.sh`)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from inkling_hs.config import CompactHSConfig
from inkling_hs.data import (
    count_reachable_tensor_elements,
    pack_token_sequences,
    sample_packed_pointer_chains,
)
from inkling_hs.model import CompactInklingHS


def make_public_cfg(policy: str = "settled_1x", ffn_mode: str = "moe") -> CompactHSConfig:
    return CompactHSConfig(
        name=f"pub_{policy}_{ffn_mode}",
        prelude_layer_ids=(0, 1),
        core_layer_ids=(2, 3, 5),
        coda_layer_ids=(6, 7),
        ffn_mode=ffn_mode,
        num_experts=4,
        top_k=2,
        dense_concat_k=2,
        vocab_size=64,
        n_lanes=4,
        delta_rows=6,
        delta_dim=24,
        default_passes=4,
        delta_stop_tau=0.06,
        cache_policy=policy,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_rel=8,
        rel_extent=28,
        sliding_window=6,
        local_source_ids=(0, 2, 3, 4, 6),
        sconv_kernel_size=4,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.1,
        moe_hidden_dim=32,
        route_scale=4.0,
    )


def init_probe_weights(model: CompactInklingHS) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "sconv" in name or "rel_logits_proj" in name or "attn_sink_proj" in name:
                torch.nn.init.normal_(p, std=0.15)
    model._snapshot_row_norm_targets()


def benchmark_cache_policies() -> None:
    torch.manual_seed(42)
    base_cfg = make_public_cfg("settled_1x", "moe")
    base_model = CompactInklingHS(base_cfg).float().eval()
    init_probe_weights(base_model)
    base_sd = base_model.state_dict()

    docs = [
        [3, 9, 14, 21, 5, 18, 27, 11, 30, 8, 12, 41, 17, 6, 33],
        [7, 2, 19, 25, 4, 16, 22, 38, 10],
    ]
    tokens, positions = pack_token_sequences(docs)[0]  # T=24 (> 4x sliding_window=6)

    print("=== 1. Multi-Turn Cache Footprint & Step Latency (T=24 across 2 packed docs, W=6, K=4) ===")
    for pol in ("naive_per_pass", "static_pass0_yoco", "settled_1x"):
        m = CompactInklingHS(replace(base_cfg, cache_policy=pol)).float().eval()
        m.load_state_dict(base_sd)

        t0 = time.perf_counter()
        caches = m.make_inference_caches()
        step_logits = []
        for s, e in [(0, 6), (6, 12), (12, 13), (13, 15), (15, 16), (16, 24)]:
            lg, _, _ = m.prefill_or_decode_step(tokens[s:e], positions[s:e], caches, max_passes=4)
            step_logits.append(lg)
        cat_lg = torch.cat(step_logits, dim=0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        elems = count_reachable_tensor_elements(caches)

        c_1tok = m.make_inference_caches()
        lg_1tok = torch.cat(
            [m.prefill_or_decode_step(tokens[t : t + 1], positions[t : t + 1], c_1tok, max_passes=4)[0] for t in range(len(tokens))],
            dim=0,
        )
        with torch.no_grad():
            par_rep = m(tokens, positions, num_passes=4, use_settled_replay=True)
        chunk_vs_1tok = (cat_lg - lg_1tok).abs().max().item()
        rep_vs_1tok = (par_rep - lg_1tok).abs().max().item()
        print(
            f"  policy={pol:18s} | cache_elems={elems:6d} | time={dt_ms:6.2f} ms "
            f"| chunk_vs_1tok_diff={chunk_vs_1tok:.3e} | replay_vs_1tok_diff={rep_vs_1tok:.3e}"
        )


def verify_physical_invariants() -> None:
    torch.manual_seed(17)
    cfg = make_public_cfg("settled_1x", "moe")
    model = CompactInklingHS(cfg).float().eval()
    init_probe_weights(model)

    print("\n=== 2. Physical & Architectural Invariants ===")
    doc_a = [4, 11, 7, 19, 23, 8]
    doc_b1 = [12, 5, 29, 3, 17, 31, 9]
    doc_b2 = [44, 51, 2, 60, 13, 48, 21]
    t_ab1, p_ab1 = pack_token_sequences([doc_a, doc_b1])[0]
    t_ab2, p_ab2 = pack_token_sequences([doc_a, doc_b2])[0]
    t_b1, p_b1 = pack_token_sequences([doc_b1])[0]

    with torch.no_grad():
        st_ab1 = model.forward_stages(t_ab1, p_ab1, num_passes=4, use_settled_replay=True)
        st_ab2 = model.forward_stages(t_ab2, p_ab2, num_passes=4, use_settled_replay=True)
        st_b1 = model.forward_stages(t_b1, p_b1, num_passes=4, use_settled_replay=True)

    n_a = len(doc_a)
    future_bleed = (st_ab1["final_hidden"][:n_a] - st_ab2["final_hidden"][:n_a]).abs().max().item()
    past_bleed = (st_ab1["final_hidden"][n_a:] - st_b1["final_hidden"]).abs().max().item()
    assert future_bleed <= 1e-5 and past_bleed <= 1e-5, f"Doc bleed: {future_bleed}, {past_bleed}"

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        st_bf16 = model.forward_stages(t_b1, p_b1, num_passes=3, use_settled_replay=False)
    assert st_bf16["S_attn"].dtype == torch.float32 and st_bf16["S_mlp"].dtype == torch.float32

    caches_stop = model.make_inference_caches()
    _, p_stop, _ = model.prefill_or_decode_step(
        t_b1[:4], p_b1[:4], caches_stop, max_passes=6, stop_on_delta_s=True, tau=10.0
    )
    assert p_stop >= 2, f"Adaptive halting ran fewer than 2 passes: {p_stop}"

    m_rn = CompactInklingHS(cfg).float()
    init_wq = m_rn.core[0].attn.wq_du.weight.data.norm(dim=-1).clone()
    init_w13 = m_rn.core[0].ffn.w13.data.norm(dim=-1).clone()
    init_hc = m_rn.core[0].hc_attn.W_a.data.clone()
    with torch.no_grad():
        for p in m_rn.parameters():
            p.mul_(1.5)
        m_rn.core[0].ffn.w13.data[0, 0, 0].mul_(2.2)
    m_rn.project_row_norms()
    wq_err = (m_rn.core[0].attn.wq_du.weight.data.norm(dim=-1) - init_wq).abs().max().item()
    w13_err = (m_rn.core[0].ffn.w13.data.norm(dim=-1) - init_w13).abs().max().item()
    hc_diff = (m_rn.core[0].hc_attn.W_a.data - 1.5 * init_hc).abs().max().item()
    assert wq_err <= 1e-5 and w13_err <= 1e-5 and hc_diff <= 1e-6

    rng = np.random.default_rng(7)
    toks, pos, q_idx, _, y_hop3 = sample_packed_pointer_chains(8, rng)
    m_train = CompactInklingHS(replace(cfg, prelude_layer_ids=(), core_layer_ids=(5,), coda_layer_ids=())).float()
    m_train.pass_checkpointing = False
    loss = F.cross_entropy(m_train(toks, pos, num_passes=4, use_settled_replay=True)[q_idx], y_hop3)
    loss.backward()
    assert torch.isfinite(loss)
    print(
        f"  causality_max_diff={max(future_bleed, past_bleed):.2e} | bf16_S_dtype={st_bf16['S_attn'].dtype} "
        f"| min_halt_passes={p_stop} | row_norm_err={max(wq_err, w13_err):.2e} | sample_multihop_loss={loss.item():.4f}"
    )


if __name__ == "__main__":
    benchmark_cache_policies()
    verify_physical_invariants()
