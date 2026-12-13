"""Local validation and baseline benchmark for mdlarc_hs.

Compares the active workspace implementation against the `pass0_draft_only`
heuristic baseline on training step latency, saved autograd activation memory,
packed cu_seqlens equivalence, and greedy multi-token decoding efficiency.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdlarc_hs import (  # noqa: E402
    END_PAIR_TOKEN_ID,
    LoopedMTPConfig,
    LoopedMTPModel,
    collate_episodes,
    compute_positions_3d,
    encode_context,
    pass0_draft_only_decode,
    speculative_decode,
    train_mtp_step,
)


def _make_dev_episodes(seed: int = 17, count: int = 8) -> List[Tuple[torch.Tensor, int]]:
    gen = torch.Generator().manual_seed(seed)
    episodes: List[Tuple[torch.Tensor, int]] = []
    for _ in range(count):
        step = int(torch.randint(1, 3, (1,), generator=gen).item())
        demos = []
        for _ in range(2):
            gi = torch.randint(0, 6, (4, 4), generator=gen)
            anc = int(gi[0, 0].item())
            go = [[(anc + step * (r + c + 1)) % 6 for c in range(4)] for r in range(4)]
            demos.append({"input": gi.tolist(), "output": go})
        gt = torch.randint(0, 6, (4, 4), generator=gen)
        t_anc = int(gt[0, 0].item())
        to = [[(t_anc + step * (r + c + 1)) % 6 for c in range(4)] for r in range(4)]
        episodes.append(encode_context(demos, {"input": gt.tolist(), "output": to}))
    return episodes


def _measure_saved_autograd_mb(model: LoopedMTPModel, batch: Dict[str, object]) -> float:
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    batch_ptrs = {v.untyped_storage().data_ptr() for v in batch.values() if torch.is_tensor(v)}
    ignore = param_ptrs | batch_ptrs
    seen: set[int] = set()
    total_bytes = 0

    def pack_hook(t: torch.Tensor) -> torch.Tensor:
        nonlocal total_bytes
        ptr = t.untyped_storage().data_ptr()
        if ptr not in ignore and ptr not in seen:
            seen.add(ptr)
            total_bytes += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
        train_mtp_step(model, None, batch)
    return total_bytes / (1024.0 * 1024.0)


@torch.no_grad()
def _uncached_reference_greedy(model: LoopedMTPModel, prompts: List[List[int]], max_new_tokens: int, device: torch.device) -> List[List[int]]:
    model.eval()
    out_seqs: List[List[int]] = []
    for prompt in prompts:
        seq = list(prompt)
        sep_idx = len(prompt) - 1
        for _ in range(max_new_tokens):
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            pos = compute_positions_3d(inp)
            logits = model(
                inp,
                sep_indices=torch.tensor([sep_idx], dtype=torch.int32, device=device),
                positions_3d=pos,
                compute_mtp_loss=False,
                return_logits=True,
            )["logits"]
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            seq.append(nxt)
            if nxt == END_PAIR_TOKEN_ID:
                break
        out_seqs.append(seq)
    return out_seqs


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Step-0 pretrained retrofit & packed cu_seqlens equivalence check
    cfg = LoopedMTPConfig(
        vocab_size=1024,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_layers=4,
        n_predict=4,
        loop_iterations=3,
        loop_start_layer=1,
        loop_end_layer=3,
        loop_hs=True,
        loop_exit_weight=0.25,
    )
    train_eps = _make_dev_episodes(seed=17, count=8)
    eval_eps = _make_dev_episodes(seed=29, count=4)
    b_pad = collate_episodes(train_eps, packed=False, device=device)
    b_pak = collate_episodes(train_eps, packed=True, device=device)

    torch.manual_seed(7)
    plain = LoopedMTPModel(replace(cfg, loop_hs=False)).to(device)
    plain.loop_input_scale.data.fill_(0.3)
    model = LoopedMTPModel(cfg).to(device)
    model.load_state_dict(plain.state_dict(), strict=False)

    plain.eval()
    model.eval()
    with torch.no_grad():
        ref0 = plain(**b_pad)["logits"][b_pad["attention_mask"]]
        pak0 = model(**b_pak)["logits"]
        step0_diff = float((ref0 - pak0).abs().max().item())

    # 2. Measure saved autograd memory & adapt for 20 steps so MTP heads learn grid patterns
    saved_mb = _measure_saved_autograd_mb(model, b_pad)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    t0 = time.perf_counter()
    last_metrics = {}
    for _ in range(20):
        last_metrics = train_mtp_step(model, opt, b_pad)
    if device.type == "cuda":
        torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # 3. Benchmark active speculative_decode vs pass0_draft_only_decode baseline
    prompts = [toks[: sep + 1].tolist() for toks, sep in eval_eps]
    gt_greedy = _uncached_reference_greedy(model, prompts, max_new_tokens=20, device=device)
    cand_stats = speculative_decode(model, prompts, max_new_tokens=20, block_size=4, device=device, return_stats=True)
    pass0_stats = pass0_draft_only_decode(model, prompts, max_new_tokens=20, device=device, return_stats=True)

    cand_exact = sum(a == b for a, b in zip(cand_stats.sequences, gt_greedy)) / len(gt_greedy)
    pass0_exact = sum(a == b for a, b in zip(pass0_stats.sequences, gt_greedy)) / len(gt_greedy)

    print(f"[val] device={device} | step0_packed_diff={step0_diff:.2e} | train_loss={last_metrics['loss']:.4f}")
    print(f"[val] train_step_ms={step_ms:.2f} | saved_autograd_mb={saved_mb:.2f}")
    print(
        f"[val] candidate_decode : exact_parity={cand_exact:.2f} | "
        f"tok_per_verify={cand_stats.tokens_per_verify:.2f} | block_evals={cand_stats.block_evaluations} | "
        f"ms={cand_stats.elapsed_ms:.2f}"
    )
    print(
        f"[val] pass0_draft_only : exact_parity={pass0_exact:.2f} | "
        f"tok_per_verify={pass0_stats.tokens_per_verify:.2f} | block_evals={pass0_stats.block_evaluations} | "
        f"ms={pass0_stats.elapsed_ms:.2f}"
    )

    assert step0_diff <= 2e-5, f"Step-0 pretrained equivalence violated: {step0_diff}"
    assert cand_exact == 1.0, f"Greedy decoding parity violated: {cand_exact}"


if __name__ == "__main__":
    main()
