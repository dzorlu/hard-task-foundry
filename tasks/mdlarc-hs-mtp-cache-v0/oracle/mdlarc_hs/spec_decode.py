"""Highway settled-cache multi-token speculative verification and rollback decoding."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Sequence, Union

import torch

from .config import (
    END_PAIR_TOKEN_ID,
    build_demo_mask,
    compute_positions_3d,
    derive_initial_state_from_prompt,
    grid_update,
    left_pad_sequences,
    speculative_grid_positions,
)


@dataclass
class DecodeStats:
    sequences: List[List[int]]
    emitted_tokens: int
    verify_forwards: int
    block_evaluations: int
    accepted_drafts: int
    proposed_drafts: int
    elapsed_ms: float

    @property
    def tokens_per_verify(self) -> float:
        return float(self.emitted_tokens) / max(1, self.verify_forwards)


@torch.no_grad()
def speculative_decode(
    model,
    prompts: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 64,
    block_size: int = 4,
    device: Optional[torch.device] = None,
    return_stats: bool = False,
) -> Union[List[List[int]], DecodeStats]:
    """Settled-KV multi-token MTP draft + greedy main-head verification with exact state rollback."""
    if block_size < 1:
        raise ValueError("block_size must be >= 1.")
    was_training = model.training
    model.eval()
    t0 = time.perf_counter()
    try:
        dev = next(model.parameters()).device if device is None else torch.device(device)
        token_limit = max(0, int(max_new_tokens))
        if hasattr(model, "reset_decode_counters"):
            model.reset_decode_counters()
        if token_limit == 0:
            seqs = [list(p) for p in prompts]
            stats = DecodeStats(seqs, 0, 0, 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
            return stats if return_stats else seqs

        prompt_ids, prompt_mask = left_pad_sequences(prompts, END_PAIR_TOKEN_ID, device=dev)
        B, prompt_len = prompt_ids.shape
        prompt_pos = compute_positions_3d(prompt_ids, prompt_mask)
        initial_state, finished = derive_initial_state_from_prompt(prompt_ids, prompt_pos)

        width = min(int(block_size), 1 + len(model.lm_head_mtp))
        capacity = prompt_len + token_limit + width + 2

        full_mask = torch.zeros((B, capacity), dtype=torch.bool, device=dev)
        full_mask[:, :prompt_len] = prompt_mask
        full_demo_mask = None
        if model.config.split_target_demo_attention:
            full_demo_mask = torch.zeros((B, capacity), dtype=torch.bool, device=dev)
            full_demo_mask[:, :prompt_len] = build_demo_mask(prompt_pos, prompt_mask)

        prefill = model.forward_generate(
            prompt_ids,
            past_key_values=None,
            positions_3d=prompt_pos,
            attention_mask=prompt_mask,
            return_hidden_states=(width > 1),
        )
        cache = tuple(
            (
                torch.cat((k, k.new_zeros((B, k.size(1), capacity - prompt_len, k.size(-1)))), dim=2),
                torch.cat((v, v.new_zeros((B, v.size(1), capacity - prompt_len, v.size(-1)))), dim=2),
            )
            for k, v in prefill["past_key_values"]
        )

        verify_calls = 0
        total_emitted = 0
        total_accepted = 0
        total_proposed = 0

        if width == 1:
            generated = torch.full((B, token_limit), END_PAIR_TOKEN_ID, dtype=torch.long, device=dev)
            logits = prefill["logits"]
            grid_state = initial_state.clone()
            cur_finished = finished.clone()
            for step_i in range(token_limit):
                if bool(cur_finished.all()):
                    break
                active_now = int((~cur_finished).long().sum().item())
                next_tok = torch.where(
                    cur_finished,
                    torch.full((B,), END_PAIR_TOKEN_ID, dtype=torch.long, device=dev),
                    logits[:, -1].argmax(dim=-1),
                )
                generated[:, step_i] = next_tok
                total_emitted += active_now
                cur_finished = cur_finished | (next_tok == END_PAIR_TOKEN_ID)
                if step_i + 1 >= token_limit or bool(cur_finished.all()):
                    verify_calls += active_now
                    break
                grid_state, tok_pos = grid_update(grid_state, next_tok)
                slot = prompt_len + step_i
                full_mask[:, slot] = ~cur_finished
                step_out = model.forward_verify(
                    input_ids=next_tok.unsqueeze(1),
                    past_key_values=cache,
                    positions_3d=tok_pos.unsqueeze(1),
                    attention_mask=full_mask,
                    cache_position=torch.tensor([slot], dtype=torch.long, device=dev),
                    demo_attention_mask=full_demo_mask,
                )
                verify_calls += active_now
                logits = step_out["logits"]
        else:
            generated = torch.full((B, token_limit + width), END_PAIR_TOKEN_ID, dtype=torch.long, device=dev)
            pending = torch.where(
                finished,
                torch.full((B,), END_PAIR_TOKEN_ID, dtype=torch.long, device=dev),
                prefill["logits"][:, -1].argmax(dim=-1),
            )
            generated[:, 0] = pending
            emitted = (~finished).long()
            total_emitted += int(emitted.sum().item())
            cur_finished = finished | (pending == END_PAIR_TOKEN_ID) | (emitted >= token_limit)
            cache_lengths = torch.full((B,), prompt_len, dtype=torch.long, device=dev)
            grid_state = initial_state.clone()
            anchor = prefill["hidden_states"][:, -1].clone()

            if total_emitted > 0 and bool(cur_finished.all()):
                verify_calls += total_emitted

            while not bool(cur_finished.all()):
                active = ~cur_finished
                active_count = int(active.long().sum().item())

                draft = model.predict_mtp(anchor)[:, : width - 1]
                tokens = torch.cat([pending[:, None], draft], dim=1)
                slots = cache_lengths[:, None] + torch.arange(width, device=dev, dtype=torch.long)[None, :]
                grid_states, positions = speculative_grid_positions(grid_state, tokens)

                key_valid = active[:, None] & (tokens != END_PAIR_TOKEN_ID).long().cumprod(dim=1).bool()
                key_valid = torch.where(cur_finished[:, None], full_mask.gather(1, slots), key_valid)
                full_mask.scatter_(1, slots, key_valid)

                verified = model.forward_verify(
                    input_ids=tokens,
                    positions_3d=positions,
                    past_key_values=cache,
                    attention_mask=full_mask,
                    cache_position=slots,
                    demo_attention_mask=full_demo_mask,
                )
                verify_calls += active_count
                total_proposed += active_count * (width - 1)

                targets = verified["logits"].argmax(dim=-1)
                accepted = (draft == targets[:, :-1]).long().cumprod(dim=1).sum(dim=1)
                correction = targets.gather(1, accepted[:, None]).squeeze(1)
                outgoing = torch.cat([draft, correction[:, None]], dim=1).scatter(
                    1, accepted[:, None], correction[:, None]
                )

                cols = torch.arange(width, device=dev)[None, :]
                is_end = outgoing == END_PAIR_TOKEN_ID
                before_end = (is_end.long().cumsum(dim=1) - is_end.long()) == 0
                valid_emit = (
                    active[:, None]
                    & (cols <= accepted[:, None])
                    & before_end
                    & (cols < (token_limit - emitted)[:, None])
                )
                write_slots = torch.where(active[:, None], emitted[:, None] + cols, token_limit + cols)
                generated.scatter_(1, write_slots, torch.where(valid_emit, outgoing, END_PAIR_TOKEN_ID))
                step_emitted = valid_emit.long().sum(dim=1)
                emitted = emitted + step_emitted
                total_emitted += int(step_emitted.sum().item())
                total_accepted += int((accepted * active.long()).sum().item())
                cur_finished = cur_finished | (valid_emit & is_end).any(dim=1) | (emitted >= token_limit)

                advance = torch.where(active, accepted + 1, torch.zeros_like(accepted))
                cache_lengths = cache_lengths + advance
                full_mask = full_mask & (torch.arange(capacity, device=dev)[None, :] < cache_lengths[:, None])

                next_anchor = (
                    verified["hidden_states"]
                    .gather(1, accepted[:, None, None].expand(-1, 1, model.config.d_model))
                    .squeeze(1)
                )
                next_grid = grid_states.gather(1, (accepted + 1)[:, None, None].expand(-1, 1, 3)).squeeze(1)
                anchor = torch.where(active[:, None], next_anchor, anchor)
                grid_state = torch.where(active[:, None], next_grid, grid_states[:, 0])
                pending = torch.where(cur_finished, torch.full_like(correction, END_PAIR_TOKEN_ID), correction)

        results: List[List[int]] = []
        for prompt, row in zip(prompts, generated[:, :token_limit].tolist()):
            if END_PAIR_TOKEN_ID in row:
                row = row[: row.index(END_PAIR_TOKEN_ID) + 1]
            results.append(list(prompt) + row)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        blk_evals = int(getattr(model, "decode_block_evaluations", 0))
        stats = DecodeStats(
            sequences=results,
            emitted_tokens=total_emitted,
            verify_forwards=max(1, verify_calls),
            block_evaluations=blk_evals,
            accepted_drafts=total_accepted,
            proposed_drafts=total_proposed,
            elapsed_ms=elapsed_ms,
        )
        return stats if return_stats else results
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def pass0_draft_only_decode(
    model,
    prompts: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 64,
    device: Optional[torch.device] = None,
    return_stats: bool = False,
) -> Union[List[List[int]], DecodeStats]:
    """Competing fast heuristic baseline: decode using only 1 loop pass (skips full K-loop verification)."""
    fast_model = model.clone_with_loop_iterations(1)
    return speculative_decode(
        fast_model,
        prompts,
        max_new_tokens=max_new_tokens,
        block_size=1,
        device=device,
        return_stats=return_stats,
    )
