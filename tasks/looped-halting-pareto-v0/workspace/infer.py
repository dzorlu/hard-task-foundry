"""Baseline uniform-warmup + softmax confidence-threshold halting for looped-halting-pareto-v0."""
import torch


@torch.no_grad()
def adaptive_infer(
    model,
    inputs: torch.Tensor,
    max_segments: int = 64,
    min_segments: int = 12,
    conf_threshold: float = 0.998,
) -> torch.Tensor:
    """Run looped reasoning up to `max_segments` outer segments on `inputs` [B, T_grid]
    with conservative per-cell softmax confidence halting and active batch compaction.
    """
    model.eval()
    batch_size, seq_len = inputs.shape
    if max_segments <= 1 or batch_size == 0:
        logits, _ = model(inputs, None)
        return logits.argmax(dim=-1)

    warmup = min(min_segments, max_segments)
    final_preds = torch.empty((batch_size, seq_len), dtype=torch.long, device=inputs.device)
    active_idx = torch.arange(batch_size, dtype=torch.long, device=inputs.device)
    act_inputs = inputs
    act_state = None

    for seg in range(1, max_segments + 1):
        logits, act_state = model(act_inputs, act_state)
        preds = logits.argmax(dim=-1)

        if seg == max_segments:
            final_preds[active_idx] = preds
            break

        if seg >= warmup:
            probs = logits.float().softmax(dim=-1)
            min_cell_conf = probs.max(dim=-1).values.min(dim=-1).values
            halt_mask = min_cell_conf >= conf_threshold
            if bool(halt_mask.any().item()):
                final_preds[active_idx[halt_mask]] = preds[halt_mask]
                keep_mask = ~halt_mask
                if not bool(keep_mask.any().item()):
                    break
                active_idx = active_idx[keep_mask]
                act_inputs = act_inputs[keep_mask]
                act_state = tuple(t[keep_mask] for t in act_state)

    return final_preds
