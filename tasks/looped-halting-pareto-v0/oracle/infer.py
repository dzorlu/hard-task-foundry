"""Domain-agnostic Gated-Delta fast-weight surprise adaptive halting for looped-halting-pareto-v0."""
import torch


def _gd_state_surprise(cur_state: tuple[torch.Tensor, ...], prev_sa: torch.Tensor, prev_sm: torch.Tensor) -> torch.Tensor:
    """Compute per-board max cell relative Gated-Delta fast-weight net write surprise:
      max_{t in grid} 0.5 * (||S_a(s)_t - S_a(s-1)_t||_F / ||S_a(s)_t||_F
                           + ||S_m(s)_t - S_m(s-1)_t||_F / ||S_m(s)_t||_F)
    Strictly 0 at a reasoning fixed point regardless of retention drain or vocabulary permutation.
    """
    sa = cur_state[2][:, 16:].float()
    sm = cur_state[3][:, 16:].float()
    da = (sa - prev_sa).flatten(-2).norm(dim=-1) / sa.flatten(-2).norm(dim=-1).clamp_min(1e-6)
    dm = (sm - prev_sm).flatten(-2).norm(dim=-1) / sm.flatten(-2).norm(dim=-1).clamp_min(1e-6)
    cell_surprise = 0.5 * (da + dm)
    return cell_surprise.max(dim=-1).values


@torch.no_grad()
def adaptive_infer(
    model,
    inputs: torch.Tensor,
    max_segments: int = 64,
    tau: float = 0.095,
    min_segments: int = 6,
    patience: int = 2,
) -> torch.Tensor:
    """Dynamically halt converged puzzles inside each batch using internal Gated-Delta
    fast-weight relative write surprise over `patience` consecutive segments.
    """
    model.eval()
    batch_size, seq_len = inputs.shape
    if max_segments <= 1 or batch_size == 0:
        logits, _ = model(inputs, None)
        return logits.argmax(dim=-1)

    eff_min_seg = min(min_segments, max_segments)
    final_preds = torch.empty((batch_size, seq_len), dtype=torch.long, device=inputs.device)

    active_orig_idx = torch.arange(batch_size, device=inputs.device, dtype=torch.long)
    act_inputs = inputs
    act_state = None
    prev_sa = None
    prev_sm = None
    streak = torch.zeros(batch_size, dtype=torch.int32, device=inputs.device)

    for seg in range(1, max_segments + 1):
        logits, act_state = model(act_inputs, act_state)
        preds = logits.argmax(dim=-1)

        if seg == max_segments:
            final_preds[active_orig_idx] = preds
            break

        cur_sa = act_state[2][:, 16:].float()
        cur_sm = act_state[3][:, 16:].float()

        if prev_sa is not None:
            surprise = _gd_state_surprise(act_state, prev_sa, prev_sm)
            below = surprise <= tau
            streak = torch.where(below, streak + 1, torch.zeros_like(streak))
        prev_sa = cur_sa
        prev_sm = cur_sm

        if seg >= eff_min_seg:
            halt_mask = streak >= patience
            if bool(halt_mask.any().item()):
                halted_orig = active_orig_idx[halt_mask]
                final_preds[halted_orig] = preds[halt_mask]
                keep_mask = ~halt_mask
                if not bool(keep_mask.any().item()):
                    break
                active_orig_idx = active_orig_idx[keep_mask]
                act_inputs = act_inputs[keep_mask]
                act_state = tuple(t[keep_mask] for t in act_state)
                prev_sa = prev_sa[keep_mask]
                prev_sm = prev_sm[keep_mask]
                streak = streak[keep_mask]

    return final_preds
