"""Stage-aligned hidden-transport + sliced-vocab KL healing distillation."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from teacher_env import BPETokenizer, BabyInklingTeacher
from .student_io import CompactBabyModel


@torch.no_grad()
def _transport_calibrate_readout(
    student: CompactBabyModel,
    cached_docs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ridge_lambda: float = 0.5,
) -> None:
    """
    Solves the ridge-regularized final-hidden linear transport map `H_student @ A ≈ H_teacher`
    (`A = (H_s^T W H_s + lambda I)^{-1} (H_s^T W H_t + lambda I)`) and updates `W_head <- W_head @ A^T`.
    """
    student.eval()
    hs_chunks: list[torch.Tensor] = []
    ht_chunks: list[torch.Tensor] = []
    w_chunks: list[torch.Tensor] = []

    for s_seq, t_final, _ in cached_docs:
        h_s = student.forward_stages(s_seq)["final_hidden"].float()
        wt = torch.ones(h_s.shape[0], dtype=torch.float32, device=h_s.device)
        tail_n = min(8, h_s.shape[0])
        wt[-tail_n:] = 10.0
        hs_chunks.append(h_s)
        ht_chunks.append(t_final.float())
        w_chunks.append(wt)

    Hs = torch.cat(hs_chunks, dim=0)
    Ht = torch.cat(ht_chunks, dim=0)
    W_tok = torch.cat(w_chunks, dim=0).unsqueeze(-1)

    HsW = Hs * W_tok
    D = Hs.shape[1]
    eye = torch.eye(D, dtype=torch.float32, device=Hs.device)
    A = torch.linalg.solve(HsW.T @ Hs + ridge_lambda * eye, HsW.T @ Ht + ridge_lambda * eye)
    w_healed = student.lm_head.weight.detach().float() @ A.T
    student.lm_head.weight.data.copy_(w_healed.to(student.lm_head.weight.dtype))


def distill_student(
    student: CompactBabyModel,
    teacher: BabyInklingTeacher,
    teacher_tokenizer: BPETokenizer,
    student_tokenizer: BPETokenizer,
    kept_old_vocab_ids: list[int],
    train_corpus: list[str],
    *,
    steps: int = 12,
    batch_size: int = 6,
    temperature: float = 1.5,
) -> dict:
    _ = teacher_tokenizer
    device = next(student.parameters()).device
    teacher = teacher.to(device).eval()
    kept_idx = torch.tensor(kept_old_vocab_ids, dtype=torch.long, device=device)

    bos_s = student_tokenizer.bos_token_id
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for doc in train_corpus[:96]:
        if not doc:
            continue
        s_ids = [bos_s] + student_tokenizer.encode(doc)
        if len(s_ids) < 2:
            continue
        t_ids = [kept_old_vocab_ids[sid] for sid in s_ids]
        pairs.append(
            (
                torch.tensor(s_ids, dtype=torch.long, device=device),
                torch.tensor(t_ids, dtype=torch.long, device=device),
            )
        )

    if not pairs:
        student.eval()
        return {"distill_steps": 0, "final_loss": 0.0}

    cached_targets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for s_seq, t_seq in pairs:
            t_final = teacher.forward_stages(t_seq)["final_hidden"].detach()
            t_raw_sliced = teacher.lm_head(t_final).float().index_select(-1, kept_idx)
            if teacher.logit_softcap > 0:
                t_soft_sliced = (teacher.logit_softcap * torch.tanh(t_raw_sliced / teacher.logit_softcap)).detach()
            else:
                t_soft_sliced = t_raw_sliced.detach()
            cached_targets.append((s_seq, t_final, t_soft_sliced))

    # Step 0: Closed-form hidden-state transport healing of sliced readout head
    _transport_calibrate_readout(student, cached_targets, ridge_lambda=0.5)

    if steps <= 0:
        student.eval()
        return {"distill_steps": 0, "final_loss": 0.0}

    # Precompute frozen student final_hidden once so readout KL polishing runs in < 0.2s!
    student.eval()
    cached_h: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for s_seq, _, t_soft_sliced in cached_targets:
            h_s = student.forward_stages(s_seq)["final_hidden"].detach()
            cached_h.append((h_s, t_soft_sliced))

    opt = torch.optim.AdamW(student.lm_head.parameters(), lr=1.5e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-4)

    last_loss = 0.0
    n_docs = len(cached_h)
    t_sq = temperature * temperature

    for step in range(steps):
        opt.zero_grad()
        total_loss = torch.tensor(0.0, device=device)
        for b_i in range(batch_size):
            h_s, t_soft_sliced = cached_h[(step * batch_size + b_i) % n_docs]
            s_logits = student.lm_head(h_s).float()
            if student.logit_softcap > 0:
                s_logits = student.logit_softcap * torch.tanh(s_logits / student.logit_softcap)

            t_logp = F.log_softmax(t_soft_sliced / temperature, dim=-1)
            s_logp = F.log_softmax(s_logits / temperature, dim=-1)
            kl_all = F.kl_div(s_logp, t_logp, log_target=True, reduction="none").sum(dim=-1)

            weights = torch.ones_like(kl_all)
            tail_n = min(8, kl_all.shape[0])
            weights[-tail_n:] = 6.0
            kl_loss = ((kl_all * weights).sum() / weights.sum()) * t_sq
            total_loss = total_loss + kl_loss / float(batch_size)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(student.lm_head.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(total_loss.item())

    student.eval()
    return {"distill_steps": steps, "final_loss": round(last_loss, 5)}
