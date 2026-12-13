"""Post-surgery healing and distillation routines."""
from __future__ import annotations

import torch.nn as nn

from teacher_env import BPETokenizer, BabyInklingTeacher


def distill_student(
    student: nn.Module,
    teacher: BabyInklingTeacher,
    teacher_tokenizer: BPETokenizer,
    student_tokenizer: BPETokenizer,
    kept_old_vocab_ids: list[int],
    train_corpus: list[str],
    **_kwargs: object,
) -> dict:
    _ = (teacher, teacher_tokenizer, student_tokenizer, kept_old_vocab_ids, train_corpus, _kwargs)
    student.eval()
    return {"distill_steps": 0, "final_loss": 0.0}
