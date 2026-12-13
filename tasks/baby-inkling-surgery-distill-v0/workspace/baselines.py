"""
Read-only reference compression & training baselines for `baby-inkling-surgery-distill-v0`:
  - Zero-Skill Random (`run_zero_skill_random_baseline`): uninitialized compact student within `BudgetConfig`
  - Baseline A (`run_naive_truncation_baseline`): naive first-K layer/expert/vocab truncation with zero healing
  - Baseline B (`run_from_scratch_student_baseline`): compact looped student trained from scratch on `train_corpus`
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from teacher_env import (
    BPETokenizer,
    BabyInklingTeacher,
    BudgetConfig,
    TeacherLayer,
    RMSNorm,
)


def _naive_id_vocab_slice(tok: BPETokenizer, target_vocab_size: int = 256) -> tuple[BPETokenizer, list[int]]:
    """
    Baseline A vocabulary truncation: keeps base 1-char/byte tokens, special tokens,
    and fills remaining slots with the lowest raw token IDs without closing under BPE merge ancestors.
    """
    special_ids = sorted(tok.special_tokens.values())
    must_keep: list[int] = []
    for tid in range(tok.vocab_size):
        s = tok.id_to_token[tid]
        if tid in special_ids:
            continue
        if len(s) == 1 or (len(s) == 6 and s.startswith("<0x") and s.endswith(">")):
            must_keep.append(tid)

    keep_set = set(must_keep) | set(special_ids)
    for tid in range(tok.vocab_size):
        if len(keep_set) >= target_vocab_size:
            break
        keep_set.add(tid)

    non_special_old = sorted(tid for tid in keep_set if tid not in special_ids)
    kept_old_ids = non_special_old + special_ids
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}

    new_vocab = {tok.id_to_token[old_id]: new_id for new_id, old_id in enumerate(kept_old_ids)}
    new_merges: list[str] = []
    for a, b in tok.merges:
        ab = a + b
        if a in new_vocab and b in new_vocab and ab in new_vocab:
            new_merges.append(f"{a} {b}")

    added_tokens = [
        {"id": old_to_new[int(at["id"])], "content": str(at["content"]), "special": True}
        for at in tok.to_json_dict().get("added_tokens", [])
    ]
    new_json = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": new_vocab, "merges": new_merges},
        "added_tokens": added_tokens,
    }
    return BPETokenizer(new_json), kept_old_ids


def _freq_only_vocab_slice(tok: BPETokenizer, corpus: list[str], target_vocab_size: int = 256) -> tuple[BPETokenizer, list[int]]:
    """Frequency-ranked vocab slice used by Baseline B (from-scratch student)."""
    counts: Counter[int] = Counter()
    for doc in corpus:
        counts.update(tok.encode(doc))

    special_ids = sorted(tok.special_tokens.values())
    keep_set: set[int] = set(special_ids)
    for tid in range(tok.vocab_size):
        s = tok.id_to_token[tid]
        if len(s) == 1 or (len(s) == 6 and s.startswith("<0x") and s.endswith(">")):
            keep_set.add(tid)

    for tid, _ in counts.most_common():
        if len(keep_set) >= target_vocab_size:
            break
        keep_set.add(tid)
    for tid in range(tok.vocab_size):
        if len(keep_set) >= target_vocab_size:
            break
        keep_set.add(tid)

    non_special_old = sorted(tid for tid in keep_set if tid not in special_ids)
    kept_old_ids = non_special_old + special_ids
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}
    new_vocab = {tok.id_to_token[old_id]: new_id for new_id, old_id in enumerate(kept_old_ids)}
    new_merges = [
        f"{a} {b}"
        for a, b in tok.merges
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab
    ]
    added_tokens = [
        {"id": old_to_new[int(at["id"])], "content": str(at["content"]), "special": True}
        for at in tok.to_json_dict().get("added_tokens", [])
    ]
    return BPETokenizer(
        {
            "version": "1.0",
            "model": {"type": "BPE", "vocab": new_vocab, "merges": new_merges},
            "added_tokens": added_tokens,
        }
    ), kept_old_ids


class BaselineCompactModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(cfg["vocab_size"])
        self.dim = int(cfg["dim"])
        self.num_layers = int(cfg["num_layers"])
        self.core_start = int(cfg["core_start"])
        self.core_end = int(cfg["core_end"])
        self.num_passes = int(cfg["num_passes"])
        self.logit_softcap = float(cfg.get("logit_softcap", 30.0))
        local_ids = set(cfg["local_layer_ids"])

        self.tok_embeddings = nn.Embedding(self.vocab_size, self.dim)
        self.layers = nn.ModuleList(
            [
                TeacherLayer(
                    dim=self.dim,
                    n_heads=int(cfg["n_heads"]),
                    head_dim=int(cfg["head_dim"]),
                    moe_hidden_dim=int(cfg["moe_hidden_dim"]),
                    num_experts=int(cfg["num_experts"]),
                    top_k=int(cfg["top_k"]),
                    is_local=(i in local_ids),
                    sliding_window=int(cfg["sliding_window"]),
                    route_scale=float(cfg.get("route_scale", 4.0)),
                )
                for i in range(self.num_layers)
            ]
        )
        self.pass_anchor_mix = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.norm = RMSNorm(self.dim)
        self.lm_head = nn.Linear(self.dim, self.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(input_ids).float()
        for i in range(0, self.core_start):
            x = self.layers[i](x)
        prelude = x
        mix = torch.clamp(self.pass_anchor_mix.float(), 0.0, 0.4)
        for p in range(self.num_passes):
            if p > 0:
                x = (1.0 - mix) * x + mix * prelude
            for i in range(self.core_start, self.core_end):
                x = self.layers[i](x)
        for i in range(self.core_end, self.num_layers):
            x = self.layers[i](x)
        lg = self.lm_head(self.norm(x)).float()
        if self.logit_softcap > 0:
            lg = self.logit_softcap * torch.tanh(lg / self.logit_softcap)
        return lg


class BaselineStudentRuntime:
    def __init__(self, model: BaselineCompactModel, tokenizer: BPETokenizer, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode_tokens(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)

    @torch.no_grad()
    def token_logprobs(self, token_ids: list[int]) -> torch.Tensor:
        inp = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        logits = self.model(inp).float()
        return F.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def score_nll(self, texts: list[str]) -> list[float]:
        bos = self.tokenizer.bos_token_id
        nlls: list[float] = []
        for t in texts:
            enc = self.tokenizer.encode(t)
            if not enc:
                nlls.append(0.0)
                continue
            seq = [bos] + enc
            lp = self.token_logprobs(seq)[:-1]
            tgt = torch.tensor(enc, dtype=torch.long, device=self.device).unsqueeze(-1)
            nll = -lp.gather(-1, tgt).sum().item()
            nlls.append(float(nll))
        return nlls

    @torch.no_grad()
    def generate_answers(self, prompts: list[str], max_new_tokens: int = 10) -> list[str]:
        bos = self.tokenizer.bos_token_id
        end_ids = {self.tokenizer.end_token_id, self.tokenizer.eos_token_id}
        outputs = [""] * len(prompts)
        by_len: dict[int, list[tuple[int, list[int]]]] = {}
        for idx, p in enumerate(prompts):
            seq = [bos] + self.tokenizer.encode(p)
            by_len.setdefault(len(seq), []).append((idx, seq))

        for _, group in by_len.items():
            g_indices = [g[0] for g in group]
            cur = torch.tensor([g[1] for g in group], dtype=torch.long, device=self.device)
            bsz = cur.shape[0]
            done = [False] * bsz
            gen_lists: list[list[int]] = [[] for _ in range(bsz)]
            for _ in range(max_new_tokens):
                nxt_ids = self.model(cur)[:, -1, :].argmax(dim=-1).tolist()
                for b_i, nid in enumerate(nxt_ids):
                    if not done[b_i]:
                        if nid in end_ids:
                            done[b_i] = True
                        else:
                            gen_lists[b_i].append(int(nid))
                if all(done):
                    break
                cur = torch.cat([cur, torch.tensor(nxt_ids, dtype=torch.long, device=self.device).unsqueeze(1)], dim=1)
            for b_i, orig_i in enumerate(g_indices):
                outputs[orig_i] = self.tokenizer.decode(gen_lists[b_i])
        return outputs


def _save_baseline_ckpt(model: BaselineCompactModel, tok: BPETokenizer, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_config.json").write_text(json.dumps(model.cfg, indent=2))
    tok.save(out / "tokenizer.json")
    sd_bf16 = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
    torch.save(sd_bf16, out / "baseline_weights.pt")
    return {"ckpt_dir": str(out), "vocab_size": tok.vocab_size, "num_layers": model.num_layers}


def load_baseline_student(ckpt_dir: str | Path, device: str = "cpu") -> BaselineStudentRuntime:
    root = Path(ckpt_dir)
    cfg = json.loads((root / "baseline_config.json").read_text())
    tok = BPETokenizer.load(root / "tokenizer.json")
    model = BaselineCompactModel(cfg)
    sd = torch.load(root / "baseline_weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    return BaselineStudentRuntime(model, tok, device=device)


@torch.no_grad()
def run_zero_skill_random_baseline(
    teacher: BabyInklingTeacher,
    teacher_tokenizer: BPETokenizer,
    out_dir: str | Path,
    *,
    budget_cfg: BudgetConfig,
    seed: int = 0,
) -> dict:
    """Zero-skill reference anchor (`x_s`): randomly initialized compact student within budget."""
    _ = budget_cfg
    sliced_tok, _ = _naive_id_vocab_slice(teacher_tokenizer, target_vocab_size=320)
    cfg = {
        "vocab_size": sliced_tok.vocab_size,
        "dim": teacher.dim,
        "num_layers": 6,
        "n_heads": teacher.n_heads,
        "head_dim": teacher.head_dim,
        "moe_hidden_dim": teacher.moe_hidden_dim,
        "num_experts": 4,
        "top_k": 2,
        "sliding_window": teacher.sliding_window,
        "core_start": 2,
        "core_end": 5,
        "num_passes": 3,
        "local_layer_ids": [0, 2, 5],
        "logit_softcap": 30.0,
    }
    g = torch.Generator(device="cpu").manual_seed(seed)
    model = BaselineCompactModel(cfg)
    for p in model.parameters():
        if p.ndim >= 2:
            p.data.copy_(torch.randn(p.shape, generator=g) * (0.02 / (p.shape[-1] ** 0.5)))
        else:
            p.data.zero_()
    return _save_baseline_ckpt(model, sliced_tok, out_dir)


@torch.no_grad()
def run_naive_truncation_baseline(
    teacher: BabyInklingTeacher,
    teacher_tokenizer: BPETokenizer,
    train_corpus: list[str],
    out_dir: str | Path,
    *,
    budget_cfg: BudgetConfig,
) -> dict:
    """
    Baseline A: Naive first-K truncation (layers `0..5`, experts `0..3`, lowest-ID 256 vocab)
    with zero route-scale calibration and zero healing distillation.
    """
    _ = (train_corpus, budget_cfg)
    sliced_tok, kept_old_ids = _naive_id_vocab_slice(teacher_tokenizer, target_vocab_size=320)
    kept_layers = [0, 1, 2, 3, 4, 5]
    local_ids = [new_i for new_i, old_i in enumerate(kept_layers) if teacher.layers[old_i].is_local]
    cfg = {
        "vocab_size": sliced_tok.vocab_size,
        "dim": teacher.dim,
        "num_layers": 6,
        "n_heads": teacher.n_heads,
        "head_dim": teacher.head_dim,
        "moe_hidden_dim": teacher.moe_hidden_dim,
        "num_experts": 4,
        "top_k": 2,
        "sliding_window": teacher.sliding_window,
        "core_start": 3,
        "core_end": 5,
        "num_passes": 1,
        "local_layer_ids": local_ids,
        "logit_softcap": teacher.logit_softcap,
    }
    model = BaselineCompactModel(cfg)
    idx_t = torch.tensor(kept_old_ids, dtype=torch.long)
    model.tok_embeddings.weight.data.copy_(teacher.tok_embeddings.weight.data.index_select(0, idx_t))
    model.lm_head.weight.data.copy_(teacher.lm_head.weight.data.index_select(0, idx_t))
    model.norm.weight.data.copy_(teacher.norm.weight.data)

    e_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    for new_i, old_i in enumerate(kept_layers):
        src = teacher.layers[old_i]
        dst = model.layers[new_i]
        dst.attn_norm.load_state_dict(src.attn_norm.state_dict())
        dst.attn.load_state_dict(src.attn.state_dict())
        dst.mlp_norm.load_state_dict(src.mlp_norm.state_dict())
        dst.moe.router_gate.weight.data.copy_(src.moe.router_gate.weight.data.index_select(0, e_idx))
        dst.moe.expert_bias.data.copy_(src.moe.expert_bias.data.index_select(0, e_idx))
        dst.moe.w1.data.copy_(src.moe.w1.data.index_select(0, e_idx))
        dst.moe.w2.data.copy_(src.moe.w2.data.index_select(0, e_idx))
        dst.moe.w3.data.copy_(src.moe.w3.data.index_select(0, e_idx))
        dst.moe.set_route_scale(src.moe.route_scale)

    return _save_baseline_ckpt(model, sliced_tok, out_dir)


def run_from_scratch_student_baseline(
    teacher: BabyInklingTeacher,
    teacher_tokenizer: BPETokenizer,
    train_corpus: list[str],
    out_dir: str | Path,
    *,
    budget_cfg: BudgetConfig,
    steps: int = 24,
    seed: int = 42,
) -> dict:
    """
    Baseline B: Randomly initialized compact looped student trained from scratch with
    next-token cross-entropy on `train_corpus` under the same compute budget.
    """
    _ = budget_cfg
    sliced_tok, _ = _freq_only_vocab_slice(teacher_tokenizer, train_corpus, target_vocab_size=320)
    cfg = {
        "vocab_size": sliced_tok.vocab_size,
        "dim": teacher.dim,
        "num_layers": 6,
        "n_heads": teacher.n_heads,
        "head_dim": teacher.head_dim,
        "moe_hidden_dim": teacher.moe_hidden_dim,
        "num_experts": 4,
        "top_k": 2,
        "sliding_window": teacher.sliding_window,
        "core_start": 2,
        "core_end": 5,
        "num_passes": 3,
        "local_layer_ids": [0, 2, 5],
        "logit_softcap": 30.0,
    }
    torch.manual_seed(seed)
    model = BaselineCompactModel(cfg)
    for p in model.parameters():
        if p.ndim >= 2:
            nn.init.normal_(p, mean=0.0, std=0.02 / (p.shape[-1] ** 0.5))

    bos = sliced_tok.bos_token_id
    encoded_docs = [[bos] + sliced_tok.encode(doc) for doc in train_corpus if doc]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    model.train()
    for step in range(steps):
        opt.zero_grad()
        loss_acc = torch.tensor(0.0)
        batch_docs = [encoded_docs[(step * 4 + k) % len(encoded_docs)] for k in range(4)]
        for seq in batch_docs:
            inp = torch.tensor(seq, dtype=torch.long)
            lg = model(inp)[:-1]
            loss_acc = loss_acc + F.cross_entropy(lg, inp[1:]) / len(batch_docs)
        loss_acc.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    return _save_baseline_ckpt(model, sliced_tok, out_dir)
