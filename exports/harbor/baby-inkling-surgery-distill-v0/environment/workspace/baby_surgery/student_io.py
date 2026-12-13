"""Standalone student model definition, serialization, and inference loader."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from teacher_env import BPETokenizer, RMSNorm, TeacherLayer


class CompactBabyModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(cfg["vocab_size"])
        self.dim = int(cfg["dim"])
        self.num_layers = int(cfg["num_layers"])
        local_ids = set(cfg.get("local_layer_ids", []))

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
        self.pass_anchor_mix = nn.Parameter(torch.tensor(float(cfg.get("pass_anchor_mix", 0.0)), dtype=torch.float32))
        self.logit_softcap = float(cfg.get("logit_softcap", 0.0))
        self.norm = RMSNorm(self.dim)
        self.lm_head = nn.Linear(self.dim, self.vocab_size, bias=False)

    def forward_stages(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.tok_embeddings(input_ids).float()
        for blk in self.layers:
            x = blk(x)
        h = self.norm(x)
        return {"prelude_hidden": x, "core_hidden": x, "final_hidden": h, "logits": self.lm_head(h).float()}

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_stages(input_ids)["logits"]


class CompressedStudentRuntime:
    def __init__(self, model: nn.Module, tokenizer: BPETokenizer, device: str = "cpu"):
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
            nlls.append(float(-lp.gather(-1, tgt).sum().item()))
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


def save_compressed_student(model: CompactBabyModel, tokenizer: BPETokenizer, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "student_config.json").write_text(json.dumps(model.cfg, indent=2))
    tokenizer.save(out / "tokenizer.json")
    sd_bf16 = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
    torch.save(sd_bf16, out / "student_weights.pt")
    return {"ckpt_dir": str(out), "vocab_size": tokenizer.vocab_size, "num_layers": model.num_layers}


def load_compressed_student(ckpt_dir: str | Path, device: str = "cpu") -> CompressedStudentRuntime:
    root = Path(ckpt_dir)
    cfg = json.loads((root / "student_config.json").read_text())
    tok = BPETokenizer.load(root / "tokenizer.json")
    model = CompactBabyModel(cfg)
    sd = torch.load(root / "student_weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    return CompressedStudentRuntime(model, tok, device=device)
