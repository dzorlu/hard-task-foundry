"""Standalone looped MoE student model, float16 checkpoint I/O, and inference runtime."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from teacher_env import BPETokenizer, RMSNorm, TeacherLayer


class CompactBabyModel(nn.Module):
    """Multi-pass looped Prelude -> Core -> Coda MoE student architecture."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(cfg["vocab_size"])
        self.dim = int(cfg["dim"])
        self.num_layers = int(cfg["num_layers"])
        self.core_start = int(cfg.get("core_start", 2))
        self.core_end = int(cfg.get("core_end", max(2, self.num_layers - 1)))
        self.num_passes = int(cfg.get("num_passes", 3))
        self.logit_softcap = float(cfg.get("logit_softcap", 30.0))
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
        self.norm = RMSNorm(self.dim)
        self.lm_head = nn.Linear(self.dim, self.vocab_size, bias=False)

    def forward_stages(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        num_passes: int | None = None,
    ) -> dict[str, torch.Tensor]:
        passes = self.num_passes if num_passes is None else num_passes
        x = self.tok_embeddings(input_ids).float()
        for i in range(0, self.core_start):
            x = self.layers[i](x, positions=positions)
        prelude_out = x

        mix = torch.clamp(self.pass_anchor_mix.float(), 0.0, 0.4)
        for p_idx in range(passes):
            if p_idx > 0:
                x = (1.0 - mix) * x + mix * prelude_out
            for i in range(self.core_start, self.core_end):
                x = self.layers[i](x, positions=positions)
        core_out = x

        for i in range(self.core_end, self.num_layers):
            x = self.layers[i](x, positions=positions)
        final_hidden = self.norm(x)
        logits = self.lm_head(final_hidden).float()
        if self.logit_softcap > 0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return {
            "prelude_hidden": prelude_out,
            "core_hidden": core_out,
            "final_hidden": final_hidden,
            "logits": logits,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        num_passes: int | None = None,
    ) -> torch.Tensor:
        return self.forward_stages(input_ids, positions=positions, num_passes=num_passes)["logits"]


class CompressedStudentRuntime:
    def __init__(self, model: CompactBabyModel, tokenizer: BPETokenizer, device: str = "cpu"):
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
    packed_sd: dict[str, object] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.ndim >= 2:
            tf = t.float()
            scale = (tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 32767.0).to(torch.float32)
            q = torch.round(tf / scale).clamp(-32767, 32767).to(torch.int16)
            packed_sd[k] = (q, scale)
        else:
            packed_sd[k] = t.float() if t.is_floating_point() else t
    torch.save(packed_sd, out / "student_weights.pt")
    return {"ckpt_dir": str(out), "vocab_size": tokenizer.vocab_size, "num_layers": model.num_layers}


def load_compressed_student(ckpt_dir: str | Path, device: str = "cpu") -> CompressedStudentRuntime:
    root = Path(ckpt_dir)
    cfg = json.loads((root / "student_config.json").read_text())
    tok = BPETokenizer.load(root / "tokenizer.json")
    model = CompactBabyModel(cfg)
    raw_sd = torch.load(root / "student_weights.pt", map_location="cpu", weights_only=True)
    restored: dict[str, torch.Tensor] = {}
    for k, val in raw_sd.items():
        if isinstance(val, tuple) and len(val) == 2:
            q, scale = val
            restored[k] = q.float() * scale.float()
        else:
            restored[k] = val.float() if val.is_floating_point() else val
    model.load_state_dict(restored)
    return CompressedStudentRuntime(model, tok, device=device)
