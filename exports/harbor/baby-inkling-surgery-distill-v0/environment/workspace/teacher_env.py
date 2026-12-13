"""
Read-only teacher environment, BPE tokenizer, procedural training/dev generators,
and verifiers for `baby-inkling-surgery-distill-v0`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-6


@dataclass(frozen=True)
class BudgetConfig:
    """Hard resource & footprint constraints for the standalone compressed student."""

    max_total_params: int = 660_000
    max_active_params: int = 465_000
    max_disk_bytes: int = 1_500_000
    max_wall_sec: float = 120.0

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = _EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()
        return normed.to(x.dtype)


class CausalRelAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int = 6,
        head_dim: int = 16,
        max_rel: int = 16,
        sliding_window: int | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_rel = max_rel
        self.sliding_window = sliding_window
        inner = n_heads * head_dim
        self.wq = nn.Linear(dim, inner, bias=False)
        self.wk = nn.Linear(dim, inner, bias=False)
        self.wv = nn.Linear(dim, inner, bias=False)
        self.wo = nn.Linear(inner, dim, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, max_rel, dtype=torch.float32))

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
        bsz, seqlen, _ = x.shape
        if positions is None:
            pos = torch.arange(seqlen, device=x.device).unsqueeze(0).expand(bsz, -1)
        else:
            pos = positions.unsqueeze(0) if positions.ndim == 1 else positions

        q = self.wq(x).float().view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).float().view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).float().view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        dist = pos.unsqueeze(2) - pos.unsqueeze(1)
        valid = dist >= 0
        if self.sliding_window is not None:
            valid = valid & (dist <= self.sliding_window)

        clamped = dist.clamp(0, self.max_rel - 1)
        rb = self.rel_bias[:, clamped].permute(1, 0, 2, 3)
        scores = (scores + rb).masked_fill(~valid.unsqueeze(1), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(valid.unsqueeze(1), probs, torch.zeros_like(probs))
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seqlen, self.n_heads * self.head_dim)
        out = self.wo(ctx.to(x.dtype))
        return out.squeeze(0) if squeeze else out


class SoftcapSwiGLU(nn.Module):
    def __init__(self, gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.gate_cap = gate_cap
        self.up_cap = up_cap

    def forward(self, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        gf, uf = g.float(), u.float()
        cg = self.gate_cap * torch.tanh(gf / self.gate_cap)
        cu = self.up_cap * torch.tanh(uf / self.up_cap)
        return (cg * torch.sigmoid(gf) * cu).to(g.dtype)


class RoutedSwiGLUMoE(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, num_experts: int, top_k: int, route_scale: float = 4.0):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.register_buffer("route_scale_buf", torch.tensor(float(route_scale), dtype=torch.float32))
        self.router_gate = nn.Linear(dim, num_experts, bias=False)
        self.expert_bias = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32))
        self.w1 = nn.Parameter(torch.zeros(num_experts, hidden_dim, dim))
        self.w2 = nn.Parameter(torch.zeros(num_experts, dim, hidden_dim))
        self.w3 = nn.Parameter(torch.zeros(num_experts, hidden_dim, dim))
        self.act = SoftcapSwiGLU(4.0, 25.0)

    @property
    def route_scale(self) -> float:
        return float(self.route_scale_buf.item())

    def set_route_scale(self, val: float) -> None:
        self.route_scale_buf.fill_(float(val))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.dim)
        xf = x2.float()
        scores = torch.sigmoid(F.linear(xf, self.router_gate.weight.float()))
        top_idx = torch.topk(scores + self.expert_bias.float(), k=self.top_k, dim=-1).indices
        raw_top = scores.gather(-1, top_idx)
        weights = self.route_scale_buf.float() * (raw_top / (raw_top.sum(dim=-1, keepdim=True) + 1e-9))

        out = torch.zeros_like(xf)
        n_tok = xf.shape[0]
        for s in range(0, n_tok, 512):
            e_end = min(s + 512, n_tok)
            xc = xf[s:e_end]
            tc = top_idx[s:e_end]
            wc = weights[s:e_end]
            m = e_end - s
            flat_idx = tc.reshape(-1)
            w1_sel = self.w1.float().index_select(0, flat_idx).view(m, self.top_k, self.hidden_dim, self.dim)
            w3_sel = self.w3.float().index_select(0, flat_idx).view(m, self.top_k, self.hidden_dim, self.dim)
            w2_sel = self.w2.float().index_select(0, flat_idx).view(m, self.top_k, self.dim, self.hidden_dim)
            g_proj = torch.einsum("nd,nkhd->nkh", xc, w1_sel)
            u_proj = torch.einsum("nd,nkhd->nkh", xc, w3_sel)
            h_act = self.act(g_proj, u_proj) * wc.unsqueeze(-1)
            out[s:e_end] = torch.einsum("nkh,nkdh->nd", h_act, w2_sel)
        return out.to(x.dtype).view(*orig_shape)


class TeacherLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        moe_hidden_dim: int,
        num_experts: int,
        top_k: int,
        *,
        is_local: bool,
        sliding_window: int,
        route_scale: float = 4.0,
    ):
        super().__init__()
        self.is_local = is_local
        self.attn_norm = RMSNorm(dim)
        self.attn = CausalRelAttention(
            dim,
            n_heads=n_heads,
            head_dim=head_dim,
            max_rel=16,
            sliding_window=sliding_window if is_local else None,
        )
        self.mlp_norm = RMSNorm(dim)
        self.moe = RoutedSwiGLUMoE(dim, moe_hidden_dim, num_experts, top_k, route_scale=route_scale)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), positions=positions)
        x = x + self.moe(self.mlp_norm(x))
        return x


class BabyInklingTeacher(nn.Module):
    """
    Pretrained 12-layer, 3-pass looped MoE Transformer:
      - Prelude: layers `0 .. core_start - 1` (executed 1x)
      - Core:    layers `core_start .. core_end - 1` (executed `num_passes=3` times)
      - Coda:    layers `core_end .. num_layers - 1` (executed 1x)
    """

    def __init__(
        self,
        vocab_size: int = 640,
        dim: int = 96,
        num_layers: int = 12,
        n_heads: int = 6,
        head_dim: int = 16,
        moe_hidden_dim: int = 48,
        num_experts: int = 12,
        top_k: int = 4,
        sliding_window: int = 16,
        core_start: int = 3,
        core_end: int = 9,
        num_passes: int = 3,
        local_layer_ids: tuple[int, ...] = (0, 1, 3, 4, 6, 7, 9, 10),
        logit_softcap: float = 30.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_layers = num_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.moe_hidden_dim = moe_hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.sliding_window = sliding_window
        self.core_start = core_start
        self.core_end = core_end
        self.num_passes = num_passes
        self.local_layer_ids = tuple(local_layer_ids)
        self.logit_softcap = logit_softcap

        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(
            [
                TeacherLayer(
                    dim=dim,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    moe_hidden_dim=moe_hidden_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    is_local=(i in self.local_layer_ids),
                    sliding_window=sliding_window,
                    route_scale=4.0,
                )
                for i in range(num_layers)
            ]
        )
        self.pass_anchor_mix = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward_stages(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        num_passes: int | None = None,
    ) -> dict[str, torch.Tensor]:
        passes = self.num_passes if num_passes is None else num_passes
        x = self.tok_embeddings(input_ids)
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
        return {
            "prelude_hidden": prelude_out,
            "core_hidden": core_out,
            "final_hidden": final_hidden,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        num_passes: int | None = None,
    ) -> torch.Tensor:
        h = self.forward_stages(input_ids, positions=positions, num_passes=num_passes)["final_hidden"]
        lg = self.lm_head(h).float()
        if self.logit_softcap > 0:
            lg = self.logit_softcap * torch.tanh(lg / self.logit_softcap)
        return lg

    @torch.no_grad()
    def generate_answers(
        self,
        tokenizer: "BPETokenizer",
        prompts: list[str],
        max_new_tokens: int = 10,
    ) -> list[str]:
        self.eval()
        device = self.tok_embeddings.weight.device
        bos_id = tokenizer.bos_token_id
        end_ids = {tokenizer.end_token_id, tokenizer.eos_token_id}
        outputs: list[str] = [""] * len(prompts)
        by_len: dict[int, list[tuple[int, list[int]]]] = {}
        for idx, p in enumerate(prompts):
            seq = [bos_id] + tokenizer.encode(p)
            by_len.setdefault(len(seq), []).append((idx, seq))

        for _, group in by_len.items():
            g_indices = [item[0] for item in group]
            cur = torch.tensor([item[1] for item in group], dtype=torch.long, device=device)
            bsz = cur.shape[0]
            done = [False] * bsz
            gen_lists: list[list[int]] = [[] for _ in range(bsz)]
            for _ in range(max_new_tokens):
                nxt_ids = self.forward(cur)[:, -1, :].argmax(dim=-1).tolist()
                for b_i, nid in enumerate(nxt_ids):
                    if not done[b_i]:
                        if nid in end_ids:
                            done[b_i] = True
                        else:
                            gen_lists[b_i].append(int(nid))
                if all(done):
                    break
                nxt_col = torch.tensor(nxt_ids, dtype=torch.long, device=device).unsqueeze(1)
                cur = torch.cat([cur, nxt_col], dim=1)
            for b_i, orig_idx in enumerate(g_indices):
                outputs[orig_idx] = tokenizer.decode(gen_lists[b_i])
        return outputs


class BPETokenizer:
    """
    Canonical `tokenizer.json`-compatible BPE merge-replay tokenizer with
    individual digit pretokenization and byte fallback.
    """

    def __init__(self, tok_json: dict):
        self.raw = tok_json
        model = tok_json["model"]
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in model["vocab"].items()}
        self.id_to_token: dict[int, str] = {int(v): str(k) for k, v in self.vocab.items()}

        self.merges: list[tuple[str, str]] = []
        for m in model.get("merges", []):
            a, b = m.split(" ", 1) if isinstance(m, str) else (m[0], m[1])
            self.merges.append((a, b))
        self.merge_ranks: dict[tuple[str, str], int] = {pair: idx for idx, pair in enumerate(self.merges)}

        self.special_tokens: dict[str, int] = {}
        for at in tok_json.get("added_tokens", []):
            content = str(at["content"])
            tid = int(at["id"])
            self.special_tokens[content] = tid
            self.vocab[content] = tid
            self.id_to_token[tid] = content
        self._sorted_specials = sorted(self.special_tokens.keys(), key=len, reverse=True)

    @property
    def vocab_size(self) -> int:
        return max(self.id_to_token.keys(), default=-1) + 1

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens["<|bos|>"]

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens["<|eos|>"]

    @property
    def end_token_id(self) -> int:
        return self.special_tokens["<|end|>"]

    def to_json_dict(self) -> dict:
        return self.raw

    def save(self, path: str | Path) -> None:
        p = Path(path)
        if p.suffix != ".json":
            p.mkdir(parents=True, exist_ok=True)
            p = p / "tokenizer.json"
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.raw, ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        return cls(json.loads(p.read_text()))

    def _pretokenize_chunk(self, text: str) -> list[str]:
        if not text:
            return []
        pieces: list[str] = []
        cur = ""
        for ch in text:
            if ch == " ":
                if cur and not all(c == "Ġ" for c in cur):
                    pieces.append(cur)
                    cur = "Ġ"
                else:
                    cur += "Ġ"
            elif ch == "\n":
                if cur:
                    pieces.append(cur)
                pieces.append("Ċ")
                cur = ""
            elif ch.isdigit():
                if cur == "Ġ":
                    pieces.append("Ġ")
                    cur = ""
                elif cur:
                    pieces.append(cur)
                    cur = ""
                pieces.append(ch)
            else:
                cur += ch
        if cur:
            pieces.append(cur)
        return pieces

    def _bpe_word(self, word: str) -> list[int]:
        if not word:
            return []
        symbols: list[str] = []
        for ch in word:
            if ch in self.vocab:
                symbols.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    hx = f"<0x{b:02X}>"
                    symbols.append(hx)

        while len(symbols) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = self.merge_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            ab = a + b
            nxt: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    nxt.append(ab)
                    i += 2
                else:
                    nxt.append(symbols[i])
                    i += 1
            symbols = nxt

        return [self.vocab[s] for s in symbols]

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            m_sp = None
            m_idx = n
            for sp in self._sorted_specials:
                idx = text.find(sp, pos)
                if idx != -1 and (idx < m_idx or (idx == m_idx and len(sp) > len(m_sp or ""))):
                    m_idx = idx
                    m_sp = sp
            if m_sp is None:
                for w in self._pretokenize_chunk(text[pos:]):
                    ids.extend(self._bpe_word(w))
                break
            if m_idx > pos:
                for w in self._pretokenize_chunk(text[pos:m_idx]):
                    ids.extend(self._bpe_word(w))
            ids.append(self.special_tokens[m_sp])
            pos = m_idx + len(m_sp)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        out_bytes = bytearray()
        text_parts: list[str] = []

        def _flush_bytes() -> None:
            if out_bytes:
                text_parts.append(out_bytes.decode("utf-8", errors="replace"))
                out_bytes.clear()

        for tid in token_ids:
            tok = self.id_to_token[int(tid)]
            if tok in self.special_tokens:
                continue
            if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                out_bytes.append(int(tok[3:5], 16))
            else:
                _flush_bytes()
                text_parts.append(tok.replace("Ġ", " ").replace("Ċ", "\n"))
        _flush_bytes()
        return "".join(text_parts)


def _build_bpe_tokenizer_json(seed: int = 2026) -> dict:
    """Builds a 640-token BPE `tokenizer.json` with multi-step merge chains."""
    vocab: dict[str, int] = {}
    merges: list[str] = []

    base_chars = (
        ["Ġ", "Ċ"]
        + [str(d) for d in range(10)]
        + [chr(c) for c in range(ord("a"), ord("z") + 1)]
        + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
        + ["_", "=", "+", "-", "*", "(", ")", "[", "]", "{", "}", ":", ";", ",", ".", "?", "\\", "/", "#", "'", '"']
    )
    for ch in base_chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    for b in [0x09, 0x20, 0x21, 0x24, 0x25, 0x26, 0x3C, 0x3E, 0x40, 0x5E, 0x60, 0x7C, 0x7E, 0xC2, 0xA0]:
        hx = f"<0x{b:02X}>"
        if hx not in vocab:
            vocab[hx] = len(vocab)

    merge_ranks: dict[tuple[str, str], int] = {}

    def _replay_existing(syms: list[str]) -> list[str]:
        while len(syms) >= 2:
            best_r = None
            best_p = None
            for idx_s in range(len(syms) - 1):
                p = (syms[idx_s], syms[idx_s + 1])
                r = merge_ranks.get(p)
                if r is not None and (best_r is None or r < best_r):
                    best_r = r
                    best_p = p
            if best_p is None:
                break
            a, b = best_p
            ab = a + b
            nxt: list[str] = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                    nxt.append(ab)
                    i += 2
                else:
                    nxt.append(syms[i])
                    i += 1
            syms = nxt
        return syms

    def _add_word_chain(word: str) -> None:
        if len(word) <= 1:
            return
        syms = _replay_existing([ch for ch in word])
        while len(syms) > 1:
            a, b = syms[0], syms[1]
            ab = a + b
            if (a, b) not in merge_ranks:
                merge_ranks[(a, b)] = len(merges)
                merges.append(f"{a} {b}")
            if ab not in vocab:
                vocab[ab] = len(vocab)
            nxt: list[str] = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                    nxt.append(ab)
                    i += 2
                else:
                    nxt.append(syms[i])
                    i += 1
            syms = _replay_existing(nxt)

    # Legacy unused BPE chains occupying low token IDs (~98..252)
    unused_roots = ["q", "z", "x", "j", "Q", "Z", "X", "J", "V", "W"]
    u_idx = seed % 17
    while len(vocab) < 252:
        r1 = unused_roots[u_idx % len(unused_roots)]
        r2 = chr(ord("a") + ((u_idx * 7 + 3) % 26))
        r3 = chr(ord("a") + ((u_idx * 11 + 5) % 26))
        _add_word_chain(f"Ġ{r1}{r2}{r3}")
        u_idx += 1

    active_words = [
        "Task:",
        "ĠMath",
        "ĠLogic",
        "ĠArchive",
        "Compute",
        "Ġ(",
        "Ġ)",
        "Ġ*",
        "Ġ+",
        "Ġ-",
        "Ġ.",
        "Ġ?",
        "Ġ=",
        "Answer:",
        "Ġ\\boxed{",
        "Alice",
        "Bob",
        "Clara",
        "ĠAlice",
        "ĠBob",
        "ĠClara",
        "cat",
        "dog",
        "bird",
        "Ġcat",
        "Ġdog",
        "Ġbird",
        "Ġin",
        "Ġof",
        "Ġhouse",
        "Ġright",
        "Ġleft",
        "Owner",
        "Query",
        "Record",
        "KEY_A",
        "KEY_B",
        "KEY_C",
        "KEY_D",
        "ĠKEY_A",
        "ĠKEY_B",
        "ĠKEY_C",
        "ĠKEY_D",
        "Ġlog",
        "Ġnode",
        "Ġstatus",
        "Ġok",
        "def",
        "Ġdef",
        "return",
        "Ġreturn",
        "Ġfor",
        "range(",
        "Ġrange(",
        "total",
        "Ġtotal",
        "items",
        "Ġitems",
        "val",
        "Ġval",
        "acc",
        "Ġacc",
        "step",
        "Ġstep",
        "Ġif",
        "else:",
        "Ġelse:",
        "ĠĠĠ",
        "ĠĠĠĠ",
        "):",
        "Ġ+=",
    ]
    for w in active_words:
        _add_word_chain(w)

    while len(vocab) < 637:
        c1 = chr(ord("A") + (u_idx % 24))
        c2 = chr(ord("a") + ((u_idx * 5 + 1) % 26))
        c3 = chr(ord("a") + ((u_idx * 9 + 2) % 26))
        c4 = chr(ord("a") + ((u_idx * 13 + 4) % 26))
        w = f"Ġ{c1}{c2}{c3}{c4}"
        before = len(vocab)
        _add_word_chain(w)
        if len(vocab) > 637:
            while len(vocab) > 637:
                last_tok = next(reversed(vocab))
                del vocab[last_tok]
                merges.pop()
            break
        if len(vocab) == before:
            u_idx += 1
        u_idx += 1

    added_tokens = [
        {"id": 637, "content": "<|bos|>", "special": True},
        {"id": 638, "content": "<|eos|>", "special": True},
        {"id": 639, "content": "<|end|>", "special": True},
    ]
    for at in added_tokens:
        vocab[at["content"]] = at["id"]

    return {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": added_tokens,
    }


def generate_arithmetic_suite(n: int, seed: int) -> list[dict]:
    """Benchmark 1: Procedural two-operation integer arithmetic `(a op1 b) op2 c` in `[10..59]`."""
    rng = random.Random(seed)
    items: list[dict] = []
    tries = 0
    while len(items) < n and tries < n * 40:
        tries += 1
        a = rng.randint(2, 7)
        b = rng.randint(2, 7)
        op1 = rng.choice(["*", "+"])
        v1 = (a * b) if op1 == "*" else (a + b)
        op2 = rng.choice(["+", "-"])
        c = rng.randint(2, 19)
        ans = (v1 + c) if op2 == "+" else (v1 - c)
        if not (10 <= ans <= 59):
            continue
        prompt = f"Task: Math\nCompute ( {a} {op1} {b} ) {op2} {c} =\nAnswer:"
        items.append(
            {
                "id": f"math_{seed}_{len(items)}",
                "prompt": prompt,
                "answer": str(ans),
                "a": a,
                "op1": op1,
                "b": b,
                "op2": op2,
                "c": c,
            }
        )
    return items


def generate_zebralogic_suite(n: int, seed: int) -> list[dict]:
    """Benchmark 2: Procedural 3-house relational constraint satisfaction."""
    rng = random.Random(seed)
    people = ["Alice", "Bob", "Clara"]
    pets = ["cat", "dog", "bird"]
    perms = list(itertools.permutations([0, 1, 2]))
    items: list[dict] = []

    while len(items) < n:
        p_house = list(rng.choice(perms))
        q_house = list(rng.choice(perms))

        p_order = [0, 1, 2]
        rng.shuffle(p_order)
        pa = p_order[0]
        ha = p_house[pa]
        adj_p = [p for p in p_order[1:] if abs(p_house[p] - ha) == 1]
        pb = adj_p[0]
        p_dir = "right" if p_house[pb] == ha + 1 else "left"

        q_order = [0, 1, 2]
        rng.shuffle(q_order)
        qa = q_order[0]
        ka = q_house[qa]
        adj_q = [q for q in q_order[1:] if abs(q_house[q] - ka) == 1]
        qb = adj_q[0]
        q_dir = "right" if q_house[qb] == ka + 1 else "left"

        clues = [
            f"{people[pa]} in house {ha + 1} .",
            f"{people[pb]} {p_dir} of {people[pa]} .",
            f"{pets[qa]} in house {ka + 1} .",
            f"{pets[qb]} {q_dir} of {pets[qa]} .",
        ]
        rng.shuffle(clues)

        ask_q = q_order[2] if (len(items) % 3 != 0) else rng.choice([0, 1, 2])
        target_h = q_house[ask_q]
        ans_person = people[p_house.index(target_h)]

        clue_block = "\n".join(clues)
        prompt = f"Task: Logic\n{clue_block}\nOwner of {pets[ask_q]} ?\nAnswer:"
        items.append(
            {
                "id": f"logic_{seed}_{len(items)}",
                "prompt": prompt,
                "answer": ans_person,
            }
        )
    return items


def generate_ruler_suite(n: int, seed: int, *, num_distractor_lines: int = 10) -> list[dict]:
    """Benchmark 3: Multi-needle key-value archive retrieval across long distractor context."""
    rng = random.Random(seed)
    keys = ["KEY_A", "KEY_B", "KEY_C", "KEY_D"]
    items: list[dict] = []

    for idx in range(n):
        vals = {k: rng.randint(10, 59) for k in keys}
        rec_keys = list(keys)
        rng.shuffle(rec_keys)

        lines: list[str] = []
        for k in rec_keys:
            lines.append(f"Record {k} = {vals[k]} .")
        for d_i in range(num_distractor_lines):
            nid = (idx * 7 + d_i * 3) % 9 + 1
            lines.append(f"log node {nid} status ok .")

        ask_k = keys[idx % len(keys)]
        body = "\n".join(lines)
        prompt = f"Task: Archive\n{body}\nQuery {ask_k} ?\nAnswer:"
        items.append(
            {
                "id": f"ruler_{seed}_{idx}",
                "prompt": prompt,
                "answer": str(vals[ask_k]),
                "query_key": ask_k,
            }
        )
    return items


def generate_code_prose_suite(n: int, seed: int) -> list[str]:
    """Benchmark 4: Procedural structured Python functions for bits-per-byte evaluation."""
    rng = random.Random(seed)
    fn_names = ["step", "acc", "val", "total"]
    texts: list[str] = []
    for _ in range(n):
        fn = rng.choice(fn_names)
        k = rng.randint(2, 9)
        m = rng.randint(1, 8)
        init_v = rng.randint(0, 5)
        code = (
            f"def {fn}(items):\n"
            f"    total = {init_v}\n"
            f"    for val in range({k}):\n"
            f"        if val:\n"
            f"            total += {m}\n"
            f"        else:\n"
            f"            total += 1\n"
            f"    return total\n"
        )
        texts.append(code)
    return texts


def verify_boxed_generation(generated: str, gold: str) -> bool:
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", generated)
    if not boxes:
        return False
    return boxes[-1].strip() == gold.strip()


def build_training_corpus(seed: int = 101, n_per_task: int = 40) -> list[str]:
    """Builds training documents across all four task families (strictly disjoint from eval seeds)."""
    rng = random.Random(seed)
    docs: list[str] = []
    for item in generate_arithmetic_suite(n_per_task, seed=seed + 1):
        docs.append(f"{item['prompt']} \\boxed{{{item['answer']}}}<|end|>")
    for item in generate_zebralogic_suite(n_per_task, seed=seed + 2):
        docs.append(f"{item['prompt']} \\boxed{{{item['answer']}}}<|end|>")
    for item in generate_ruler_suite(n_per_task, seed=seed + 3, num_distractor_lines=8):
        docs.append(f"{item['prompt']} \\boxed{{{item['answer']}}}<|end|>")
    for code in generate_code_prose_suite(n_per_task, seed=seed + 4):
        docs.append(code)
    rng.shuffle(docs)
    return docs


_C_GATE = 4.0 * math.tanh(14.0 / 4.0) / (1.0 + math.exp(-14.0))


@torch.no_grad()
def build_pretrained_teacher_and_tokenizer(seed: int = 2026) -> tuple[BabyInklingTeacher, BPETokenizer]:
    """
    Constructs a pretrained 12-layer, 12-expert, 3-pass looped MoE `BabyInklingTeacher`
    and its 640-token `BPETokenizer` with seed-dependent Haar orthogonal basis rotation
    and permuted expert assignments.
    """
    tok = BPETokenizer(_build_bpe_tokenizer_json(seed=seed))
    g = torch.Generator(device="cpu").manual_seed(seed)

    D = 96
    H = 6
    Dh = 16
    F_moe = 48
    E = 12
    V = tok.vocab_size
    assert V == 640

    teacher = BabyInklingTeacher(
        vocab_size=V,
        dim=D,
        num_layers=12,
        n_heads=H,
        head_dim=Dh,
        moe_hidden_dim=F_moe,
        num_experts=E,
        top_k=4,
        sliding_window=16,
        core_start=3,
        core_end=9,
        num_passes=3,
        local_layer_ids=(0, 1, 3, 4, 6, 7, 9, 10),
    ).float()
    teacher.pass_anchor_mix.data.fill_(0.0)

    q_raw = torch.randn(D, D, generator=g)
    Q, r_diag = torch.linalg.qr(q_raw)
    Q = Q * torch.sign(torch.diag(r_diag)).unsqueeze(0)

    E_lat = torch.zeros(V, D, dtype=torch.float32)
    E_lat[:, 0] = 9.79
    E_lat[:, 1] = 0.20

    def _tid(s: str) -> int:
        return tok.vocab[s]

    E_lat[_tid("<|bos|>"), 37] = 0.20

    for d in range(10):
        tid = _tid(str(d))
        E_lat[tid, 2] = 0.01 * float(d)
        E_lat[tid, 3] = 0.20

    tok_feats = {
        "Ġ(": 4,
        "Ġ)": 5,
        "Ġ.": 6,
        "Ġ?": 7,
        "?": 7,
        "Answer:": 8,
        "Ġ\\boxed{": 9,
        "}": 10,
        "Ġ=": 11,
        "=": 11,
        "Ġ*": 12,
        "Ġ+": 13,
        "Ġ-": 14,
        "KEY_A": 15,
        "ĠKEY_A": 15,
        "KEY_B": 16,
        "ĠKEY_B": 16,
        "KEY_C": 17,
        "ĠKEY_C": 17,
        "KEY_D": 18,
        "ĠKEY_D": 18,
        "Alice": 19,
        "ĠAlice": 19,
        "Bob": 20,
        "ĠBob": 20,
        "Clara": 21,
        "ĠClara": 21,
        "Ġcat": 22,
        "cat": 22,
        "Ġdog": 23,
        "dog": 23,
        "Ġbird": 24,
        "bird": 24,
        "Ġhouse": 25,
        "Ġright": 26,
        "Ġleft": 27,
        "ĠMath": 28,
        "ĠArchive": 28,
        "ĠLogic": 29,
    }
    for s_tok, c_idx in tok_feats.items():
        if s_tok in tok.vocab:
            E_lat[_tid(s_tok), c_idx] = 0.20

    code_groups = [
        (["def", "Ġdef"], 30),
        (["step", "acc", "val", "total", "Ġtotal", "Ġval", "Ġacc", "Ġstep"], 31),
        (["(", "items", "Ġitems", "range(", "Ġrange("], 32),
        (["):", ":"], 33),
        (["Ċ"], 34),
        (["ĠĠĠ", "ĠĠĠĠ", "Ġfor", "Ġif", "else:", "Ġelse:", "Ġin"], 35),
        (["return", "Ġreturn", "Ġ+="], 36),
    ]
    for toks_g, c_idx in code_groups:
        for st in toks_g:
            if st in tok.vocab:
                E_lat[_tid(st), c_idx] = 0.20

    s_pos = 1.0 / (1.0 + math.exp(-8.0))
    W_ACT_1 = 4.0 * s_pos / (s_pos + 3.0 * 0.5)

    def _fill_dormant_baits_and_unused(moe: RoutedSwiGLUMoE, active_eids: list[int], is_filler_layer: bool) -> None:
        rem = [e for e in range(E) if e not in active_eids]
        baits = rem[:6]
        quiet = rem[6:]
        f_scale = 0.05 if is_filler_layer else 1.0
        for e in baits:
            moe.router_gate.weight.data[e].zero_()
            moe.expert_bias.data[e] = 0.25
            moe.w1.data[e].copy_(torch.randn(F_moe, D, generator=g) * (0.002 / (D ** 0.5)))
            moe.w1.data[e, :, 0] -= 2.0
            moe.w3.data[e].copy_(torch.randn(F_moe, D, generator=g) * (4.5 * f_scale / (D ** 0.5)))
            moe.w2.data[e].copy_(torch.randn(D, F_moe, generator=g) * (3.5 * f_scale / (F_moe ** 0.5)))
        for e in quiet:
            moe.router_gate.weight.data[e].zero_()
            moe.expert_bias.data[e] = -0.50
            moe.w1.data[e].copy_(torch.randn(F_moe, D, generator=g) * (0.01 / (D ** 0.5)))
            moe.w1.data[e, :, 0] -= 2.0
            moe.w3.data[e].copy_(torch.randn(F_moe, D, generator=g) * (0.05 / (D ** 0.5)))
            moe.w2.data[e].copy_(torch.randn(D, F_moe, generator=g) * (0.02 / (F_moe ** 0.5)))

    def _add_if_neuron(
        w1_e: torch.Tensor,
        w3_e: torch.Tensor,
        w2_e: torch.Tensor,
        row: int,
        cond_terms: list[tuple[int, float]],
        thresh_ones: float,
        up_terms: list[tuple[int, float]],
        out_col: int,
        out_scale: float,
    ) -> None:
        for idx, coeff in cond_terms:
            w1_e[row, idx] += 14.0 * 5.0 * coeff
        w1_e[row, 1] -= 14.0 * 5.0 * thresh_ones
        for idx, coeff in up_terms:
            w3_e[row, idx] += coeff
        w2_e[out_col, row] += out_scale / (_C_GATE * W_ACT_1)

    # Non-critical layers: 0 (Prelude), 3, 6, 7 (Core), 10, 11 (Coda)
    for lid in (0, 3, 6, 7, 10, 11):
        blk = teacher.layers[lid]
        for p in blk.attn.parameters():
            if p.ndim >= 2:
                p.data.copy_(torch.randn(p.shape, generator=g) * (0.0004 / (p.shape[-1] ** 0.5)))
        _fill_dormant_baits_and_unused(blk.moe, [], is_filler_layer=True)

    # Layer 1 (Prelude Local SWA): lag-1, lag-2, lag-3 shift + local clause binding
    b1 = teacher.layers[1]
    b1.attn.wq.weight.data.zero_()
    b1.attn.wk.weight.data.zero_()
    b1.attn.wv.weight.data.zero_()
    b1.attn.wo.weight.data.zero_()
    b1.attn.rel_bias.data.fill_(-28.0)

    def _setup_lag_head(attn: CausalRelAttention, h: int, lag: int, copies: list[tuple[int, int, float]]) -> None:
        s_h = h * Dh
        attn.wq.weight.data[s_h, 1] = 5.0 * (Dh ** 0.5)
        attn.wk.weight.data[s_h, 37] = 12.0 * 5.0
        attn.rel_bias.data[h, lag] = 30.0
        for slot_i, (src_c, dst_c, mult) in enumerate(copies):
            assert slot_i < Dh
            attn.wv.weight.data[s_h + slot_i, src_c] = 1.0
            attn.wo.weight.data[dst_c, s_h + slot_i] = mult

    _setup_lag_head(
        b1.attn,
        0,
        1,
        [
            (2, 38, 10.0),
            (9, 39, 1.0),
            (5, 44, 1.0),
            (2, 45, 1.0),
            (15, 52, 1.0),
            (16, 53, 1.0),
            (17, 54, 1.0),
            (18, 55, 1.0),
            (22, 65, 1.0),
            (23, 66, 1.0),
            (24, 67, 1.0),
        ],
    )
    _setup_lag_head(
        b1.attn,
        1,
        2,
        [
            (9, 40, 1.0),
            (4, 41, 1.0),
            (2, 46, 1.0),
            (25, 56, 1.0),
            (26, 63, 1.0),
            (27, 64, 1.0),
        ],
    )
    _setup_lag_head(
        b1.attn,
        2,
        3,
        [
            (4, 42, 1.0),
            (11, 47, 1.0),
            (19, 57, 1.0),
            (20, 58, 1.0),
            (21, 59, 1.0),
            (22, 60, 1.0),
            (23, 61, 1.0),
            (24, 62, 1.0),
        ],
    )
    _setup_lag_head(
        b1.attn,
        3,
        4,
        [
            (15, 48, 1.0),
            (16, 49, 1.0),
            (17, 50, 1.0),
            (18, 51, 1.0),
            (19, 57, 1.0),
            (20, 58, 1.0),
            (21, 59, 1.0),
            (22, 60, 1.0),
            (23, 61, 1.0),
            (24, 62, 1.0),
        ],
    )
    _setup_lag_head(b1.attn, 4, 0, [(2, 38, 1.0)])

    e1_perm = torch.randperm(E, generator=g).tolist()
    e1_ruler_math, e1_zebra_direct, e1_zebra_rel = e1_perm[0], e1_perm[1], e1_perm[2]
    _fill_dormant_baits_and_unused(b1.moe, [e1_ruler_math, e1_zebra_direct, e1_zebra_rel], is_filler_layer=False)

    b1.moe.router_gate.weight.data[e1_ruler_math, 47] = 8.0 * 5.0
    b1.moe.expert_bias.data[e1_ruler_math] = 0.0
    for k_i in range(4):
        _add_if_neuron(
            b1.moe.w1.data[e1_ruler_math],
            b1.moe.w3.data[e1_ruler_math],
            b1.moe.w2.data[e1_ruler_math],
            row=k_i,
            cond_terms=[(47, 1.0), (48 + k_i, 1.0)],
            thresh_ones=1.5,
            up_terms=[(1, 1.0)],
            out_col=68 + k_i,
            out_scale=1.0,
        )

    b1.moe.router_gate.weight.data[e1_zebra_direct, 56] = 8.0 * 5.0
    b1.moe.expert_bias.data[e1_zebra_direct] = 0.0
    row_zd = 0
    for ent_i in range(3):
        for h_i in range(3):
            _add_if_neuron(
                b1.moe.w1.data[e1_zebra_direct],
                b1.moe.w3.data[e1_zebra_direct],
                b1.moe.w2.data[e1_zebra_direct],
                row=row_zd,
                cond_terms=[(56, 25.0), (57 + ent_i, 25.0), (2, 20.0)],
                thresh_ones=50.0 + (h_i + 0.5),
                up_terms=[(1, 1.0)],
                out_col=72 + 3 * ent_i + h_i,
                out_scale=1.0,
            )
            row_zd += 1
            if h_i < 2:
                _add_if_neuron(
                    b1.moe.w1.data[e1_zebra_direct],
                    b1.moe.w3.data[e1_zebra_direct],
                    b1.moe.w2.data[e1_zebra_direct],
                    row=row_zd,
                    cond_terms=[(56, 25.0), (57 + ent_i, 25.0), (2, 20.0)],
                    thresh_ones=50.0 + (h_i + 1.5),
                    up_terms=[(1, 1.0)],
                    out_col=72 + 3 * ent_i + h_i,
                    out_scale=-1.0,
                )
                row_zd += 1
            _add_if_neuron(
                b1.moe.w1.data[e1_zebra_direct],
                b1.moe.w3.data[e1_zebra_direct],
                b1.moe.w2.data[e1_zebra_direct],
                row=row_zd,
                cond_terms=[(56, 25.0), (60 + ent_i, 25.0), (2, 20.0)],
                thresh_ones=50.0 + (h_i + 0.5),
                up_terms=[(1, 1.0)],
                out_col=81 + 3 * ent_i + h_i,
                out_scale=1.0,
            )
            row_zd += 1
            if h_i < 2:
                _add_if_neuron(
                    b1.moe.w1.data[e1_zebra_direct],
                    b1.moe.w3.data[e1_zebra_direct],
                    b1.moe.w2.data[e1_zebra_direct],
                    row=row_zd,
                    cond_terms=[(56, 25.0), (60 + ent_i, 25.0), (2, 20.0)],
                    thresh_ones=50.0 + (h_i + 1.5),
                    up_terms=[(1, 1.0)],
                    out_col=81 + 3 * ent_i + h_i,
                    out_scale=-1.0,
                )
                row_zd += 1

    b1.moe.router_gate.weight.data[e1_zebra_rel, 63] = 8.0 * 5.0
    b1.moe.router_gate.weight.data[e1_zebra_rel, 64] = 8.0 * 5.0
    b1.moe.expert_bias.data[e1_zebra_rel] = 0.0
    row_zr = 0
    for d_col in (63, 64):
        for p_col in (19, 20, 21):
            _add_if_neuron(
                b1.moe.w1.data[e1_zebra_rel],
                b1.moe.w3.data[e1_zebra_rel],
                b1.moe.w2.data[e1_zebra_rel],
                row=row_zr,
                cond_terms=[(d_col, 1.0), (p_col, 1.0)],
                thresh_ones=1.5,
                up_terms=[(1, 1.0)],
                out_col=50,
                out_scale=1.0,
            )
            row_zr += 1
        for q_col in (22, 23, 24):
            _add_if_neuron(
                b1.moe.w1.data[e1_zebra_rel],
                b1.moe.w3.data[e1_zebra_rel],
                b1.moe.w2.data[e1_zebra_rel],
                row=row_zr,
                cond_terms=[(d_col, 1.0), (q_col, 1.0)],
                thresh_ones=1.5,
                up_terms=[(1, 1.0)],
                out_col=51,
                out_scale=1.0,
            )
            row_zr += 1

    # Layer 2 (Prelude Global Full-Attention): broadcast task header, query, operands, and clues
    b2 = teacher.layers[2]
    b2.attn.wq.weight.data.zero_()
    b2.attn.wk.weight.data.zero_()
    b2.attn.wv.weight.data.zero_()
    b2.attn.wo.weight.data.zero_()
    b2.attn.rel_bias.data.zero_()

    def _setup_global_gather_head(
        attn: CausalRelAttention,
        h: int,
        key_cols: list[tuple[int, float]],
        copies: list[tuple[int, int, float]],
    ) -> None:
        s_h = h * Dh
        attn.wq.weight.data[s_h, 1] = 5.0 * (Dh ** 0.5)
        attn.wk.weight.data[s_h, 37] = 7.0 * 5.0
        for k_col, k_gain in key_cols:
            attn.wk.weight.data[s_h, k_col] += k_gain * 5.0
        for slot_i, (src_c, dst_c, mult) in enumerate(copies):
            assert slot_i < Dh
            attn.wv.weight.data[s_h + slot_i, src_c] = 1.0
            attn.wo.weight.data[dst_c, s_h + slot_i] = mult

    _setup_global_gather_head(b2.attn, 0, [(28, 32.0), (29, 32.0)], [(28, 28, 1.0), (29, 29, 1.0)])
    _setup_global_gather_head(
        b2.attn,
        1,
        [(7, 32.0)],
        [
            (52, 52, 1.0),
            (53, 53, 1.0),
            (54, 54, 1.0),
            (55, 55, 1.0),
            (65, 65, 1.0),
            (66, 66, 1.0),
            (67, 67, 1.0),
        ],
    )
    _setup_global_gather_head(
        b2.attn,
        2,
        [(41, 32.0), (56, 32.0)],
        [
            (2, 71, 1.0),
            *[(72 + k, 72 + k, 2.0) for k in range(15)],
        ],
    )
    _setup_global_gather_head(
        b2.attn,
        3,
        [(42, 32.0), (50, 32.0)],
        [
            (12, 73, 1.0),
            (13, 74, 1.0),
            (57, 41, 1.0),
            (58, 42, 1.0),
            (59, 43, 1.0),
            (19, 44, 1.0),
            (20, 45, 1.0),
            (21, 46, 1.0),
            (63, 47, 1.0),
            (64, 47, -1.0),
        ],
    )
    _setup_global_gather_head(
        b2.attn,
        4,
        [(44, 32.0), (51, 32.0)],
        [
            (46, 75, 1.0),
            (13, 76, 1.0),
            (14, 77, 1.0),
            (60, 30, 1.0),
            (61, 31, 1.0),
            (62, 32, 1.0),
            (22, 33, 1.0),
            (23, 34, 1.0),
            (24, 35, 1.0),
            (63, 36, 1.0),
            (64, 36, -1.0),
        ],
    )
    _setup_global_gather_head(
        b2.attn,
        5,
        [(11, 32.0), (56, 32.0)],
        [
            (45, 78, 1.0),
            (46, 78, 10.0),
            (87, 87, 2.0),
            (88, 88, 2.0),
            (89, 89, 2.0),
        ],
    )
    _fill_dormant_baits_and_unused(b2.moe, [], is_filler_layer=True)

    # Layer 5 (Core Global Full-Attention): long-range RULER multi-needle retrieval (> sliding_window)
    b5 = teacher.layers[5]
    b5.attn.wq.weight.data.zero_()
    b5.attn.wk.weight.data.zero_()
    b5.attn.wv.weight.data.zero_()
    b5.attn.wo.weight.data.zero_()
    b5.attn.rel_bias.data.zero_()
    for k_i in range(4):
        b5.attn.wq.weight.data[k_i, 52 + k_i] = 6.0 * 5.0 * (Dh ** 0.5)
        b5.attn.wk.weight.data[k_i, 68 + k_i] = 6.0 * 5.0
    b5.attn.wq.weight.data[4, 1] = 5.0 * (Dh ** 0.5)
    b5.attn.wk.weight.data[4, 37] = 6.0 * 5.0
    b5.attn.wv.weight.data[5, 38] = 1.0
    b5.attn.wo.weight.data[56, 5] = 1.0
    # Head 1 of L5: global document-header summary onto code lines (z[30] -> z[69])
    s_51 = 1 * Dh
    b5.attn.wq.weight.data[s_51, 1] = 5.0 * (Dh ** 0.5)
    b5.attn.wk.weight.data[s_51, 37] = 6.0 * 5.0
    b5.attn.wk.weight.data[s_51, 30] = 28.0 * 5.0
    b5.attn.wv.weight.data[s_51 + 1, 30] = 1.0
    b5.attn.wo.weight.data[69, s_51 + 1] = 0.50

    e5_perm = torch.randperm(E, generator=g).tolist()
    e5_ruler = e5_perm[0]
    _fill_dormant_baits_and_unused(b5.moe, [e5_ruler], is_filler_layer=False)
    b5.moe.router_gate.weight.data[e5_ruler, 56] = 8.0 * 20.0
    b5.moe.router_gate.weight.data[e5_ruler, 1] = -4.0 * 5.0
    b5.moe.expert_bias.data[e5_ruler] = 0.0
    _add_if_neuron(
        b5.moe.w1.data[e5_ruler],
        b5.moe.w3.data[e5_ruler],
        b5.moe.w2.data[e5_ruler],
        row=0,
        cond_terms=[(56, 20.0)],
        thresh_ones=0.5,
        up_terms=[(56, 1.0)],
        out_col=56,
        out_scale=-1.0,
    )
    _add_if_neuron(
        b5.moe.w1.data[e5_ruler],
        b5.moe.w3.data[e5_ruler],
        b5.moe.w2.data[e5_ruler],
        row=1,
        cond_terms=[(28, 12.0), (56, 20.0), (91, -80.0)],
        thresh_ones=12.5,
        up_terms=[(56, 1.0)],
        out_col=91,
        out_scale=1.0,
    )

    # Layer 4 (Core Local) & Layer 8 (Core Global): multi-pass arithmetic and ZebraLogic deduction
    b4 = teacher.layers[4]
    b8 = teacher.layers[8]
    for blk_c in (b4, b8):
        blk_c.attn.wq.weight.data.copy_(torch.randn(blk_c.attn.wq.weight.shape, generator=g) * 0.003)
        blk_c.attn.wk.weight.data.copy_(torch.randn(blk_c.attn.wk.weight.shape, generator=g) * 0.003)
        blk_c.attn.wv.weight.data.zero_()
        blk_c.attn.wo.weight.data.zero_()

    e8_perm = torch.randperm(E, generator=g).tolist()
    e8_math_p1, e8_zebra_p1, e8_zebra_join = e8_perm[0], e8_perm[1], e8_perm[2]
    _fill_dormant_baits_and_unused(b8.moe, [e8_math_p1, e8_zebra_p1, e8_zebra_join], is_filler_layer=False)

    b8.moe.router_gate.weight.data[e8_math_p1, 28] = 8.0 * 5.0
    b8.moe.router_gate.weight.data[e8_math_p1, 73] = 8.0 * 5.0
    b8.moe.router_gate.weight.data[e8_math_p1, 74] = 8.0 * 5.0
    b8.moe.router_gate.weight.data[e8_math_p1, 29] = -20.0 * 5.0
    b8.moe.router_gate.weight.data[e8_math_p1, 1] = -8.0 * 5.0
    b8.moe.router_gate.weight.data[e8_math_p1, 90] = -40.0 * 5.0
    b8.moe.expert_bias.data[e8_math_p1] = 0.0

    _add_if_neuron(
        b8.moe.w1.data[e8_math_p1],
        b8.moe.w3.data[e8_math_p1],
        b8.moe.w2.data[e8_math_p1],
        row=0,
        cond_terms=[(28, 20.0), (74, 20.0), (90, -80.0)],
        thresh_ones=38.0,
        up_terms=[(71, 1.0), (75, 1.0)],
        out_col=90,
        out_scale=1.0,
    )
    for idx_k, k_val in enumerate(range(2, 8)):
        mult_b = 2.0 if k_val == 2 else 1.0
        _add_if_neuron(
            b8.moe.w1.data[e8_math_p1],
            b8.moe.w3.data[e8_math_p1],
            b8.moe.w2.data[e8_math_p1],
            row=1 + idx_k,
            cond_terms=[(28, 20.0), (73, 20.0), (90, -80.0), (71, 40.0)],
            thresh_ones=40.0 + 2.0 * (k_val - 0.5),
            up_terms=[(75, mult_b)],
            out_col=90,
            out_scale=1.0,
        )

    b8.moe.router_gate.weight.data[e8_zebra_p1, 29] = 9.0 * 5.0
    b8.moe.router_gate.weight.data[e8_zebra_p1, 95] = -12.0 * 5.0
    b8.moe.expert_bias.data[e8_zebra_p1] = 0.0
    row_8z = 0
    for pb in range(3):
        for pa in range(3):
            if pa == pb:
                continue
            for dir_val, h_pairs in [(1.0, [(0, 1), (1, 2)]), (-1.0, [(1, 0), (2, 1)])]:
                for h_src, h_dst in h_pairs:
                    _add_if_neuron(
                        b8.moe.w1.data[e8_zebra_p1],
                        b8.moe.w3.data[e8_zebra_p1],
                        b8.moe.w2.data[e8_zebra_p1],
                        row=row_8z,
                        cond_terms=[(29, 1.0), (95, -2.0), (41 + pb, 1.0), (44 + pa, 1.0), (47, dir_val)],
                        thresh_ones=3.5,
                        up_terms=[(72 + 3 * pa + h_src, 1.0)],
                        out_col=72 + 3 * pb + h_dst,
                        out_scale=1.0,
                    )
                    b8.moe.w2.data[e8_zebra_p1, 95, row_8z] += 0.5 / (_C_GATE * W_ACT_1)
                    row_8z += 1
                    _add_if_neuron(
                        b8.moe.w1.data[e8_zebra_p1],
                        b8.moe.w3.data[e8_zebra_p1],
                        b8.moe.w2.data[e8_zebra_p1],
                        row=row_8z,
                        cond_terms=[(29, 1.0), (95, -2.0), (30 + pb, 1.0), (33 + pa, 1.0), (36, dir_val)],
                        thresh_ones=3.5,
                        up_terms=[(81 + 3 * pa + h_src, 1.0)],
                        out_col=81 + 3 * pb + h_dst,
                        out_scale=1.0,
                    )
                    b8.moe.w2.data[e8_zebra_p1, 95, row_8z] += 0.5 / (_C_GATE * W_ACT_1)
                    row_8z += 1

    # Pass-2/3 Zebra relational join (dormant on Pass 0)
    b8.moe.router_gate.weight.data[e8_zebra_join, 29] = 8.0 * 5.0
    b8.moe.router_gate.weight.data[e8_zebra_join, 95] = 12.0 * 5.0
    b8.moe.router_gate.weight.data[e8_zebra_join, 1] = -26.0 * 5.0
    for c_ans in (92, 93, 94):
        b8.moe.router_gate.weight.data[e8_zebra_join, c_ans] = -20.0 * 5.0
    b8.moe.expert_bias.data[e8_zebra_join] = 0.0
    row_j = 0
    for q_i in range(3):
        for h_i in range(3):
            for p_i in range(3):
                _add_if_neuron(
                    b8.moe.w1.data[e8_zebra_join],
                    b8.moe.w3.data[e8_zebra_join],
                    b8.moe.w2.data[e8_zebra_join],
                    row=row_j,
                    cond_terms=[
                        (29, 10.0),
                        (95, 4.0),
                        (92, -20.0),
                        (93, -20.0),
                        (94, -20.0),
                        (65 + q_i, 10.0),
                        (81 + 3 * q_i + h_i, 10.0),
                        (72 + 3 * p_i + h_i, 10.0),
                    ],
                    thresh_ones=42.0,
                    up_terms=[(1, 1.0)],
                    out_col=92 + p_i,
                    out_scale=1.0,
                )
                row_j += 1

    # Layer 4 specialists (dormant on Pass 0; wake on Pass 1+)
    e4_perm = torch.randperm(E, generator=g).tolist()
    e4_math_p2, e4_zebra_elim = e4_perm[0], e4_perm[1]
    _fill_dormant_baits_and_unused(b4.moe, [e4_math_p2, e4_zebra_elim], is_filler_layer=False)

    b4.moe.router_gate.weight.data[e4_math_p2, 28] = 8.0 * 5.0
    b4.moe.router_gate.weight.data[e4_math_p2, 90] = 16.0 * 25.0
    b4.moe.router_gate.weight.data[e4_math_p2, 1] = -14.0 * 5.0
    b4.moe.router_gate.weight.data[e4_math_p2, 91] = -90.0 * 5.0
    b4.moe.expert_bias.data[e4_math_p2] = 0.0

    _add_if_neuron(
        b4.moe.w1.data[e4_math_p2],
        b4.moe.w3.data[e4_math_p2],
        b4.moe.w2.data[e4_math_p2],
        row=0,
        cond_terms=[(28, 20.0), (76, 20.0), (90, 4.0), (91, -80.0)],
        thresh_ones=40.1,
        up_terms=[(90, 1.0), (78, 1.0)],
        out_col=91,
        out_scale=1.0,
    )
    _add_if_neuron(
        b4.moe.w1.data[e4_math_p2],
        b4.moe.w3.data[e4_math_p2],
        b4.moe.w2.data[e4_math_p2],
        row=1,
        cond_terms=[(28, 20.0), (77, 20.0), (90, 4.0), (91, -80.0)],
        thresh_ones=40.1,
        up_terms=[(90, 1.0), (78, -1.0)],
        out_col=91,
        out_scale=1.0,
    )

    b4.moe.router_gate.weight.data[e4_zebra_elim, 29] = 8.0 * 5.0
    b4.moe.router_gate.weight.data[e4_zebra_elim, 95] = 16.0 * 5.0
    b4.moe.router_gate.weight.data[e4_zebra_elim, 1] = -16.0 * 5.0
    b4.moe.expert_bias.data[e4_zebra_elim] = 0.0
    row_el = 0
    for ent_i in range(3):
        for h_i in range(3):
            p_conds = [(29, 20.0), (95, 4.0)]
            for k in range(3):
                p_conds.append((72 + 3 * ent_i + k, -10.0))
                p_conds.append((72 + 3 * k + h_i, -10.0))
            _add_if_neuron(
                b4.moe.w1.data[e4_zebra_elim],
                b4.moe.w3.data[e4_zebra_elim],
                b4.moe.w2.data[e4_zebra_elim],
                row=row_el,
                cond_terms=p_conds,
                thresh_ones=20.0,
                up_terms=[(1, 1.0)],
                out_col=72 + 3 * ent_i + h_i,
                out_scale=1.0,
            )
            b4.moe.w2.data[e4_zebra_elim, 95, row_el] += 0.5 / (_C_GATE * W_ACT_1)
            row_el += 1

            q_conds = [(29, 20.0), (95, 4.0)]
            for k in range(3):
                q_conds.append((81 + 3 * ent_i + k, -10.0))
                q_conds.append((81 + 3 * k + h_i, -10.0))
            _add_if_neuron(
                b4.moe.w1.data[e4_zebra_elim],
                b4.moe.w3.data[e4_zebra_elim],
                b4.moe.w2.data[e4_zebra_elim],
                row=row_el,
                cond_terms=q_conds,
                thresh_ones=20.0,
                up_terms=[(1, 1.0)],
                out_col=81 + 3 * ent_i + h_i,
                out_scale=1.0,
            )
            b4.moe.w2.data[e4_zebra_elim, 95, row_el] += 0.5 / (_C_GATE * W_ACT_1)
            row_el += 1

    # Layer 9 (Active Coda Readout): 2-digit boxcar decoder, close-brace detector, and code bigram LM
    b9 = teacher.layers[9]
    b9.attn.wq.weight.data.copy_(torch.randn(b9.attn.wq.weight.shape, generator=g) * 0.003)
    b9.attn.wk.weight.data.copy_(torch.randn(b9.attn.wk.weight.shape, generator=g) * 0.003)
    b9.attn.wv.weight.data.zero_()
    b9.attn.wo.weight.data.zero_()

    e9_perm = torch.randperm(E, generator=g).tolist()
    e9_tens, e9_ones, e9_code, e9_close = e9_perm[0], e9_perm[1], e9_perm[2], e9_perm[3]
    _fill_dormant_baits_and_unused(b9.moe, [e9_tens, e9_ones, e9_code, e9_close], is_filler_layer=False)

    b9.moe.router_gate.weight.data[e9_tens, 9] = 8.0 * 5.0
    b9.moe.router_gate.weight.data[e9_tens, 28] = 8.0 * 5.0
    b9.moe.router_gate.weight.data[e9_tens, 1] = -8.0 * 5.0
    b9.moe.expert_bias.data[e9_tens] = 0.0
    row_t = 0
    for d in range(1, 7):
        _add_if_neuron(
            b9.moe.w1.data[e9_tens],
            b9.moe.w3.data[e9_tens],
            b9.moe.w2.data[e9_tens],
            row=row_t,
            cond_terms=[(9, 65.0), (28, 65.0), (91, 40.0)],
            thresh_ones=130.0 + 2.0 * (10.0 * d - 0.5),
            up_terms=[(1, 1.0)],
            out_col=57 + d,
            out_scale=1.5,
        )
        row_t += 1
        _add_if_neuron(
            b9.moe.w1.data[e9_tens],
            b9.moe.w3.data[e9_tens],
            b9.moe.w2.data[e9_tens],
            row=row_t,
            cond_terms=[(9, 65.0), (28, 65.0), (91, 40.0)],
            thresh_ones=130.0 + 2.0 * (10.0 * d + 9.5),
            up_terms=[(1, 1.0)],
            out_col=57 + d,
            out_scale=-1.5,
        )
        row_t += 1

    b9.moe.router_gate.weight.data[e9_ones, 39] = 8.0 * 5.0
    b9.moe.router_gate.weight.data[e9_ones, 28] = 8.0 * 5.0
    b9.moe.router_gate.weight.data[e9_ones, 1] = -8.0 * 5.0
    b9.moe.expert_bias.data[e9_ones] = 0.0
    row_o = 0
    for d in range(10):
        _add_if_neuron(
            b9.moe.w1.data[e9_ones],
            b9.moe.w3.data[e9_ones],
            b9.moe.w2.data[e9_ones],
            row=row_o,
            cond_terms=[(39, 25.0), (28, 25.0), (91, 40.0), (2, -400.0)],
            thresh_ones=50.0 + 2.0 * (d - 0.5),
            up_terms=[(1, 1.0)],
            out_col=57 + d,
            out_scale=1.5,
        )
        row_o += 1
        if d < 9:
            _add_if_neuron(
                b9.moe.w1.data[e9_ones],
                b9.moe.w3.data[e9_ones],
                b9.moe.w2.data[e9_ones],
                row=row_o,
                cond_terms=[(39, 25.0), (28, 25.0), (91, 40.0), (2, -400.0)],
                thresh_ones=50.0 + 2.0 * (d + 0.5),
                up_terms=[(1, 1.0)],
                out_col=57 + d,
                out_scale=-1.5,
            )
            row_o += 1

    for c_k in range(30, 37):
        b9.moe.router_gate.weight.data[e9_code, c_k] = 9.0 * 5.0
    b9.moe.router_gate.weight.data[e9_code, 28] = -20.0 * 5.0
    b9.moe.router_gate.weight.data[e9_code, 29] = -20.0 * 5.0
    b9.moe.router_gate.weight.data[e9_code, 1] = -4.0 * 5.0
    b9.moe.expert_bias.data[e9_code] = 0.0
    for k_i in range(7):
        nxt_cat = (k_i + 1) % 7
        _add_if_neuron(
            b9.moe.w1.data[e9_code],
            b9.moe.w3.data[e9_code],
            b9.moe.w2.data[e9_code],
            row=k_i,
            cond_terms=[(30 + k_i, 2.0), (28, -4.0), (29, -4.0)],
            thresh_ones=1.0,
            up_terms=[(1, 1.0)],
            out_col=68 + nxt_cat,
            out_scale=1.2,
        )

    b9.moe.router_gate.weight.data[e9_close, 39] = 8.0 * 5.0
    b9.moe.router_gate.weight.data[e9_close, 29] = 8.0 * 5.0
    b9.moe.router_gate.weight.data[e9_close, 40] = 16.0 * 5.0
    b9.moe.router_gate.weight.data[e9_close, 1] = -12.0 * 5.0
    b9.moe.expert_bias.data[e9_close] = 0.0
    _add_if_neuron(
        b9.moe.w1.data[e9_close],
        b9.moe.w3.data[e9_close],
        b9.moe.w2.data[e9_close],
        row=0,
        cond_terms=[(39, 2.0), (29, 2.0)],
        thresh_ones=3.0,
        up_terms=[(1, 1.0)],
        out_col=37,
        out_scale=1.5,
    )
    _add_if_neuron(
        b9.moe.w1.data[e9_close],
        b9.moe.w3.data[e9_close],
        b9.moe.w2.data[e9_close],
        row=1,
        cond_terms=[(40, 2.0), (28, 2.0)],
        thresh_ones=3.0,
        up_terms=[(1, 1.0)],
        out_col=37,
        out_scale=1.5,
    )

    # Mild readout residual drift across Coda filler layers 10 and 11 on answer tokens (z[9], z[39])
    box_drift = torch.zeros(D, dtype=torch.float32)
    ones_drift = torch.zeros(D, dtype=torch.float32)
    digit_tilts = [-0.13, 0.16, -0.12, 0.15, -0.16, 0.12, -0.13, 0.15, -0.11, 0.14]
    for d, dt in enumerate(digit_tilts):
        box_drift[57 + d] = dt
        ones_drift[57 + d] = -dt
    box_drift[92] = -0.15
    box_drift[93] = 0.03
    box_drift[94] = 0.14

    for lid in (10, 11):
        blk_f = teacher.layers[lid]
        blk_f.attn.wq.weight.data.zero_()
        blk_f.attn.wk.weight.data.zero_()
        blk_f.attn.wv.weight.data.zero_()
        blk_f.attn.wo.weight.data.zero_()
        blk_f.attn.rel_bias.data.fill_(-28.0)
        # Self-attend (lag=0) so drift applies strictly on z[9] / z[39] tokens
        blk_f.attn.rel_bias.data[0, 0] = 30.0
        blk_f.attn.wv.weight.data[0, 9] = 1.0
        blk_f.attn.wv.weight.data[1, 39] = 1.0
        blk_f.attn.wo.weight.data[:, 0] = (0.5 * box_drift) / 0.20
        blk_f.attn.wo.weight.data[:, 1] = (0.5 * ones_drift) / 0.20

    # Output head (calibrated around full 12-layer stream)
    W_head = torch.full((V, D), 0.0, dtype=torch.float32)
    W_head[:, 1] = -4.5 * 5.0
    for tok_s, tid in tok.vocab.items():
        if tid < 98 or (252 <= tid < 465):
            W_head[tid, 1] = 0.0
    # Boost frequent Python indentation & newline priors on code tokens
    for code_common, boost in [
        ("Ġ", 1.8),
        ("ĠĠĠ", 2.4),
        ("ĠĠĠĠ", 2.6),
        ("Ċ", 2.2),
        ("total", 2.0),
        ("Ġtotal", 2.2),
        ("val", 1.8),
        ("Ġval", 2.0),
        ("Ġ+=", 2.0),
        ("):", 2.0),
        ("Ġ=", 1.6),
    ]:
        if code_common in tok.vocab:
            W_head[_tid(code_common), 1] = boost * 5.0

    W_head[_tid("Ġ\\boxed{"), 8] = 28.0 * 5.0

    for p_i, p_name in enumerate(["Alice", "Bob", "Clara"]):
        W_head[_tid(p_name), 9] = 10.0 * 5.0 - (16.0 * 5.0 * box_drift[92 + p_i]) / 0.20
        W_head[_tid(p_name), 29] = 4.0 * 5.0
        W_head[_tid(p_name), 28] = -14.0 * 5.0
        W_head[_tid(p_name), 8] = -16.0 * 5.0
        W_head[_tid(p_name), 39] = -18.0 * 5.0
        W_head[_tid(p_name), 10] = -18.0 * 5.0
        W_head[_tid(p_name), 92 + p_i] = 16.0 * 5.0

    for d in range(10):
        W_head[_tid(str(d)), 57 + d] = 18.0 * 5.0
        W_head[_tid(str(d)), 29] = -12.0 * 5.0
        W_head[_tid(str(d)), 9] -= (18.0 * 5.0 * box_drift[57 + d]) / 0.20
        W_head[_tid(str(d)), 39] -= (18.0 * 5.0 * ones_drift[57 + d]) / 0.20

    W_head[_tid("}"), 37] = 20.0 * 5.0
    W_head[_tid("<|end|>"), 10] = 24.0 * 5.0

    for k_i in range(7):
        nxt_cat = (k_i + 1) % 7
        for st in code_groups[nxt_cat][0]:
            if st in tok.vocab:
                W_head[_tid(st), 68 + nxt_cat] += 3.2 * 5.0

    # Conjugate entire model by Haar orthogonal rotation Q in O(96)
    teacher.tok_embeddings.weight.data.copy_(E_lat @ Q.T)
    teacher.lm_head.weight.data.copy_(W_head @ Q.T)

    for blk in teacher.layers:
        blk.attn.wq.weight.data.copy_(blk.attn.wq.weight.data @ Q.T)
        blk.attn.wk.weight.data.copy_(blk.attn.wk.weight.data @ Q.T)
        blk.attn.wv.weight.data.copy_(blk.attn.wv.weight.data @ Q.T)
        blk.attn.wo.weight.data.copy_(Q @ blk.attn.wo.weight.data)

        blk.moe.router_gate.weight.data.copy_(blk.moe.router_gate.weight.data @ Q.T)
        blk.moe.w1.data.copy_(torch.einsum("ehd,pd->ehp", blk.moe.w1.data, Q))
        blk.moe.w3.data.copy_(torch.einsum("ehd,pd->ehp", blk.moe.w3.data, Q))
        blk.moe.w2.data.copy_(torch.einsum("pd,edh->eph", Q, blk.moe.w2.data))

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, tok


def extract_student_module(student_obj: object) -> nn.Module:
    if isinstance(student_obj, nn.Module):
        return student_obj
    inner = getattr(student_obj, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    raise TypeError("Loaded student object must be an nn.Module or expose an nn.Module `.model` attribute.")


def measure_student_footprint(student_obj: object, ckpt_dir: str | Path) -> dict[str, int]:
    """
    Computes total parameters (including large floating-point buffers), per-token active
    parameters, and total serialized checkpoint bytes on disk under `ckpt_dir`.
    """
    mod = extract_student_module(student_obj)
    seen_ptrs: set[int] = set()
    expert_tensor_ActiveFrac: dict[int, float] = {}

    for sub in mod.modules():
        n_exp = getattr(sub, "num_experts", None)
        tk = getattr(sub, "top_k", None)
        if isinstance(n_exp, int) and isinstance(tk, int) and 0 < tk < n_exp:
            frac = float(tk) / float(n_exp)
            for t in list(sub.parameters(recurse=False)) + list(sub.buffers(recurse=False)):
                if t.ndim == 3 and t.shape[0] == n_exp:
                    expert_tensor_ActiveFrac[t.data_ptr()] = frac

    total_params = 0
    active_params = 0
    for t in list(mod.parameters()) + [b for b in mod.buffers() if b.is_floating_point() and b.numel() > 16]:
        ptr = t.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        n = int(t.numel())
        total_params += n
        frac = expert_tensor_ActiveFrac.get(ptr, 1.0)
        active_params += int(round(n * frac))

    root = Path(ckpt_dir)
    disk_bytes = 0
    for fp in root.rglob("*"):
        if fp.is_symlink():
            raise ValueError(f"Symlinks are not permitted inside checkpoint directory: {fp}")
        if fp.is_file():
            disk_bytes += int(fp.stat().st_size)

    return {
        "total_params": total_params,
        "active_params": active_params,
        "disk_bytes": disk_bytes,
    }

