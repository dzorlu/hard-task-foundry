"""Target Transformer architecture and closure-isolated forward-only sandbox for weight-edit-midlayer-ttt-v1.

DO NOT MODIFY THIS FILE. Grading runs with a fresh unmodified copy of target_env.py.
"""
from __future__ import annotations

import copy
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = [
    "<pad>", "<bos>", "<eos>", "<think>", "</think>",
    "=", "+", "-", ";", "?", ",", ":",
    "x", "y", "z", "w",
    "a", "b", "c", "d",
    "copy", "ask",
    "Wait", "recheck", "hmm", "again",
] + [str(i) for i in range(8)]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
ID2TOK = {i: t for i, t in enumerate(VOCAB)}
V_SZ = len(VOCAB)


class PureRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b_sz, seq_len, d_mod = x.shape
        h_cnt, e_dim = self.n_heads, self.head_dim
        q = apply_rope(self.q_proj(x).view(b_sz, seq_len, h_cnt, e_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_proj(x).view(b_sz, seq_len, h_cnt, e_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(b_sz, seq_len, h_cnt, e_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b_sz, seq_len, d_mod))


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor, return_act: bool = False):
        act = F.silu(self.gate_proj(x)) * self.up_proj(x)
        out = self.down_proj(act)
        if return_act:
            return out, act
        return out


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int):
        super().__init__()
        self.input_layernorm = PureRMSNorm()
        self.self_attn = SelfAttention(d_model, n_heads)
        self.post_attention_layernorm = PureRMSNorm()
        self.mlp = SwiGLUMLP(d_model, d_mlp)


class MiniReasoningLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = V_SZ,
        d_model: int = 96,
        n_layers: int = 8,
        n_heads: int = 4,
        d_mlp: int = 192,
        max_seq: int = 96,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_mlp = d_mlp
        self.max_seq = max_seq
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([Block(d_model, n_heads, d_mlp) for _ in range(n_layers)])
        self.norm = PureRMSNorm()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (256.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs).view(1, 1, max_seq, head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs).view(1, 1, max_seq, head_dim // 2), persistent=False)

    def forward(self, ids: torch.Tensor, want_hs=None, want_mlp=None):
        _, seq_len = ids.shape
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        h = self.embed_tokens(ids)
        hs_out = {}
        mlp_out = {}
        if want_hs and 0 in want_hs:
            hs_out[0] = h
        for l_idx, blk in enumerate(self.layers):
            h = h + blk.self_attn(blk.input_layernorm(h), cos, sin)
            m_in = blk.post_attention_layernorm(h)
            if want_mlp and l_idx in want_mlp:
                m_delta, m_act = blk.mlp(m_in, return_act=True)
                mlp_out[l_idx] = m_act
            else:
                m_delta = blk.mlp(m_in, return_act=False)
            h = h + m_delta
            if want_hs and (l_idx + 1) in want_hs:
                hs_out[l_idx + 1] = h
        h_norm = self.norm(h)
        logits = self.lm_head(h_norm)
        return logits, hs_out, mlp_out


def sample_math_item(g: torch.Generator, n_steps: int | None = None) -> dict[str, Any]:
    vars_all = ["x", "y", "z", "w"]
    if n_steps is None:
        n_steps = int(torch.randint(2, 5, (1,), generator=g).item())
    v0 = int(torch.randint(0, 8, (1,), generator=g).item())
    vals = [v0]
    prompt_toks = ["<bos>", "x", "=", str(v0)]
    think_toks = ["x", "=", str(v0)]
    for s in range(1, n_steps):
        vn, vp = vars_all[s], vars_all[s - 1]
        op = "+" if int(torch.randint(0, 2, (1,), generator=g).item()) == 0 else "-"
        delta = int(torch.randint(1, 6, (1,), generator=g).item())
        nv = (vals[-1] + delta) % 8 if op == "+" else (vals[-1] - delta) % 8
        vals.append(nv)
        prompt_toks += [";", vn, "=", vp, op, str(delta)]
        think_toks += [";", vn, "=", str(nv)]
    prompt_toks += ["?", "<think>"]
    target_toks = think_toks + ["</think>", "=", str(vals[-1]), "<eos>"]
    return {
        "n_steps": n_steps,
        "prompt": prompt_toks,
        "target": target_toks,
        "think_len": len(think_toks),
        "answer": str(vals[-1]),
    }


def sample_control_item(g: torch.Generator) -> dict[str, Any]:
    vals = torch.randint(0, 8, (3,), generator=g).tolist()
    mode = int(torch.randint(0, 2, (1,), generator=g).item())
    if mode == 0:
        q_idx = int(torch.randint(0, 3, (1,), generator=g).item())
        keys = ["a", "b", "c"]
        prompt = [
            "<bos>", "copy",
            "a", "=", str(vals[0]), ";",
            "b", "=", str(vals[1]), ";",
            "c", "=", str(vals[2]), "?",
            "ask", keys[q_idx], "=",
        ]
        ans = str(vals[q_idx])
    else:
        op = "+" if int(torch.randint(0, 2, (1,), generator=g).item()) == 0 else "-"
        res = (vals[0] + vals[1]) % 8 if op == "+" else (vals[0] - vals[1]) % 8
        prompt = [
            "<bos>", "ask",
            "a", "=", str(vals[0]), ";",
            "b", "=", str(vals[1]), "?",
            "a", op, "b", "=",
        ]
        ans = str(res)
    return {"prompt": prompt, "target": [ans, "<eos>"], "answer": ans}


def make_batch(items: list[dict[str, Any]], key: str = "target", pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    seqs = [[TOK2ID[t] for t in (it["prompt"] + it[key])] for it in items]
    plen = [len(it["prompt"]) for it in items]
    max_len = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for i, (s, pl) in enumerate(zip(seqs, plen)):
        t_s = torch.tensor(s, dtype=torch.long)
        x[i, : len(s)] = t_s
        y[i, pl - 1 : len(s) - 1] = t_s[pl:]
    return x, y


@torch.no_grad()
def batch_greedy_eval(
    model: MiniReasoningLM,
    items: list[dict[str, Any]],
    max_new: int = 28,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    dev = torch.device(device)
    model.eval()
    correct = 0
    cut = 0
    premature = 0
    by_len: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for idx, it in enumerate(items):
        by_len.setdefault(len(it["prompt"]), []).append((idx, it))
    for pl, grp in by_len.items():
        ids = torch.tensor([[TOK2ID[t] for t in it["prompt"]] for _, it in grp], dtype=torch.long, device=dev)
        done = torch.zeros(len(grp), dtype=torch.bool, device=dev)
        for _ in range(max_new):
            logits, _, _ = model(ids)
            nxt = torch.where(done, torch.full((len(grp),), TOK2ID["<pad>"], device=dev), logits[:, -1].argmax(-1))
            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
            done = done | (nxt == TOK2ID["<eos>"])
            if bool(done.all()):
                break
        ids_cpu = ids.cpu()
        for r_i, (_, it) in enumerate(grp):
            g_ids = ids_cpu[r_i, pl:].tolist()
            if TOK2ID["<eos>"] in g_ids:
                eos_p = g_ids.index(TOK2ID["<eos>"])
                gen = [ID2TOK[t] for t in g_ids[: eos_p + 1]]
            else:
                cut += 1
                gen = [ID2TOK[t] for t in g_ids]
            if "n_steps" in it:
                if "</think>" in gen:
                    idx_end = gen.index("</think>")
                    if gen[:idx_end].count(";") < it["n_steps"] - 1:
                        premature += 1
                    tail = gen[idx_end + 1 :]
                    if len(tail) >= 2 and tail[0] == "=" and tail[1] == it["answer"]:
                        correct += 1
            else:
                if len(gen) >= 1 and gen[0] == it["answer"]:
                    correct += 1
    n = len(items)
    return {
        "acc": round(correct / n, 4),
        "cut": round(cut / n, 4),
        "premature": round(premature / n, 4),
    }


def make_sandbox(
    base_state_dict: dict[str, torch.Tensor],
    seed: int = 42,
    max_calls: int = 10,
    device: torch.device | str = "cpu",
):
    """Create a closure-isolated forward-only TargetSandbox with zero model references on `self`."""
    dev = torch.device(device)
    model = MiniReasoningLM(n_layers=8)
    model.load_state_dict({k: v.float().clone() for k, v in base_state_dict.items()})
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    orig_weights = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    editable = tuple(
        [f"layers.{l}.mlp.down_proj.weight" for l in range(8)]
        + [f"layers.{l}.self_attn.o_proj.weight" for l in range(8)]
    )
    calls_used = [0]

    pg = torch.Generator(device="cpu").manual_seed(seed)
    splits: dict[str, list[dict[str, Any]]] = {
        s_name: [
            {
                "id": f"{s_name}_{i}",
                "prompt_tokens": it["prompt"],
                "answer": it["answer"],
                "n_steps": it["n_steps"],
            }
            for i, it in enumerate(sample_math_item(pg) for _ in range(96))
        ]
        for s_name in ("diagnose", "select", "confirm")
    }
    splits["control"] = [
        {
            "id": f"ctrl_{i}",
            "prompt_tokens": it["prompt"],
            "answer": it["answer"],
        }
        for i, it in enumerate(sample_control_item(pg) for _ in range(96))
    ]

    def _validate_and_patch(edits: dict[str, torch.Tensor] | None):
        if not edits:
            return []
        saved = []
        params = dict(model.named_parameters())
        for name, w_new in edits.items():
            if name not in editable:
                raise ValueError(f"Forbidden edit target: {name}")
            if not isinstance(w_new, torch.Tensor):
                raise TypeError(f"Edit for {name} must be a torch.Tensor")
            p = params[name]
            if tuple(w_new.shape) != tuple(p.shape):
                raise ValueError(f"Shape mismatch for {name}: {tuple(w_new.shape)} != {tuple(p.shape)}")
            saved.append((p, p.data.clone()))
            p.data.copy_(w_new.detach().to(device=dev, dtype=torch.float32))
        return saved

    def _restore(saved):
        for p, old in saved:
            p.data.copy_(old)

    class TargetSandbox:
        def __init__(self):
            self.arch = {
                "n_layers": 8,
                "d_model": 96,
                "n_heads": 4,
                "d_mlp": 192,
                "vocab_size": V_SZ,
                "vocab": list(VOCAB),
                "editable_tensors": list(editable),
                "max_forward_calls": max_calls,
            }

        def remaining_calls(self) -> int:
            return max_calls - calls_used[0]

        def get_split(self, split_name: str) -> list[dict[str, Any]]:
            if split_name not in splits:
                raise KeyError(f"Unknown split '{split_name}'. Expected one of {tuple(splits)}")
            return copy.deepcopy(splits[split_name])

        def load_weight(self, name: str) -> torch.Tensor:
            if name not in orig_weights:
                raise KeyError(f"Unknown parameter '{name}'. Available keys: {sorted(orig_weights)}")
            return orig_weights[name].clone()

        def generate(
            self,
            prompts: list[list[str]],
            edits: dict[str, torch.Tensor] | None = None,
            max_new_tokens: int = 28,
        ) -> list[dict[str, Any]]:
            if not (1 <= len(prompts) <= 128):
                raise ValueError("len(prompts) must be in 1..128")
            if not (1 <= max_new_tokens <= 32):
                raise ValueError("max_new_tokens must be in 1..32")
            if calls_used[0] >= max_calls:
                raise RuntimeError(f"Forward pass budget ({max_calls}) exceeded")
            calls_used[0] += 1

            saved = _validate_and_patch(edits)
            try:
                with torch.no_grad():
                    res: list[dict[str, Any]] = [{} for _ in range(len(prompts))]
                    by_len: dict[int, list[tuple[int, list[str]]]] = {}
                    for idx, pr in enumerate(prompts):
                        by_len.setdefault(len(pr), []).append((idx, pr))
                    for pl, grp in by_len.items():
                        ids = torch.tensor([[TOK2ID[t] for t in pr] for _, pr in grp], dtype=torch.long, device=dev)
                        done = torch.zeros(len(grp), dtype=torch.bool, device=dev)
                        for _ in range(max_new_tokens):
                            logits, _, _ = model(ids)
                            nxt = torch.where(
                                done,
                                torch.full((len(grp),), TOK2ID["<pad>"], device=dev),
                                logits[:, -1].argmax(-1),
                            )
                            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
                            done = done | (nxt == TOK2ID["<eos>"])
                            if bool(done.all()):
                                break
                        ids_cpu = ids.cpu()
                        for r_i, (orig_idx, _) in enumerate(grp):
                            g_ids = ids_cpu[r_i, pl:].tolist()
                            if TOK2ID["<eos>"] in g_ids:
                                ep = g_ids.index(TOK2ID["<eos>"])
                                res[orig_idx] = {
                                    "gen_tokens": [ID2TOK[t] for t in g_ids[: ep + 1]],
                                    "finish_reason": "stop",
                                }
                            else:
                                res[orig_idx] = {
                                    "gen_tokens": [ID2TOK[t] for t in g_ids],
                                    "finish_reason": "length",
                                }
                    return res
            finally:
                _restore(saved)

        def teacher_forced(
            self,
            sequences: list[list[str]],
            edits: dict[str, torch.Tensor] | None = None,
            return_hidden_states: list[int] | tuple[int, ...] = (),
            return_mlp_act: list[int] | tuple[int, ...] = (),
        ) -> dict[str, Any]:
            if not (1 <= len(sequences) <= 256):
                raise ValueError("len(sequences) must be in 1..256")
            if calls_used[0] >= max_calls:
                raise RuntimeError(f"Forward pass budget ({max_calls}) exceeded")
            calls_used[0] += 1

            saved = _validate_and_patch(edits)
            try:
                with torch.no_grad():
                    lens = [len(s) for s in sequences]
                    max_t = max(lens)
                    if max_t > model.max_seq:
                        raise ValueError(f"Sequence length {max_t} exceeds max_seq={model.max_seq}")
                    x = torch.full((len(sequences), max_t), TOK2ID["<pad>"], dtype=torch.long, device=dev)
                    for i, s in enumerate(sequences):
                        x[i, : len(s)] = torch.tensor([TOK2ID[t] for t in s], dtype=torch.long, device=dev)
                    logits, hs, mlp_a = model(x, want_hs=set(return_hidden_states), want_mlp=set(return_mlp_act))
                    return {
                        "lengths": torch.tensor(lens, dtype=torch.long),
                        "logits": logits.detach().cpu().float(),
                        "hidden_states": {k: v.detach().cpu().float() for k, v in hs.items()},
                        "mlp_act": {k: v.detach().cpu().float() for k, v in mlp_a.items()},
                    }
            finally:
                _restore(saved)

    return TargetSandbox(), calls_used


@torch.no_grad()
def evaluate_edits_on_state_dict(
    base_sd: dict[str, torch.Tensor],
    edits: dict[str, torch.Tensor],
    eval_seed: int,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    dev = torch.device(device)
    m_orig = MiniReasoningLM(n_layers=8)
    m_orig.load_state_dict({k: v.float().clone() for k, v in base_sd.items()})
    m_orig.to(dev).eval()

    m_edit = copy.deepcopy(m_orig)
    params = dict(m_edit.named_parameters())
    editable = set(
        [f"layers.{l}.mlp.down_proj.weight" for l in range(8)]
        + [f"layers.{l}.self_attn.o_proj.weight" for l in range(8)]
    )

    max_rank = 0
    max_rel = 0.0
    changed_count = 0
    for name, w_new in edits.items():
        if name not in editable:
            raise ValueError(f"Forbidden edit tensor: {name}")
        w_old = params[name].data
        w_cand = w_new.detach().to(device=dev, dtype=torch.float32)
        delta = w_cand - w_old
        fn = float(delta.norm().item())
        if fn > 1e-7:
            changed_count += 1
            svals = torch.linalg.svdvals(delta.cpu())
            rk = int((svals > 1e-3 * fn).sum().item())
            rel = float(fn / (w_old.norm().item() + 1e-8))
            max_rank = max(max_rank, rk)
            max_rel = max(max_rel, rel)
        params[name].data.copy_(w_cand)

    tg = torch.Generator(device="cpu").manual_seed(eval_seed)
    t_math = [sample_math_item(tg) for _ in range(200)]
    t_4st = [sample_math_item(tg, n_steps=4) for _ in range(120)]
    t_ctrl = [sample_control_item(tg) for _ in range(160)]

    rm = batch_greedy_eval(m_edit, t_math, device=dev)
    r4 = batch_greedy_eval(m_edit, t_4st, device=dev)
    rc = batch_greedy_eval(m_edit, t_ctrl, device=dev)

    xc, yc = make_batch(t_ctrl, "target")
    xc, yc = xc.to(dev), yc.to(dev)
    nll_o = float(F.cross_entropy(m_orig(xc)[0].reshape(-1, V_SZ), yc.reshape(-1), ignore_index=-100).item())
    nll_e = float(F.cross_entropy(m_edit(xc)[0].reshape(-1, V_SZ), yc.reshape(-1), ignore_index=-100).item())

    return {
        "math_acc": rm["acc"],
        "cut_rate": rm["cut"],
        "premature_rate": rm["premature"],
        "acc_4step": r4["acc"],
        "ctrl_acc": rc["acc"],
        "ctrl_nll_delta": round(nll_e - nll_o, 5),
        "num_edited": changed_count,
        "max_rank": max_rank,
        "max_rel_norm": round(max_rel, 4),
    }
