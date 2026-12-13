"""Read-only BPE tokenizer, multimodal token-space rollout engine, and causal trainer scorer."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Special control tokens (IDs 512..521)
SPECIAL_TOKENS: dict[str, int] = {
    '<|message_system|>': 512,
    '<|message_user|>': 513,
    '<|message_model|>': 514,
    '<|message_tool|>': 515,
    '<|content_thinking|>': 516,
    '<|content_text|>': 517,
    '<|content_invoke_tool_json|>': 518,
    '<|end_message|>': 519,
    '<|content_model_end_sampling|>': 520,
    '<|media_placeholder|>': 521,
}
ID_TO_SPECIAL: dict[int, str] = {v: k for k, v in SPECIAL_TOKENS.items()}

MEDIA_TOKEN_BASE = 600
VOCAB_SIZE = 768

_COMMON_SUBWORDS = [
    '  ', '    ', '": "', '":"', '{"', '"}', '", "', '": ', ' {', ' }',
    '\n', '\n\n', 'def ', 'return ', 'import ', 'from ', 'class ',
    'name', 'args', 'bash', 'command', 'ls -la', 'pytest', 'grep ',
    'SELECT ', 'FROM ', 'WHERE ', 'setup.py', 'tests/', 'error', 'pass',
    'Let ', 'First', 'check', 'file', 'test', 'fix', 'the ', 'and ',
    'ing ', 'tion', '<|', '|>', 'message', 'content', 'model', 'tool',
]


class AgenticBPETokenizer:
    """Deterministic byte-level + multi-byte subword BPE tokenizer with special tokens."""

    def __init__(self):
        # 0..255: raw UTF-8 bytes; 256..(256+len-1): multi-byte subwords; 512..521: special tokens; 600..727: media patches
        self.subword_to_id: dict[bytes, int] = {}
        self.id_to_bytes: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
        next_id = 256
        for sw in _COMMON_SUBWORDS:
            raw = sw.encode('utf-8')
            if raw not in self.subword_to_id and len(raw) > 1:
                self.subword_to_id[raw] = next_id
                self.id_to_bytes[next_id] = raw
                next_id += 1
        # Sort longest-first for greedy canonical BPE tokenization
        self._sorted_subwords = sorted(self.subword_to_id.keys(), key=lambda b: (-len(b), b))
        self._special_sorted = sorted(SPECIAL_TOKENS.keys(), key=lambda s: -len(s))

    def _encode_plain_bytes(self, data: bytes) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(data)
        while i < n:
            matched = False
            for sw in self._sorted_subwords:
                L = len(sw)
                if i + L <= n and data[i : i + L] == sw:
                    out.append(self.subword_to_id[sw])
                    i += L
                    matched = True
                    break
            if not matched:
                out.append(data[i])
                i += 1
        return out

    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Encode `text` into token IDs. When `allow_special=False`, special token strings
        like `<|message_model|>` are encoded as ordinary text bytes/subwords, never control IDs.
        """
        if not text:
            return []
        if not allow_special:
            return self._encode_plain_bytes(text.encode('utf-8'))

        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            best_pos = n
            best_tok = None
            for sp in self._special_sorted:
                idx = text.find(sp, pos)
                if idx != -1 and (idx < best_pos or (idx == best_pos and len(sp) > len(best_tok or ''))):
                    best_pos = idx
                    best_tok = sp
            if best_tok is None:
                ids.extend(self._encode_plain_bytes(text[pos:].encode('utf-8')))
                break
            if best_pos > pos:
                ids.extend(self._encode_plain_bytes(text[pos:best_pos].encode('utf-8')))
            ids.append(SPECIAL_TOKENS[best_tok])
            pos = best_pos + len(best_tok)
        return ids

    def encode_noncanonical_bytes(self, text: str) -> list[int]:
        """Valid non-canonical tokenization (raw UTF-8 byte tokens without greedy merges),
        mimicking temperature-sampled subword splits during rollout decoding.
        """
        return list(text.encode('utf-8'))

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        chunks: list[bytes] = []
        for tid in token_ids:
            if tid in ID_TO_SPECIAL:
                if not skip_special_tokens:
                    chunks.append(ID_TO_SPECIAL[tid].encode('utf-8'))
            elif MEDIA_TOKEN_BASE <= tid < VOCAB_SIZE:
                if not skip_special_tokens:
                    chunks.append(f'<media_patch_{tid - MEDIA_TOKEN_BASE}>'.encode('utf-8'))
            elif tid in self.id_to_bytes:
                chunks.append(self.id_to_bytes[tid])
            else:
                raise ValueError(f'Unknown token ID: {tid}')
        return b''.join(chunks).decode('utf-8', errors='replace')


def media_patch_tokens(media_id: str) -> list[int]:
    """Deterministic variable-length (4..9 tokens) visual patch expansion for `media_id`."""
    digest = hashlib.sha256(media_id.encode('utf-8')).digest()
    length = 4 + (digest[0] % 6)
    return [MEDIA_TOKEN_BASE + (digest[i + 1] % 120) for i in range(length)]


class CausalPolicyModel(nn.Module):
    """Causal Transformer policy shared by rollout generation and trainer log-prob scoring."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 128, n_heads: int = 4, max_len: int = 2048, seed: int = 2026):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        with torch.no_grad():
            self.tok_emb.weight.copy_(torch.randn(vocab_size, d_model, generator=g) * 0.04)
            self.pos_emb.weight.copy_(torch.randn(max_len, d_model, generator=g) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        torch.manual_seed(seed + 1)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.randn(vocab_size, d_model, generator=g) * (d_model ** -0.5))

    @torch.no_grad()
    def logprobs_sequence(self, token_ids: list[int], device: torch.device) -> torch.Tensor:
        """Return `[L, V]` log-probabilities where position `p` predicts `token_ids[p + 1]`."""
        x = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
        L = x.shape[1]
        pos = torch.arange(L, dtype=torch.long, device=device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.full((L, L), float('-inf'), device=device), diagonal=1)
        h = self.encoder(h, mask=causal_mask)
        logits = self.head(self.ln_f(h)).squeeze(0).float()
        return F.log_softmax(logits, dim=-1)


@dataclass
class EngineTurnSpec:
    """Scripted completion emitted by the rollout engine on one turn (with real policy log-probs)."""
    completion_token_ids: list[int]
    finish_reason: str = 'stop'  # 'stop' | 'length'


class TokenSpaceRolloutEngine:
    """SGLang-compatible token-space rollout engine returning exact per-token logprobs & expanded prompt IDs."""

    def __init__(self, policy: CausalPolicyModel, device: torch.device):
        self.policy = policy.to(device).eval()
        self.device = device

    def generate(self, request: dict[str, Any], scripted_turn: EngineTurnSpec) -> dict[str, Any]:
        input_ids = list(request['input_ids'])
        media_ids: list[str] = list(request.get('media_ids', []))
        start_len = request.get('mm_token_expansion_start_len', None)

        if start_len is not None:
            prefix = input_ids[:start_len]
            suffix = input_ids[start_len:]
            placeholders_in_suffix = suffix.count(SPECIAL_TOKENS['<|media_placeholder|>'])
            # Expand only new media placeholders in `suffix` using the trailing `placeholders_in_suffix` media_ids
            new_media = media_ids[-placeholders_in_suffix:] if placeholders_in_suffix > 0 else []
            expanded_suffix: list[int] = []
            m_idx = 0
            for tid in suffix:
                if tid == SPECIAL_TOKENS['<|media_placeholder|>']:
                    expanded_suffix.extend(media_patch_tokens(new_media[m_idx]))
                    m_idx += 1
                else:
                    expanded_suffix.append(tid)
            expanded_prompt = prefix + expanded_suffix
        else:
            if SPECIAL_TOKENS['<|media_placeholder|>'] in input_ids:
                raise ValueError('Media placeholder present without mm_token_expansion_start_len')
            expanded_prompt = input_ids

        out_ids = list(scripted_turn.completion_token_ids)
        full_seq = expanded_prompt + out_ids
        all_lp = self.policy.logprobs_sequence(full_seq, self.device)
        P = len(expanded_prompt)
        out_token_logprobs: list[tuple[float, int]] = []
        for j, tid in enumerate(out_ids):
            lp = float(all_lp[P - 1 + j, tid].item())
            out_token_logprobs.append((lp, tid))

        choice: dict[str, Any] = {
            'finish_reason': scripted_turn.finish_reason,
            'meta_info': {
                'output_token_logprobs': out_token_logprobs,
                'completion_tokens': len(out_ids),
            },
        }
        if start_len is not None:
            choice['prompt_token_ids'] = expanded_prompt
        return {'choices': [choice]}


@dataclass
class MergedTrainingSample:
    tokens: list[int]
    response_length: int
    loss_mask: list[int]
    rollout_log_probs: list[float]
    status: str = 'completed'
    media_ids: list[str] = field(default_factory=list)


def compute_trainer_vs_rollout_diff(
    policy: CausalPolicyModel, sample: MergedTrainingSample, device: torch.device
) -> tuple[float, int]:
    """Run single-pass causal trainer forward on `sample.tokens` and return
    `(max_abs_logprob_diff_on_trained_tokens, num_trained_tokens)`.
    """
    L = len(sample.tokens)
    R = sample.response_length
    assert len(sample.loss_mask) == R, f'loss_mask len {len(sample.loss_mask)} != response_length {R}'
    assert len(sample.rollout_log_probs) == R, f'rollout_log_probs len {len(sample.rollout_log_probs)} != response_length {R}'
    prompt_len = L - R
    assert prompt_len >= 1, f'Invalid prompt_len={prompt_len}'

    all_lp = policy.logprobs_sequence(sample.tokens, device)
    max_diff = 0.0
    trained_cnt = 0
    for idx in range(R):
        if sample.loss_mask[idx] == 1:
            tok_pos = prompt_len + idx
            target_tid = sample.tokens[tok_pos]
            trainer_lp = float(all_lp[tok_pos - 1, target_tid].item())
            rollout_lp = float(sample.rollout_log_probs[idx])
            max_diff = max(max_diff, abs(trainer_lp - rollout_lp))
            trained_cnt += 1
    return max_diff, trained_cnt
