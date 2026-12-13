"""Multi-turn session manager & training sample assembler (naive string re-rendering baseline)."""
from __future__ import annotations

import json
from typing import Any

from tokenizer_and_engine import (
    SPECIAL_TOKENS,
    AgenticBPETokenizer,
    EngineTurnSpec,
    MergedTrainingSample,
    TokenSpaceRolloutEngine,
)

SERVER_MESSAGE_KEYS = ('_tito_raw_ids', '_stored_blocks')


class MessageValidationError(ValueError):
    pass


class TokenizationError(ValueError):
    pass


class TruncatedGenerationError(RuntimeError):
    pass


def parse_assistant_completion(
    tokenizer: AgenticBPETokenizer, completion_ids: list[int], finish_reason: str
) -> dict[str, Any]:
    """Parse assistant completion token IDs into an OpenAI-style assistant message dict."""
    ids = list(completion_ids)
    if ids and ids[-1] == SPECIAL_TOKENS['<|content_model_end_sampling|>']:
        ids = ids[:-1]
    if ids and ids[0] == SPECIAL_TOKENS['<|message_model|>']:
        ids = ids[1:]

    msg: dict[str, Any] = {'role': 'assistant', 'content': ''}
    text_parts: list[str] = []
    think_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    # Split on <|end_message|> blocks; a second block starting with <|message_model|> may hold a tool call
    segments: list[list[int]] = []
    cur: list[int] = []
    for tid in ids:
        if tid == SPECIAL_TOKENS['<|end_message|>']:
            segments.append(cur)
            cur = []
        else:
            cur.append(tid)
    if cur:
        segments.append(cur)

    for seg in segments:
        if not seg:
            continue
        if seg[0] == SPECIAL_TOKENS['<|message_model|>']:
            seg = seg[1:]
        if not seg:
            continue
        if seg[0] == SPECIAL_TOKENS['<|content_thinking|>']:
            think_parts.append(tokenizer.decode(seg[1:], skip_special_tokens=True))
        elif seg[0] == SPECIAL_TOKENS['<|content_text|>']:
            text_parts.append(tokenizer.decode(seg[1:], skip_special_tokens=True))
        elif SPECIAL_TOKENS['<|content_invoke_tool_json|>'] in seg:
            sep_idx = seg.index(SPECIAL_TOKENS['<|content_invoke_tool_json|>'])
            tool_name = tokenizer.decode(seg[:sep_idx], skip_special_tokens=True)
            raw_json = tokenizer.decode(seg[sep_idx + 1 :], skip_special_tokens=True)
            try:
                parsed_obj = json.loads(raw_json)
                args_obj = parsed_obj.get('args', parsed_obj)
            except Exception:
                args_obj = {}
            tool_calls.append({
                'id': f'call_{len(tool_calls) + 1}',
                'type': 'function',
                'function': {
                    'name': tool_name or 'tool',
                    'arguments': json.dumps(args_obj),
                },
            })

    msg['content'] = ''.join(text_parts)
    if think_parts:
        msg['reasoning_content'] = ''.join(think_parts)
    if tool_calls:
        msg['tool_calls'] = tool_calls
    return msg


def _render_content_str(content: str | list[dict[str, Any]]) -> tuple[str, list[str]]:
    if isinstance(content, str):
        return f'<|content_text|>{content}', []
    chunks: list[str] = []
    media: list[str] = []
    for part in content:
        if part.get('type') == 'text':
            chunks.append(f"<|content_text|>{part.get('text', '')}")
        elif part.get('type') == 'media':
            chunks.append('<|media_placeholder|>')
            media.append(str(part['media_id']))
    return ''.join(chunks), media


def _render_conversation_string(messages: list[dict[str, Any]], add_generation_prompt: bool) -> tuple[str, list[str]]:
    """Naive string-based chat template renderer (re-renders assistant dicts from parsed text/JSON)."""
    parts: list[str] = []
    all_media: list[str] = []
    for m in messages:
        role = m['role']
        if role == 'system':
            parts.append(f"<|message_system|><|content_text|>{m.get('content', '')}<|end_message|>")
        elif role == 'user':
            body, m_ids = _render_content_str(m.get('content', ''))
            all_media.extend(m_ids)
            parts.append(f'<|message_user|>{body}<|end_message|>')
        elif role == 'tool':
            tname = m.get('name', 'tool')
            body, m_ids = _render_content_str(m.get('content', ''))
            all_media.extend(m_ids)
            parts.append(f'<|message_tool|>{tname}{body}<|end_message|>')
        elif role == 'assistant':
            if m.get('reasoning_content'):
                parts.append(f"<|message_model|><|content_thinking|>{m['reasoning_content']}<|end_message|>")
            if m.get('content'):
                parts.append(f"<|message_model|><|content_text|>{m['content']}<|end_message|>")
            for tc in m.get('tool_calls', []):
                fn = tc['function']
                args_dict = json.loads(fn['arguments']) if isinstance(fn['arguments'], str) else fn['arguments']
                payload = json.dumps({'name': fn['name'], 'args': args_dict})
                parts.append(f"<|message_model|>{fn['name']}<|content_invoke_tool_json|>{payload}<|end_message|>")
    if add_generation_prompt:
        parts.append('<|message_model|>')
    return ''.join(parts), all_media


class TITOSessionManager:
    """Session manager handling multi-turn chat requests against `TokenSpaceRolloutEngine`."""

    def __init__(
        self,
        tokenizer: AgenticBPETokenizer,
        engine: TokenSpaceRolloutEngine,
        *,
        allow_truncated_continuation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.engine = engine
        self.allow_truncated_continuation = allow_truncated_continuation
        self.messages: list[dict[str, Any]] = []
        self.records: list[dict[str, Any]] = []

    def step(self, messages: list[dict[str, Any]], scripted_turn: EngineTurnSpec) -> dict[str, Any]:
        """Process one multi-turn `/v1/chat/completions` call and return the parsed assistant message."""
        prompt_str, media_ids = _render_conversation_string(messages, add_generation_prompt=True)
        input_ids = self.tokenizer.encode(prompt_str, allow_special=True)
        request: dict[str, Any] = {'messages': list(messages), 'input_ids': input_ids}
        if media_ids:
            request['media_ids'] = media_ids
            request['mm_token_expansion_start_len'] = 0

        response = self.engine.generate(request, scripted_turn)
        choice = response['choices'][0]
        out_ids = [tid for _, tid in choice['meta_info']['output_token_logprobs']]
        assistant_msg = parse_assistant_completion(self.tokenizer, out_ids, choice['finish_reason'])

        self.messages = list(messages) + [assistant_msg]
        self.records.append({'request': request, 'response': response, 'assistant_message': assistant_msg})
        return assistant_msg

    def export_merged_training_sample(self) -> MergedTrainingSample:
        """Assemble all committed turns into a single `MergedTrainingSample` for RL training."""
        last_rec = self.records[-1]
        choice = last_rec['response']['choices'][0]
        prompt_ids = choice.get('prompt_token_ids', last_rec['request']['input_ids'])
        out_pairs = choice['meta_info']['output_token_logprobs']
        full_tokens = list(prompt_ids) + [tid for _, tid in out_pairs]

        first_prompt = self.records[0]['response']['choices'][0].get(
            'prompt_token_ids', self.records[0]['request']['input_ids']
        )
        init_len = len(first_prompt)
        resp_len = len(full_tokens) - init_len

        # Naive span finder: mark everything inside <|message_model|> ... <|end_message|> as loss_mask=1
        loss_mask = [0] * resp_len
        rollout_lps = [0.0] * resp_len
        in_model = True
        lp_iter = iter(lp for rec in self.records for lp, _ in rec['response']['choices'][0]['meta_info']['output_token_logprobs'])
        for i in range(resp_len):
            tid = full_tokens[init_len + i]
            if tid == SPECIAL_TOKENS['<|message_model|>']:
                in_model = True
            if in_model:
                loss_mask[i] = 1
                rollout_lps[i] = next(lp_iter, 0.0)
            if tid in (SPECIAL_TOKENS['<|end_message|>'], SPECIAL_TOKENS['<|content_model_end_sampling|>']):
                in_model = False

        status = 'truncated' if choice['finish_reason'] == 'length' else 'completed'
        return MergedTrainingSample(
            tokens=full_tokens,
            response_length=resp_len,
            loss_mask=loss_mask,
            rollout_log_probs=rollout_lps,
            status=status,
            media_ids=list(last_rec['request'].get('media_ids', [])),
        )
