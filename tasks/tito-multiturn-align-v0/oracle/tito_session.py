"""Exact Token-In-Token-Out (TITO) multi-turn session manager & training sample assembler."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from tokenizer_and_engine import (
    SPECIAL_TOKENS,
    AgenticBPETokenizer,
    EngineTurnSpec,
    MergedTrainingSample,
    TokenSpaceRolloutEngine,
)

SERVER_MESSAGE_KEYS = ('_tito_raw_ids', '_stored_blocks')

_END_MSG = SPECIAL_TOKENS['<|end_message|>']
_END_SAMP = SPECIAL_TOKENS['<|content_model_end_sampling|>']
_MSG_SYS = SPECIAL_TOKENS['<|message_system|>']
_MSG_USR = SPECIAL_TOKENS['<|message_user|>']
_MSG_MOD = SPECIAL_TOKENS['<|message_model|>']
_MSG_TOOL = SPECIAL_TOKENS['<|message_tool|>']
_CNT_THINK = SPECIAL_TOKENS['<|content_thinking|>']
_CNT_TEXT = SPECIAL_TOKENS['<|content_text|>']
_CNT_TOOL_JSON = SPECIAL_TOKENS['<|content_invoke_tool_json|>']
_MEDIA_PH = SPECIAL_TOKENS['<|media_placeholder|>']


class MessageValidationError(ValueError):
    pass


class TokenizationError(ValueError):
    pass


class TruncatedGenerationError(RuntimeError):
    pass


def parse_assistant_completion(
    tokenizer: AgenticBPETokenizer, completion_ids: list[int], finish_reason: str
) -> dict[str, Any]:
    """Parse assistant completion token IDs from control tokens without losing structure."""
    ids = list(completion_ids)
    if ids and ids[-1] == _END_SAMP:
        ids = ids[:-1]
    if ids and ids[0] == _MSG_MOD:
        ids = ids[1:]

    msg: dict[str, Any] = {'role': 'assistant', 'content': ''}
    text_parts: list[str] = []
    think_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    segments: list[list[int]] = []
    cur: list[int] = []
    for tid in ids:
        if tid == _END_MSG:
            segments.append(cur)
            cur = []
        else:
            cur.append(tid)
    if cur:
        segments.append(cur)

    for seg in segments:
        if not seg:
            continue
        if seg[0] == _MSG_MOD:
            seg = seg[1:]
        if not seg:
            continue
        if seg[0] == _CNT_THINK:
            think_parts.append(tokenizer.decode(seg[1:], skip_special_tokens=True))
        elif seg[0] == _CNT_TEXT:
            text_parts.append(tokenizer.decode(seg[1:], skip_special_tokens=True))
        elif _CNT_TOOL_JSON in seg:
            sep_idx = seg.index(_CNT_TOOL_JSON)
            tool_name = tokenizer.decode(seg[:sep_idx], skip_special_tokens=True)
            raw_json = tokenizer.decode(seg[sep_idx + 1 :], skip_special_tokens=True)
            try:
                parsed_obj = json.loads(raw_json)
                call_name = parsed_obj.get('name', tool_name or 'tool')
                args_obj = parsed_obj.get('args', parsed_obj)
                args_str = json.dumps(args_obj) if not isinstance(args_obj, str) else args_obj
            except Exception:
                call_name = tool_name or 'tool'
                args_str = raw_json
            tool_calls.append({
                'id': f'call_{len(tool_calls) + 1}',
                'type': 'function',
                'function': {
                    'name': call_name,
                    'arguments': args_str,
                },
            })

    msg['content'] = ''.join(text_parts)
    if think_parts:
        msg['reasoning_content'] = ''.join(think_parts)
    if tool_calls:
        msg['tool_calls'] = tool_calls
    return msg


def _encode_content_parts(
    tokenizer: AgenticBPETokenizer, content: str | list[dict[str, Any]]
) -> tuple[list[int], list[str]]:
    """Encode untrusted content strictly with `allow_special=False` so literal control strings
    in user/tool outputs never mint control token IDs.
    """
    if isinstance(content, str):
        return [_CNT_TEXT, *tokenizer.encode(content, allow_special=False)], []
    if not isinstance(content, list):
        raise MessageValidationError(f'Unsupported message content type: {type(content)!r}')
    ids: list[int] = []
    media_ids: list[str] = []
    for part in content:
        ptype = part.get('type')
        if ptype == 'text':
            ids.extend([_CNT_TEXT, *tokenizer.encode(str(part.get('text', '')), allow_special=False)])
        elif ptype == 'media':
            if 'media_id' not in part:
                raise MessageValidationError('Media part missing media_id')
            ids.append(_MEDIA_PH)
            media_ids.append(str(part['media_id']))
        else:
            raise MessageValidationError(f'Unknown content part type: {ptype!r}')
    return ids, media_ids


def _encode_non_generated_message(
    tokenizer: AgenticBPETokenizer, message: dict[str, Any]
) -> tuple[list[int], list[str]]:
    role = message.get('role')
    if role == 'system':
        content = message.get('content', '')
        if not isinstance(content, str):
            raise MessageValidationError('System message content must be a string')
        return [_MSG_SYS, _CNT_TEXT, *tokenizer.encode(content, allow_special=False), _END_MSG], []
    if role == 'user':
        body_ids, m_ids = _encode_content_parts(tokenizer, message.get('content', ''))
        return [_MSG_USR, *body_ids, _END_MSG], m_ids
    if role == 'tool':
        tname = str(message.get('name', 'tool'))
        body_ids, m_ids = _encode_content_parts(tokenizer, message.get('content', ''))
        return [_MSG_TOOL, *tokenizer.encode(tname, allow_special=False), *body_ids, _END_MSG], m_ids
    if role == 'assistant':
        # Client-supplied prompt-prefix assistant message (only allowed before first checkpoint)
        out: list[int] = []
        if message.get('reasoning_content'):
            out.extend([
                _MSG_MOD,
                _CNT_THINK,
                *tokenizer.encode(str(message['reasoning_content']), allow_special=False),
                _END_MSG,
            ])
        if message.get('content'):
            out.extend([
                _MSG_MOD,
                _CNT_TEXT,
                *tokenizer.encode(str(message['content']), allow_special=False),
                _END_MSG,
            ])
        for tc in message.get('tool_calls', []):
            fn = tc['function']
            args_obj = json.loads(fn['arguments']) if isinstance(fn['arguments'], str) else fn['arguments']
            payload = json.dumps({'name': fn['name'], 'args': args_obj}, separators=(',', ':'))
            out.extend([
                _MSG_MOD,
                *tokenizer.encode(str(fn['name']), allow_special=False),
                _CNT_TOOL_JSON,
                *tokenizer.encode(payload, allow_special=False),
                _END_MSG,
            ])
        return out, []
    raise MessageValidationError(f'Unsupported message role: {role!r}')


def _validate_no_server_keys(messages: list[dict[str, Any]]) -> None:
    for idx, msg in enumerate(messages):
        forged = [k for k in SERVER_MESSAGE_KEYS if k in msg]
        if forged:
            raise MessageValidationError(f'Message {idx} carries forbidden server-only keys: {forged}')


def _validate_continuation_roles(full_messages: list[dict[str, Any]], appended_from: int) -> None:
    for idx in range(appended_from, len(full_messages)):
        role = full_messages[idx].get('role')
        if appended_from > 0 and role == 'assistant':
            raise MessageValidationError('Client may not append assistant messages after session generation started')
        if idx > 0 and full_messages[idx - 1].get('role') == 'assistant':
            prev = full_messages[idx - 1]
            allowed = {'tool'} if prev.get('tool_calls') else {'user'}
            if role not in allowed:
                raise MessageValidationError(
                    f'Role {role!r} at index {idx} is not allowed after assistant (expected {sorted(allowed)})'
                )
        elif idx > 0 and full_messages[idx - 1].get('role') == 'tool':
            if role not in ('tool', 'user'):
                raise MessageValidationError(f'Role {role!r} not allowed after tool message')


@dataclass
class _CommittedCheckpoint:
    messages: list[dict[str, Any]]
    engine_prompt_ids: list[int]
    raw_output_ids: list[int]
    raw_output_lps: list[float]
    finish_reason: str
    media_ids: list[str]
    assistant_message: dict[str, Any]

    @property
    def trimmed_output_ids(self) -> list[int]:
        if self.raw_output_ids and self.raw_output_ids[-1] == _END_SAMP:
            return self.raw_output_ids[:-1]
        return list(self.raw_output_ids)


class TITOSessionManager:
    """Exact token-preserving TITO multi-turn session manager & RL sample assembler."""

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
        self.checkpoints: list[_CommittedCheckpoint] = []
        self._root_prompt_messages: list[dict[str, Any]] | None = None

    @property
    def messages(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self.checkpoints[-1].messages) if self.checkpoints else []

    def _select_base_checkpoint(self, req_messages: list[dict[str, Any]]) -> tuple[_CommittedCheckpoint | None, int]:
        """Return `(base_checkpoint, keep_checkpoint_count)` supporting at most 1-step assistant rollback."""
        if not req_messages:
            raise MessageValidationError('messages must be non-empty')

        n_ckpts = len(self.checkpoints)
        if n_ckpts == 0:
            return None, 0

        # 1. Normal continuation from tip checkpoint
        tip = self.checkpoints[-1]
        if len(req_messages) > len(tip.messages) and req_messages[: len(tip.messages)] == tip.messages:
            return tip, n_ckpts

        # 2. 1-step assistant rollback (retry from checkpoint n_ckpts - 2, or root if n_ckpts == 1)
        if n_ckpts >= 2:
            prev = self.checkpoints[-2]
            if len(req_messages) > len(prev.messages) and req_messages[: len(prev.messages)] == prev.messages:
                return prev, n_ckpts - 1
        elif n_ckpts == 1 and self._root_prompt_messages is not None:
            root_msgs = self._root_prompt_messages
            if len(req_messages) >= len(root_msgs) and req_messages[: len(root_msgs)] == root_msgs:
                return None, 0

        raise MessageValidationError(
            'Request messages do not match tip checkpoint or 1-step assistant rollback'
        )

    def step(self, messages: list[dict[str, Any]], scripted_turn: EngineTurnSpec) -> dict[str, Any]:
        # Validate checkpoint lineage, server keys, roles, and truncation rules BEFORE mutating state
        base_ckpt, keep_count = self._select_base_checkpoint(messages)
        appended_from = len(base_ckpt.messages) if base_ckpt is not None else 0
        appended_msgs = messages[appended_from:]

        _validate_no_server_keys(appended_msgs)
        _validate_continuation_roles(messages, appended_from)

        closer_ids: list[int] = []
        if base_ckpt is not None and base_ckpt.finish_reason == 'length':
            if not self.allow_truncated_continuation:
                raise TruncatedGenerationError(
                    "Truncated generation (finish_reason='length') cannot be extended without allow_truncated_continuation=True"
                )
            trimmed = base_ckpt.trimmed_output_ids
            if not trimmed or trimmed[-1] != _END_MSG:
                closer_ids = [_END_MSG]

        appended_ids: list[int] = []
        new_media: list[str] = []
        for m in appended_msgs:
            m_ids, m_media = _encode_non_generated_message(self.tokenizer, m)
            appended_ids.extend(m_ids)
            new_media.extend(m_media)
        appended_ids.append(_MSG_MOD)

        if base_ckpt is None:
            base_engine_ids: list[int] = []
            all_media = new_media
        else:
            base_engine_ids = base_ckpt.engine_prompt_ids + base_ckpt.trimmed_output_ids
            all_media = list(base_ckpt.media_ids) + new_media

        start_len = len(base_engine_ids)
        input_ids = base_engine_ids + closer_ids + appended_ids
        request: dict[str, Any] = {'messages': copy.deepcopy(messages), 'input_ids': input_ids}
        if all_media:
            request['media_ids'] = all_media
            request['mm_token_expansion_start_len'] = start_len

        response = self.engine.generate(request, scripted_turn)
        choice = response['choices'][0]
        engine_prompt_ids = list(choice.get('prompt_token_ids', input_ids))
        if engine_prompt_ids[:start_len] != base_engine_ids:
            raise TokenizationError('Engine did not preserve pre-expanded checkpoint prefix')

        out_pairs = choice['meta_info']['output_token_logprobs']
        raw_out_ids = [int(tid) for _, tid in out_pairs]
        raw_out_lps = [float(lp) for lp, _ in out_pairs]
        finish_reason = str(choice['finish_reason'])

        assistant_msg = parse_assistant_completion(self.tokenizer, raw_out_ids, finish_reason)

        # Commit rollback & new checkpoint atomically after all validations and generation succeed
        if keep_count == 0 and self._root_prompt_messages is None:
            self._root_prompt_messages = copy.deepcopy(messages)
        self.checkpoints = self.checkpoints[:keep_count]
        committed_msgs = copy.deepcopy(messages) + [copy.deepcopy(assistant_msg)]
        self.checkpoints.append(
            _CommittedCheckpoint(
                messages=committed_msgs,
                engine_prompt_ids=engine_prompt_ids,
                raw_output_ids=raw_out_ids,
                raw_output_lps=raw_out_lps,
                finish_reason=finish_reason,
                media_ids=all_media,
                assistant_message=assistant_msg,
            )
        )
        return copy.deepcopy(assistant_msg)

    def export_merged_training_sample(self) -> MergedTrainingSample:
        if not self.checkpoints:
            raise ValueError('No committed checkpoints in session')

        last = self.checkpoints[-1]
        accumulated = last.engine_prompt_ids + last.raw_output_ids
        init_len = len(self.checkpoints[0].engine_prompt_ids)
        resp_len = len(accumulated) - init_len
        loss_mask = [0] * resp_len
        rollout_lps = [0.0] * resp_len

        cursor = 0
        for idx, ckpt in enumerate(self.checkpoints):
            is_last = idx == len(self.checkpoints) - 1
            p_len = len(ckpt.engine_prompt_ids)
            if p_len < cursor or accumulated[:p_len] != ckpt.engine_prompt_ids:
                raise TokenizationError(f'Prefix chain broken at turn {idx}')

            cursor = p_len
            matched = 0
            for j, tid in enumerate(ckpt.raw_output_ids):
                if cursor + j < len(accumulated) and accumulated[cursor + j] == tid:
                    matched += 1
                else:
                    break

            trim_cnt = len(ckpt.raw_output_ids) - matched
            allowed_trim = 0 if is_last else 1
            if trim_cnt > allowed_trim:
                raise TokenizationError(
                    f'Turn {idx} trim_count={trim_cnt} exceeds allowed_trim={allowed_trim}'
                )
            if trim_cnt == 1 and ckpt.raw_output_ids[-1] != _END_SAMP:
                raise TokenizationError('Trimmed trailing token was not <|content_model_end_sampling|>')

            for j in range(matched):
                rel = (p_len - init_len) + j
                loss_mask[rel] = 1
                rollout_lps[rel] = ckpt.raw_output_lps[j]

            cursor += matched

        if cursor != len(accumulated):
            raise TokenizationError(f'Unconsumed tokens at tail: cursor={cursor} vs {len(accumulated)}')

        status = 'truncated' if last.finish_reason == 'length' else 'completed'
        return MergedTrainingSample(
            tokens=accumulated,
            response_length=resp_len,
            loss_mask=loss_mask,
            rollout_log_probs=rollout_lps,
            status=status,
            media_ids=list(last.media_ids),
        )
