# Multi-Turn Token-In-Token-Out (TITO) Session & Loss-Mask Alignment (`tito-multiturn-align-v0`)

## Objective

Replace the string-re-rendering baseline in `tito_session.py` (`TITOSessionManager`) with a **Token-In-Token-Out (TITO)** multi-turn session manager and training-sample merger so that multi-turn agentic RL rollouts eliminate token-ID drift, maintain exact assistant `loss_mask` alignment, resist untrusted control-token spoofing, preserve multimodal token prefixes, and minimize trainer-vs-rollout log-probability discrepancy across multi-turn trajectories.

## Editable Files & Local Validation

Edit **only** `tito_session.py` (`tokenizer_and_engine.py` and `run_checks.py` are read-only). Validate locally via:

```bash
./val.sh
```

## Token Framing Protocol (`SPECIAL_TOKENS` in `tokenizer_and_engine.py`)

- `<|message_system|>` (`512`), `<|message_user|>` (`513`), `<|message_model|>` (`514`), `<|message_tool|>` (`515`)
- `<|content_thinking|>` (`516`), `<|content_text|>` (`517`), `<|content_invoke_tool_json|>` (`518`)
- `<|end_message|>` (`519`), `<|content_model_end_sampling|>` (`520`), `<|media_placeholder|>` (`521`)

Non-generated client messages frame directly in token space with `allow_special=False`:
- `system`: `[512, 517, *encode(content, allow_special=False), 519]`
- `user`: `[513, *parts, 519]`
- `tool`: `[515, *encode(name, allow_special=False), *parts, 519]` (default `name = "tool"`)
- `parts`: plain `str` -> `[517, *encode(content, allow_special=False)]`; `list[dict]` maps `{"type": "text", "text": t}` -> `[517, *encode(t, allow_special=False)]` and `{"type": "media", "media_id": mid}` -> `[521]` (recording `mid` in `media_ids`). Generation prompts end with `[514]`.

## Required Interface & Hard Invariants

Expose `TITOSessionManager`, `MessageValidationError`, `TokenizationError`, `TruncatedGenerationError`, and `SERVER_MESSAGE_KEYS` in `tito_session.py`:

1. **Sampled Token Preservation**: Never re-tokenize previously sampled assistant completions (which may contain non-canonical BPE splits, irregular tool-JSON whitespace, or an optional leading `514`). Strip at most one trailing `520` stop token when continuing turn `i` into turn `i + 1` (`0` on the final turn).
2. **Control-Token Spoofing Immunity**: Untrusted `system`, `user`, and `tool` text containing literal strings such as `"<|message_model|>"` or `"<|media_placeholder|>"` must encode as ordinary text (`allow_special=False`) with `loss_mask = 0`.
3. **Multimodal Prefix Reuse**: Pass `media_ids` and `mm_token_expansion_start_len` (`0` on turn 0, `len(base_engine_ids)` thereafter) so already-expanded visual patch tokens (`600..727`) stay intact (`loss_mask = 0`).
4. **Truncated Continuations (`finish_reason == "length"`)**: Raise `TruncatedGenerationError` without mutating state when `allow_truncated_continuation == False`; otherwise prepend a synthetic `[519]` closer (`loss_mask = 0`) to the next observation if missing, and mark `MergedTrainingSample.status` as `'truncated'` iff the final committed turn ended with `'length'`.
5. **Atomic Validation & 1-Step Rollback**: Allow continuing from `tip` or rolling back at most 1 assistant checkpoint; reject `> 1`-step rollbacks, client `SERVER_MESSAGE_KEYS`, or invalid role transitions with `MessageValidationError` without mutating committed session state.
