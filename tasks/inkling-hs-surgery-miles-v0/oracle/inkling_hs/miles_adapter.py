from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_hs.config import CompactHSConfig
from inkling_hs.model_stub import CompactInklingHS

_HF_PREFIX = "model.llm."


def _is_fp32_subkey(subkey: str) -> bool:
    if subkey in ("embed_norm.weight", "norm.weight", "coda_read_weights"):
        return True
    if (
        ".hc_attn." in subkey
        or ".hc_mlp." in subkey
        or ".delta_attn." in subkey
        or ".delta_mlp." in subkey
        or subkey.endswith("norm.weight")
        or subkey.endswith("clip.scale")
        or subkey.endswith(".expert_bias")
        or subkey.endswith(".route_scale_buf")
        or subkey.endswith(".mlp.gate.bias")
        or subkey.endswith(".mlp.route_scale")
    ):
        return True
    return False


class CompactInklingHSStateDictAdapter:
    """
    Bidirectional `model.llm.*` Hugging Face <-> `miles` TorchTitan (`CompactInklingHS`) state-dict adapter:
    - Slices / zero-pads `tok_embeddings.weight` & `output.weight` between `cfg.vocab_size` (padded multiple-of-64)
      and `cfg.unpadded_vocab_size` (`model.llm.embed.weight`, `model.llm.unembed.weight`).
    - Flattens / unflattens `(prelude.{i}, core.{i}, coda.{i})` <-> `model.llm.layers.{flat_idx}`.
    - Interleaves / de-interleaves TorchTitan split expert `w1, w3` (`[E, F, D]`) <-> HF `mlp.experts.gate_up_proj`
      (`[E, 2 * F, D]` row-interleaved along `F` as `[gate_0, up_0, gate_1, up_1, ...]`), maps `w2` <->
      `mlp.experts.down_proj`, and preserves persistent `fp32` `route_scale_buf` <-> `mlp.route_scale`.
    - Preserves `fp32` precision on all norms, clip scales, router biases/scales, `HC4Mixer`, and `BottleneckedGatedDelta`.
    """

    @staticmethod
    def _stage_to_flat(stage: str, stage_idx: int, cfg: CompactHSConfig) -> int:
        n_pre = len(cfg.prelude_layer_ids)
        n_core = len(cfg.core_layer_ids)
        if stage == "prelude":
            return stage_idx
        if stage == "core":
            return n_pre + stage_idx
        if stage == "coda":
            return n_pre + n_core + stage_idx
        raise KeyError(f"Unknown stage {stage!r}")

    @staticmethod
    def _flat_to_stage(flat_idx: int, cfg: CompactHSConfig) -> tuple[str, int]:
        n_pre = len(cfg.prelude_layer_ids)
        n_core = len(cfg.core_layer_ids)
        n_coda = len(cfg.coda_layer_ids)
        if 0 <= flat_idx < n_pre:
            return "prelude", flat_idx
        if n_pre <= flat_idx < n_pre + n_core:
            return "core", flat_idx - n_pre
        if n_pre + n_core <= flat_idx < n_pre + n_core + n_coda:
            return "coda", flat_idx - n_pre - n_core
        raise IndexError(f"Layer index {flat_idx} out of range for total layers {n_pre + n_core + n_coda}")

    @classmethod
    def to_hf(
        cls,
        miles_state_dict: dict[str, torch.Tensor],
        cfg: CompactHSConfig,
    ) -> dict[str, torch.Tensor]:
        hf_sd: dict[str, torch.Tensor] = {}
        v_unpad = cfg.unpadded_vocab_size

        pending_w1: dict[int, torch.Tensor] = {}
        pending_w3: dict[int, torch.Tensor] = {}

        for key, val in miles_state_dict.items():
            t = val.float() if _is_fp32_subkey(key) else val

            if key == "tok_embeddings.weight":
                hf_sd[f"{_HF_PREFIX}embed.weight"] = t[:v_unpad].clone()
                continue
            if key in ("output.weight", "lm_head.weight"):
                hf_sd[f"{_HF_PREFIX}unembed.weight"] = t[:v_unpad].clone()
                continue
            if key in ("embed_norm.weight", "norm.weight", "coda_read_weights"):
                hf_sd[f"{_HF_PREFIX}{key}"] = t.float().clone()
                continue

            parts = key.split(".", 2)
            if len(parts) == 3 and parts[0] in ("prelude", "core", "coda"):
                stage, s_idx_str, rest = parts[0], parts[1], parts[2]
                flat_idx = cls._stage_to_flat(stage, int(s_idx_str), cfg)
                l_pref = f"{_HF_PREFIX}layers.{flat_idx}."

                if rest == "ffn.router_gate.weight":
                    hf_sd[f"{l_pref}mlp.gate.weight"] = t.clone()
                elif rest == "ffn.expert_bias":
                    hf_sd[f"{l_pref}mlp.gate.bias"] = t.float().clone()
                elif rest == "ffn.route_scale_buf":
                    hf_sd[f"{l_pref}mlp.route_scale"] = t.float().clone()
                elif rest == "ffn.w1":
                    pending_w1[flat_idx] = t
                elif rest == "ffn.w3":
                    pending_w3[flat_idx] = t
                elif rest == "ffn.w2":
                    hf_sd[f"{l_pref}mlp.experts.down_proj"] = t.clone()
                elif rest == "ffn.w_gate.weight":
                    hf_sd[f"{l_pref}mlp.gate_proj.weight"] = t.clone()
                elif rest == "ffn.w_up.weight":
                    hf_sd[f"{l_pref}mlp.up_proj.weight"] = t.clone()
                elif rest == "ffn.w_down.weight":
                    hf_sd[f"{l_pref}mlp.down_proj.weight"] = t.clone()
                else:
                    hf_sd[f"{l_pref}{rest}"] = t.clone()
            else:
                hf_sd[f"{_HF_PREFIX}{key}"] = t.clone()

        if set(pending_w1.keys()) != set(pending_w3.keys()):
            raise RuntimeError("Mismatched ffn.w1 and ffn.w3 keys during to_hf conversion")
        for flat_idx, w1 in sorted(pending_w1.items()):
            w3 = pending_w3[flat_idx]
            e, f_dim, d = w1.shape
            # Row-interleave [E, F, D] pair along F -> [E, F, 2, D] -> [E, 2*F, D]
            interleaved = torch.stack([w1, w3], dim=2).reshape(e, 2 * f_dim, d).contiguous()
            hf_sd[f"{_HF_PREFIX}layers.{flat_idx}.mlp.experts.gate_up_proj"] = interleaved

        return hf_sd

    @classmethod
    def from_hf(
        cls,
        hf_state_dict: dict[str, torch.Tensor],
        cfg: CompactHSConfig,
    ) -> dict[str, torch.Tensor]:
        miles_sd: dict[str, torch.Tensor] = {}
        v_pad = cfg.vocab_size
        v_unpad = cfg.unpadded_vocab_size

        def _pad_vocab_matrix(mat: torch.Tensor) -> torch.Tensor:
            sliced = mat[:v_unpad]
            if sliced.shape[0] < v_pad:
                return F.pad(sliced, (0, 0, 0, v_pad - sliced.shape[0]), value=0.0).contiguous()
            return sliced.clone().contiguous()

        for raw_key, val in hf_state_dict.items():
            sub = raw_key[len(_HF_PREFIX) :] if raw_key.startswith(_HF_PREFIX) else raw_key

            if sub == "embed.weight":
                miles_sd["tok_embeddings.weight"] = _pad_vocab_matrix(val)
                continue
            if sub == "unembed.weight":
                miles_sd["output.weight"] = _pad_vocab_matrix(val)
                continue
            if sub in ("embed_norm.weight", "norm.weight", "coda_read_weights"):
                miles_sd[sub] = val.float().clone()
                continue

            if sub.startswith("layers."):
                parts = sub.split(".", 2)
                flat_idx, rest = int(parts[1]), parts[2]
                stage, s_idx = cls._flat_to_stage(flat_idx, cfg)
                s_pref = f"{stage}.{s_idx}."

                if rest == "mlp.gate.weight":
                    miles_sd[f"{s_pref}ffn.router_gate.weight"] = val.clone()
                elif rest == "mlp.gate.bias":
                    miles_sd[f"{s_pref}ffn.expert_bias"] = val.float().clone()
                elif rest == "mlp.route_scale":
                    miles_sd[f"{s_pref}ffn.route_scale_buf"] = val.float().clone()
                elif rest == "mlp.experts.gate_up_proj":
                    e, two_f, d = val.shape
                    f_dim = two_f // 2
                    deint = val.view(e, f_dim, 2, d)
                    miles_sd[f"{s_pref}ffn.w1"] = deint[:, :, 0, :].contiguous()
                    miles_sd[f"{s_pref}ffn.w3"] = deint[:, :, 1, :].contiguous()
                elif rest == "mlp.experts.down_proj":
                    miles_sd[f"{s_pref}ffn.w2"] = val.clone()
                elif rest == "mlp.gate_proj.weight":
                    miles_sd[f"{s_pref}ffn.w_gate.weight"] = val.clone()
                elif rest == "mlp.up_proj.weight":
                    miles_sd[f"{s_pref}ffn.w_up.weight"] = val.clone()
                elif rest == "mlp.down_proj.weight":
                    miles_sd[f"{s_pref}ffn.w_down.weight"] = val.clone()
                else:
                    out_k = f"{s_pref}{rest}"
                    miles_sd[out_k] = val.float().clone() if _is_fp32_subkey(out_k) else val.clone()
            else:
                miles_sd[sub] = val.float().clone() if _is_fp32_subkey(sub) else val.clone()

        return miles_sd


def load_compact_inkling_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    num_passes: int | None = None,
    use_settled_replay: bool = False,
) -> tuple[CompactInklingHS, torch.Tensor]:
    """
    Loads an exported `CompactInklingHS` HF checkpoint directory (`compact_hs_config.json`,
    `model_state.pt`, `new_to_old.pt`) with exact mixed-precision (`fp32` + `dtype`) restoration
    and locked hypersphere `project_row_norms()` targets.
    """
    ckpt = Path(checkpoint_dir)
    cfg = CompactHSConfig.from_json(ckpt / "compact_hs_config.json")
    if num_passes is not None:
        cfg = CompactHSConfig(**{**cfg.to_dict(), "default_passes": int(num_passes)})

    new_to_old: torch.Tensor = torch.load(ckpt / "new_to_old.pt", map_location="cpu", weights_only=True)
    model = CompactInklingHS(cfg).to(device=device, dtype=dtype)
    model.ensure_fp32_precision_submodules()
    model.default_settled_replay_in_forward = bool(use_settled_replay)

    raw_hf_sd: dict[str, torch.Tensor] = torch.load(
        ckpt / "model_state.pt", map_location=device, weights_only=True
    )
    clean_sd = CompactInklingHSStateDictAdapter.from_hf(raw_hf_sd, cfg)

    expected_dtypes = {
        **{k: p.dtype for k, p in model.named_parameters()},
        **{k: b.dtype for k, b in model.named_buffers()},
    }
    typed_sd = {
        k: v.to(device=device, dtype=expected_dtypes.get(k, v.dtype))
        for k, v in clean_sd.items()
    }
    model.load_state_dict(typed_sd, strict=True)
    model.ensure_fp32_precision_submodules()
    model.project_row_norms()
    return model, new_to_old


def _derive_positions_and_doc_ids(
    num_tokens: int,
    device: torch.device,
    cu_seqlens: torch.Tensor | None,
    positions: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens is not None:
        cu = cu_seqlens.to(device=device, dtype=torch.long).flatten()
        assert cu.numel() >= 2 and int(cu[0].item()) == 0 and int(cu[-1].item()) == num_tokens, (
            f"Invalid cu_seqlens bounds for T={num_tokens}: {cu.tolist()}"
        )
        pos_out = torch.zeros(num_tokens, dtype=torch.long, device=device)
        doc_out = torch.zeros(num_tokens, dtype=torch.long, device=device)
        for doc_idx in range(cu.numel() - 1):
            s = int(cu[doc_idx].item())
            e = int(cu[doc_idx + 1].item())
            if e < s:
                raise ValueError(f"Non-monotonic cu_seqlens at doc {doc_idx}: {s} > {e}")
            if e > s:
                pos_out[s:e] = torch.arange(e - s, dtype=torch.long, device=device)
                doc_out[s:e] = doc_idx
        return pos_out, doc_out

    if positions is not None:
        pos_out = positions.to(device=device, dtype=torch.long)
        doc_out = torch.cumsum((pos_out == 0).long(), dim=0) - 1
        return pos_out, doc_out

    pos_out = torch.arange(num_tokens, dtype=torch.long, device=device)
    doc_out = torch.zeros(num_tokens, dtype=torch.long, device=device)
    return pos_out, doc_out


def compute_packed_token_logprobs(
    model: CompactInklingHS,
    tokens: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    *,
    response_mask: torch.Tensor | None = None,
    num_passes: int | None = None,
    use_settled_replay: bool = True,
    tile_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tiled GRPO / RLVR token log-probability evaluation over 1D packed multi-document episodes:
    1. Resets intra-document `positions` to `0` at every `cu_seqlens` boundary and passes explicit `doc_ids`
       so attention and 4-tap `ShortConv` lags never leak across episodes.
    2. Masks cross-document causal shift boundaries (`doc_ids[:-1] != doc_ids[1:]`) so the final token of
       document `i` never predicts the first token of document `i + 1` (zeroing invalid entries in autograd).
    3. Projects strictly onto `model.output.weight[:model.cfg.unpadded_vocab_size]` so padded multiple-of-64
       rows neither dilute the `log_softmax` partition function nor accumulate spurious gradients.

    Returns:
        next_token_logprobs: [T - 1] fp32 log-probabilities (0.0 where `valid_mask` is False).
        valid_mask:          [T - 1] bool mask of valid intra-document next-token predictions.
    """
    assert tokens.ndim == 1 and tokens.numel() >= 2
    pos_t, doc_t = _derive_positions_and_doc_ids(tokens.numel(), tokens.device, cu_seqlens, positions)

    prev_skip = model._skip_lm_head
    try:
        model._skip_lm_head = True
        hidden = model(
            tokens,
            pos_t,
            doc_ids=doc_t,
            num_passes=num_passes,
            use_settled_replay=use_settled_replay,
        )
    finally:
        model._skip_lm_head = prev_skip

    h_pred = hidden[:-1]
    targets = tokens[1:]
    valid_mask = (doc_t[:-1] == doc_t[1:]) & (pos_t[1:] == pos_t[:-1] + 1)
    if response_mask is not None:
        valid_mask = valid_mask & response_mask[1:].to(device=tokens.device, dtype=torch.bool)

    v_unpad = model.cfg.unpadded_vocab_size
    w_unpad = model.output.weight[:v_unpad]
    cap = model.cfg.final_logit_softcapping
    use_bf16_gemm = h_pred.is_cuda and h_pred.dtype in (torch.bfloat16, torch.float16)
    w_proj = w_unpad.to(h_pred.dtype) if use_bf16_gemm else w_unpad.float()

    chunks: list[torch.Tensor] = []
    for s in range(0, h_pred.shape[0], tile_tokens):
        e = min(s + tile_tokens, h_pred.shape[0])
        vm = valid_mask[s:e]
        h_in = h_pred[s:e] if use_bf16_gemm else h_pred[s:e].float()
        lg = F.linear(h_in, w_proj).float()
        if cap > 0:
            lg = cap * torch.tanh(lg / cap)
        logp = F.log_softmax(lg, dim=-1)
        safe_tgt = torch.where(vm, targets[s:e].clamp(0, v_unpad - 1), torch.zeros_like(targets[s:e]))
        tok_lp = logp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
        tok_lp = torch.where(vm, tok_lp, torch.zeros_like(tok_lp))
        chunks.append(tok_lp)

    return torch.cat(chunks, dim=0), valid_mask
