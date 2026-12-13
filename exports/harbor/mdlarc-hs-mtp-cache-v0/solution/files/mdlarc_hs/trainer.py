"""Depth-looped 3D-RoPE Transformer model with memory-optimal chunked MTP training step."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import (
    LoopedMTPConfig,
    MultiHeadSelfAttention,
    RMSNorm,
    build_packed_split_layout,
    build_prefix_lm_sdpa_mask,
    cache_query_positions,
    compute_positions_3d,
    rms_norm_no_weight,
    role_positions,
)
from .highway import hs_gd_step, hs_hc_read, hs_hc_write, init_loop_hs_parameters
from .mtp_head import MTPHead, build_output_targets_and_mask
from .spec_decode import DecodeStats, speculative_decode


class FeedForward(nn.Module):
    def __init__(self, config: LoopedMTPConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(config.d_model, config.d_ff * 2)
        self.fc_out = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        in_dtype = hidden_states.dtype
        h, gate = self.fc_in(hidden_states).chunk(2, dim=-1)
        h = self.dropout(h * F.silu(gate))
        return self.dropout(self.fc_out(h)).to(in_dtype)


class TransformerBlock(nn.Module):
    def __init__(self, config: LoopedMTPConfig) -> None:
        super().__init__()
        self.ln_1 = RMSNorm(config.d_model)
        self.attention = MultiHeadSelfAttention(config)
        self.ln_2 = RMSNorm(config.d_model)
        self.ff = FeedForward(config)
        self.hidden_state_scale = nn.Parameter(torch.tensor(1.0))
        self.token_input_skip_scale = nn.Parameter(torch.tensor(0.0))

    def _apply_input_shortcut(self, states: torch.Tensor, token_input_residual: torch.Tensor) -> torch.Tensor:
        h_scale = self.hidden_state_scale.to(device=states.device, dtype=states.dtype)
        t_scale = self.token_input_skip_scale.to(device=states.device, dtype=states.dtype)
        return states * h_scale + token_input_residual * t_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        token_input_residual: torch.Tensor,
        pos_xyz: Optional[torch.Tensor] = None,
        sdpa_mask: Optional[torch.Tensor] = None,
        packed_layout: Optional[Dict[str, object]] = None,
        rope_tables: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        hs_bundle: Optional[tuple] = None,
    ):
        if hs_bundle is not None:
            (
                H,
                S_attn,
                S_ff,
                wa0,
                wb0,
                wm0,
                ab0,
                bb0,
                mb0,
                sc0,
                gdw0,
                gdb0,
                gds0,
                wa1,
                wb1,
                wm1,
                ab1,
                bb1,
                mb1,
                sc1,
                gdw1,
                gdb1,
                gds1,
                w_out,
            ) = hs_bundle
            H = self._apply_input_shortcut(H, token_input_residual.unsqueeze(-2))
            x_in, Hn = hs_hc_read(H, wa0, ab0, sc0[0])
            attn_out = self.attention(
                self.ln_1(x_in),
                pos_xyz=pos_xyz,
                sdpa_mask=sdpa_mask,
                packed_layout=packed_layout,
                rope_tables=rope_tables,
            )
            u_attn, S_attn = hs_gd_step(attn_out, S_attn, gdw0, gdb0, gds0)
            H = hs_hc_write(H, Hn, x_in, u_attn, wb0, wm0, bb0, mb0, sc0[1], sc0[2])

            x_in, Hn = hs_hc_read(H, wa1, ab1, sc1[0])
            ff_out = self.ff(self.ln_2(x_in))
            u_ff, S_ff = hs_gd_step(ff_out, S_ff, gdw1, gdb1, gds1)
            H = hs_hc_write(H, Hn, x_in, u_ff, wb1, wm1, bb1, mb1, sc1[1], sc1[2])

            hidden_states = torch.einsum("k,...kd->...d", w_out.to(H.dtype), H)
            return hidden_states, H, S_attn, S_ff

        hidden_states = self._apply_input_shortcut(hidden_states, token_input_residual)
        attn_out = self.attention(
            self.ln_1(hidden_states),
            pos_xyz=pos_xyz,
            sdpa_mask=sdpa_mask,
            packed_layout=packed_layout,
            rope_tables=rope_tables,
        )
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.ff(self.ln_2(hidden_states))
        return hidden_states

    def forward_with_cache(
        self,
        hidden_states: torch.Tensor,
        *,
        token_input_residual: torch.Tensor,
        pos_xyz: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cache_position: Optional[torch.Tensor] = None,
        sdpa_mask: Optional[torch.Tensor] = None,
        demo_attention_mask: Optional[torch.Tensor] = None,
        hs_bundle: Optional[tuple] = None,
    ):
        if hs_bundle is not None:
            (
                H,
                S_attn,
                S_ff,
                wa0,
                wb0,
                wm0,
                ab0,
                bb0,
                mb0,
                sc0,
                gdw0,
                gdb0,
                gds0,
                wa1,
                wb1,
                wm1,
                ab1,
                bb1,
                mb1,
                sc1,
                gdw1,
                gdb1,
                gds1,
                w_out,
            ) = hs_bundle
            H = self._apply_input_shortcut(H, token_input_residual.unsqueeze(-2))
            x_in, Hn = hs_hc_read(H, wa0, ab0, sc0[0])
            attn_out, present_kv = self.attention.forward_with_cache(
                self.ln_1(x_in),
                pos_xyz=pos_xyz,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                cache_position=cache_position,
                sdpa_mask=sdpa_mask,
                demo_attention_mask=demo_attention_mask,
            )
            u_attn, S_attn = hs_gd_step(attn_out, S_attn, gdw0, gdb0, gds0)
            H = hs_hc_write(H, Hn, x_in, u_attn, wb0, wm0, bb0, mb0, sc0[1], sc0[2])

            x_in, Hn = hs_hc_read(H, wa1, ab1, sc1[0])
            ff_out = self.ff(self.ln_2(x_in))
            u_ff, S_ff = hs_gd_step(ff_out, S_ff, gdw1, gdb1, gds1)
            H = hs_hc_write(H, Hn, x_in, u_ff, wb1, wm1, bb1, mb1, sc1[1], sc1[2])

            hidden_states = torch.einsum("k,...kd->...d", w_out.to(H.dtype), H)
            if attention_mask is not None:
                seq_len = hidden_states.size(1)
                if cache_position is not None:
                    pos = cache_query_positions(cache_position, hidden_states.size(0), seq_len).clamp(
                        max=attention_mask.size(1) - 1
                    )
                else:
                    pos = (
                        torch.arange(attention_mask.size(1) - seq_len, attention_mask.size(1), device=hidden_states.device)
                        .view(1, -1)
                        .expand(attention_mask.size(0), -1)
                    )
                tok_mask = attention_mask.gather(1, pos)
                hidden_states = hidden_states * tok_mask.unsqueeze(-1)
                tm = tok_mask[..., None, None]
                H = H * tm
                S_attn = S_attn * tm
                S_ff = S_ff * tm
            return hidden_states, present_kv, H, S_attn, S_ff

        hidden_states = self._apply_input_shortcut(hidden_states, token_input_residual)
        attn_out, present_kv = self.attention.forward_with_cache(
            self.ln_1(hidden_states),
            pos_xyz=pos_xyz,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position,
            sdpa_mask=sdpa_mask,
            demo_attention_mask=demo_attention_mask,
        )
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.ff(self.ln_2(hidden_states))
        if attention_mask is not None:
            seq_len = hidden_states.size(1)
            if cache_position is not None:
                pos = cache_query_positions(cache_position, hidden_states.size(0), seq_len).clamp(
                    max=attention_mask.size(1) - 1
                )
            else:
                pos = (
                    torch.arange(attention_mask.size(1) - seq_len, attention_mask.size(1), device=hidden_states.device)
                    .view(1, -1)
                    .expand(attention_mask.size(0), -1)
                )
            tok_mask = attention_mask.gather(1, pos)
            hidden_states = hidden_states * tok_mask.unsqueeze(-1)
        return hidden_states, present_kv


class LoopedMTPModel(nn.Module):
    """Weight-tied depth-looped 3D-RoPE Transformer with fused Highway + Chunked MTP."""

    def __init__(self, config: LoopedMTPConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.input_norm = RMSNorm(config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model)

        self.apply(self._init_weights)
        self.mtp_head = MTPHead(config)

        if config.loop_iterations > 1 and config.loop_input_injection:
            self.loop_input_scale = nn.Parameter(torch.tensor(0.0))

        start, end = config.loop_start_layer, config.loop_end_layer
        self.layer_schedule = (
            tuple(range(config.n_layers))
            if config.loop_iterations == 1
            else (tuple(range(start)) + tuple(range(start, end)) * config.loop_iterations + tuple(range(end, config.n_layers)))
        )
        self._loop_restart_steps = (
            ()
            if config.loop_iterations == 1
            else tuple(start + (end - start) * it for it in range(1, config.loop_iterations))
        )
        self._init_loop_hs(config)

        if config.split_target_demo_attention:
            with torch.random.fork_rng(devices=[]):
                for blk in self.blocks:
                    gate = nn.Linear(config.d_model, config.n_heads, bias=True)
                    nn.init.zeros_(gate.weight)
                    nn.init.zeros_(gate.bias)
                    blk.attention.target_demo_gate = gate

        self.decode_block_evaluations: int = 0

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def lm_head(self) -> nn.Linear:
        return self.mtp_head.lm_head

    @property
    def lm_head_mtp(self) -> nn.ModuleList:
        return self.mtp_head.lm_head_mtp

    @property
    def cache_layer_count(self) -> int:
        return len(self.layer_schedule)

    def reset_decode_counters(self) -> None:
        self.decode_block_evaluations = 0

    def clone_with_loop_iterations(self, k_eval: int) -> "LoopedMTPModel":
        """Instantiate an evaluation model at loop depth k_eval loading compatible weights."""
        new_cfg = replace(
            self.config,
            loop_iterations=int(k_eval),
            loop_hs=(self.config.loop_hs and int(k_eval) > 1),
            loop_exit_weight=(self.config.loop_exit_weight if int(k_eval) > 1 else 0.0),
        )
        cloned = LoopedMTPModel(new_cfg).to(next(self.parameters()).device)
        src_sd = self.state_dict()
        dst_keys = set(cloned.state_dict().keys())
        filtered = {k: v for k, v in src_sd.items() if k in dst_keys}
        cloned.load_state_dict(filtered, strict=True)
        cloned.eval()
        return cloned

    def _init_loop_hs(self, config: LoopedMTPConfig) -> None:
        total = len(self.layer_schedule)
        iteration_of = [0] * total
        position_of = [-1] * total
        self._loop_iteration_end: Dict[int, int] = {}
        self._loop_span = 0
        if config.loop_iterations > 1:
            start, end = config.loop_start_layer, config.loop_end_layer
            span = end - start
            self._loop_span = span
            for k in range(config.loop_iterations):
                for pos in range(span):
                    idx = start + k * span + pos
                    iteration_of[idx] = k + 1
                    position_of[idx] = pos
                self._loop_iteration_end[start + span * (k + 1) - 1] = k + 1
        self._loop_iteration_of = tuple(iteration_of)
        self._loop_position = tuple(position_of)
        self._loop_exit_iterations = frozenset(range(1, config.loop_iterations))

        for name, val in init_loop_hs_parameters(config).items():
            setattr(self, name, nn.Parameter(val))

    def _loop_input(
        self,
        hidden_states: torch.Tensor,
        state: Optional[Dict[str, object]],
        logical_idx: int,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, object]]]:
        cfg = self.config
        if cfg.loop_iterations == 1:
            return hidden_states, state
        if state is None:
            state = {}
        if logical_idx == cfg.loop_start_layer:
            state["prelude"] = hidden_states
            if cfg.loop_hs:
                state["hs_H"] = hidden_states.unsqueeze(-2).expand(*hidden_states.shape[:-1], 4, cfg.d_model).clone()
                state["hs_S"] = [
                    torch.zeros(*hidden_states.shape[:-1], 8, cfg.d_model, device=hidden_states.device, dtype=torch.float32)
                    for _ in range(2 * self._loop_span)
                ]
        elif logical_idx in self._loop_restart_steps:
            if cfg.loop_input_injection:
                delta = self.loop_input_scale.to(hidden_states.dtype) * rms_norm_no_weight(state["prelude"])
                hidden_states = hidden_states + delta
                if cfg.loop_hs:
                    state["hs_H"] = state["hs_H"] + delta.unsqueeze(-2)
        return hidden_states, state

    def _build_hs_bundle(self, state: Optional[Dict[str, object]], logical_idx: int) -> Optional[tuple]:
        if not self.config.loop_hs or self.config.loop_iterations == 1 or state is None:
            return None
        pos = self._loop_position[logical_idx]
        if pos < 0:
            return None
        s0, s1 = 2 * pos, 2 * pos + 1
        S_list = state["hs_S"]
        return (
            state["hs_H"],
            S_list[s0],
            S_list[s1],
            self.loop_hs_hc_wa[s0],
            self.loop_hs_hc_wb[s0],
            self.loop_hs_hc_wm[s0],
            self.loop_hs_hc_abias[s0],
            self.loop_hs_hc_bbias[s0],
            self.loop_hs_hc_mbias[s0],
            self.loop_hs_hc_scales[s0],
            self.loop_hs_gd_w[s0],
            self.loop_hs_gd_bias[s0],
            self.loop_hs_gd_scale[s0],
            self.loop_hs_hc_wa[s1],
            self.loop_hs_hc_wb[s1],
            self.loop_hs_hc_wm[s1],
            self.loop_hs_hc_abias[s1],
            self.loop_hs_hc_bbias[s1],
            self.loop_hs_hc_mbias[s1],
            self.loop_hs_hc_scales[s1],
            self.loop_hs_gd_w[s1],
            self.loop_hs_gd_bias[s1],
            self.loop_hs_gd_scale[s1],
            0.25 + self.loop_hs_out_bias,
        )

    def _store_hs_state(
        self,
        state: Dict[str, object],
        logical_idx: int,
        H: torch.Tensor,
        S_attn: torch.Tensor,
        S_ff: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> None:
        pos = self._loop_position[logical_idx]
        if pad_mask is not None:
            m = pad_mask[..., None, None]
            H = H * m
            S_attn = S_attn * m
            S_ff = S_ff * m
        state["hs_H"] = H
        state["hs_S"][2 * pos] = S_attn
        state["hs_S"][2 * pos + 1] = S_ff

    def _loop_exit_due(self, logical_idx: int) -> bool:
        it = self._loop_iteration_end.get(logical_idx)
        return (
            self.training
            and self.config.loop_exit_weight > 0.0
            and self.config.loop_iterations > 1
            and it is not None
            and it in self._loop_exit_iterations
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        sep_indices: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        positions_3d: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        compute_mtp_loss: bool = True,
        return_logits: bool = True,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if sep_indices is None:
            raise ValueError("sep_indices is required.")
        if input_ids.dim() == 1:
            return self._forward_varlen(
                input_ids=input_ids,
                sep_indices=sep_indices,
                targets=targets,
                positions_3d=positions_3d,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                compute_mtp_loss=compute_mtp_loss,
                return_logits=return_logits,
            )
        if input_ids.dim() == 2:
            return self._forward_padded(
                input_ids=input_ids,
                attention_mask=attention_mask,
                sep_indices=sep_indices,
                targets=targets,
                positions_3d=positions_3d,
                compute_mtp_loss=compute_mtp_loss,
                return_logits=return_logits,
            )
        raise ValueError("input_ids must be 1D packed or 2D padded.")

    def _forward_padded(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        sep_indices: torch.Tensor,
        targets: Optional[torch.Tensor],
        positions_3d: Optional[torch.Tensor],
        compute_mtp_loss: bool,
        return_logits: bool,
    ) -> Dict[str, Optional[torch.Tensor]]:
        B, S = input_ids.shape
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        else:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        sep_indices = sep_indices.to(device=device, dtype=torch.int32)

        pos_xyz = (
            compute_positions_3d(input_ids, attention_mask)
            if positions_3d is None
            else positions_3d.to(device=device, dtype=torch.int32)
        )
        if self.config.attention_pattern == "pair_group":
            target_z = pos_xyz[..., 2].gather(1, sep_indices.long().clamp(min=0, max=S - 1)[:, None])
            pos_xyz = role_positions(pos_xyz, target_z)

        token_embeds = self.token_embedding(input_ids)
        hidden_states = self.input_norm(token_embeds)

        prefix_lengths = sep_indices.long().clamp(min=0, max=S - 1) + 1
        sdpa_mask = build_prefix_lm_sdpa_mask(
            attention_mask,
            prefix_lengths,
            hidden_states.dtype,
            input_ids=input_ids,
            attention_pattern=self.config.attention_pattern,
        )

        loop_state: Optional[Dict[str, object]] = None
        exit_states: List[torch.Tensor] = []
        for logical_idx, layer_idx in enumerate(self.layer_schedule):
            block = self.blocks[layer_idx]
            hidden_states, loop_state = self._loop_input(hidden_states, loop_state, logical_idx)
            hs_bundle = self._build_hs_bundle(loop_state, logical_idx)
            if hs_bundle is not None and self.training and torch.is_grad_enabled():
                out = checkpoint(
                    lambda h, te, hb, _blk=block: _blk(
                        h,
                        token_input_residual=te,
                        pos_xyz=pos_xyz,
                        sdpa_mask=sdpa_mask,
                        hs_bundle=hb,
                    ),
                    hidden_states,
                    token_embeds,
                    hs_bundle,
                    use_reentrant=False,
                )
            else:
                out = block(
                    hidden_states,
                    token_input_residual=token_embeds,
                    pos_xyz=pos_xyz,
                    sdpa_mask=sdpa_mask,
                    hs_bundle=hs_bundle,
                )
            if hs_bundle is not None:
                hidden_states, H_out, Sa_out, Sf_out = out
                self._store_hs_state(loop_state, logical_idx, H_out, Sa_out, Sf_out, pad_mask=attention_mask)
            else:
                hidden_states = out
            hidden_states = hidden_states * attention_mask.unsqueeze(-1)
            if self._loop_exit_due(logical_idx):
                exit_states.append(hidden_states)

        coda_start = (
            self.config.loop_start_layer + self._loop_span * self.config.loop_iterations if exit_states else 0
        )
        finished_exits: List[torch.Tensor] = []
        for ex in exit_states:
            for layer_idx in self.layer_schedule[coda_start:]:
                ex = self.blocks[layer_idx](
                    ex,
                    token_input_residual=token_embeds,
                    pos_xyz=pos_xyz,
                    sdpa_mask=sdpa_mask,
                ) * attention_mask.unsqueeze(-1)
            finished_exits.append(self.norm(ex))

        hidden_states = self.norm(hidden_states)
        head_out = self.mtp_head.compute_losses(
            hidden_states,
            input_ids,
            sep_indices,
            attention_mask=attention_mask,
            targets=targets,
            compute_mtp_loss=compute_mtp_loss,
            return_logits=return_logits,
        )

        loop_exit_loss = None
        if finished_exits:
            shift_targets, valid_output = build_output_targets_and_mask(
                input_ids, sep_indices, attention_mask=attention_mask, targets=targets
            )
            ex_losses = [
                self.mtp_head.compute_single_head_loss(ex, shift_targets, valid_output)
                for ex in finished_exits
            ]
            loop_exit_loss = torch.stack(ex_losses).mean()
            head_out["loss"] = head_out["loss"] + self.config.loop_exit_weight * loop_exit_loss

        head_out["loop_exit_loss"] = loop_exit_loss
        return head_out

    def _forward_varlen(
        self,
        *,
        input_ids: torch.Tensor,
        sep_indices: torch.Tensor,
        targets: Optional[torch.Tensor],
        positions_3d: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
        max_seqlen: Optional[int],
        compute_mtp_loss: bool,
        return_logits: bool,
    ) -> Dict[str, Optional[torch.Tensor]]:
        del max_seqlen
        if cu_seqlens is None or positions_3d is None:
            raise ValueError("Packed 1D forward requires both cu_seqlens and positions_3d.")
        device = input_ids.device
        total_tokens = int(input_ids.size(0))
        cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32)
        sep_indices = sep_indices.to(device=device, dtype=torch.int32)
        seq_lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()

        pos_xyz = positions_3d.to(device=device, dtype=torch.int32)
        if self.config.attention_pattern == "pair_group":
            target_indices = cu_seqlens[:-1].long() + sep_indices.long()
            target_z = torch.repeat_interleave(pos_xyz[target_indices, 2], seq_lengths, output_size=total_tokens)
            pos_xyz = role_positions(pos_xyz, target_z)

        rope_tables = self.blocks[0].attention.rope.tables(pos_xyz)
        token_embeds = self.token_embedding(input_ids)
        hidden_states = self.input_norm(token_embeds)

        prefix_lengths = sep_indices.long().clamp(min=0) + 1
        packed_layout = build_packed_split_layout(
            input_ids,
            cu_seqlens,
            prefix_lengths,
            attention_pattern=self.config.attention_pattern,
            split_target_demo=self.config.split_target_demo_attention,
        )

        loop_state: Optional[Dict[str, object]] = None
        exit_states: List[torch.Tensor] = []
        for logical_idx, layer_idx in enumerate(self.layer_schedule):
            block = self.blocks[layer_idx]
            hidden_states, loop_state = self._loop_input(hidden_states, loop_state, logical_idx)
            hs_bundle = self._build_hs_bundle(loop_state, logical_idx)
            if hs_bundle is not None and self.training and torch.is_grad_enabled():
                out = checkpoint(
                    lambda h, te, hb, _blk=block: _blk(
                        h,
                        token_input_residual=te,
                        pos_xyz=pos_xyz,
                        packed_layout=packed_layout,
                        rope_tables=rope_tables,
                        hs_bundle=hb,
                    ),
                    hidden_states,
                    token_embeds,
                    hs_bundle,
                    use_reentrant=False,
                )
            else:
                out = block(
                    hidden_states,
                    token_input_residual=token_embeds,
                    pos_xyz=pos_xyz,
                    packed_layout=packed_layout,
                    rope_tables=rope_tables,
                    hs_bundle=hs_bundle,
                )
            if hs_bundle is not None:
                hidden_states, H_out, Sa_out, Sf_out = out
                self._store_hs_state(loop_state, logical_idx, H_out, Sa_out, Sf_out)
            else:
                hidden_states = out
            if self._loop_exit_due(logical_idx):
                exit_states.append(hidden_states)

        coda_start = (
            self.config.loop_start_layer + self._loop_span * self.config.loop_iterations if exit_states else 0
        )
        finished_exits: List[torch.Tensor] = []
        for ex in exit_states:
            for layer_idx in self.layer_schedule[coda_start:]:
                ex = self.blocks[layer_idx](
                    ex,
                    token_input_residual=token_embeds,
                    pos_xyz=pos_xyz,
                    packed_layout=packed_layout,
                    rope_tables=rope_tables,
                )
            finished_exits.append(self.norm(ex))

        hidden_states = self.norm(hidden_states)
        head_out = self.mtp_head.compute_losses(
            hidden_states,
            input_ids,
            sep_indices,
            targets=targets,
            cu_seqlens=cu_seqlens,
            compute_mtp_loss=compute_mtp_loss,
            return_logits=return_logits,
        )

        loop_exit_loss = None
        if finished_exits:
            packed_targets, valid_output = build_output_targets_and_mask(
                input_ids, sep_indices, targets=targets, cu_seqlens=cu_seqlens
            )
            ex_losses = [
                self.mtp_head.compute_single_head_loss(ex, packed_targets, valid_output)
                for ex in finished_exits
            ]
            loop_exit_loss = torch.stack(ex_losses).mean()
            head_out["loss"] = head_out["loss"] + self.config.loop_exit_weight * loop_exit_loss

        head_out["loop_exit_loss"] = loop_exit_loss
        return head_out

    def predict_mtp(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.mtp_head.predict_draft(hidden_states)

    def forward_verify(self, **kwargs) -> Dict[str, object]:
        return self.forward_generate(return_hidden_states=True, **kwargs)

    def forward_generate(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        positions_3d: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        demo_attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
    ) -> Dict[str, object]:
        B, S = input_ids.shape
        device = input_ids.device
        decoding = past_key_values is not None

        if attention_mask is not None:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        elif not decoding:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)

        if positions_3d is None:
            if decoding:
                raise ValueError("positions_3d is required when decoding with past_key_values.")
            pos_xyz = compute_positions_3d(input_ids, attention_mask)
        else:
            pos_xyz = positions_3d.to(device=device, dtype=torch.int32)

        if self.config.attention_pattern == "pair_group":
            if not decoding:
                pos_xyz = role_positions(pos_xyz, pos_xyz[:, -1:, 2])
            else:
                pos_xyz = torch.cat((pos_xyz[..., :2], torch.full_like(pos_xyz[..., 2:], 4)), dim=-1)

        token_embeds = self.token_embedding(input_ids)
        hidden_states = self.input_norm(token_embeds)

        if not decoding:
            prefill_bias = build_prefix_lm_sdpa_mask(
                attention_mask,
                torch.full((B,), S, device=device, dtype=torch.long),
                hidden_states.dtype,
                input_ids=input_ids,
                attention_pattern=self.config.attention_pattern,
            )
            past_out: List[Tuple[torch.Tensor, torch.Tensor]] = []
            loop_state: Optional[Dict[str, object]] = None
            for logical_idx, layer_idx in enumerate(self.layer_schedule):
                block = self.blocks[layer_idx]
                hidden_states, loop_state = self._loop_input(hidden_states, loop_state, logical_idx)
                hs_bundle = self._build_hs_bundle(loop_state, logical_idx)
                cache_out = block.forward_with_cache(
                    hidden_states,
                    token_input_residual=token_embeds,
                    pos_xyz=pos_xyz,
                    attention_mask=attention_mask,
                    past_key_value=None,
                    sdpa_mask=prefill_bias,
                    hs_bundle=hs_bundle,
                )
                self.decode_block_evaluations += B
                if hs_bundle is not None:
                    hidden_states, present_kv, H_out, Sa_out, Sf_out = cache_out
                    self._store_hs_state(loop_state, logical_idx, H_out, Sa_out, Sf_out)
                else:
                    hidden_states, present_kv = cache_out
                past_out.append(present_kv)

            hidden_states = self.norm(hidden_states)
            logits = self.mtp_head.project_main(hidden_states[:, -1:, :])
            res: Dict[str, object] = {"logits": logits, "past_key_values": tuple(past_out)}
            if return_hidden_states:
                res["hidden_states"] = hidden_states[:, -1:, :]
            return res

        if len(past_key_values) != self.cache_layer_count:
            raise ValueError(f"Expected {self.cache_layer_count} KV cache entries, got {len(past_key_values)}.")

        loop_state = None
        for logical_idx, layer_idx in enumerate(self.layer_schedule):
            block = self.blocks[layer_idx]
            hidden_states, loop_state = self._loop_input(hidden_states, loop_state, logical_idx)
            hs_bundle = self._build_hs_bundle(loop_state, logical_idx)
            cache_out = block.forward_with_cache(
                hidden_states,
                token_input_residual=token_embeds,
                pos_xyz=pos_xyz,
                attention_mask=attention_mask,
                past_key_value=past_key_values[logical_idx],
                cache_position=cache_position,
                demo_attention_mask=demo_attention_mask,
                hs_bundle=hs_bundle,
            )
            self.decode_block_evaluations += B
            if hs_bundle is not None:
                hidden_states, _, H_out, Sa_out, Sf_out = cache_out
                self._store_hs_state(loop_state, logical_idx, H_out, Sa_out, Sf_out)
            else:
                hidden_states, _ = cache_out

        hidden_states = self.norm(hidden_states)
        logits = self.mtp_head.project_main(hidden_states)
        res = {"logits": logits}
        if return_hidden_states:
            res["hidden_states"] = hidden_states
        return res

    @torch.no_grad()
    def cached_decode(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        max_new_tokens: int = 64,
        block_size: int = 4,
        device: Optional[torch.device] = None,
        return_stats: bool = False,
    ) -> Union[List[List[int]], DecodeStats]:
        return speculative_decode(
            self,
            prompts,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
            device=device,
            return_stats=return_stats,
        )


def train_mtp_step(
    model: LoopedMTPModel,
    optimizer: Optional[torch.optim.Optimizer],
    batch: Dict[str, object],
) -> Dict[str, float]:
    """Run one memory-optimal looped MTP forward + backward (+ optional optimizer step)."""
    model.train()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    else:
        model.zero_grad(set_to_none=True)
    out = model(**batch, compute_mtp_loss=True, return_logits=False)
    loss = out["loss"]
    loss.backward()
    if optimizer is not None:
        optimizer.step()
    return {
        "loss": float(loss.detach().item()),
        "output_loss": float(out["output_loss"].detach().item()),
        "mtp_loss": float(out["mtp_loss"].detach().item()) if out["mtp_loss"] is not None else 0.0,
    }
