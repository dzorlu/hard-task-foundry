from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from inkling_hs.config import InklingArchConfig
from inkling_hs.model_stub import (
    CompactInklingHS,
    CompactMoEFFN,
    Fp32OutLinear,
    InklingAttention,
    InklingRMSNorm,
    LayerInferenceCache,
    PackedDocs,
    ShortConv,
    unit_rms_norm,
)

_RMS_EPS = 1e-6


def block_attn_res(
    blocks: list[torch.Tensor],
    partial: torch.Tensor | None,
    query: torch.Tensor,
    *,
    partial_addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Inkling-2-Mini depth-wise softmax over unit-RMS bucket sums (fp32 output)."""
    sources = [*blocks, partial] if partial is not None else list(blocks)
    values = torch.stack([s.float() for s in sources])  # [N, T, D]
    if partial_addend is not None:
        values = torch.cat([values[:-1], (values[-1] + partial_addend.float()).unsqueeze(0)])
    inv_rms = torch.rsqrt(values.square().mean(dim=-1) + _RMS_EPS)  # [N, T]
    if values.shape[0] == 1:
        return values[0] * inv_rms[0].unsqueeze(-1)
    eff_q = query.float() * (values.shape[-1] ** -0.5)
    logits = torch.einsum("ntd,d,nt->tn", values, eff_q, inv_rms)
    probs = torch.softmax(logits, dim=-1)
    return torch.einsum("tn,ntd->td", probs, values * inv_rms.unsqueeze(-1))


class MessageController(nn.Module):
    """Native Inkling-2-Mini low-rank cross-pass bank controller."""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * dim))
        self.gain_weight = nn.Parameter(torch.zeros(dim, rank))
        self.forget_weight = nn.Parameter(torch.zeros(dim, rank))
        nn.init.normal_(self.down_weight, std=0.02)

    def forward(self, destination: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack((destination.float(), message.float()), dim=1)
        normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + _RMS_EPS)
        hidden = F.linear(normed.flatten(1), self.down_weight.float())
        gain = F.linear(hidden, self.gain_weight.float())
        forget = F.linear(hidden, self.forget_weight.float())
        return (1.0 - torch.tanh(forget)) * destination.float() + torch.tanh(gain) * message.float()


class LoopQueries(nn.Module):
    def __init__(self, dim: int, num_core_layers: int):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(2 * num_core_layers, dim, dtype=torch.float32))
        self.kv_queries = nn.Parameter(torch.zeros(2 * num_core_layers, dim, dtype=torch.float32))

    def forward(self, bank: list[torch.Tensor], core_index: int, module: str) -> torch.Tensor:
        q_bank = self.queries if module in ("attn", "mlp") else self.kv_queries
        return block_attn_res(bank, None, q_bank[2 * core_index + int(module in ("mlp", "v"))])


class NativeInklingBlock(nn.Module):
    def __init__(self, arch: InklingArchConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.is_local = layer_id in arch.local_layer_ids
        self.is_block_boundary = (layer_id % arch.block_size) == 0

        n_heads = arch.swa_n_heads if self.is_local else arch.n_heads
        n_kv = arch.swa_n_kv_heads if self.is_local else arch.n_kv_heads
        h_dim = arch.swa_head_dim if self.is_local else arch.head_dim

        self.attn = InklingAttention(
            dim=arch.dim,
            n_heads=n_heads,
            n_kv_heads=n_kv,
            head_dim=h_dim,
            d_rel=arch.d_rel,
            rel_extent=arch.rel_extent,
            is_local=self.is_local,
            sliding_window=arch.sliding_window,
            qk_clip=arch.qk_clip,
            rel_clip=arch.rel_clip,
            sconv_kernel_size=arch.sconv_kernel_size,
        )
        if self.is_local:
            self.attn_norm = InklingRMSNorm(arch.dim, arch.norm_eps)
        else:
            self.q_input_norm = InklingRMSNorm(arch.dim, arch.norm_eps)
            self.k_input_norm = InklingRMSNorm(arch.dim, arch.norm_eps)
            self.v_input_norm = InklingRMSNorm(arch.dim, arch.norm_eps)

        self.mlp_norm = InklingRMSNorm(arch.dim, arch.norm_eps)
        self.feed_forward = CompactMoEFFN(
            dim=arch.dim,
            hidden_dim=arch.moe_hidden_dim,
            num_experts=arch.num_experts,
            top_k=arch.top_k,
            route_scale=arch.route_scale,
            gate_cap=arch.gate_cap,
            up_cap=arch.up_cap,
            persist_route_scale=False,
        )
        self.attn_sconv = ShortConv(arch.dim, arch.sconv_kernel_size)
        self.mlp_sconv = ShortConv(arch.dim, arch.sconv_kernel_size)

        if layer_id == 0:
            self.register_parameter("attn_query", None)
        else:
            q_shape = (arch.dim,) if self.is_local else (3, arch.dim)
            self.attn_query = nn.Parameter(torch.zeros(q_shape, dtype=torch.float32))
        self.mlp_query = nn.Parameter(torch.zeros(arch.dim, dtype=torch.float32))

        in_core = arch.core_start <= layer_id < arch.core_end
        if in_core:
            self.controllers = nn.ModuleDict(
                {name: MessageController(arch.dim, arch.gate_rank) for name in ("attn", "k", "v", "mlp")}
            )
        else:
            self.controllers = None

    def _attention_inputs(self, blocks: list[torch.Tensor], partial: torch.Tensor) -> list[torch.Tensor]:
        streams = 1 if self.is_local else 3
        if not blocks:
            return [partial] * streams
        if self.is_local:
            return [block_attn_res(blocks, partial, self.attn_query)]
        return [block_attn_res(blocks, partial, self.attn_query[i]) for i in range(3)]

    def forward(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor,
        docs: PackedDocs,
        messages: tuple[LoopQueries, list[torch.Tensor], int] | None = None,
        *,
        cache: LayerInferenceCache | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        streams = self._attention_inputs(blocks, partial)
        raw_attn_streams = [s.detach() for s in streams]

        if messages is not None and self.controllers is not None:
            loop_q, bank, core_idx = messages
            if self.is_local:
                streams = streams * 3
            streams = [
                self.controllers[name](s, loop_q(bank, core_idx, name))
                for name, s in zip(("attn", "k", "v"), streams, strict=True)
            ]

        if self.is_local and messages is None:
            normed = self.attn_norm(streams[0], out_dtype=partial.dtype)
            q_in = k_in = v_in = normed
        elif self.is_local:
            q_in, k_in, v_in = (self.attn_norm(s, out_dtype=partial.dtype) for s in streams)
        else:
            q_in = self.q_input_norm(streams[0], out_dtype=partial.dtype)
            k_in = self.k_input_norm(streams[1], out_dtype=partial.dtype)
            v_in = self.v_input_norm(streams[2], out_dtype=partial.dtype)

        attn_raw, attn_state = self.attn(q_in, k_in, v_in, docs, cache=cache)
        attn_lags = None if cache is None else cache.attn_sconv_lags
        attention = self.attn_sconv(attn_raw, docs.positions, prev_lags=attn_lags)

        if self.is_block_boundary:
            mlp_input = block_attn_res([*blocks, partial], attention, self.mlp_query)
        else:
            mlp_input = block_attn_res(blocks, partial, self.mlp_query, partial_addend=attention)
        raw_mlp_in = mlp_input.detach()

        if messages is not None and self.controllers is not None:
            loop_q, bank, core_idx = messages
            mlp_input = self.controllers["mlp"](mlp_input, loop_q(bank, core_idx, "mlp"))

        mlp_normed = self.mlp_norm(mlp_input, out_dtype=partial.dtype)
        mlp_ffn = self.feed_forward(mlp_normed)
        mlp_lags = None if cache is None else cache.mlp_sconv_lags
        mlp = self.mlp_sconv(mlp_ffn, docs.positions, prev_lags=mlp_lags)

        if self.is_block_boundary:
            new_blocks = [*blocks, partial]
            new_partial = (attention.float() + mlp.float()).to(partial.dtype)
        else:
            new_blocks = blocks
            new_partial = (partial.float() + attention.float() + mlp.float()).to(partial.dtype)

        diag = {
            **attn_state,
            "attn_raw": attn_raw,
            "mlp_raw": mlp_ffn,
            "attn_in": raw_attn_streams[0],
            "mlp_normed": mlp_normed.detach(),
            "mlp_ffn": mlp_ffn.detach(),
            "mlp_in": raw_mlp_in,
            "layer_delta": (attention.float() + mlp.float()).detach(),
        }
        return new_blocks, new_partial, diag


class Inkling2Teacher(nn.Module):
    """Standalone 3-pass native teacher model providing stage-cosine and tiled sliced-vocab top-K targets."""

    def __init__(self, arch: InklingArchConfig):
        super().__init__()
        self.arch = arch
        self.tok_embeddings = nn.Embedding(arch.vocab_size, arch.dim)
        self.embed_norm = InklingRMSNorm(arch.dim, arch.norm_eps)
        self.layers = nn.ModuleList([NativeInklingBlock(arch, i) for i in range(arch.num_layers)])
        self.loop_queries = LoopQueries(arch.dim, arch.core_end - arch.core_start)
        self.output_query = nn.Parameter(torch.zeros(arch.dim, dtype=torch.float32))
        self.norm = InklingRMSNorm(arch.dim, arch.norm_eps)
        self.lm_head = Fp32OutLinear(arch.dim, arch.vocab_size)

        with torch.no_grad():
            if arch.unpadded_vocab_size < arch.vocab_size:
                self.tok_embeddings.weight.data[arch.unpadded_vocab_size :].zero_()
                self.lm_head.weight.data[arch.unpadded_vocab_size :].zero_()

    @torch.no_grad()
    def forward_stages(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        num_passes: int | None = None,
        *,
        doc_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Runs native 3-pass forward and returns:
        - `prelude_unit`: [T, D] fp32 unit-RMS Prelude exit (B1 sum normalized).
        - `core_unit`:    [T, D] fp32 unit-RMS final Core exit (Coda's first depth-attention readout).
        - `final_hidden`: [T, D] post-norm final hidden state right before `lm_head`.
        """
        assert tokens.ndim == 1 and positions.ndim == 1
        passes = self.arch.num_passes if num_passes is None else num_passes
        docs = PackedDocs.build(
            positions,
            n_floor=self.arch.log_scaling_n_floor,
            alpha=self.arch.log_scaling_alpha,
            doc_ids=doc_ids,
        )

        partial = self.embed_norm(self.tok_embeddings(tokens))
        blocks: list[torch.Tensor] = []

        for l_idx in range(0, self.arch.core_start):
            blocks, partial, _ = self.layers[l_idx](blocks, partial, docs)
        prelude_blocks, prelude_partial = list(blocks), partial
        prelude_unit = unit_rms_norm(prelude_partial.float())

        for p_idx in range(passes):
            bank = None
            if p_idx > 0:
                bank = [*blocks[len(prelude_blocks) + 1 :], partial]
                blocks, partial = list(prelude_blocks), prelude_partial
            for c_idx, l_idx in enumerate(range(self.arch.core_start, self.arch.core_end)):
                msgs = None if bank is None else (self.loop_queries, bank, c_idx)
                blocks, partial, _ = self.layers[l_idx](blocks, partial, docs, msgs)

        coda_first = self.layers[self.arch.core_end]
        core_streams = coda_first._attention_inputs(blocks, partial)
        core_unit = unit_rms_norm(core_streams[0].float())

        for l_idx in range(self.arch.core_end, self.arch.num_layers):
            blocks, partial, _ = self.layers[l_idx](blocks, partial, docs)

        hidden = self.norm(block_attn_res(blocks, partial, self.output_query))
        return {
            "prelude_unit": prelude_unit,
            "core_unit": core_unit,
            "final_hidden": hidden,
        }

    @torch.no_grad()
    def tiled_topk_sliced_logprobs(
        self,
        final_hidden: torch.Tensor,
        new_to_old: torch.Tensor,
        top_k: int = 32,
        tile_tokens: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes memory-safe tiled teacher softcapped top-K log-probabilities + tail probability
        strictly over the student's active unpadded vocabulary (`0 .. V_unpadded - 1`).

        `new_to_old` has shape `[V_student_padded]` where active rows `0 .. V_unpadded - 1` store
        valid teacher token IDs (`0 <= old_id < self.arch.unpadded_vocab_size`) and padded rows
        `V_unpadded .. V_student_padded - 1` store `-1`.

        Returns:
            top_idx:   [T, K] int64 student token indices strictly in `0 .. V_unpadded - 1`.
            top_logp:  [T, K] fp32 log-probabilities normalized over the `V_unpadded` sliced vocabulary.
            tail_prob: [T, 1] fp32 remaining probability mass `1 - sum(exp(top_logp))`.
        """
        nto = new_to_old.to(device=self.lm_head.weight.device, dtype=torch.long)
        valid_mask = (nto >= 0) & (nto < self.arch.unpadded_vocab_size)
        valid_old_ids = nto[valid_mask]
        assert valid_old_ids.numel() > 0, "new_to_old contains no valid unpadded teacher token IDs"
        # Ensure active rows form a clean prefix [0 .. V_unpadded - 1]
        assert bool(valid_mask[: valid_old_ids.numel()].all().item()), (
            "Active unpadded IDs in new_to_old must occupy contiguous prefix [0 .. V_unpadded - 1]"
        )

        w_sliced = self.lm_head.weight.index_select(0, valid_old_ids)
        cap = self.arch.final_logit_softcapping
        k_eff = min(int(top_k), int(w_sliced.shape[0]))

        idx_chunks: list[torch.Tensor] = []
        logp_chunks: list[torch.Tensor] = []
        tail_chunks: list[torch.Tensor] = []

        t_total = final_hidden.shape[0]
        use_bf16_gemm = final_hidden.is_cuda and final_hidden.dtype in (torch.bfloat16, torch.float16)
        w_proj = w_sliced.to(final_hidden.dtype) if use_bf16_gemm else w_sliced.float()

        for start in range(0, t_total, tile_tokens):
            h_tile = final_hidden[start : start + tile_tokens]
            h_in = h_tile if use_bf16_gemm else h_tile.float()
            logits = F.linear(h_in, w_proj).float()
            if cap > 0:
                logits = cap * torch.tanh(logits / cap)
            log_probs = F.log_softmax(logits, dim=-1)
            top_lp, top_i = torch.topk(log_probs, k=k_eff, dim=-1)
            tail_p = (1.0 - top_lp.exp().sum(dim=-1, keepdim=True)).clamp_min(0.0)
            idx_chunks.append(top_i)
            logp_chunks.append(top_lp)
            tail_chunks.append(tail_p)

        return (
            torch.cat(idx_chunks, dim=0),
            torch.cat(logp_chunks, dim=0),
            torch.cat(tail_chunks, dim=0),
        )


def compute_healing_distillation_loss(
    student: CompactInklingHS,
    student_stages: dict[str, torch.Tensor],
    teacher_stages: dict[str, torch.Tensor],
    top_idx: torch.Tensor,
    top_logp: torch.Tensor,
    tail_prob: torch.Tensor,
    *,
    loss_mask: torch.Tensor | None = None,
    stage_cos_weight: float = 0.25,
    tile_tokens: int = 1024,
) -> dict[str, torch.Tensor]:
    """
    Joint post-surgery healing objective combining:
    1. Unit-RMS Prelude & Core stage cosine alignment (`1 - cos_sim`).
    2. Memory-safe tiled top-K + tail Forward KL over the student's UNPADDED vocabulary
       (`0 .. student.cfg.unpadded_vocab_size - 1`), excluding padded multiple-of-64 rows.
    """
    s_pre = student_stages["prelude_unit"].float()
    t_pre = teacher_stages["prelude_unit"].detach().float()
    s_core = student_stages["core_unit"].float()
    t_core = teacher_stages["core_unit"].detach().float()

    pre_vec = 1.0 - F.cosine_similarity(s_pre, t_pre, dim=-1)
    core_vec = 1.0 - F.cosine_similarity(s_core, t_core, dim=-1)

    if loss_mask is not None:
        m = loss_mask.float()
        denom = m.sum().clamp_min(1.0)
        prelude_cos_loss = (pre_vec * m).sum() / denom
        core_cos_loss = (core_vec * m).sum() / denom
    else:
        prelude_cos_loss = pre_vec.mean()
        core_cos_loss = core_vec.mean()

    final_hidden = student_stages["final_hidden"]
    t_total = final_hidden.shape[0]
    cap = student.cfg.final_logit_softcapping
    v_unpadded = student.cfg.unpadded_vocab_size
    w_unpadded = student.output.weight[:v_unpadded]
    eps = 1e-8
    use_ckpt = student.pass_checkpointing and torch.is_grad_enabled()

    total_kl = final_hidden.new_zeros((), dtype=torch.float32)
    total_weight = final_hidden.new_zeros((), dtype=torch.float32)

    for start in range(0, t_total, tile_tokens):
        end = min(start + tile_tokens, t_total)
        h_tile = final_hidden[start:end]
        idx_tile = top_idx[start:end]
        tlp_tile = top_logp[start:end].detach().float()
        ttail_tile = tail_prob[start:end].detach().float()

        def _tile_kl(
            h_t: torch.Tensor,
            w_u: torch.Tensor,
            _idx: torch.Tensor = idx_tile,
            _tlp: torch.Tensor = tlp_tile,
            _ttail: torch.Tensor = ttail_tile,
        ) -> torch.Tensor:
            if h_t.is_cuda and h_t.dtype in (torch.bfloat16, torch.float16):
                logits = F.linear(h_t, w_u.to(h_t.dtype)).float()
            else:
                logits = F.linear(h_t.float(), w_u.float())
            if cap > 0:
                logits = cap * torch.tanh(logits / cap)
            s_log_probs = F.log_softmax(logits, dim=-1)  # [M, V_unpadded]

            s_top_lp = s_log_probs.gather(-1, _idx)
            s_tail_p = (1.0 - s_top_lp.exp().sum(dim=-1, keepdim=True)).clamp_min(eps)
            s_tail_lp = s_tail_p.log()

            t_top_p = _tlp.exp()
            kl_top = (t_top_p * (_tlp - s_top_lp)).sum(dim=-1)
            t_tail_safe = _ttail.clamp_min(eps)
            kl_tail = (_ttail * (t_tail_safe.log() - s_tail_lp)).squeeze(-1)
            return kl_top + kl_tail

        if use_ckpt:
            kl_tok = checkpoint(_tile_kl, h_tile, w_unpadded, use_reentrant=False)
        else:
            kl_tok = _tile_kl(h_tile, w_unpadded)

        if loss_mask is not None:
            m_tile = loss_mask[start:end].float()
            total_kl = total_kl + (kl_tok * m_tile).sum()
            total_weight = total_weight + m_tile.sum()
        else:
            total_kl = total_kl + kl_tok.sum()
            total_weight = total_weight + float(end - start)

    kl_loss = total_kl / total_weight.clamp_min(1.0)
    total_loss = kl_loss + stage_cos_weight * (prelude_cos_loss + core_cos_loss)
    return {
        "total_loss": total_loss,
        "kl_loss": kl_loss,
        "prelude_cos_loss": prelude_cos_loss,
        "core_cos_loss": core_cos_loss,
    }
