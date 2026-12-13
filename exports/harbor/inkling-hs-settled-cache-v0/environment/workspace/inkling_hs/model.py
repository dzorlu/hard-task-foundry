from __future__ import annotations

import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from inkling_hs.config import CompactHSConfig
from inkling_hs.hs_core import BottleneckedGatedDelta, HC4Mixer, token_delta_s
from inkling_hs.layers import (
    CompactMoEFFN,
    ConsolidatedDenseFFN,
    Fp32OutLinear,
    InklingAttention,
    InklingRMSNorm,
    LayerInferenceCache,
    PackedDocs,
    ShortConv,
    unit_rms_norm,
)

# Hypersphere row-norm projection regex matching pretrained attention, embedding, LM head, and MoE/Dense FFN
# while strictly excluding HC4Mixer (H) and BottleneckedGatedDelta (S) parameters.
_ROW_NORM_PARAM = re.compile(
    r"(?:^tok_embeddings\.weight|^lm_head\.weight"
    r"|\.attn\.(?:wq_du|wk_dv|wv_dv|wr_du|gate_attn|attn_sink_proj|wo_ud)\.weight"
    r"|\.ffn\.(?:router_gate\.weight|w13|w2|w_gate\.weight|w_up\.weight|w_down\.weight))$"
)


class CompactHSBlock(nn.Module):
    """
    One Compact Inkling-HS block:
    - 4-lane `HC4Mixer` around Attention (1 readout on local SWA, 3 decoupled Q/K/V readouts on global) and FFN.
    - Core layers (`has_delta=True`) read/write shared per-token fp32 Gated-Delta tables `(S_attn, S_mlp)`.
    """

    def __init__(self, cfg: CompactHSConfig, source_layer_id: int, *, has_delta: bool):
        super().__init__()
        self.source_layer_id = source_layer_id
        self.is_local = cfg.is_local_source(source_layer_id)
        self.has_delta = has_delta

        self.hc_attn = HC4Mixer(cfg.dim, n_lanes=cfg.n_lanes, n_reads=1 if self.is_local else 3)
        self.hc_mlp = HC4Mixer(cfg.dim, n_lanes=cfg.n_lanes, n_reads=1)

        self.attn = InklingAttention(
            dim=cfg.dim,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            d_rel=cfg.d_rel,
            rel_extent=cfg.rel_extent,
            is_local=self.is_local,
            sliding_window=cfg.sliding_window,
            qk_clip=cfg.qk_clip,
            rel_clip=cfg.rel_clip,
            sconv_kernel_size=cfg.sconv_kernel_size,
        )
        if self.is_local:
            self.attn_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
        else:
            self.q_input_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
            self.k_input_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
            self.v_input_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)

        self.mlp_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
        if cfg.ffn_mode == "moe":
            self.ffn: nn.Module = CompactMoEFFN(
                dim=cfg.dim,
                hidden_dim=cfg.moe_hidden_dim,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                route_scale=cfg.route_scale,
                gate_cap=cfg.gate_cap,
                up_cap=cfg.up_cap,
                persist_route_scale=True,
            )
        elif cfg.ffn_mode == "dense":
            self.ffn = ConsolidatedDenseFFN(
                dim=cfg.dim,
                hidden_dim=cfg.dense_concat_k * cfg.moe_hidden_dim,
                gate_cap=cfg.gate_cap,
                up_cap=cfg.up_cap,
            )
        else:
            raise ValueError(f"Unsupported ffn_mode: {cfg.ffn_mode}")

        self.attn_sconv = ShortConv(cfg.dim, cfg.sconv_kernel_size)
        self.mlp_sconv = ShortConv(cfg.dim, cfg.sconv_kernel_size)

        if has_delta:
            self.delta_attn: BottleneckedGatedDelta | None = BottleneckedGatedDelta(
                cfg.dim, cfg.delta_rows, cfg.delta_dim
            )
            self.delta_mlp: BottleneckedGatedDelta | None = BottleneckedGatedDelta(
                cfg.dim, cfg.delta_rows, cfg.delta_dim
            )
        else:
            self.delta_attn = None
            self.delta_mlp = None

    def forward(
        self,
        H: torch.Tensor,
        docs: PackedDocs,
        S_attn: torch.Tensor | None = None,
        S_mlp: torch.Tensor | None = None,
        *,
        cache: LayerInferenceCache | None = None,
        pass_idx: int = 0,
        frozen_kv: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
        # 1. Attention half
        attn_reads, Hn_a = self.hc_attn.read(H)
        if self.is_local:
            x_q_ctx = attn_reads[0]
            q_in = k_in = v_in = self.attn_norm(x_q_ctx, out_dtype=H.dtype)
        else:
            x_q_ctx = attn_reads[0]
            q_in = self.q_input_norm(attn_reads[0], out_dtype=H.dtype)
            k_in = self.k_input_norm(attn_reads[1], out_dtype=H.dtype)
            v_in = self.v_input_norm(attn_reads[2], out_dtype=H.dtype)

        attn_raw, attn_state = self.attn(
            q_in,
            k_in,
            v_in,
            docs,
            cache=cache,
            pass_idx=pass_idx,
            frozen_kv=frozen_kv,
        )
        attn_lags = None if cache is None else cache.get_lags_for_pass("attn", pass_idx)
        v_attn = self.attn_sconv(attn_raw, docs.positions, prev_lags=attn_lags)

        if self.has_delta and S_attn is not None and self.delta_attn is not None:
            u_attn, S_attn = self.delta_attn(v_attn, x_q_ctx, S_attn)
        else:
            u_attn = v_attn
        H = self.hc_attn.write(H, Hn_a, x_q_ctx, u_attn)

        # 2. FFN half
        mlp_reads, Hn_m = self.hc_mlp.read(H)
        x_m_ctx = mlp_reads[0]
        mlp_raw = self.ffn(self.mlp_norm(x_m_ctx, out_dtype=H.dtype))
        mlp_lags = None if cache is None else cache.get_lags_for_pass("mlp", pass_idx)
        v_mlp = self.mlp_sconv(mlp_raw, docs.positions, prev_lags=mlp_lags)

        if self.has_delta and S_mlp is not None and self.delta_mlp is not None:
            u_mlp, S_mlp = self.delta_mlp(v_mlp, x_m_ctx, S_mlp)
        else:
            u_mlp = v_mlp
        H = self.hc_mlp.write(H, Hn_m, x_m_ctx, u_mlp)

        step_state = {
            **attn_state,
            "attn_raw": attn_raw,
            "mlp_raw": mlp_raw,
        }
        return H, S_attn, S_mlp, step_state


class CompactInklingHS(nn.Module):
    """
    Compact looped language model:
    Prelude (H only) -> Elastic Looped Core (H + shared dual fp32 Gated-Delta S) -> Coda (H only) -> Softcapped LM Head.

    Starter implementation provides two working competing reference policies:
    - `naive_per_pass`: full per-pass KV & ShortConv unroll (`O(P * T)` cache footprint).
    - `static_pass0_yoco`: freezes Pass-0 KV across deeper core passes (`1x` pass slots, reduced multi-hop expressivity).
    In this starter codebase, `cache_policy="settled_1x"` defaults to the `naive_per_pass` execution path.
    """

    def __init__(self, cfg: CompactHSConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed_norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)

        self.prelude = nn.ModuleList(
            [CompactHSBlock(cfg, lid, has_delta=False) for lid in cfg.prelude_layer_ids]
        )
        self.core = nn.ModuleList(
            [CompactHSBlock(cfg, lid, has_delta=True) for lid in cfg.core_layer_ids]
        )
        self.coda = nn.ModuleList(
            [CompactHSBlock(cfg, lid, has_delta=False) for lid in cfg.coda_layer_ids]
        )

        self.coda_read_weights = nn.Parameter(torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float32))
        self.norm = InklingRMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = Fp32OutLinear(cfg.dim, cfg.vocab_size)

        self.pass_checkpointing: bool = True
        self._skip_lm_head: bool = False
        self.default_settled_replay_in_forward: bool = False
        self._row_norm_targets: dict[str, torch.Tensor] = {}
        self._snapshot_row_norm_targets()

    @torch.no_grad()
    def _snapshot_row_norm_targets(self) -> None:
        self._row_norm_targets.clear()
        for name, param in self.named_parameters():
            if _ROW_NORM_PARAM.search(name):
                self._row_norm_targets[name] = param.detach().float().norm(dim=-1, keepdim=True)

    def ensure_fp32_precision_submodules(self) -> "CompactInklingHS":
        self.embed_norm.weight.data = self.embed_norm.weight.data.float()
        self.norm.weight.data = self.norm.weight.data.float()
        self.coda_read_weights.data = self.coda_read_weights.data.float()
        for blk in [*self.prelude, *self.core, *self.coda]:
            blk.hc_attn.float()
            blk.hc_mlp.float()
            if blk.delta_attn is not None:
                blk.delta_attn.float()
            if blk.delta_mlp is not None:
                blk.delta_mlp.float()
            if blk.is_local:
                blk.attn_norm.weight.data = blk.attn_norm.weight.data.float()
            else:
                blk.q_input_norm.weight.data = blk.q_input_norm.weight.data.float()
                blk.k_input_norm.weight.data = blk.k_input_norm.weight.data.float()
                blk.v_input_norm.weight.data = blk.v_input_norm.weight.data.float()
            blk.mlp_norm.weight.data = blk.mlp_norm.weight.data.float()
            if blk.attn.q_l2_clip.scale is not None:
                blk.attn.q_l2_clip.scale.data = blk.attn.q_l2_clip.scale.data.float()
            if blk.attn.rel_l2_clip.scale is not None:
                blk.attn.rel_l2_clip.scale.data = blk.attn.rel_l2_clip.scale.data.float()
            if isinstance(blk.ffn, CompactMoEFFN):
                blk.ffn.expert_bias.data = blk.ffn.expert_bias.data.float()
                if blk.ffn.route_scale_buf is not None:
                    blk.ffn.route_scale_buf = blk.ffn.route_scale_buf.float()
        return self

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        num_passes: int | None = None,
        use_settled_replay: bool | None = None,
    ) -> torch.Tensor:
        if positions is None:
            positions = torch.arange(tokens.shape[0], dtype=torch.long, device=tokens.device)
        assert tokens.ndim == 1 and positions.ndim == 1, "CompactInklingHS operates on 1D packed sequences"
        rep = self.default_settled_replay_in_forward if use_settled_replay is None else use_settled_replay
        stages = self.forward_stages(tokens, positions, num_passes=num_passes, use_settled_replay=rep)
        if self._skip_lm_head:
            return stages["final_hidden"]
        return self.compute_logits(stages["final_hidden"])

    def init_highway_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        x0 = self.embed_norm(self.tok_embeddings(tokens))
        z = torch.zeros_like(x0)
        return torch.stack([x0, x0, z, z], dim=1)

    def readout_hidden(self, H: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=H.device.type, enabled=False):
            Hn = unit_rms_norm(H.float())
            mixed = torch.einsum("n,tnd->td", self.coda_read_weights.float(), Hn)
        return self.norm(mixed, out_dtype=H.dtype)

    def _run_block_maybe_ckpt(
        self,
        block: CompactHSBlock,
        H: torch.Tensor,
        docs: PackedDocs,
        S_attn: torch.Tensor | None = None,
        S_mlp: torch.Tensor | None = None,
        frozen_kv: dict[str, torch.Tensor] | None = None,
        use_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
        if not use_ckpt:
            return block(H, docs, S_attn, S_mlp, frozen_kv=frozen_kv)

        if S_attn is not None and S_mlp is not None:
            def _fn_core(h_in: torch.Tensor, sa_in: torch.Tensor, sm_in: torch.Tensor):
                ho, sao, smo, _ = block(h_in, docs, sa_in, sm_in, frozen_kv=frozen_kv)
                return ho, sao, smo

            ho, sao, smo = checkpoint(_fn_core, H, S_attn, S_mlp, use_reentrant=False)
            return ho, sao, smo, {}

        def _fn_outer(h_in: torch.Tensor):
            ho, _, _, _ = block(h_in, docs, frozen_kv=frozen_kv)
            return ho

        H_out = checkpoint(_fn_outer, H, use_reentrant=False)
        return H_out, None, None, {}

    def forward_stages(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        num_passes: int | None = None,
        *,
        use_settled_replay: bool = False,
    ) -> dict[str, torch.Tensor]:
        assert tokens.ndim == 1 and positions.ndim == 1
        _ = use_settled_replay  # starter baseline executes standard same-pass unrolled forward
        passes = self.cfg.default_passes if num_passes is None else num_passes
        docs = PackedDocs.build(
            positions,
            n_floor=self.cfg.log_scaling_n_floor,
            alpha=self.cfg.log_scaling_alpha,
        )

        use_ckpt = self.pass_checkpointing and torch.is_grad_enabled() and self.cfg.cache_policy != "static_pass0_yoco"
        H = self.init_highway_from_tokens(tokens)
        for block in self.prelude:
            H, _, _, _ = self._run_block_maybe_ckpt(block, H, docs, use_ckpt=use_ckpt)

        H_anchor = H[:, 0, :].clone()
        prelude_unit = unit_rms_norm(H_anchor.float())

        t_len = H.shape[0]
        S_attn = torch.zeros(t_len, self.cfg.delta_rows, self.cfg.delta_dim, dtype=torch.float32, device=H.device)
        S_mlp = torch.zeros_like(S_attn)
        delta_s_last = torch.zeros(t_len, dtype=torch.float32, device=H.device)
        pass0_core_kv: list[dict[str, torch.Tensor] | None] = [None for _ in self.core]

        for p_idx in range(passes):
            Sa_prev = S_attn if p_idx >= 1 else None
            Sm_prev = S_mlp if p_idx >= 1 else None
            if p_idx > 0:
                H = torch.cat([H_anchor.unsqueeze(1), H[:, 1:, :]], dim=1)
            for i, block in enumerate(self.core):
                fkv = pass0_core_kv[i] if (self.cfg.cache_policy == "static_pass0_yoco" and p_idx > 0) else None
                H, S_attn_o, S_mlp_o, st = self._run_block_maybe_ckpt(
                    block, H, docs, S_attn, S_mlp, frozen_kv=fkv, use_ckpt=use_ckpt
                )
                assert S_attn_o is not None and S_mlp_o is not None
                S_attn, S_mlp = S_attn_o, S_mlp_o
                if self.cfg.cache_policy == "static_pass0_yoco" and p_idx == 0:
                    pass0_core_kv[i] = st

            if p_idx >= 1 and Sa_prev is not None and Sm_prev is not None:
                delta_s_last = token_delta_s(S_attn.detach(), S_mlp.detach(), Sa_prev.detach(), Sm_prev.detach())

        if len(self.coda) > 0:
            core_reads, _ = self.coda[0].hc_attn.read(H)
            core_unit = unit_rms_norm(core_reads[0].float())
        else:
            core_unit = unit_rms_norm(
                torch.einsum("n,tnd->td", self.coda_read_weights.float(), unit_rms_norm(H.float()))
            )

        for block in self.coda:
            H, _, _, _ = self._run_block_maybe_ckpt(block, H, docs, use_ckpt=use_ckpt)

        final_hidden = self.readout_hidden(H)
        return {
            "prelude_unit": prelude_unit,
            "core_unit": core_unit,
            "final_hidden": final_hidden,
            "delta_s_last": delta_s_last,
            "S_attn": S_attn,
            "S_mlp": S_mlp,
        }

    def compute_logits(self, final_hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(final_hidden)
        cap = self.cfg.final_logit_softcapping
        return cap * torch.tanh(logits / cap) if cap > 0 else logits

    def tiled_topk_kl_loss(
        self,
        final_hidden: torch.Tensor,
        teacher_top_idx: torch.Tensor,
        teacher_top_probs: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        tile_tokens: int = 1024,
    ) -> torch.Tensor:
        t_total = final_hidden.shape[0]
        cap = self.cfg.final_logit_softcapping
        eps = 1e-8
        use_ckpt = self.pass_checkpointing and torch.is_grad_enabled()

        total_kl = final_hidden.new_zeros((), dtype=torch.float32)
        total_weight = final_hidden.new_zeros((), dtype=torch.float32)

        for start in range(0, t_total, tile_tokens):
            end = min(start + tile_tokens, t_total)
            h_tile = final_hidden[start:end]
            idx_tile = teacher_top_idx[start:end]
            t_prob_tile = teacher_top_probs[start:end]

            def _compute_tile_kl(
                h_t: torch.Tensor,
                w_head: torch.Tensor,
                _idx: torch.Tensor = idx_tile,
                _tp: torch.Tensor = t_prob_tile,
            ) -> torch.Tensor:
                with torch.amp.autocast(device_type=h_t.device.type, enabled=False):
                    logits = F.linear(h_t.float(), w_head.float())
                    if cap > 0:
                        logits = cap * torch.tanh(logits / cap)
                    log_probs = F.log_softmax(logits, dim=-1)
                    s_top_logp = log_probs.gather(-1, _idx)
                    s_top_p = s_top_logp.exp()
                    s_tail_p = (1.0 - s_top_p.sum(dim=-1, keepdim=True)).clamp_min(eps)
                    s_all_logp = torch.cat([s_top_logp, s_tail_p.log()], dim=-1)
                    t_clamped = _tp.float().clamp_min(eps)
                    return (_tp.float() * (t_clamped.log() - s_all_logp)).sum(dim=-1)

            if use_ckpt:
                kl_per_tok = checkpoint(_compute_tile_kl, h_tile, self.lm_head.weight, use_reentrant=False)
            else:
                kl_per_tok = _compute_tile_kl(h_tile, self.lm_head.weight)

            if loss_mask is not None:
                m_tile = loss_mask[start:end].float()
                total_kl = total_kl + (kl_per_tok * m_tile).sum()
                total_weight = total_weight + m_tile.sum()
            else:
                total_kl = total_kl + kl_per_tok.sum()
                total_weight = total_weight + float(end - start)

        return total_kl / total_weight.clamp_min(1.0)

    def make_inference_caches(self, policy: str | None = None) -> dict[str, list[LayerInferenceCache]]:
        pol = self.cfg.cache_policy if policy is None else policy
        return {
            "prelude": [LayerInferenceCache(policy=pol) for _ in self.prelude],
            "core": [LayerInferenceCache(policy=pol) for _ in self.core],
            "coda": [LayerInferenceCache(policy=pol) for _ in self.coda],
        }

    @torch.no_grad()
    def prefill_or_decode_step(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        caches: dict[str, list[LayerInferenceCache]],
        *,
        max_passes: int | None = None,
        stop_on_delta_s: bool = False,
        tau: float | None = None,
        delta_s_reduce: str = "all",
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        passes = self.cfg.default_passes if max_passes is None else max_passes
        stop_tau = self.cfg.delta_stop_tau if tau is None else tau

        all_caches = [
            (getattr(self, grp)[i], c)
            for grp in ("prelude", "core", "coda")
            for i, c in enumerate(caches[grp])
        ]
        ref_cache = next((c for blk, c in all_caches if not blk.is_local), all_caches[0][1])
        use_per_pass = ref_cache.uses_per_pass_storage

        init_prefixes = {id(c): (c.positions, c.doc_ids) for _, c in all_caches}
        ref_pos, ref_doc = init_prefixes[id(ref_cache)]
        docs_ref = PackedDocs.build(
            positions,
            n_floor=self.cfg.log_scaling_n_floor,
            alpha=self.cfg.log_scaling_alpha,
            prefix_positions=ref_pos,
            prefix_doc_ids=ref_doc,
        )

        def _docs_for_cache(c: LayerInferenceCache) -> PackedDocs:
            if c is ref_cache:
                return docs_ref
            p_pos, p_doc = init_prefixes[id(c)]
            return PackedDocs.build(
                positions,
                n_floor=self.cfg.log_scaling_n_floor,
                alpha=self.cfg.log_scaling_alpha,
                doc_ids=docs_ref.doc_ids,
                prefix_positions=p_pos,
                prefix_doc_ids=p_doc,
            )

        H = self.init_highway_from_tokens(tokens)

        for i, block in enumerate(self.prelude):
            c = caches["prelude"][i]
            d_i = _docs_for_cache(c)
            H, _, _, st = block(H, d_i, cache=c, pass_idx=0)
            if use_per_pass:
                c.commit_naive_pass(
                    0, st["k"], st["v"], d_i.positions, d_i.doc_ids,
                    st["k_raw"], st["v_raw"], st["attn_raw"], st["mlp_raw"],
                )
            else:
                c.commit_static_pass0(
                    st["k"], st["v"], d_i.positions, d_i.doc_ids,
                    st["k_raw"], st["v_raw"], st["attn_raw"], st["mlp_raw"],
                )

        H_anchor = H[:, 0, :].clone()
        t_cur = H.shape[0]
        Sa = torch.zeros(t_cur, self.cfg.delta_rows, self.cfg.delta_dim, dtype=torch.float32, device=H.device)
        Sm = torch.zeros_like(Sa)
        ds = torch.zeros(t_cur, dtype=torch.float32, device=H.device)

        core_docs = [_docs_for_cache(caches["core"][i]) for i in range(len(self.core))]
        per_pass_core_states: list[list[dict[str, torch.Tensor]]] = []
        pass0_core_states: list[dict[str, torch.Tensor] | None] = [None for _ in self.core]
        passes_run = 0

        for p_idx in range(passes):
            passes_run = p_idx + 1
            Sa_prev = Sa if p_idx >= 1 else None
            Sm_prev = Sm if p_idx >= 1 else None
            if p_idx > 0:
                H = torch.cat([H_anchor.unsqueeze(1), H[:, 1:, :]], dim=1)
            pass_row: list[dict[str, torch.Tensor]] = []
            for i, block in enumerate(self.core):
                fkv = pass0_core_states[i] if (not use_per_pass and p_idx > 0) else None
                H, Sa_out, Sm_out, st = block(
                    H, core_docs[i], Sa, Sm, cache=caches["core"][i], pass_idx=p_idx, frozen_kv=fkv
                )
                assert Sa_out is not None and Sm_out is not None
                Sa, Sm = Sa_out, Sm_out
                if use_per_pass:
                    pass_row.append(st)
                elif p_idx == 0:
                    pass0_core_states[i] = st
            if use_per_pass:
                per_pass_core_states.append(pass_row)

            if p_idx >= 1 and Sa_prev is not None and Sm_prev is not None:
                ds = token_delta_s(Sa, Sm, Sa_prev.detach(), Sm_prev.detach())
                if stop_on_delta_s:
                    if delta_s_reduce == "tail_q90" and ds.numel() > 1:
                        crit = torch.maximum(ds[-1], torch.quantile(ds, 0.90))
                        should_stop = bool((crit <= stop_tau).item())
                    else:
                        should_stop = bool((ds <= stop_tau).all().item())
                    if should_stop:
                        break

        if use_per_pass:
            for p_idx, pass_row in enumerate(per_pass_core_states):
                for i, st in enumerate(pass_row):
                    caches["core"][i].commit_naive_pass(
                        p_idx, st["k"], st["v"], core_docs[i].positions, core_docs[i].doc_ids,
                        st["k_raw"], st["v_raw"], st["attn_raw"], st["mlp_raw"],
                    )
        else:
            for i, st_opt in enumerate(pass0_core_states):
                assert st_opt is not None
                caches["core"][i].commit_static_pass0(
                    st_opt["k"], st_opt["v"], core_docs[i].positions, core_docs[i].doc_ids,
                    st_opt["k_raw"], st_opt["v_raw"], st_opt["attn_raw"], st_opt["mlp_raw"],
                )

        for i, block in enumerate(self.coda):
            c = caches["coda"][i]
            d_i = _docs_for_cache(c)
            H, _, _, st = block(H, d_i, cache=c, pass_idx=0)
            if use_per_pass:
                c.commit_naive_pass(
                    0, st["k"], st["v"], d_i.positions, d_i.doc_ids,
                    st["k_raw"], st["v_raw"], st["attn_raw"], st["mlp_raw"],
                )
            else:
                c.commit_static_pass0(
                    st["k"], st["v"], d_i.positions, d_i.doc_ids,
                    st["k_raw"], st["v_raw"], st["attn_raw"], st["mlp_raw"],
                )

        logits = self.compute_logits(self.readout_hidden(H))
        return logits, passes_run, ds

    @torch.no_grad()
    def project_row_norms(self) -> None:
        """
        Enforces the pretrained hypersphere row-norm invariant along `dim=-1` on attention,
        embedding, LM head, and MoE/Dense FFN weights while leaving HC4Mixer (H) and
        BottleneckedGatedDelta (S) completely unconstrained.
        """
        for name, param in self.named_parameters():
            if not param.requires_grad or not _ROW_NORM_PARAM.search(name):
                continue
            norms = param.float().norm(dim=-1, keepdim=True)
            if name not in self._row_norm_targets:
                self._row_norm_targets[name] = norms
                continue
            target = self._row_norm_targets[name].to(norms.device)
            param.mul_((target / norms.clamp(min=1e-12)).to(param.dtype))
