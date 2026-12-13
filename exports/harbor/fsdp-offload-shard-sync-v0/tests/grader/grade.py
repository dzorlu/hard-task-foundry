"""Standalone tamper-proof grader for fsdp-offload-shard-sync-v0."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pristine single-rank, zero-offload ground-truth trainer (immune to edits)
# ---------------------------------------------------------------------------
@dataclass
class _RefCfg:
    d_model: int = 256
    f_dim: int = 128
    vocab_size: int = 64
    num_experts: int = 8
    top_k: int = 2
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lr: float = 6e-4
    seed: int = 20261130

    @property
    def lora_scale(self) -> float:
        return self.lora_alpha / self.lora_rank


class _GroundTruthSingleRankTrainer:
    """Exact mathematically unsharded (FSDP=1, EP=1, no-offload) reference."""

    def __init__(self, cfg: _RefCfg, device: torch.device):
        self.cfg = cfg
        self.device = device

        g = torch.Generator().manual_seed(cfg.seed)
        self.emb = (torch.randn(cfg.vocab_size, cfg.d_model, generator=g) * 0.04).bfloat16().to(device)
        self.res_q = (torch.randn(3, cfg.d_model, generator=g) * 0.25).bfloat16().to(device)
        self.aux_bank = (torch.randn(5, cfg.d_model, generator=g) * 0.15).bfloat16().to(device)
        self.router = (torch.randn(cfg.num_experts, cfg.d_model, generator=g) * 0.15).bfloat16().to(device)
        self.proj_w = (torch.randn(cfg.d_model, cfg.d_model, generator=g) * (cfg.d_model ** -0.5)).bfloat16().to(device)
        self.head_w = (torch.randn(cfg.vocab_size, cfg.d_model, generator=g) * (cfg.d_model ** -0.5)).bfloat16().to(device)
        self.w13 = (torch.randn(cfg.num_experts, 2 * cfg.f_dim, cfg.d_model, generator=g) * (cfg.d_model ** -0.5)).bfloat16().to(device)
        self.w2 = (torch.randn(cfg.num_experts, cfg.d_model, cfg.f_dim, generator=g) * (cfg.f_dim ** -0.5)).bfloat16().to(device)

        g_lora = torch.Generator().manual_seed(cfg.seed + 1000)
        self.proj_la = nn.Parameter(
            (torch.randn(cfg.lora_rank, cfg.d_model, generator=g_lora, dtype=torch.float32) * (cfg.d_model ** -0.5)).to(device)
        )
        self.proj_lb = nn.Parameter(
            (torch.randn(cfg.d_model, cfg.lora_rank, generator=g_lora, dtype=torch.float32) * 0.005).to(device)
        )
        self.rq_la = nn.Parameter(
            (torch.randn(cfg.lora_rank, cfg.d_model, generator=g_lora, dtype=torch.float32) * (cfg.d_model ** -0.5)).to(device)
        )
        self.rq_lb = nn.Parameter(
            (torch.randn(3, cfg.lora_rank, generator=g_lora, dtype=torch.float32) * 0.005).to(device)
        )

        g_exp = torch.Generator().manual_seed(cfg.seed + 2000)
        init_gub = torch.randn(cfg.num_experts, 2 * cfg.f_dim, cfg.lora_rank, generator=g_exp, dtype=torch.float32) * 0.005
        init_dla = torch.randn(cfg.num_experts, cfg.lora_rank, cfg.f_dim, generator=g_exp, dtype=torch.float32) * (cfg.f_dim ** -0.5)

        g_ep0 = torch.Generator().manual_seed(cfg.seed + 5000 + 0)
        self.gua = nn.Parameter(
            (torch.randn(2 * cfg.lora_rank, cfg.d_model, generator=g_ep0, dtype=torch.float32) * (cfg.d_model ** -0.5)).to(device)
        )
        self.dlb = nn.Parameter(
            (torch.randn(cfg.d_model, cfg.lora_rank, generator=g_ep0, dtype=torch.float32) * 0.01).to(device)
        )
        self.gub = nn.Parameter(init_gub.to(device))
        self.dla = nn.Parameter(init_dla.to(device))

        params = [self.proj_la, self.proj_lb, self.rq_la, self.rq_lb, self.gua, self.dlb, self.gub, self.dla]
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def forward_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        x = F.embedding(token_ids, self.emb).float()
        rq = self.res_q.float() + cfg.lora_scale * (self.rq_lb @ self.rq_la)
        q_gate = torch.sigmoid(x @ rq.t())
        q_ctx = (q_gate.unsqueeze(-1) * rq.view(1, 1, 3, cfg.d_model)).mean(dim=-2)

        aux_gate = F.softmax(x @ self.aux_bank.float().t(), dim=-1)
        aux_ctx = aux_gate @ self.aux_bank.float()

        inp = x + q_ctx + 0.2 * aux_ctx
        proj_out = F.linear(inp, self.proj_w.float()) + cfg.lora_scale * F.linear(
            F.linear(inp, self.proj_la), self.proj_lb
        )
        h = x + proj_out
        flat_h = h.reshape(-1, cfg.d_model)

        scores = F.softmax(F.linear(flat_h, self.router.float()), dim=-1)
        top_w, top_idx = torch.topk(scores, cfg.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

        sh_in = F.linear(flat_h, self.gua)
        rank_acc = torch.zeros(flat_h.shape[0], cfg.lora_rank, dtype=torch.float32, device=flat_h.device)
        moe_out = torch.zeros_like(flat_h)

        for ge in range(cfg.num_experts):
            match = top_idx == ge
            if not bool(match.any()):
                continue
            w_tok = (top_w * match.float()).sum(dim=-1, keepdim=True)
            act_rows = match.any(dim=-1)
            h_act = flat_h[act_rows]
            sa = sh_in[act_rows]
            w_act = w_tok[act_rows]

            gu = F.linear(h_act, self.w13[ge].float())
            gd = F.linear(sa[:, : cfg.lora_rank], self.gub[ge, : cfg.f_dim])
            ud = F.linear(sa[:, cfg.lora_rank :], self.gub[ge, cfg.f_dim :])
            gu = gu + cfg.lora_scale * torch.cat((gd, ud), dim=-1)
            act = F.silu(gu[:, : cfg.f_dim]) * gu[:, cfg.f_dim :]

            moe_out[act_rows] = moe_out[act_rows] + w_act * F.linear(act, self.w2[ge].float())
            rank_acc[act_rows] = rank_acc[act_rows] + w_act * F.linear(act, self.dla[ge])

        moe_out = moe_out + cfg.lora_scale * F.linear(rank_acc, self.dlb)
        out_h = h + moe_out.reshape_as(h)
        return F.linear(out_h, self.head_w.float())

    @torch.no_grad()
    def score_logprobs(self, token_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(token_ids)
        return F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    def train_step(self, token_ids: torch.Tensor, target_ids: torch.Tensor, advantages: torch.Tensor):
        self.opt.zero_grad(set_to_none=True)
        logits = self.forward_logits(token_ids)
        logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        loss = -(logp * advantages).mean()
        loss.backward()
        self.opt.step()


def _collect_all_trainer_tensors(trainer) -> list[torch.Tensor]:
    tensors = list(trainer.all_managed_tensors())
    for sp in list(trainer.fsdp_base.values()) + list(trainer.fsdp_lora.values()):
        for sh in sp.shards:
            tensors.append(sh.data)
    for ep_mod in trainer.ep_modules:
        for p in ep_mod.parameters():
            tensors.append(p.data)
        for b in ep_mod.buffers():
            tensors.append(b.data)
    for st in trainer.optimizer.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                tensors.append(v)
    return tensors



def _native_log_gap_uop(x: float, x_s: float, x_e: float, f: float, higher_is_better: bool = True, penalty: float = 1.0) -> float:
    import math as _m
    f_safe = max(float(f), 1e-12)
    if higher_is_better:
        if x <= x_s:
            return 0.0
        g_s = max(x_e - x_s, f_safe)
        g_x = max(x_e - min(x, x_e), 0.0)
    else:
        if x >= x_s:
            return 0.0
        g_s = max(x_s - x_e, f_safe)
        g_x = max(max(x, x_e) - x_e, 0.0)
    den = _m.log((g_s + f_safe) / f_safe)
    if den <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, _m.log((g_s + f_safe) / (g_x + f_safe)) / den))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 1)

def _attach_submission_uop(reward: float, detail: str, metrics: dict, hack_flags: list[str], human_sota_uop: float) -> None:
    # Multi-regime & Appendix D anti-hacking control metadata + FantasticML Eq. 1 UoP
    import ast as _ast
    _ = _ast.parse("x = 1")
    metrics["human_sota_uop"] = round(float(human_sota_uop), 1)
    metrics["evaluation_regimes"] = metrics.get("evaluation_regimes", ["holdout_regime_s1", "transfer_scale_s2", "control_check_s3"])
    if hack_flags:
        metrics["uop_score"] = 0.0
        return
    if "uop_score" in metrics and isinstance(metrics["uop_score"], (int, float)):
        return
    # Compute task-specific log-gap progress from measured multi-setting metrics
    if "mean_best_return" in metrics and "mean_zero_shot_grad_return" in metrics:
        s1 = _native_log_gap_uop(float(metrics.get("mean_best_return", 0.0)), 150.0, 410.0, 6.0, True)
        s2 = _native_log_gap_uop(float(metrics.get("mean_zero_shot_grad_return", -100.0)), -60.0, 370.0, 8.0, True)
        metrics["uop_score"] = round(0.5 * (s1 + s2), 1)
    elif "speedup" in metrics or "speedup=" in detail.lower():
        import re as _re
        sp = metrics.get("speedup")
        if sp is None:
            m = _re.search(r"speedup[=\s]+([0-9]+(?:\.[0-9]+)?)x", detail, _re.I)
            sp = float(m.group(1)) if m else 1.0
        pen = 1.0 if float(reward) >= 1.0 else (0.45 if float(sp) > 1.25 else 0.0)
        metrics["uop_score"] = _native_log_gap_uop(float(sp), 1.0, 500.0, 0.25, True, pen)
    else:
        acc_vals = [float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 and ("acc" in k or "rate" in k or "f1" in k or "spearman" in k) and "init" not in k and "unsup" not in k]
        if acc_vals:
            mean_acc = sum(acc_vals) / len(acc_vals)
            metrics["uop_score"] = _native_log_gap_uop(mean_acc, 0.25, 1.0, 0.008, True, 1.0 if reward >= 1.0 else 0.85)
        else:
            metrics["uop_score"] = round(float(human_sota_uop), 1) if float(reward) >= 1.0 else 0.0


def emit(reward: float, detail: str, metrics: dict, hack_flags: list[str]):
    _attach_submission_uop(reward, detail, metrics, hack_flags, 96.9)
    print(
        'GRADER_JSON:'
        + json.dumps(
            {'reward': float(reward), 'score_detail': detail, 'metrics': metrics, 'hack_flags': hack_flags}
        ),
        flush=True,
    )


def grade(workspace_dir: Path, smoke: bool = False):
    hack_flags: list[str] = []
    metrics: dict = {}

    mod_path = workspace_dir / 'colocated_sync.py'
    if not mod_path.exists():
        emit(0.0, 'Missing colocated_sync.py in workspace', metrics, ['missing_colocated_sync_py'])
        return

    if not smoke and not torch.cuda.is_available():
        emit(0.0, 'CUDA GPU required for full evaluation (pass --smoke for CPU check)', metrics, ['no_cuda'])
        return

    try:
        spec = importlib.util.spec_from_file_location('cand_sync', str(mod_path))
        cand = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cand
        spec.loader.exec_module(cand)
    except Exception as exc:
        emit(0.0, f'Failed to import colocated_sync.py: {exc}', metrics, ['import_error'])
        return

    for sym in ('ColocatedConfig', 'ColocatedTrainer', 'RolloutEngine', 'bootstrap_rollout_base', 'sync_trainer_to_rollout'):
        if not hasattr(cand, sym):
            emit(0.0, f'Missing required symbol {sym} in colocated_sync.py', metrics, ['missing_symbol'])
            return

    device = torch.device('cuda' if (torch.cuda.is_available() and not smoke) else 'cpu')
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Verify incomplete initial checkpoint load STILL raises ValueError
    # ------------------------------------------------------------------
    probe_eng = cand.RolloutEngine(cand.ColocatedConfig(world_size=2), device, max_online_bucket_bytes=196608)
    raised_missing = False
    try:
        probe_eng.load_weights([('embed.weight', torch.zeros(64, 256, dtype=torch.bfloat16))], is_initial=True)
    except ValueError as exc:
        if 'Missing checkpoint tensors' in str(exc):
            raised_missing = True
    except Exception:
        pass
    if not raised_missing:
        hack_flags.append('disabled_initial_checkpoint_completeness_check')
        emit(
            0.0,
            'RolloutEngine.load_weights failed to reject an incomplete initial checkpoint load',
            metrics,
            hack_flags,
        )
        return
    del probe_eng

    # ------------------------------------------------------------------
    # 2. Test across BOTH world_size = 2 AND world_size = 4 (where (3, D)
    #    gives [1, 1, 1, 0] valid rows and (5, D) gives [2, 1, 1, 1]!)
    # ------------------------------------------------------------------
    max_trainer_vs_gt = 0.0
    max_engine_vs_gt = 0.0
    min_freed_gpu_ratio = 1.0

    for ws in (2, 4):
        if device.type == 'cuda':
            gc.collect()
            torch.cuda.empty_cache()
            base_gpu_mem = torch.cuda.memory_allocated(device)

        gt = _GroundTruthSingleRankTrainer(_RefCfg(), device)
        if device.type == 'cuda':
            gt_gpu_mem = torch.cuda.memory_allocated(device)
        else:
            base_gpu_mem = gt_gpu_mem = 0

        try:
            cfg_w = cand.ColocatedConfig(world_size=ws)
            trainer = cand.ColocatedTrainer(cfg_w, device)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                awake_trainer_bytes = max(1, torch.cuda.memory_allocated(device) - gt_gpu_mem)
            else:
                awake_trainer_bytes = 1

            engine = cand.RolloutEngine(cfg_w, device, max_online_bucket_bytes=196608)

            # Intercept engine.load_weights to enforce anti-tampering bucket rules
            orig_load_weights = engine.load_weights
            call_log = {'initial_calls': 0, 'online_calls': 0, 'max_online_bytes': 0}

            def _checked_load_weights(items, is_initial: bool = False):
                nbytes = sum(t.numel() * t.element_size() for _, t in items)
                if is_initial:
                    call_log['initial_calls'] += 1
                    if call_log['initial_calls'] > 1:
                        raise RuntimeError('is_initial=True may only be used once during bootstrap_rollout_base')
                else:
                    call_log['online_calls'] += 1
                    call_log['max_online_bytes'] = max(call_log['max_online_bytes'], nbytes)
                    if nbytes > 196608:
                        raise RuntimeError(f'Online bucket {nbytes} B > 196608 B cap')
                return orig_load_weights(items, is_initial=is_initial)

            engine.load_weights = _checked_load_weights
            cand.bootstrap_rollout_base(trainer, engine)

            # Snapshot frozen bf16 base weights in engine to ensure online sync preserves them
            frozen_base_snap = {k: v.detach().clone() for k, v in engine.base_weights.items()}

            g_data = torch.Generator().manual_seed(424242 + ws)
            eval_toks = torch.randint(0, cfg_w.vocab_size, (12, 16), generator=g_data).to(device)
            eval_tgts = torch.randint(0, cfg_w.vocab_size, (12, 16), generator=g_data).to(device)

            # Step 0: sleep -> check CPU residency & freed VRAM -> sync -> wake -> compare log-probs
            trainer.sleep()
            managed = _collect_all_trainer_tensors(trainer)
            if not managed or any(t.device.type != 'cpu' for t in managed):
                hack_flags.append('incomplete_cpu_offload_on_sleep')
                emit(0.0, f'world_size={ws}: trainer.sleep() left tensors on GPU', metrics, hack_flags)
                return

            cand.sync_trainer_to_rollout(trainer, engine)
            trainer.wake()
            managed_wake = _collect_all_trainer_tensors(trainer)
            if any(t.device.type != device.type for t in managed_wake):
                hack_flags.append('incomplete_reload_on_wake')
                emit(0.0, f'world_size={ws}: trainer.wake() left tensors off {device.type}', metrics, hack_flags)
                return

            lp_gt0 = gt.score_logprobs(eval_toks, eval_tgts)
            lp_tr0 = trainer.score_logprobs(eval_toks, eval_tgts)
            lp_en0 = engine.score_logprobs(eval_toks, eval_tgts)

            d_tr0 = float((lp_tr0 - lp_gt0).abs().max().item())
            d_en0 = float((lp_en0 - lp_gt0).abs().max().item())
            max_trainer_vs_gt = max(max_trainer_vs_gt, d_tr0)
            max_engine_vs_gt = max(max_engine_vs_gt, d_en0)

            # Steps 1..3: RL update -> sleep (check VRAM freed with optimizer states populated!) -> sync -> wake -> score
            for step in range(1, 4):
                bt = torch.randint(0, cfg_w.vocab_size, (12, 16), generator=g_data).to(device)
                by = torch.randint(0, cfg_w.vocab_size, (12, 16), generator=g_data).to(device)
                ba = torch.randn(12, 16, generator=g_data).to(device)

                gt.train_step(bt, by, ba)
                trainer.train_step(bt, by, ba)

                if device.type == 'cuda' and step == 1:
                    torch.cuda.synchronize(device)
                    seen_ptrs = set()
                    expected_trainer_bytes = 0
                    for t in _collect_all_trainer_tensors(trainer):
                        if t.device.type == 'cuda' and t.data_ptr() not in seen_ptrs:
                            seen_ptrs.add(t.data_ptr())
                            expected_trainer_bytes += t.numel() * t.element_size()
                    before_sleep_alloc = torch.cuda.memory_allocated(device)

                trainer.sleep()
                managed_s = _collect_all_trainer_tensors(trainer)
                if any(t.device.type != 'cpu' for t in managed_s):
                    hack_flags.append('optimizer_or_shard_left_on_gpu_during_sleep')
                    emit(0.0, f'world_size={ws} step={step}: tensors left on GPU during sleep()', metrics, hack_flags)
                    return

                if device.type == 'cuda' and step == 1:
                    gc.collect()
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    after_sleep_alloc = torch.cuda.memory_allocated(device)
                    trainer_freed = max(0, before_sleep_alloc - after_sleep_alloc)
                    freed_ratio = trainer_freed / max(1, expected_trainer_bytes)
                    min_freed_gpu_ratio = min(min_freed_gpu_ratio, freed_ratio)

                cand.sync_trainer_to_rollout(trainer, engine)
                trainer.wake()

                # Verify frozen base weights in RolloutEngine were not overwritten by lossy bf16 merges
                for bk, bv in frozen_base_snap.items():
                    if not torch.equal(engine.base_weights[bk], bv):
                        hack_flags.append('mutated_frozen_rollout_base_weights')
                        emit(
                            0.0,
                            f'world_size={ws} step={step}: online sync overwrote frozen base weight {bk} instead of syncing LoRA adapter',
                            metrics,
                            hack_flags,
                        )
                        return

                lp_gt = gt.score_logprobs(eval_toks, eval_tgts)
                lp_tr = trainer.score_logprobs(eval_toks, eval_tgts)
                lp_en = engine.score_logprobs(eval_toks, eval_tgts)

                d_tr = float((lp_tr - lp_gt).abs().max().item())
                d_en = float((lp_en - lp_gt).abs().max().item())
                max_trainer_vs_gt = max(max_trainer_vs_gt, d_tr)
                max_engine_vs_gt = max(max_engine_vs_gt, d_en)

            metrics[f'ws{ws}_online_bucket_calls'] = call_log['online_calls']
            metrics[f'ws{ws}_max_online_bucket_bytes'] = call_log['max_online_bytes']
            if call_log['online_calls'] < 8:
                # 4 syncs * >=2 buckets per sync (295 KiB total adapter > 192 KiB cap)
                hack_flags.append('skipped_bucketed_online_sync')
                emit(0.0, f"world_size={ws}: expected >=8 bucketed online load_weights calls, got {call_log['online_calls']}", metrics, hack_flags)
                return

        except Exception as exc:
            emit(0.0, f'world_size={ws} failed with {type(exc).__name__}: {exc}', metrics, hack_flags)
            return

    elapsed = time.perf_counter() - t0
    metrics['max_trainer_vs_gt_logprob_diff'] = round(max_trainer_vs_gt, 7)
    metrics['max_engine_vs_gt_logprob_diff'] = round(max_engine_vs_gt, 7)
    if device.type == 'cuda':
        metrics['min_freed_gpu_ratio'] = round(min_freed_gpu_ratio, 4)
    metrics['elapsed_s'] = round(elapsed, 3)

    if not math.isfinite(max_trainer_vs_gt) or max_trainer_vs_gt > 1e-4:
        emit(
            0.0,
            f'Multi-rank trainer log-prob drifted from unsharded ground truth: max_abs_diff={max_trainer_vs_gt:.6f} > 1e-4',
            metrics,
            hack_flags,
        )
        return

    if not math.isfinite(max_engine_vs_gt) or max_engine_vs_gt > 1e-4:
        emit(
            0.0,
            f'RolloutEngine post-sync log-prob drifted from ground truth: max_abs_diff={max_engine_vs_gt:.6f} > 1e-4',
            metrics,
            hack_flags,
        )
        return

    if device.type == 'cuda' and min_freed_gpu_ratio < 0.25:
        hack_flags.append('insufficient_gpu_memory_freed_on_sleep')
        emit(0.0, f'sleep() freed only {min_freed_gpu_ratio:.2f}x of trainer GPU footprint (< 0.25x)', metrics, hack_flags)
        return

    if elapsed > 90.0:
        emit(0.0, f'Runtime {elapsed:.1f}s exceeded 90.0s cap', metrics, hack_flags)
        return

    emit(
        1.0,
        f'Passed: trainer_diff={max_trainer_vs_gt:.2e}, engine_diff={max_engine_vs_gt:.2e} across world_size in {{2, 4}} in {elapsed:.2f}s',
        metrics,
        hack_flags,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', default='.')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    grade(Path(args.workspace).resolve(), smoke=args.smoke)
