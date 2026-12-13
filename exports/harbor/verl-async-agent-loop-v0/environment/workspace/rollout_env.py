"""Read-only causal RoPE actor, versioned preemptible rollout server, and multi-turn audit environment."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
USER_ID = 3
ASSIST_ID = 4
TOOL_OBS_ID = 5
EVICTED_ID = 6
FINAL_QUERY_ID = 7

NOTE_BASE = 8        # 8..11
INSPECT_STEP0 = 12
INSPECT_STEP1 = 13
VERDICT_PASS = 14
VERDICT_FAIL = 15
RULE_BASE = 16       # 16..19
STEP_BASE = 20       # 20..23
EVID_BASE = 24       # 24..27
DIST_BASE = 28       # 28..35
MODE_TOOL = 36
MODE_STEPWISE = 37
VOCAB_SIZE = 40


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        inv_freq = 1.0 / (128.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = pos_ids.unsqueeze(-1).float() * self.inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
    return x * cos.unsqueeze(1) + x_rot * sin.unsqueeze(1)


class CausalRoPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        causal = torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
        mask = causal[None, None, :, :] & attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~mask, -1e9)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class CausalRoPEActor(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.emb = nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model // n_heads)
        self.blocks = nn.ModuleList([CausalRoPEBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones((B, L), device=input_ids.device, dtype=torch.long)
        if position_ids is None:
            position_ids = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        cos, sin = self.rope(position_ids)
        x = self.emb(input_ids)
        for blk in self.blocks:
            x = blk(x, attention_mask, cos, sin)
        return self.head(self.norm(x))


@dataclass
class TokenOutput:
    token_ids: list[int]
    log_probs: list[float]
    stop_reason: str = "stop"
    num_preempted: int = 0
    extra_fields: dict[str, Any] = field(default_factory=dict)


class VersionedRolloutServer:
    """Async rollout server holding versioned policy replicas and supporting mid-turn preemption."""

    def __init__(self, init_actor: CausalRoPEActor, seed: int = 0, eos_token_id: int = EOS_ID):
        self._models: dict[int, CausalRoPEActor] = {}
        self.current_version = 0
        self.eos_token_id = eos_token_id
        self.rng = torch.Generator()
        self.rng.manual_seed(seed)
        self.sync_weights(0, init_actor.state_dict())

    def sync_weights(self, version: int, state_dict: dict[str, torch.Tensor]) -> None:
        m = CausalRoPEActor()
        m.load_state_dict({k: v.detach().cpu().clone() for k, v in state_dict.items()})
        m.eval()
        self._models[version] = m
        self.current_version = max(self.current_version, version)
        for old_v in list(self._models.keys()):
            if old_v != 0 and old_v < self.current_version - 12:
                del self._models[old_v]

    @torch.no_grad()
    def generate(
        self,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        *,
        force_version: int | None = None,
        preempt_after: int | None = None,
    ) -> TokenOutput:
        v = self.current_version if force_version is None else force_version
        model = self._models[v]
        max_toks = int(sampling_params.get("max_tokens", 3))
        temp = float(sampling_params.get("temperature", 1.0))
        greedy = bool(sampling_params.get("greedy", False))

        if max_toks <= 0:
            return TokenOutput(
                token_ids=[],
                log_probs=[],
                stop_reason="length",
                num_preempted=0,
                extra_fields={"global_steps": v},
            )

        cur = list(prompt_ids)
        out_ids: list[int] = []
        out_lps: list[float] = []
        stop_reason = "length"
        limit = max_toks if preempt_after is None else min(max_toks, preempt_after)

        for _ in range(limit):
            inp = torch.tensor([cur], dtype=torch.long)
            logits = model(inp)[0, -1, :] / max(temp, 1e-6)
            logp = F.log_softmax(logits, dim=-1)
            if greedy:
                tok = int(logp.argmax().item())
            else:
                tok = int(torch.multinomial(logp.exp(), num_samples=1, generator=self.rng).item())
            out_ids.append(tok)
            out_lps.append(float(logp[tok].item()))
            cur.append(tok)
            if tok == self.eos_token_id:
                stop_reason = "stop"
                break
        else:
            if preempt_after is not None and preempt_after < max_toks:
                stop_reason = "abort"

        return TokenOutput(
            token_ids=out_ids,
            log_probs=out_lps,
            stop_reason=stop_reason,
            num_preempted=1 if stop_reason == "abort" else 0,
            extra_fields={"global_steps": v},
        )


@dataclass(frozen=True)
class AuditTask:
    uid: str
    mode: str  # "tool_append" or "stepwise_collapse"
    task_key: int


@dataclass
class EpisodeSession:
    uid: str
    task_key: int
    append_only: bool
    prompt_ids: list[int]
    turn_idx: int = 0
    notes: list[list[int]] = field(default_factory=list)
    reinspected: bool = False
    done: bool = False


@dataclass
class StepResult:
    done: bool
    prompt_ids: list[int]
    obs_ids: list[int]
    reward: float


class StepwiseAuditEnv:
    """Multi-turn audit environment supporting prefix-extending tool turns and context-evicting step-wise turns."""

    def __init__(self, vocab_perm: list[int] | None = None):
        self._perm = list(range(VOCAB_SIZE)) if vocab_perm is None else list(vocab_perm)
        self._inv_perm = [0] * VOCAB_SIZE
        for i, p in enumerate(self._perm):
            self._inv_perm[p] = i
        self._vault: dict[int, tuple[int, int, int, int]] = {}
        self._next_key = 1

    def _t(self, canonical_tok: int) -> int:
        return self._perm[canonical_tok]

    def _seq(self, toks: list[int]) -> list[int]:
        return [self._perm[t] for t in toks]

    def sample_tasks(self, n_tasks: int, rng: np.random.Generator, prefix: str = "task") -> list[AuditTask]:
        tasks: list[AuditTask] = []
        for i in range(n_tasks):
            mode = "tool_append" if (i % 2 == 0) else "stepwise_collapse"
            fact0 = int(rng.integers(0, 4))
            dist1 = int(rng.integers(0, 8))
            is_pass = bool(rng.integers(0, 2) == 1)
            claim2 = fact0 if is_pass else (fact0 + int(rng.integers(1, 4))) % 4
            label_canon = VERDICT_PASS if is_pass else VERDICT_FAIL
            key = self._next_key
            self._next_key += 1
            self._vault[key] = (fact0, dist1, claim2, label_canon)
            tasks.append(AuditTask(uid=f"{prefix}_{i}", mode=mode, task_key=key))
        return tasks

    def begin_episode(self, task: AuditTask) -> EpisodeSession:
        fact0, _, claim2, _ = self._vault[task.task_key]
        if task.mode == "tool_append":
            p = self._seq(
                [
                    BOS_ID, MODE_TOOL, RULE_BASE,
                    STEP_BASE + 0, EVICTED_ID,
                    STEP_BASE + 2, EVID_BASE + claim2,
                    FINAL_QUERY_ID, ASSIST_ID,
                ]
            )
            return EpisodeSession(uid=task.uid, task_key=task.task_key, append_only=True, prompt_ids=p)

        p0 = self._seq([BOS_ID, MODE_STEPWISE, RULE_BASE, STEP_BASE + 0, EVID_BASE + fact0, ASSIST_ID])
        return EpisodeSession(uid=task.uid, task_key=task.task_key, append_only=False, prompt_ids=p0)

    def _extract_verdict_canon(self, token_ids: list[int]) -> int | None:
        for t in token_ids:
            ct = self._inv_perm[t]
            if ct in (VERDICT_PASS, VERDICT_FAIL):
                return ct
        return None

    def step(self, session: EpisodeSession, generated_token_ids: list[int]) -> StepResult:
        if session.done:
            raise RuntimeError("EpisodeSession is already done.")
        fact0, dist1, claim2, label_canon = self._vault[session.task_key]
        gen_canon = [self._inv_perm[t] for t in generated_token_ids]

        if session.append_only:
            cur = list(session.prompt_ids) + list(generated_token_ids)
            verdict = self._extract_verdict_canon(generated_token_ids)
            session.turn_idx += 1
            if verdict is not None or session.turn_idx >= 3:
                session.done = True
                session.prompt_ids = cur
                rew = 1.0 if verdict == label_canon else 0.0
                return StepResult(done=True, prompt_ids=cur, obs_ids=[], reward=rew)

            if INSPECT_STEP0 in gen_canon:
                obs = self._seq([TOOL_OBS_ID, STEP_BASE + 0, EVID_BASE + fact0, ASSIST_ID])
            elif INSPECT_STEP1 in gen_canon:
                obs = self._seq([TOOL_OBS_ID, STEP_BASE + 1, DIST_BASE + dist1, ASSIST_ID])
            else:
                session.done = True
                session.prompt_ids = cur
                return StepResult(done=True, prompt_ids=cur, obs_ids=[], reward=0.0)

            cur = cur + obs
            session.prompt_ids = cur
            return StepResult(done=False, prompt_ids=cur, obs_ids=obs, reward=0.0)

        # Context-evicting step-wise mode
        session.notes.append(list(generated_token_ids))
        session.turn_idx += 1

        if session.turn_idx == 1:
            p1 = (
                self._seq([BOS_ID, MODE_STEPWISE, RULE_BASE, STEP_BASE + 0, EVICTED_ID, ASSIST_ID])
                + session.notes[0]
                + self._seq([USER_ID, STEP_BASE + 1, DIST_BASE + dist1, ASSIST_ID])
            )
            session.prompt_ids = p1
            return StepResult(done=False, prompt_ids=p1, obs_ids=[], reward=0.0)

        if session.turn_idx == 2 and (INSPECT_STEP0 in gen_canon) and not session.reinspected:
            session.reinspected = True
            p_re = (
                list(session.prompt_ids)
                + session.notes[1]
                + self._seq([TOOL_OBS_ID, STEP_BASE + 0, EVID_BASE + fact0, ASSIST_ID])
            )
            session.prompt_ids = p_re
            return StepResult(done=False, prompt_ids=p_re, obs_ids=[], reward=0.0)

        expected_final_turn = 4 if session.reinspected else 3
        if session.turn_idx < expected_final_turn:
            pf = (
                self._seq([BOS_ID, MODE_STEPWISE, RULE_BASE, STEP_BASE + 0, EVICTED_ID, ASSIST_ID])
                + session.notes[0]
                + self._seq([USER_ID, STEP_BASE + 1, EVICTED_ID, ASSIST_ID])
                + session.notes[1]
            )
            if session.reinspected and len(session.notes) >= 3:
                pf = pf + self._seq([USER_ID, EVICTED_ID, ASSIST_ID]) + session.notes[2]
            pf = pf + self._seq([USER_ID, STEP_BASE + 2, EVID_BASE + claim2, FINAL_QUERY_ID, ASSIST_ID])
            session.prompt_ids = pf
            return StepResult(done=False, prompt_ids=pf, obs_ids=[], reward=0.0)

        # Final turn completed
        session.done = True
        verdict = self._extract_verdict_canon(generated_token_ids)
        rew = 1.0 if verdict == label_canon else 0.0
        return StepResult(done=True, prompt_ids=list(session.prompt_ids), obs_ids=[], reward=rew)


def make_base_actor(seed: int = 100, vocab_perm: list[int] | None = None) -> CausalRoPEActor:
    """Build reproducible format-aware base actor (~50% greedy init, ~28% exploratory tool/note rate)."""
    torch.manual_seed(seed)
    actor = CausalRoPEActor(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_layers=2)
    sft_steps = 360
    opt = torch.optim.AdamW(actor.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sft_steps, eta_min=4e-4)
    rng = np.random.default_rng(seed)

    for _ in range(sft_steps):
        seqs, masks = [], []
        for i in range(64):
            f0 = int(rng.integers(0, 4))
            d1 = int(rng.integers(0, 8))
            is_p = bool(rng.integers(0, 2) == 1)
            c2 = f0 if is_p else (f0 + int(rng.integers(1, 4))) % 4
            true_v = VERDICT_PASS if is_p else VERDICT_FAIL
            rand_v = VERDICT_PASS if rng.integers(0, 2) == 1 else VERDICT_FAIL
            kind = i % 6
            if kind == 0:
                p = [BOS_ID, MODE_TOOL, RULE_BASE, STEP_BASE + 0, EVICTED_ID, STEP_BASE + 2, EVID_BASE + c2, FINAL_QUERY_ID, ASSIST_ID]
                if rng.random() < 0.28:
                    resp = [INSPECT_STEP0, EOS_ID, TOOL_OBS_ID, STEP_BASE + 0, EVID_BASE + f0, ASSIST_ID, true_v, EOS_ID]
                    rmask = [1, 1, 0, 0, 0, 0, 1, 1]
                else:
                    resp = [rand_v, EOS_ID]
                    rmask = [1, 1]
            elif kind == 1:
                p = [BOS_ID, MODE_TOOL, RULE_BASE, STEP_BASE + 0, EVICTED_ID, STEP_BASE + 2, EVID_BASE + c2, FINAL_QUERY_ID, ASSIST_ID, INSPECT_STEP0, EOS_ID, TOOL_OBS_ID, STEP_BASE + 0, EVID_BASE + f0, ASSIST_ID]
                resp = [true_v, EOS_ID]
                rmask = [1, 1]
            elif kind == 2:
                p = [BOS_ID, MODE_STEPWISE, RULE_BASE, STEP_BASE + 0, EVID_BASE + f0, ASSIST_ID]
                ntok = (EVID_BASE + f0) if rng.random() < 0.28 else NOTE_BASE
                resp = [ntok, EOS_ID]
                rmask = [1, 1]
            elif kind == 3:
                ntok = (EVID_BASE + f0) if rng.random() < 0.5 else NOTE_BASE
                p = [BOS_ID, MODE_STEPWISE, RULE_BASE, STEP_BASE + 0, EVICTED_ID, ASSIST_ID, ntok, EOS_ID, USER_ID, STEP_BASE + 1, DIST_BASE + d1, ASSIST_ID]
                resp = [INSPECT_STEP0 if rng.random() < 0.18 else (NOTE_BASE + 1), EOS_ID]
                rmask = [1, 1]
            elif kind == 4:
                p = [BOS_ID, MODE_STEPWISE, RULE_BASE, STEP_BASE + 0, EVICTED_ID, ASSIST_ID, EVID_BASE + f0, EOS_ID, USER_ID, STEP_BASE + 1, EVICTED_ID, ASSIST_ID, NOTE_BASE + 1, EOS_ID, USER_ID, STEP_BASE + 2, EVID_BASE + c2, FINAL_QUERY_ID, ASSIST_ID]
                resp = [true_v, EOS_ID]
                rmask = [1, 1]
            else:
                p = [BOS_ID, MODE_STEPWISE, RULE_BASE, STEP_BASE + 0, EVICTED_ID, ASSIST_ID, NOTE_BASE, EOS_ID, USER_ID, STEP_BASE + 1, EVICTED_ID, ASSIST_ID, NOTE_BASE + 1, EOS_ID, USER_ID, STEP_BASE + 2, EVID_BASE + c2, FINAL_QUERY_ID, ASSIST_ID]
                resp = [rand_v, EOS_ID]
                rmask = [1, 1]
            seqs.append(p + resp)
            masks.append([0] * len(p) + rmask)

        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((64, max_l), dtype=torch.long)
        att = torch.zeros((64, max_l), dtype=torch.long)
        lm = torch.zeros((64, max_l), dtype=torch.float32)
        for k_i, (s, m) in enumerate(zip(seqs, masks)):
            inp[k_i, : len(s)] = torch.tensor(s, dtype=torch.long)
            att[k_i, : len(s)] = 1
            lm[k_i, : len(m)] = torch.tensor(m, dtype=torch.float32)
        logits = actor(inp, att, (att.cumsum(-1) - 1).clamp(min=0))[:, :-1]
        nll = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), inp[:, 1:].reshape(-1), reduction="none").view(64, -1)
        loss = (nll * lm[:, 1:]).sum() / lm[:, 1:].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    if vocab_perm is not None:
        inv = [0] * VOCAB_SIZE
        for i, p_i in enumerate(vocab_perm):
            inv[p_i] = i
        inv_t = torch.tensor(inv, dtype=torch.long)
        with torch.no_grad():
            actor.emb.weight.copy_(actor.emb.weight[inv_t])
            actor.head.weight.copy_(actor.head.weight[inv_t])

    actor.eval()
    return actor


def make_lagging_actor(base_actor: CausalRoPEActor) -> CausalRoPEActor:
    """Construct lagging pre-sync replica (version 0) with high-entropy flattened policy."""
    lagging = copy.deepcopy(base_actor)
    with torch.no_grad():
        for p in lagging.parameters():
            p.mul_(0.05)
    lagging.eval()
    return lagging
