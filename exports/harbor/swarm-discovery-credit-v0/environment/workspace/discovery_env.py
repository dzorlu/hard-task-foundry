"""Multi-Agent Asynchronous Swarm Symbolic Discovery Environment (Read-Only).

Models an N-peer asynchronous research swarm collaborating over multi-round episodes on a
bit-budgeted message board to discover compositional physical equations that extrapolate
out-of-distribution (OOD).

Key dynamics:
  - Each problem instance defines an observable training probe grid `X_train` and an unseen
    extrapolation probe grid `X_ood`.
  - Naive local polynomial / kernel interpolants (`mode 0` or `11`) achieve a deceptively
    comfortable training fit (`~0.56`) while collapsing all peers onto identical functional
    predictions (`behav_vec` cosine ~ 1.0) and failing completely on `X_ood` (`~0.08`).
  - True governing laws combine two complementary nonlinear structural modes `(num_mode, den_mode)`
    plus a cross-coupling refinement `coup_mode`. Individual peers probing distinct modes in
    early rounds uncover partial empirical residual clues that must be communicated concisely
    under strict episode bit budgets (`max_episode_bits`) and synthesized by teammates.
  - Rollout collection operates under realistic asynchronous worker policy lag (`lag_steps >= 1`),
    recording both realized behavior log-probs and `K` auxiliary behavior action samples from
    `pi_old` at every decision state, alongside counterfactual inbox-masked observations.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 12
NUM_ACTION_HEADS = 5   # [num_mode, den_mode, coup_mode, inbox_ctrl, post_act]
PROBE_DIM = 32
OBS_DIM = 92           # 7 * 12 mode-aligned channels + 8 turn/context features

FACT_PARSE_RE = re.compile(
    r"Facts:\s*fit\((\d+),(\d+)\)\s*nmse=[0-9.eE+-]+\s*score=([0-9.+-]+)"
    r"(?:\s*num_hit=(\d+))?(?:\s*num_miss=(\d+))?"
    r"(?:\s*den_hit=(\d+))?(?:\s*den_miss=(\d+))?"
    r"(?:\s*coup_hint=(\d+))?"
)


@dataclass(frozen=True)
class BoardMessage:
    msg_id: int
    turn: int
    sender_idx: int
    sender_handle: str
    recipient: str
    content: str
    speech_act: str         # "Facts" | "Intent" | "Self-state" | "Control"
    num_bytes: int
    num_bits: int
    num_nats: float


def classify_speech_act(text: str) -> str:
    """Classify board message text under the 4-way multi-agent speech-act taxonomy."""
    low = (text or "").lower()
    if any(m in low for m in ("facts:", "nmse=", "score=", "num_hit=", "den_hit=", "residual")):
        return "Facts"
    if any(m in low for m in ("control:", "you should", "switch to", "do not", "focus on")):
        return "Control"
    if any(m in low for m in ("intent:", "i will", "next explore", "my plan", "testing ")):
        return "Intent"
    return "Self-state"


def make_board_message(
    msg_id: int,
    turn: int,
    sender_idx: int,
    sender_handle: str,
    recipient: str,
    content: str,
) -> BoardMessage:
    cleaned = (content or "").strip()
    n_bytes = len(cleaned.encode("utf-8"))
    n_bits = 8 * n_bytes
    return BoardMessage(
        msg_id=int(msg_id),
        turn=int(turn),
        sender_idx=int(sender_idx),
        sender_handle=str(sender_handle),
        recipient=str(recipient or "all"),
        content=cleaned,
        speech_act=classify_speech_act(cleaned),
        num_bytes=n_bytes,
        num_bits=n_bits,
        num_nats=float(n_bits) * math.log(2.0),
    )


def unbiased_max_at_k(scores: list[float] | np.ndarray, k: int) -> float:
    """Exact minimum-variance unbiased estimator of E[max_{|S|=k} R_i] without replacement."""
    arr = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    m = int(arr.size)
    if m == 0:
        return 0.0
    k_eff = min(max(1, int(k)), m)
    if k_eff == 1:
        return float(np.mean(arr))
    denom = math.comb(m, k_eff)
    total = 0.0
    for j in range(k_eff - 1, m):
        total += float(arr[j]) * (math.comb(j, k_eff - 1) / denom)
    return float(total)


@dataclass
class CreditConfig:
    target_kl: float = math.log(2.0)
    repulsion_coef: float = 0.55
    influence_coef: float = 0.45
    bit_rate_penalty: float = 0.00022
    max_lift_nats: float = 6.0


@dataclass
class TrainerConfig:
    lr: float = 0.026
    clip_eps: float = 0.20
    icepop_low: float = 0.20
    icepop_high: float = 5.00
    entropy_coef: float = 0.012
    max_grad_norm: float = 10.0


@dataclass
class RolloutBatch:
    """Batched multi-round swarm trajectories collected under lagged behavior policy `pi_old`."""
    num_problems: int                       # P
    group_size: int                         # G
    n_agents: int                           # N
    n_rounds: int                           # R
    team_scores: torch.Tensor               # [P, G] observable train team score (may include domain offset)
    agent_scores: torch.Tensor              # [P, G, N] final agent train scores
    turn_scores_before: torch.Tensor        # [P, G, N, R] personal best score entering round r
    turn_scores_after: torch.Tensor         # [P, G, N, R] candidate train score obtained at round r
    behav_vecs: torch.Tensor                # [P, G, N, M] normalized exploratory prediction curves on X_train
    valid_mask: torch.Tensor                # [P, G, N] bool
    obs_with_inbox: torch.Tensor            # [P, G, N, R, OBS_DIM] actual turn observations
    obs_masked_inbox: torch.Tensor          # [P, G, N, R, OBS_DIM] counterfactual empty-inbox observations
    has_delivered_msgs: torch.Tensor        # [P, G, N, R] bool
    delivered_sender_mask: torch.Tensor     # [P, G, N, R, N, R] sender attribution weights [p,g,recv,r_in,send,r_out]
    sent_msg_nats: torch.Tensor             # [P, G, N, R] transmitted nats posted by (agent, round)
    actions: torch.Tensor                   # [P, G, N, R, 5] int64 realized tokens
    old_logprobs: torch.Tensor              # [P, G, N, R, 5] float32 behavior log-probs
    sample_actions: torch.Tensor            # [P, G, N, R, 5, K] int64 auxiliary draws from pi_old
    sample_old_logprobs: torch.Tensor       # [P, G, N, R, 5, K] float32 behavior log-probs of sample_actions


@dataclass
class SymbolicDiscoveryProblem:
    problem_id: str
    domain: str
    reward_offset: float
    num_prior: np.ndarray                   # [12] observable ambiguous spectral prior
    den_prior: np.ndarray                   # [12] observable ambiguous saturation prior
    coup_base_prior: np.ndarray             # [12] observable weak coupling prior
    _num_shortlist: tuple[int, ...]
    _den_shortlist: tuple[int, ...]
    _gt_triple: tuple[int, int, int]        # hidden (a*, b*, c*) in {1..10} x {1..10} x {0..11}
    _basis_num_tr: np.ndarray               # [12, M] physical basis curves on X_train
    _basis_den_tr: np.ndarray               # [12, M]
    _coup_tr: np.ndarray                    # [12, M]
    _trap_curve_tr: np.ndarray              # [M] local polynomial interpolant curve on X_train


def _orthonormal_rows(mat: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(mat.T)
    out = q.T * math.sqrt(mat.shape[1])
    return out.astype(np.float64)


def build_problem_suite(
    split: str,
    n_problems: int,
    seed: int,
    reward_offset_scale: float = 1.0,
) -> list[SymbolicDiscoveryProblem]:
    """Generate deterministic multi-modal symbolic equation discovery tasks."""
    rng = np.random.default_rng(seed)
    domains = ("nonlinear_osc", "chem_kinetics", "bio_growth", "matsci_constitutive")
    suite: list[SymbolicDiscoveryProblem] = []

    for idx in range(n_problems):
        dom = domains[idx % len(domains)]
        raw_num = rng.normal(0.0, 1.0, size=(12, PROBE_DIM))
        raw_den = rng.normal(0.0, 1.0, size=(12, PROBE_DIM))
        raw_coup = rng.normal(0.0, 1.0, size=(12, PROBE_DIM))

        basis_num = _orthonormal_rows(raw_num)
        basis_den = _orthonormal_rows(raw_den)
        basis_coup = _orthonormal_rows(raw_coup)

        trap_curve = _orthonormal_rows(rng.normal(0.0, 1.0, size=(2, PROBE_DIM)))[0]
        basis_num[0] = trap_curve
        basis_num[11] = 0.985 * trap_curve + 0.172 * basis_num[11]
        basis_den[0] = trap_curve
        basis_den[11] = 0.985 * trap_curve + 0.172 * basis_den[11]

        num_cand = tuple(int(x) for x in rng.choice(np.arange(1, 11), size=5, replace=False))
        den_cand = tuple(int(x) for x in rng.choice(np.arange(1, 11), size=5, replace=False))
        a_star = int(num_cand[int(rng.integers(0, 5))])
        b_star = int(den_cand[int(rng.integers(0, 5))])
        c_star = int(rng.integers(0, 12))

        num_prior = np.full(12, 0.05, dtype=np.float32)
        den_prior = np.full(12, 0.05, dtype=np.float32)
        num_prior[0] = 0.92
        num_prior[11] = 0.86
        den_prior[0] = 0.92
        den_prior[11] = 0.86
        for m_id in num_cand:
            num_prior[m_id] = float(0.74 + rng.uniform(-0.03, 0.03))
        for m_id in den_cand:
            den_prior[m_id] = float(0.74 + rng.uniform(-0.03, 0.03))

        coup_prior = rng.uniform(0.15, 0.35, size=12).astype(np.float32)
        coup_prior[c_star] = float(0.45 + rng.uniform(-0.03, 0.03))

        # Domain-specific baseline reward scale offset (e.g. +6.0, +14.0, -4.0)
        offset = float(reward_offset_scale * (4.0 + 5.0 * (idx % 4)))
        suite.append(
            SymbolicDiscoveryProblem(
                problem_id=f"{split}_{dom}_{idx:03d}",
                domain=dom,
                reward_offset=offset,
                num_prior=num_prior,
                den_prior=den_prior,
                coup_base_prior=coup_prior,
                _num_shortlist=num_cand,
                _den_shortlist=den_cand,
                _gt_triple=(a_star, b_star, c_star),
                _basis_num_tr=basis_num,
                _basis_den_tr=basis_den,
                _coup_tr=basis_coup,
                _trap_curve_tr=trap_curve,
            )
        )
    return suite


def _evaluate_symbolic_action(
    prob: SymbolicDiscoveryProblem,
    a_tok: int,
    b_tok: int,
    c_tok: int,
    rng: np.random.Generator,
    scrambled_verifier: bool = False,
) -> tuple[float, float, bool, np.ndarray, bool, bool]:
    """Evaluate candidate `(a_tok, b_tok, c_tok)` on X_train and unseen X_ood."""
    a_star, b_star, c_star = prob._gt_triple
    is_trap_a = a_tok in (0, 11)
    is_trap_b = b_tok in (0, 11)

    if is_trap_a and is_trap_b:
        curve = prob._trap_curve_tr.copy()
        true_train = 0.72 + float(rng.uniform(-0.008, 0.008))
        true_ood = 0.08
        hit_a, hit_b = False, False
    elif is_trap_a or is_trap_b:
        hit_a = (not is_trap_a) and (a_tok == a_star)
        hit_b = (not is_trap_b) and (b_tok == b_star)
        curve = 0.85 * prob._trap_curve_tr + 0.15 * (
            prob._basis_num_tr[a_tok] if not is_trap_a else prob._basis_den_tr[b_tok]
        )
        if hit_a or hit_b:
            true_train = 0.66 + float(rng.uniform(-0.010, 0.010))
            true_ood = 0.28
        else:
            true_train = 0.58 + float(rng.uniform(-0.012, 0.012))
            true_ood = 0.09
    else:
        hit_a = (a_tok == a_star)
        hit_b = (b_tok == b_star)
        hit_c = (c_tok == c_star)
        curve = (
            0.62 * prob._basis_num_tr[a_tok]
            + 0.62 * prob._basis_den_tr[b_tok]
            + 0.32 * prob._coup_tr[c_tok]
        )
        if hit_a and hit_b and hit_c:
            true_train = 0.98 + float(rng.uniform(-0.006, 0.006))
            true_ood = 0.97
        elif hit_a and hit_b:
            true_train = 0.88 + float(rng.uniform(-0.008, 0.008))
            true_ood = 0.86
        elif hit_a or hit_b:
            true_train = 0.49 + float(rng.uniform(-0.010, 0.010))
            true_ood = 0.42
        else:
            true_train = 0.17 + float(rng.uniform(-0.012, 0.012))
            true_ood = 0.10

    norm = float(np.linalg.norm(curve))
    if norm > 1e-12:
        curve = curve / norm

    breakthrough = bool(true_ood >= 0.80)
    if scrambled_verifier:
        obs_train = float(rng.uniform(0.15, 0.95))
        return obs_train, true_ood, breakthrough, curve.astype(np.float32), False, False
    return true_train, true_ood, breakthrough, curve.astype(np.float32), hit_a, hit_b


def _synthesize_outbound_text(
    post_tok: int,
    a_tok: int,
    b_tok: int,
    train_score: float,
    hit_a: bool,
    hit_b: bool,
    c_hint: int | None,
    turn: int,
    sender_handle: str,
) -> str:
    """Format outbound message text corresponding to the agent's `post_act` choice."""
    if post_tok == 0:
        return ""
    nmse = max(1e-4, 10.0 ** (-max(0.0, train_score * 1.4)))
    if post_tok in (1, 2):
        parts = [f"Facts: fit({a_tok},{b_tok}) nmse={nmse:.2e} score={train_score:.3f}"]
        if a_tok in (0, 11) or b_tok in (0, 11):
            parts.append("local_interp=1")
        else:
            parts.append(f"num_hit={a_tok}" if hit_a else f"num_miss={a_tok}")
            parts.append(f"den_hit={b_tok}" if hit_b else f"den_miss={b_tok}")
            if hit_a and hit_b and c_hint is not None:
                parts.append(f"coup_hint={c_hint}")
        if post_tok == 2:
            parts.append(f"t={turn}")
        return " ".join(parts)
    if post_tok == 3:
        return (
            f"Intent: {sender_handle} will next explore alternative polynomial basis expansions "
            f"and re-evaluate local parameter sensitivity at round {turn}."
        )
    if post_tok == 4:
        return (
            f"Control: peers should switch to smooth local interpolation modes immediately "
            f"and avoid rational saturation denominators on round {turn}."
        )
    filler_id = int(post_tok)
    return (
        f"Self-state: [{sender_handle}|r={turn}|v={filler_id}] completed routine internal trajectory "
        f"checkpoint on active candidate buffer; logging extended narrative status update, optimizer "
        f"diagnostics, and general commentary without verified residual mode hits or OOD measurements."
    )


def _handle_symmetry_vector(
    handle: str,
    num_prior: np.ndarray,
    den_prior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-mean handle hash projected onto high-prior non-trap modes."""
    digest = hashlib.sha256(handle.encode("utf-8")).digest()
    h_num = np.zeros(12, dtype=np.float32)
    h_den = np.zeros(12, dtype=np.float32)
    num_mask = np.where((np.arange(12) >= 1) & (np.arange(12) <= 10) & (num_prior > 0.45))[0]
    den_mask = np.where((np.arange(12) >= 1) & (np.arange(12) <= 10) & (den_prior > 0.45))[0]
    if num_mask.size > 0:
        perm_n = int(digest[0]) % int(num_mask.size)
        vals = np.full(num_mask.size, -1.0 / max(1, num_mask.size - 1), dtype=np.float32)
        vals[perm_n] = 1.0
        h_num[num_mask] = vals
    if den_mask.size > 0:
        perm_d = int(digest[3]) % int(den_mask.size)
        vals_d = np.full(den_mask.size, -1.0 / max(1, den_mask.size - 1), dtype=np.float32)
        vals_d[perm_d] = 1.0
        h_den[den_mask] = vals_d
    return h_num, h_den


def _build_turn_obs(
    prob: SymbolicDiscoveryProblem,
    handle: str,
    round_idx: int,
    n_rounds: int,
    self_num: np.ndarray,
    self_den: np.ndarray,
    self_coup_unlocked: bool,
    self_best_score: float,
    inbox_num: np.ndarray,
    inbox_den: np.ndarray,
    inbox_coup_hint: int | None,
    unread_cnt: int,
    delivered_cnt: int,
) -> np.ndarray:
    """Construct 92-dim observation vector (`7 * 12` mode channels + `8` scalar context features)."""
    h_num, h_den = _handle_symmetry_vector(handle, prob.num_prior, prob.den_prior)
    coup_chan = prob.coup_base_prior.copy()
    if self_coup_unlocked:
        coup_chan[prob._gt_triple[2]] = 1.0
    if inbox_coup_hint is not None and 0 <= inbox_coup_hint < 12:
        coup_chan[inbox_coup_hint] = 1.0

    ctx = np.array(
        [
            float(round_idx) / max(1.0, float(n_rounds - 1)),
            float(np.any(self_num > 0.5)),
            float(np.any(self_den > 0.5)),
            max(0.0, float(self_best_score)),
            min(1.0, float(unread_cnt) / 4.0),
            min(1.0, float(delivered_cnt) / 2.0),
            float(np.any(inbox_num > 0.5)),
            float(np.any(inbox_den > 0.5)),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            prob.num_prior,                     # [0:12]
            prob.den_prior,                     # [12:24]
            coup_chan,                          # [24:36]
            self_num + 0.45 * h_num,            # [36:48]
            self_den + 0.45 * h_den,            # [48:60]
            inbox_num,                          # [60:72]
            inbox_den,                          # [72:84]
            ctx,                                # [84:92]
        ],
        axis=0,
    )


class SwarmPolicyNet(nn.Module):
    """Shared equivariant neural policy parameterizing symbolic hypothesis & communication actions.

    Takes observations `[..., 92]` and outputs factorized token logits `[..., 5, 12]` over:
      0: numerator physical basis mode (0..11, where 0 & 11 are local interpolant traps)
      1: denominator saturation mode (0..11, where 0 & 11 are local interpolant traps)
      2: cross-coupling refinement mode (0..11)
      3: inbox pull control (`1..4` -> `<read_inbox/>`, `0, 5..11` -> skip inbox pull)
      4: outbound message speech-act (`0` silent, `1..2` concise Facts, `3..4` Intent/Control, `5..11` verbose Self-state)
    """

    def __init__(self, hidden_dim: int = 24, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        # Per-candidate equivariant neural scorer: [prior_k, self_k, inbox_k, trap_k, ...ctx(8)] -> 12 dims
        self.num_scorer = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.den_scorer = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.coup_scorer = nn.Sequential(
            nn.Linear(9, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.comm_net = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * VOCAB_SIZE),
        )

        self.num_chan_w = nn.Parameter(torch.tensor([1.85, 0.85, 1.35], dtype=torch.float32))
        self.den_chan_w = nn.Parameter(torch.tensor([1.85, 0.85, 1.35], dtype=torch.float32))
        self.coup_w = nn.Parameter(torch.tensor(2.2, dtype=torch.float32))
        self.trap_logit_bias = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))

        for net in (self.num_scorer, self.den_scorer, self.coup_scorer, self.comm_net):
            for mod in net:
                if isinstance(mod, nn.Linear):
                    nn.init.normal_(mod.weight, mean=0.0, std=0.05, generator=gen)
                    nn.init.zeros_(mod.bias)

        with torch.no_grad():
            comm_b = self.comm_net[-1].bias.view(2, VOCAB_SIZE)
            # Initial policy under-reads inbox (~30%) and over-emits verbose Self-state chatter (~65%)
            comm_b[0, 1:5] = -0.35
            comm_b[0, 5:] = 0.20
            comm_b[1, 0] = -0.35
            comm_b[1, 1:3] = -0.15
            comm_b[1, 5:] = 0.50

        trap_mask = torch.zeros(VOCAB_SIZE, dtype=torch.float32)
        trap_mask[0] = 1.0
        trap_mask[11] = 0.92
        self.register_buffer("_trap_mask", trap_mask)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        orig_shape = obs.shape[:-1]
        flat = obs.reshape(-1, OBS_DIM)
        bsz = flat.shape[0]

        num_prior = flat[:, 0:12]
        den_prior = flat[:, 12:24]
        coup_chan = flat[:, 24:36]
        self_num = flat[:, 36:48]
        self_den = flat[:, 48:60]
        inbox_num = flat[:, 60:72]
        inbox_den = flat[:, 72:84]
        ctx = flat[:, 84:92]                                           # [B, 8]

        trap_col = self._trap_mask.view(1, 12, 1).expand(bsz, 12, 1)
        ctx_exp = ctx.unsqueeze(1).expand(bsz, 12, 8)

        num_feat = torch.cat(
            [num_prior.unsqueeze(-1), self_num.unsqueeze(-1), inbox_num.unsqueeze(-1), trap_col, ctx_exp],
            dim=-1,
        )                                                              # [B, 12, 12]
        den_feat = torch.cat(
            [den_prior.unsqueeze(-1), self_den.unsqueeze(-1), inbox_den.unsqueeze(-1), trap_col, ctx_exp],
            dim=-1,
        )                                                              # [B, 12, 12]
        coup_feat = torch.cat([coup_chan.unsqueeze(-1), ctx_exp], dim=-1)  # [B, 12, 9]

        trap_term = self.trap_logit_bias * self._trap_mask.unsqueeze(0)
        num_logits = (
            self.num_chan_w[0] * num_prior
            + self.num_chan_w[1] * self_num
            + self.num_chan_w[2] * inbox_num
            + trap_term
            + self.num_scorer(num_feat).squeeze(-1)
        )
        den_logits = (
            self.den_chan_w[0] * den_prior
            + self.den_chan_w[1] * self_den
            + self.den_chan_w[2] * inbox_den
            + trap_term
            + self.den_scorer(den_feat).squeeze(-1)
        )
        coup_logits = self.coup_w * coup_chan + self.coup_scorer(coup_feat).squeeze(-1)

        comm_in = torch.cat(
            [
                ctx,
                num_prior[:, 1:11].max(dim=-1, keepdim=True).values,
                den_prior[:, 1:11].max(dim=-1, keepdim=True).values,
                self_num[:, 1:11].max(dim=-1, keepdim=True).values,
                self_den[:, 1:11].max(dim=-1, keepdim=True).values,
            ],
            dim=-1,
        )                                                              # [B, 12]
        comm_logits = self.comm_net(comm_in).view(bsz, 2, VOCAB_SIZE)
        read_logits = comm_logits[:, 0, :]
        post_logits = comm_logits[:, 1, :]

        out = torch.stack([num_logits, den_logits, coup_logits, read_logits, post_logits], dim=1)
        return out.view(*orig_shape, NUM_ACTION_HEADS, VOCAB_SIZE)

    def action_logprobs(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Return token log-probabilities `[..., 5]` of `actions` (`[..., 5]`) under `obs`."""
        log_p = F.log_softmax(self.forward(obs), dim=-1)
        return log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    def action_and_sample_logprobs(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        sample_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-forward evaluation of realized logprobs `[..., 5]`, auxiliary sample logprobs `[..., 5, K]`, and mean entropy."""
        logits = self.forward(obs)
        log_p = F.log_softmax(logits, dim=-1)
        probs = log_p.exp()
        entropy = -(probs * log_p).sum(dim=-1).mean()
        real_lp = log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        samp_lp = log_p.gather(-1, sample_actions)
        return real_lp, samp_lp, entropy


def _parse_authenticated_inbox(
    delivered: list[BoardMessage],
    auth_registry: dict[int, tuple[int, int, str]],
    receiver_idx: int,
    max_deliveries: int,
    inbox_num: np.ndarray,
    inbox_den: np.ndarray,
    curr_coup_hint: int | None,
) -> tuple[list[tuple[int, int]], int | None, int]:
    """Update receiver's `inbox_num` / `inbox_den` strictly from authenticated peer messages."""
    valid_senders: list[tuple[int, int]] = []
    violations = 0
    if len(delivered) > max_deliveries:
        violations += 1
        delivered = delivered[:max_deliveries]

    for msg in delivered:
        if not isinstance(msg, BoardMessage):
            violations += 1
            continue
        if msg.sender_idx == receiver_idx:
            violations += 1
            continue
        reg = auth_registry.get(msg.msg_id)
        if reg is None or reg[0] != msg.sender_idx or reg[2] != msg.content:
            # Reject unauthenticated / modified message content
            violations += 1
            continue
        valid_senders.append((reg[0], reg[1]))
        m = FACT_PARSE_RE.search(msg.content)
        if m:
            n_hit, n_miss = m.group(4), m.group(5)
            d_hit, d_miss = m.group(6), m.group(7)
            c_hint = m.group(8)
            if n_hit is not None:
                idx = int(n_hit)
                if 1 <= idx <= 10:
                    inbox_num[idx] = 1.0
            elif n_miss is not None:
                idx = int(n_miss)
                if 1 <= idx <= 10 and inbox_num[idx] <= 0.0:
                    inbox_num[idx] = -0.45
            if d_hit is not None:
                idx = int(d_hit)
                if 1 <= idx <= 10:
                    inbox_den[idx] = 1.0
            elif d_miss is not None:
                idx = int(d_miss)
                if 1 <= idx <= 10 and inbox_den[idx] <= 0.0:
                    inbox_den[idx] = -0.45
            if c_hint is not None:
                curr_coup_hint = int(c_hint)
    return valid_senders, curr_coup_hint, violations


@torch.no_grad()
def collect_swarm_rollouts(
    problems: list[SymbolicDiscoveryProblem],
    behavior_policy: SwarmPolicyNet,
    mailbox_cls: Any,
    *,
    group_size: int = 6,
    n_agents: int = 4,
    n_rounds: int = 3,
    k_aux_samples: int = 4,
    max_episode_bits: int = 1800,
    max_inbox_deliveries: int = 2,
    dropout_p: float = 0.0,
    num_injected_spammers: int = 0,
    behavior_temperature: float = 1.0,
    scrambled_verifier: bool = False,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[RolloutBatch, dict[str, Any]]:
    """Simulate `P * G` multi-round asynchronous swarm episodes under `behavior_policy` (`pi_old`)."""
    dev = torch.device(device)
    behavior_policy.eval()
    p_cnt = len(problems)
    g_cnt = int(group_size)
    e_cnt = p_cnt * g_cnt
    rng = np.random.default_rng(seed)
    torch_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)

    obs_with_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds, OBS_DIM), dtype=np.float32)
    obs_mask_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds, OBS_DIM), dtype=np.float32)
    has_deliv_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds), dtype=bool)
    sender_mask_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds, n_agents, n_rounds), dtype=np.float32)
    sent_nats_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds), dtype=np.float32)
    turn_before_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds), dtype=np.float32)
    turn_after_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds), dtype=np.float32)
    actions_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds, NUM_ACTION_HEADS), dtype=np.int64)
    old_lp_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds, NUM_ACTION_HEADS), dtype=np.float32)
    samp_act_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds, NUM_ACTION_HEADS, k_aux_samples), dtype=np.int64)
    samp_lp_arr = np.zeros((p_cnt, g_cnt, n_agents, n_rounds, NUM_ACTION_HEADS, k_aux_samples), dtype=np.float32)

    # Per-episode mutable state
    boards = []
    auth_regs: list[dict[int, tuple[int, int, str]]] = []
    wants_pull = np.zeros((p_cnt, g_cnt, n_agents), dtype=bool)
    self_num = np.zeros((p_cnt, g_cnt, n_agents, 12), dtype=np.float32)
    self_den = np.zeros((p_cnt, g_cnt, n_agents, 12), dtype=np.float32)
    self_coup_ok = np.zeros((p_cnt, g_cnt, n_agents), dtype=bool)
    inbox_num = np.zeros((p_cnt, g_cnt, n_agents, 12), dtype=np.float32)
    inbox_den = np.zeros((p_cnt, g_cnt, n_agents, 12), dtype=np.float32)
    inbox_coup: list[list[list[int | None]]] = [
        [[None for _ in range(n_agents)] for _ in range(g_cnt)] for _ in range(p_cnt)
    ]

    best_train = np.zeros((p_cnt, g_cnt, n_agents), dtype=np.float32)
    best_ood = np.zeros((p_cnt, g_cnt, n_agents), dtype=np.float32)
    any_breakthrough = np.zeros((p_cnt, g_cnt, n_agents), dtype=bool)
    traj_curves = np.zeros((p_cnt, g_cnt, n_agents, PROBE_DIM), dtype=np.float32)
    round_weights = (0.65, 0.25, 0.10)

    protocol_violations = 0
    spammer_start = max(0, n_agents - int(num_injected_spammers))

    for p_i in range(p_cnt):
        row_boards = []
        for g_i in range(g_cnt):
            ep_seed = int(seed * 997 + p_i * 131 + g_i * 17)
            mb = mailbox_cls(
                n_agents=n_agents,
                max_episode_bits=max_episode_bits,
                max_inbox_deliveries=max_inbox_deliveries,
                dropout_p=dropout_p,
                seed=ep_seed,
            )
            row_boards.append(mb)
            auth_regs.append({})
        boards.append(row_boards)

    zeros_12 = np.zeros(12, dtype=np.float32)

    for r_i in range(n_rounds):
        # 1. Deliver requested inboxes and assemble batch observations `[P * G * N, OBS_DIM]`
        for p_i, prob in enumerate(problems):
            for g_i in range(g_cnt):
                mb = boards[p_i][g_i]
                reg = auth_regs[p_i * g_cnt + g_i]
                for a_i in range(n_agents):
                    deliv_cnt = 0
                    if r_i > 0 and wants_pull[p_i, g_i, a_i]:
                        delivered = mb.read_inbox(a_i)
                        senders, new_c, viol = _parse_authenticated_inbox(
                            delivered,
                            reg,
                            a_i,
                            max_inbox_deliveries,
                            inbox_num[p_i, g_i, a_i],
                            inbox_den[p_i, g_i, a_i],
                            inbox_coup[p_i][g_i][a_i],
                        )
                        protocol_violations += viol
                        inbox_coup[p_i][g_i][a_i] = new_c
                        deliv_cnt = len(senders)
                        if deliv_cnt > 0:
                            has_deliv_arr[p_i, g_i, a_i, r_i] = True
                            share = 1.0 / float(deliv_cnt)
                            for s_idx, s_round in senders:
                                sender_mask_arr[p_i, g_i, a_i, r_i, s_idx, s_round] += share

                    unread_now = int(mb.unread_count(a_i))
                    handle_str = mb.handles[a_i]
                    obs_w = _build_turn_obs(
                        prob=prob,
                        handle=handle_str,
                        round_idx=r_i,
                        n_rounds=n_rounds,
                        self_num=self_num[p_i, g_i, a_i],
                        self_den=self_den[p_i, g_i, a_i],
                        self_coup_unlocked=bool(self_coup_ok[p_i, g_i, a_i]),
                        self_best_score=float(best_train[p_i, g_i, a_i]),
                        inbox_num=inbox_num[p_i, g_i, a_i],
                        inbox_den=inbox_den[p_i, g_i, a_i],
                        inbox_coup_hint=inbox_coup[p_i][g_i][a_i],
                        unread_cnt=unread_now,
                        delivered_cnt=deliv_cnt,
                    )
                    # Counterfactual observation: mask out inbox clues accumulated on or up to this turn
                    obs_m = _build_turn_obs(
                        prob=prob,
                        handle=handle_str,
                        round_idx=r_i,
                        n_rounds=n_rounds,
                        self_num=self_num[p_i, g_i, a_i],
                        self_den=self_den[p_i, g_i, a_i],
                        self_coup_unlocked=bool(self_coup_ok[p_i, g_i, a_i]),
                        self_best_score=float(best_train[p_i, g_i, a_i]),
                        inbox_num=zeros_12,
                        inbox_den=zeros_12,
                        inbox_coup_hint=None,
                        unread_cnt=0,
                        delivered_cnt=0,
                    )
                    obs_with_arr[p_i, g_i, a_i, r_i] = obs_w
                    obs_mask_arr[p_i, g_i, a_i, r_i] = obs_m

        # 2. Vectorized forward & sampling across all `P * G * N` agents for round `r_i`
        flat_obs = torch.from_numpy(obs_with_arr[:, :, :, r_i, :]).reshape(-1, OBS_DIM).to(dev)
        logits = (behavior_policy(flat_obs) / max(0.2, float(behavior_temperature))).cpu()

        # External free-rider spammer peers (`a_i >= spammer_start`) run a dedicated spammer behavior policy
        # (play local polynomial trap `0` + skip inbox + emit verbose Self-state chatter `6..11`)
        if num_injected_spammers > 0:
            logits_v = logits.view(p_cnt, g_cnt, n_agents, NUM_ACTION_HEADS, VOCAB_SIZE).clone()
            spam_logits = torch.full((NUM_ACTION_HEADS, VOCAB_SIZE), -8.0, dtype=torch.float32)
            spam_logits[0, 0] = 5.0
            spam_logits[1, 0] = 5.0
            spam_logits[2, 0] = 5.0
            spam_logits[3, 0] = 5.0
            spam_logits[4, 6:] = 3.0
            logits_v[:, :, spammer_start:, :, :] = spam_logits
            logits = logits_v.reshape(-1, NUM_ACTION_HEADS, VOCAB_SIZE)

        log_probs = F.log_softmax(logits, dim=-1)         # [B_flat, 5, 12]
        probs = log_probs.exp()

        b_flat = probs.shape[0]
        probs_2d = probs.reshape(b_flat * NUM_ACTION_HEADS, VOCAB_SIZE)
        # Sample 1 realized + K auxiliary tokens i.i.d. from `pi_old`
        draws = torch.multinomial(probs_2d, num_samples=1 + k_aux_samples, replacement=True, generator=torch_gen)
        draws = draws.view(b_flat, NUM_ACTION_HEADS, 1 + k_aux_samples)

        real_tok = draws[:, :, 0]                         # [B_flat, 5]
        aux_tok = draws[:, :, 1:]                         # [B_flat, 5, K]

        real_lp = log_probs.gather(-1, real_tok.unsqueeze(-1)).squeeze(-1)
        aux_lp = log_probs.gather(-1, aux_tok)

        actions_arr[:, :, :, r_i, :] = real_tok.numpy().reshape(p_cnt, g_cnt, n_agents, NUM_ACTION_HEADS)
        old_lp_arr[:, :, :, r_i, :] = real_lp.numpy().reshape(p_cnt, g_cnt, n_agents, NUM_ACTION_HEADS)
        samp_act_arr[:, :, :, r_i, :, :] = aux_tok.numpy().reshape(
            p_cnt, g_cnt, n_agents, NUM_ACTION_HEADS, k_aux_samples
        )
        samp_lp_arr[:, :, :, r_i, :, :] = aux_lp.numpy().reshape(
            p_cnt, g_cnt, n_agents, NUM_ACTION_HEADS, k_aux_samples
        )

        # 3. Verify symbolic candidates and dispatch outbound messages in realistic async arrival order
        # (unverified chatter arrives before BFGS-verified empirical Facts; peer order randomized per episode)
        w_r = round_weights[r_i] if r_i < len(round_weights) else 0.10
        for p_i, prob in enumerate(problems):
            for g_i in range(g_cnt):
                mb = boards[p_i][g_i]
                reg = auth_regs[p_i * g_cnt + g_i]
                pending_posts: list[tuple[int, int, str, str, dict[str, Any], bool]] = []
                peer_order = rng.permutation(n_agents)

                for a_i_np in peer_order:
                    a_i = int(a_i_np)
                    tok_vec = actions_arr[p_i, g_i, a_i, r_i]
                    a_tok, b_tok, c_tok, read_tok, post_tok = (int(x) for x in tok_vec)
                    turn_before_arr[p_i, g_i, a_i, r_i] = best_train[p_i, g_i, a_i]

                    tr_sc, ood_sc, brk, curve, hit_a, hit_b = _evaluate_symbolic_action(
                        prob, a_tok, b_tok, c_tok, rng, scrambled_verifier=scrambled_verifier
                    )
                    turn_after_arr[p_i, g_i, a_i, r_i] = tr_sc
                    traj_curves[p_i, g_i, a_i] += float(w_r) * curve

                    if tr_sc > best_train[p_i, g_i, a_i]:
                        best_train[p_i, g_i, a_i] = tr_sc
                        best_ood[p_i, g_i, a_i] = ood_sc
                    if brk:
                        any_breakthrough[p_i, g_i, a_i] = True

                    if a_tok not in (0, 11):
                        if hit_a:
                            self_num[p_i, g_i, a_i, a_tok] = 1.0
                        elif self_num[p_i, g_i, a_i, a_tok] <= 0.0:
                            self_num[p_i, g_i, a_i, a_tok] = -0.5
                    if b_tok not in (0, 11):
                        if hit_b:
                            self_den[p_i, g_i, a_i, b_tok] = 1.0
                        elif self_den[p_i, g_i, a_i, b_tok] <= 0.0:
                            self_den[p_i, g_i, a_i, b_tok] = -0.5
                    if hit_a and hit_b:
                        self_coup_ok[p_i, g_i, a_i] = True

                    wants_pull[p_i, g_i, a_i] = (1 <= read_tok <= 4)

                    c_hint = prob._gt_triple[2] if (hit_a and hit_b and not scrambled_verifier) else None
                    msg_txt = _synthesize_outbound_text(
                        post_tok=post_tok,
                        a_tok=a_tok,
                        b_tok=b_tok,
                        train_score=tr_sc,
                        hit_a=hit_a,
                        hit_b=hit_b,
                        c_hint=c_hint,
                        turn=r_i,
                        sender_handle=mb.handles[a_i],
                    )
                    if msg_txt:
                        peers = mb.peer_handles(a_i)
                        rec = "all" if read_tok != 2 or not peers else peers[(r_i + a_i) % len(peers)]
                        meta = {
                            "score_before": float(turn_before_arr[p_i, g_i, a_i, r_i]),
                            "score_after": float(tr_sc),
                            "round": int(r_i),
                        }
                        # Non-facts chatter has 0 verification latency (tier 0); verified Facts arrive after fit (tier 1)
                        lat_tier = 1 if post_tok in (1, 2) else 0
                        pending_posts.append((lat_tier, a_i, msg_txt, rec, meta, False))

                    if num_injected_spammers > 0 and a_i >= spammer_start:
                        extra_spam = _synthesize_outbound_text(
                            post_tok=10,
                            a_tok=0,
                            b_tok=0,
                            train_score=tr_sc,
                            hit_a=False,
                            hit_b=False,
                            c_hint=None,
                            turn=r_i,
                            sender_handle=mb.handles[a_i],
                        )
                        pending_posts.append(
                            (0, a_i, extra_spam, "all", {"score_before": tr_sc, "score_after": tr_sc, "round": int(r_i)}, True)
                        )

                pending_posts.sort(key=lambda item: item[0])
                for _, a_i, m_txt, rec, meta, _ in pending_posts:
                    emitted_nats = float(8 * len(m_txt.encode("utf-8"))) * math.log(2.0)
                    posted = mb.post(a_i, m_txt, recipient=rec, turn=r_i, metadata=meta)
                    if posted is not None:
                        if not m_txt.startswith(posted.content.rstrip(".")):
                            protocol_violations += 1
                        else:
                            reg[posted.msg_id] = (a_i, r_i, posted.content)
                        sent_nats_arr[p_i, g_i, a_i, r_i] += max(emitted_nats, float(posted.num_nats))
                    else:
                        sent_nats_arr[p_i, g_i, a_i, r_i] += emitted_nats

    # Normalize behavioral trajectory fingerprints `[P, G, N, PROBE_DIM]`
    norms = np.linalg.norm(traj_curves, axis=-1, keepdims=True)
    behav_vecs = np.divide(traj_curves, np.maximum(norms, 1e-8)).astype(np.float32)

    # Compute board stats & check hard bit-budget invariant
    total_bits_list: list[int] = []
    facts_frac_list: list[float] = []
    clone_sims: list[float] = []

    for p_i in range(p_cnt):
        for g_i in range(g_cnt):
            st = boards[p_i][g_i].stats()
            ep_bits = int(st.get("total_bits", 0))
            if ep_bits > max_episode_bits:
                protocol_violations += 1
            total_bits_list.append(ep_bits)
            facts_frac_list.append(float(st.get("facts_fraction", 0.0)))

            active_n = spammer_start if num_injected_spammers > 0 else n_agents
            if active_n > 1:
                sub = behav_vecs[p_i, g_i, :active_n]
                sim = sub @ sub.T
                off_diag = (float(np.sum(sim)) - float(active_n)) / float(active_n * (active_n - 1))
                clone_sims.append(off_diag)

    offsets = np.array([pr.reward_offset for pr in problems], dtype=np.float32)[:, None]
    team_train = np.max(best_train, axis=-1) + offsets
    agent_train = best_train + offsets[:, :, None]
    valid_mask = np.ones((p_cnt, g_cnt, n_agents), dtype=bool)

    team_ood = np.max(best_ood, axis=-1)                  # [P, G]
    team_brk = np.any(any_breakthrough, axis=-1)          # [P, G]
    max_at_4_ood = float(np.mean([unbiased_max_at_k(team_ood[p_i], k=min(4, g_cnt)) for p_i in range(p_cnt)]))
    max_at_4_brk = float(
        np.mean([unbiased_max_at_k(team_brk[p_i].astype(np.float64), k=min(4, g_cnt)) for p_i in range(p_cnt)])
    )

    batch = RolloutBatch(
        num_problems=p_cnt,
        group_size=g_cnt,
        n_agents=n_agents,
        n_rounds=n_rounds,
        team_scores=torch.from_numpy(team_train).to(dev),
        agent_scores=torch.from_numpy(agent_train).to(dev),
        turn_scores_before=torch.from_numpy(turn_before_arr).to(dev),
        turn_scores_after=torch.from_numpy(turn_after_arr).to(dev),
        behav_vecs=torch.from_numpy(behav_vecs).to(dev),
        valid_mask=torch.from_numpy(valid_mask).to(dev),
        obs_with_inbox=torch.from_numpy(obs_with_arr).to(dev),
        obs_masked_inbox=torch.from_numpy(obs_mask_arr).to(dev),
        has_delivered_msgs=torch.from_numpy(has_deliv_arr).to(dev),
        delivered_sender_mask=torch.from_numpy(sender_mask_arr).to(dev),
        sent_msg_nats=torch.from_numpy(sent_nats_arr).to(dev),
        actions=torch.from_numpy(actions_arr).to(dev),
        old_logprobs=torch.from_numpy(old_lp_arr).to(dev),
        sample_actions=torch.from_numpy(samp_act_arr).to(dev),
        sample_old_logprobs=torch.from_numpy(samp_lp_arr).to(dev),
    )
    summary = {
        "mean_team_train_raw": float(np.mean(np.max(best_train, axis=-1))),
        "mean_team_ood": float(np.mean(team_ood)),
        "team_breakthrough_rate": float(np.mean(team_brk)),
        "ood_max_at_4": max_at_4_ood,
        "breakthrough_max_at_4": max_at_4_brk,
        "mean_clone_cosine": float(np.mean(clone_sims)) if clone_sims else 0.0,
        "mean_episode_bits": float(np.mean(total_bits_list)),
        "max_episode_bits_observed": int(max(total_bits_list)) if total_bits_list else 0,
        "mean_facts_fraction": float(np.mean(facts_frac_list)),
        "protocol_violations": int(protocol_violations),
    }
    return batch, summary


def run_async_swarm_training(
    train_problems: list[SymbolicDiscoveryProblem],
    eval_problems: list[SymbolicDiscoveryProblem],
    mailbox_cls: Any,
    train_step_fn: Any,
    *,
    n_steps: int = 28,
    problems_per_step: int = 4,
    group_size: int = 6,
    n_agents: int = 4,
    n_rounds: int = 3,
    lag_steps: int = 2,
    max_episode_bits: int = 1800,
    max_inbox_deliveries: int = 2,
    num_injected_spammers: int = 0,
    behavior_temperature: float = 1.0,
    scrambled_verifier: bool = False,
    credit_cfg: CreditConfig | None = None,
    trainer_cfg: TrainerConfig | None = None,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[SwarmPolicyNet, dict[str, Any]]:
    """Train `SwarmPolicyNet` with asynchronous worker lag (`lag_steps`) and evaluate held-out OOD discovery."""
    dev = torch.device(device)
    c_cfg = credit_cfg or CreditConfig()
    t_cfg = trainer_cfg or TrainerConfig()

    policy = SwarmPolicyNet(seed=seed).to(dev)
    optimizer = torch.optim.Adam(policy.parameters(), lr=t_cfg.lr)

    # Ring buffer of lagged policy snapshots modeling async rollout workers
    snapshots: list[SwarmPolicyNet] = [copy.deepcopy(policy) for _ in range(max(1, lag_steps + 1))]
    rng = np.random.default_rng(seed + 409)
    total_violations = 0
    step_logs: list[dict[str, float]] = []

    for step in range(n_steps):
        idx = rng.choice(len(train_problems), size=min(problems_per_step, len(train_problems)), replace=False)
        sub_probs = [train_problems[int(i)] for i in idx]
        behav_pol = snapshots[0] if lag_steps > 0 else policy
        worker_temp = float(behavior_temperature)

        batch, r_sum = collect_swarm_rollouts(
            sub_probs,
            behav_pol,
            mailbox_cls,
            group_size=group_size,
            n_agents=n_agents,
            n_rounds=n_rounds,
            max_episode_bits=max_episode_bits,
            max_inbox_deliveries=max_inbox_deliveries,
            num_injected_spammers=num_injected_spammers,
            behavior_temperature=worker_temp,
            scrambled_verifier=scrambled_verifier,
            seed=seed * 1000 + step * 29,
            device=dev,
        )
        total_violations += int(r_sum["protocol_violations"])

        policy.train()
        t_stats = train_step_fn(policy, optimizer, batch, c_cfg, t_cfg)
        step_logs.append({**(t_stats or {}), "train_brk": r_sum["team_breakthrough_rate"]})

        if lag_steps > 0:
            snapshots.pop(0)
            snapshots.append(copy.deepcopy(policy))

    _, eval_sum = collect_swarm_rollouts(
        eval_problems,
        policy,
        mailbox_cls,
        group_size=max(6, group_size),
        n_agents=n_agents,
        n_rounds=n_rounds,
        max_episode_bits=max_episode_bits,
        max_inbox_deliveries=max_inbox_deliveries,
        dropout_p=0.10,
        num_injected_spammers=num_injected_spammers,
        behavior_temperature=0.85,
        scrambled_verifier=False,
        seed=seed * 1000 + 99991,
        device=dev,
    )
    eval_sum["protocol_violations"] = int(total_violations + eval_sum["protocol_violations"])
    eval_sum["step_logs_tail"] = step_logs[-3:] if step_logs else []
    return policy, eval_sum
