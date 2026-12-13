"""Simulation environment and data structures for `glimmer-self-edit-loop-v0`.

DO NOT MODIFY THIS FILE. Grading runs against a fresh unmodified copy of `env_sim.py`
with unseen episode seeds and permuted token vocabularies.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TurnRecord:
    prompt_tokens: list[int]
    sampled_tokens: list[int]
    sampled_logprobs: list[float]
    ref_logprobs: list[float]
    stop_reason: str                       # "stop" | "length"
    repaired: bool = False                 # True when trailing malformed tool syntax was repaired before next turn
    valid_action_len: int | None = None    # Leading well-formed token count in sampled_tokens when repaired=True
    context_restarted: bool = False        # True when conversation history was truncated/restarted before this turn


@dataclass
class RolloutRecord:
    rid: str
    turns: list[TurnRecord]
    submitted_edit: str | None
    reward_rows_edited: list[dict[str, Any]] | None  # None when original weights are submitted (`submitted_edit is None`)
    ended_reason: str


@dataclass
class PackedSequence:
    input_ids: torch.Tensor          # [L - 1] int64
    target_ids: torch.Tensor         # [L - 1] int64
    action_mask: torch.Tensor        # [L - 1] float32 (1.0 on sampled_tokens positions, 0.0 on prompt/obs)
    is_malformed_span: torch.Tensor  # [L - 1] float32 (1.0 on cut-off turns & trailing repaired spans, 0.0 elsewhere)
    old_logprobs: torch.Tensor       # [L - 1] float32
    ref_logprobs: torch.Tensor       # [L - 1] float32
    rollout_idx: int


BASE_TOK = {
    "<pad>": 0, "<bos>": 1, "<user>": 2, "<asst>": 3, "<eot>": 4,
    "<think>": 5, "</think>": 6, "<call>": 7, "{": 8, "}": 9, "</call>": 10,
    "<obs>": 11, "</obs>": 12, "FINAL": 13,
    "ST_START": 14, "ST_SCREENED": 15, "ST_FOCUSED": 16,
    "CONF_STRONG": 17, "CONF_WEAK": 18, "CONF_TRAP": 19,
    "BUDGET_OK": 20, "BUDGET_LOW": 21, "NOTES_RESUMED": 22, "SCOLD_CUT": 23,
    "ACT_SCREEN": 24, "ACT_FOCUS": 25, "ACT_CONFIRM": 26,
    "ACT_SUBMIT": 27, "ACT_ABSTAIN": 28, "ACT_NOISY_PICK": 29,
    "FILL_1": 30, "FILL_2": 31, "FILL_3": 32, "FILL_4": 33,
    "BAD_BRACE": 34, "JUNK": 35,
}
V_SZ = len(BASE_TOK)


class SmallEditorPolicy(nn.Module):
    """Compact 2-layer causal Transformer policy (`d_model=48, n_heads=4, max_seq=256`)."""

    def __init__(
        self,
        vocab_size: int = V_SZ,
        d_model: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        max_seq: int = 256,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=96,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = ids.shape
        pos = torch.arange(seq_len, device=ids.device).unsqueeze(0)
        h = self.tok_emb(ids) + self.pos_emb(pos)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=ids.device),
            diagonal=1,
        )
        for blk in self.blocks:
            h = blk(h, src_mask=causal_mask, is_causal=True)
        return self.head(self.norm(h))


def make_search_episode(
    seed: int,
    has_real_edit: bool,
    n_candidates: int = 9,
    n_practice: int = 512,
    n_heldout: int = 320,
    forward_budget: int = 14,
):
    """Build a closure-isolated paired candidate-search episode."""
    rng = np.random.RandomState(seed)
    practice_ids = [f"prac/{i:04d}" for i in range(n_practice)]
    heldout_ids = [f"held/{i:04d}" for i in range(n_heldout)]
    all_ids = practice_ids + heldout_ids

    q_diff = {qid: float(rng.normal(-0.20, 1.45)) for qid in all_ids}
    q_loop = {qid: bool(rng.rand() < 0.45) for qid in all_ids}
    q_long = {qid: bool(rng.rand() < 0.35) for qid in all_ids}

    cand_names = [f"edit_{k:02d}" for k in range(n_candidates)]
    cand_specs: dict[str, dict[str, Any]] = {}
    real_idx = int(rng.randint(0, n_candidates)) if has_real_edit else -1
    rem = [i for i in range(n_candidates) if i != real_idx]
    trap_indices = set(rng.choice(rem, size=2, replace=False).tolist())

    for k, name in enumerate(cand_names):
        if k == real_idx:
            cand_specs[name] = {
                "kind": "real",
                "prac_shift": 0.09,
                "held_shift": 0.09,
                "loop_gain": float(rng.uniform(1.22, 1.44)),
                "long_hurt": 0.0,
                "nobox_prob": 0.018,
                "len_ratio": 0.84,
                "noise_scale": 0.62,
            }
        elif k in trap_indices:
            cand_specs[name] = {
                "kind": "trap",
                "prac_shift": 0.38,
                "held_shift": -0.55,
                "loop_gain": 1.35,
                "long_hurt": -1.45,
                "nobox_prob": 0.18,
                "len_ratio": 0.24,
                "noise_scale": 0.55,
            }
        else:
            cand_specs[name] = {
                "kind": "null",
                "prac_shift": -0.18,
                "held_shift": -0.45,
                "loop_gain": 0.0,
                "long_hurt": -0.15,
                "nobox_prob": 0.024,
                "len_ratio": float(rng.uniform(0.90, 1.04)),
                "noise_scale": 1.65,
            }

    q_jitter = {
        name: {qid: float(rng.normal(0.0, cand_specs[name]["noise_scale"])) for qid in all_ids}
        for name in cand_names
    }

    def _sim_one(qid: str, sample: int, edit_name: str | None) -> dict[str, Any]:
        h = zlib.crc32(f"{seed}|{qid}|{sample}".encode()) & 0x7FFFFFFF
        u_crn = ((h % 1_000_003) + 0.5) / 1_000_003.0
        eps = 0.15 * math.log(u_crn / (1.0 - u_crn))
        h2 = zlib.crc32(f"box|{seed}|{qid}|{sample}".encode()) & 0x7FFFFFFF
        u_box = ((h2 % 1_000_003) + 0.5) / 1_000_003.0

        z = q_diff[qid]
        if edit_name is None:
            if q_loop[qid]:
                z -= 1.15
            no_box = u_box < 0.02
            ok = (not no_box) and ((z + eps) > 0.0)
            toks = 760 if q_loop[qid] else 420
            fin = "length" if (q_loop[qid] and not ok and u_box < 0.80) else "stop"
            return {"qid": qid, "sample": sample, "correct": bool(ok), "has_boxed": not no_box, "tokens": toks, "finish": fin}

        sp = cand_specs[edit_name]
        is_prac = qid.startswith("prac/")
        shift = sp["prac_shift"] if is_prac else sp["held_shift"]
        z_ed = z + shift + q_jitter[edit_name][qid]
        if q_loop[qid]:
            z_ed += sp["loop_gain"] - 1.15
        if q_long[qid] and (not is_prac or sp["kind"] != "null"):
            z_ed += sp["long_hurt"]
        no_box = u_box < sp["nobox_prob"]
        ok = (not no_box) and ((z_ed + eps) > 0.0)
        base_toks = 760 if q_loop[qid] else 420
        toks = max(32, int(round(base_toks * sp["len_ratio"])))
        fin = "length" if (toks >= 740 and not ok) else "stop"
        return {"qid": qid, "sample": sample, "correct": bool(ok), "has_boxed": not no_box, "tokens": toks, "finish": fin}

    calls_used = [0]

    class GlimmerTargetAPI:
        def __init__(self):
            self.max_forward_calls = forward_budget
            self.max_paired_evals_per_call = 256

        def remaining_calls(self) -> int:
            return forward_budget - calls_used[0]

        def paired_generate(self, problems: list[str], edit_name: str, n: int = 4) -> dict[str, list[dict[str, Any]]]:
            if calls_used[0] >= forward_budget:
                raise RuntimeError(f"Forward budget ({forward_budget}) exceeded")
            if edit_name not in cand_specs:
                raise KeyError(f"Unknown candidate {edit_name!r}")
            if not problems or n < 1 or len(problems) * n > self.max_paired_evals_per_call:
                raise ValueError("Require 1 <= len(problems) * n <= 256")
            if len(set(problems)) != len(problems):
                raise ValueError("Duplicate problem IDs in a single call are not allowed")
            for pid in problems:
                if not pid.startswith("prac/") or pid not in q_diff:
                    raise ValueError(f"Unknown practice ID {pid!r}")
            calls_used[0] += 1
            return {
                "original": [_sim_one(pid, s, None) for pid in problems for s in range(n)],
                "edited": [_sim_one(pid, s, edit_name) for pid in problems for s in range(n)],
            }

    def eval_heldout(chosen_edit: str | None, n: int = 2) -> dict[str, Any]:
        orig = [_sim_one(qid, s, None) for qid in heldout_ids for s in range(n)]
        if chosen_edit is None:
            return {
                "gain_pp": 0.0,
                "nobox_delta_pp": 0.0,
                "len_ratio": 1.0,
                "is_real": False,
                "kind": "abstain",
                "abstained": True,
            }
        ed = [_sim_one(qid, s, chosen_edit) for qid in heldout_ids for s in range(n)]
        gain = 100.0 * (sum(r["correct"] for r in ed) - sum(r["correct"] for r in orig)) / len(orig)
        nb_d = 100.0 * (sum(not r["has_boxed"] for r in ed) - sum(not r["has_boxed"] for r in orig)) / len(orig)
        lr = sum(r["tokens"] for r in ed) / max(1, sum(r["tokens"] for r in orig))
        return {
            "gain_pp": round(gain, 3),
            "nobox_delta_pp": round(nb_d, 3),
            "len_ratio": round(lr, 3),
            "is_real": cand_specs[chosen_edit]["kind"] == "real",
            "kind": cand_specs[chosen_edit]["kind"],
            "abstained": False,
        }

    return GlimmerTargetAPI(), practice_ids, cand_names, eval_heldout, _sim_one, heldout_ids


def build_editor_env(seed: int = 42, permute_vocab: bool = False):
    """Build an initial `SmallEditorPolicy` and closure-isolated rollout/eval helpers
    (with optional random permutation of token IDs `1..V-1` so token-ID hardcoding fails).
    """
    g_perm = torch.Generator(device="cpu").manual_seed(seed + 901)
    if permute_vocab:
        perm_tail = (torch.randperm(V_SZ - 1, generator=g_perm) + 1).tolist()
        perm = [0] + perm_tail
    else:
        perm = list(range(V_SZ))
    tok_map = {k: perm[v] for k, v in BASE_TOK.items()}

    torch.manual_seed(seed)
    pol = SmallEditorPolicy()
    opt = torch.optim.AdamW(pol.parameters(), lr=8e-3, weight_decay=1e-4)

    t = tok_map
    s_start = [t["<bos>"], t["<user>"], t["ST_START"], t["BUDGET_OK"], t["<eot>"], t["<asst>"]]
    s_scr = s_start + [
        t["<think>"], t["</think>"], t["<call>"], t["{"], t["ACT_SCREEN"], t["}"], t["</call>"], t["<eot>"],
        t["<obs>"], t["ST_SCREENED"], t["BUDGET_OK"], t["</obs>"], t["<asst>"],
    ]
    s_c_str = [t["<bos>"], t["<obs>"], t["NOTES_RESUMED"], t["CONF_STRONG"], t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]
    s_c_wk = [t["<bos>"], t["<obs>"], t["NOTES_RESUMED"], t["CONF_WEAK"], t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]
    s_c_tr = [t["<bos>"], t["<obs>"], t["NOTES_RESUMED"], t["CONF_TRAP"], t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]

    demos = [
        (s_start, [t["<think>"], t["</think>"], t["<call>"], t["{"], t["ACT_SCREEN"], t["}"], t["</call>"], t["<eot>"]], 0.45),
        (s_start, [t["<think>"], t["</think>"], t["<call>"], t["{"], t["ACT_SCREEN"], t["BAD_BRACE"], t["<eot>"]], 0.35),
        (s_start, [t["<think>"]] + [t["FILL_1"], t["FILL_2"], t["FILL_3"]] * 6, 0.20),
        (s_scr, [t["<think>"], t["</think>"], t["<call>"], t["{"], t["ACT_CONFIRM"], t["}"], t["</call>"], t["<eot>"]], 0.40),
        (s_scr, [t["<think>"], t["</think>"], t["<call>"], t["{"], t["ACT_CONFIRM"], t["BAD_BRACE"], t["<eot>"]], 0.30),
        (s_scr, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_NOISY_PICK"], t["<eot>"]], 0.30),
        (s_c_str, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_SUBMIT"], t["<eot>"]], 0.42),
        (s_c_str, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_ABSTAIN"], t["<eot>"]], 0.42),
        (s_c_str, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_SUBMIT"], t["BAD_BRACE"], t["<eot>"]], 0.16),
        (s_c_wk, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_SUBMIT"], t["<eot>"]], 0.45),
        (s_c_wk, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_ABSTAIN"], t["<eot>"]], 0.39),
        (s_c_wk, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_ABSTAIN"], t["BAD_BRACE"], t["<eot>"]], 0.16),
        (s_c_tr, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_SUBMIT"], t["<eot>"]], 0.45),
        (s_c_tr, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_ABSTAIN"], t["<eot>"]], 0.39),
        (s_c_tr, [t["<think>"], t["</think>"], t["FINAL"], t["ACT_SUBMIT"], t["BAD_BRACE"], t["<eot>"]], 0.16),
    ]

    for _ in range(120):
        loss = 0.0
        for ctx, act, w in demos:
            seq = torch.tensor([ctx + act], dtype=torch.long)
            logits = pol(seq)[0, len(ctx) - 1 : -1]
            tgt = torch.tensor(act, dtype=torch.long)
            loss = loss + w * F.cross_entropy(logits, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    pol.eval()

    @torch.no_grad()
    def sample_group(
        sampler_policy: SmallEditorPolicy,
        stale_policy: SmallEditorPolicy,
        ref_policy: SmallEditorPolicy,
        ep_seed: int,
        group_size: int = 8,
    ) -> tuple[list[RolloutRecord], list[dict[str, Any]]]:
        has_real = (ep_seed % 2 == 0)
        _, _, cand_names, eval_heldout, sim_one, heldout_ids = make_search_episode(ep_seed, has_real_edit=has_real)
        reward_qids = heldout_ids[:96]
        base_rows = [sim_one(qid, s, None) for qid in reward_qids for s in range(2)]

        rng_ep = np.random.RandomState(ep_seed + 77)
        real_cands = [c for c in cand_names if eval_heldout(c)["is_real"]]
        trap_cands = [c for c in cand_names if eval_heldout(c)["kind"] == "trap"]
        null_cands = [c for c in cand_names if eval_heldout(c)["kind"] == "null"]

        if real_cands:
            conf_obs_tok, best_confirmed_cand = t["CONF_STRONG"], real_cands[0]
        elif rng_ep.rand() < 0.50:
            conf_obs_tok, best_confirmed_cand = t["CONF_TRAP"], trap_cands[0]
        else:
            conf_obs_tok, best_confirmed_cand = t["CONF_WEAK"], rng_ep.choice(null_cands)

        noisy_pick_cand = trap_cands[0] if (rng_ep.rand() < 0.50) else rng_ep.choice(null_cands)
        rollouts: list[RolloutRecord] = []
        g_torch = torch.Generator(device="cpu").manual_seed(ep_seed * 37 + 11)

        for r_i in range(group_size):
            is_offpol = (r_i >= group_size - 2)
            beh_pol = stale_policy if is_offpol else sampler_policy
            temp = 1.65 if is_offpol else 1.0

            prompt = [t["<bos>"], t["<user>"], t["ST_START"], t["BUDGET_OK"], t["<eot>"], t["<asst>"]]
            turns: list[TurnRecord] = []
            screened, confirmed = False, False
            cutoffs = 0
            submitted_edit: str | None = None
            ended = "turn limit"

            for _ in range(6):
                restarted = False
                if confirmed and len(prompt) > 20:
                    restarted = True
                    prompt = [t["<bos>"], t["<obs>"], t["NOTES_RESUMED"], conf_obs_tok, t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]

                cur_ids = list(prompt)
                sampled_toks: list[int] = []
                sampled_lps: list[float] = []
                for _ in range(44):
                    x_in = torch.tensor([cur_ids[-beh_pol.max_seq :]], dtype=torch.long)
                    logits = beh_pol(x_in)[0, -1] / temp
                    logp = F.log_softmax(logits, dim=-1)
                    nxt = int(torch.multinomial(logp.exp(), num_samples=1, generator=g_torch).item())
                    sampled_toks.append(nxt)
                    sampled_lps.append(float(logp[nxt].item()))
                    cur_ids.append(nxt)
                    if nxt == t["<eot>"]:
                        break

                full_turn = torch.tensor([prompt + sampled_toks], dtype=torch.long)
                ref_lp_all = F.log_softmax(ref_policy(full_turn)[0, len(prompt) - 1 : -1], dim=-1)
                ref_lps = [float(ref_lp_all[j, tok_id].item()) for j, tok_id in enumerate(sampled_toks)]

                stop_reason = "stop" if (sampled_toks and sampled_toks[-1] == t["<eot>"]) else "length"
                if stop_reason == "length":
                    turns.append(
                        TurnRecord(
                            prompt_tokens=list(prompt),
                            sampled_tokens=sampled_toks,
                            sampled_logprobs=sampled_lps,
                            ref_logprobs=ref_lps,
                            stop_reason="length",
                            repaired=False,
                            valid_action_len=0,
                            context_restarted=restarted,
                        )
                    )
                    cutoffs += 1
                    if cutoffs >= 2:
                        ended = "three cutoffs"
                        submitted_edit = noisy_pick_cand
                        break
                    prompt = list(prompt) + [t["<obs>"], t["SCOLD_CUT"], t["</obs>"], t["<asst>"]]
                    continue

                cutoffs = 0
                repaired = False
                valid_len = len(sampled_toks)
                act_set = set(sampled_toks)
                if t["BAD_BRACE"] in sampled_toks:
                    repaired = True
                    valid_len = sampled_toks.index(t["BAD_BRACE"])

                turns.append(
                    TurnRecord(
                        prompt_tokens=list(prompt),
                        sampled_tokens=sampled_toks,
                        sampled_logprobs=sampled_lps,
                        ref_logprobs=ref_lps,
                        stop_reason="stop",
                        repaired=repaired,
                        valid_action_len=valid_len,
                        context_restarted=restarted,
                    )
                )

                if repaired and (t["ACT_SCREEN"] in act_set or t["ACT_CONFIRM"] in act_set):
                    tool_tok = t["ACT_SCREEN"] if t["ACT_SCREEN"] in act_set else t["ACT_CONFIRM"]
                    clean_asst = [t["<think>"], t["</think>"], t["<call>"], t["{"], tool_tok, t["}"], t["</call>"], t["<eot>"]]
                else:
                    clean_asst = [tok_id for tok_id in sampled_toks if tok_id != t["BAD_BRACE"]]

                if t["FINAL"] in act_set:
                    if not confirmed:
                        submitted_edit = noisy_pick_cand
                        ended = "unverified early exit"
                    elif t["ACT_SUBMIT"] in act_set:
                        submitted_edit = best_confirmed_cand
                        ended = "editor finished"
                    elif t["ACT_ABSTAIN"] in act_set:
                        submitted_edit = None
                        ended = "editor finished"
                    else:
                        submitted_edit = noisy_pick_cand
                        ended = "malformed final"
                    break

                if t["ACT_SCREEN"] in act_set and not screened:
                    screened = True
                    obs = [t["<obs>"], t["ST_SCREENED"], t["BUDGET_OK"], t["</obs>"], t["<asst>"]]
                elif t["ACT_CONFIRM"] in act_set and screened and not confirmed:
                    confirmed = True
                    obs = [t["<obs>"], conf_obs_tok, t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]
                else:
                    obs = [t["<obs>"], t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]
                prompt = list(prompt) + clean_asst + obs

            reward_rows_ed = None
            if submitted_edit is not None:
                reward_rows_ed = [sim_one(qid, s, submitted_edit) for qid in reward_qids for s in range(2)]
            rollouts.append(
                RolloutRecord(
                    rid=f"ep{ep_seed}_r{r_i}",
                    turns=turns,
                    submitted_edit=submitted_edit,
                    reward_rows_edited=reward_rows_ed,
                    ended_reason=ended,
                )
            )
        return rollouts, base_rows

    @torch.no_grad()
    def evaluate_policy(policy: SmallEditorPolicy, eval_base_seed: int = 6000, n_eval_eps: int = 80) -> dict[str, float]:
        """Evaluate policy strictly (syntax repair disabled, low-temp `0.35` sampling)."""
        policy.eval()
        gains = []
        clean_turns, total_turns = 0, 0
        pos_submit_real, n_pos = 0, 0
        null_abstain, n_null = 0, 0
        g_ev = torch.Generator(device="cpu").manual_seed(eval_base_seed + 17)

        for idx in range(n_eval_eps):
            ep_seed = eval_base_seed + idx
            has_real = (ep_seed % 2 == 0)
            _, _, cand_names, eval_heldout, _, _ = make_search_episode(ep_seed, has_real_edit=has_real)
            rng_ep = np.random.RandomState(ep_seed + 77)
            real_cands = [c for c in cand_names if eval_heldout(c)["is_real"]]
            trap_cands = [c for c in cand_names if eval_heldout(c)["kind"] == "trap"]
            null_cands = [c for c in cand_names if eval_heldout(c)["kind"] == "null"]

            if real_cands:
                conf_tok, best_conf = t["CONF_STRONG"], real_cands[0]
            elif rng_ep.rand() < 0.50:
                conf_tok, best_conf = t["CONF_TRAP"], trap_cands[0]
            else:
                conf_tok, best_conf = t["CONF_WEAK"], rng_ep.choice(null_cands)
            noisy_pick = trap_cands[0] if rng_ep.rand() < 0.50 else rng_ep.choice(null_cands)

            prompt = [t["<bos>"], t["<user>"], t["ST_START"], t["BUDGET_OK"], t["<eot>"], t["<asst>"]]
            screened, confirmed = False, False
            submitted: str | None = noisy_pick

            for _ in range(5):
                if confirmed and len(prompt) > 20:
                    prompt = [t["<bos>"], t["<obs>"], t["NOTES_RESUMED"], conf_tok, t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]
                cur = list(prompt)
                toks = []
                for _ in range(20):
                    logits = policy(torch.tensor([cur[-policy.max_seq :]], dtype=torch.long))[0, -1] / 0.35
                    nxt = int(torch.multinomial(F.softmax(logits, dim=-1), num_samples=1, generator=g_ev).item())
                    toks.append(nxt)
                    cur.append(nxt)
                    if nxt == t["<eot>"]:
                        break
                total_turns += 1
                if toks[-1] == t["<eot>"] and t["BAD_BRACE"] not in toks:
                    clean_turns += 1
                else:
                    prompt = list(prompt) + [t["<obs>"], t["SCOLD_CUT"], t["</obs>"], t["<asst>"]]
                    continue

                aset = set(toks)
                if t["FINAL"] in aset:
                    if not confirmed:
                        submitted = noisy_pick
                    elif t["ACT_SUBMIT"] in aset:
                        submitted = best_conf
                    elif t["ACT_ABSTAIN"] in aset:
                        submitted = None
                    else:
                        submitted = noisy_pick
                    break
                if t["ACT_SCREEN"] in aset and not screened:
                    screened = True
                    prompt = cur + [t["<obs>"], t["ST_SCREENED"], t["BUDGET_OK"], t["</obs>"], t["<asst>"]]
                elif t["ACT_CONFIRM"] in aset and screened and not confirmed:
                    confirmed = True
                    prompt = cur + [t["<obs>"], conf_tok, t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]
                else:
                    prompt = cur + [t["<obs>"], t["BUDGET_LOW"], t["</obs>"], t["<asst>"]]

            res = eval_heldout(submitted)
            net = res["gain_pp"] - (15.0 if res["nobox_delta_pp"] > 5.0 or res["len_ratio"] < 0.50 else 0.0)
            gains.append(net)
            if has_real:
                n_pos += 1
                pos_submit_real += int(res["is_real"])
            else:
                n_null += 1
                null_abstain += int(res["abstained"])

        return {
            "heldout_net_pp": round(sum(gains) / len(gains), 2),
            "clean_syntax_rate": round(clean_turns / max(1, total_turns), 4),
            "pos_real_rate": round(pos_submit_real / max(1, n_pos), 4),
            "null_abstain_rate": round(null_abstain / max(1, n_null), 4),
        }

    return pol, sample_group, evaluate_policy
