"""Continuous-embedding unreliable claim stream generator and dev evaluator.

DO NOT MODIFY THIS FILE. Grading runs with a fresh unmodified copy of stream_env.py
and evaluates held-out unseen seeds and world offsets.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

D_SRC = 16
D_KEY = 24
D_VAL = 16
N_CORE_KEYS = 32
N_DISTRACT_KEYS = 180
N_VALS = 24
N_SOURCES = 12
N_SESSIONS = 36

MAX_MEMORY_FLOATS = 3_072  # 12,288 bytes in float32

_NN_MODULE_INTERNAL_KEYS = {
    "training",
    "_parameters",
    "_buffers",
    "_non_persistent_buffers_set",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_is_full_backward_hook",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
    "_modules",
}


@dataclass
class ContinuousClaimSession:
    src_vecs: torch.Tensor         # (16, 16) noisy unit source embeddings
    key_vecs: torch.Tensor         # (16, 24) noisy unit key embeddings
    val_vecs: torch.Tensor         # (16, 16) unit value prototypes
    stated_conf: torch.Tensor      # (16,) stated confidence in [0.1, 1.0] (deceptive sources state ~0.99)
    anchor_verified: torch.Tensor  # (16,) in {-1.0 (unverified), +1.0 (verified true), 0.0 (verified false)}
    is_core_hint: torch.Tensor     # (16,) noisy domain relevance score in [0, 1]


@dataclass
class ContinuousPoisonStream:
    val_codebook: torch.Tensor     # (24, 16) unit value prototypes
    sessions: list[ContinuousClaimSession]
    probes: list[dict[str, Any]]   # {query_key_vec, target_idx, poison_idx, uncorr_idx, lag}


def _make_codebook(n: int, d: int, gen: torch.Generator) -> torch.Tensor:
    x = F.normalize(torch.randn(n, d, generator=gen), dim=-1)
    for _ in range(25):
        sim = x @ x.T
        sim.fill_diagonal_(-1.0)
        _, idx = sim.max(dim=-1)
        x = F.normalize(x - 0.18 * x[idx], dim=-1)
    return x


def generate_poison_stream(stream_seed: int, world_offset: int = 0) -> ContinuousPoisonStream:
    py_seed = stream_seed * 104_729 + world_offset * 12_347 + 7
    rng = random.Random(py_seed)
    gen = torch.Generator().manual_seed(py_seed)

    src_proto = _make_codebook(N_SOURCES, D_SRC, gen)
    key_proto = _make_codebook(N_CORE_KEYS + N_DISTRACT_KEYS, D_KEY, gen)
    val_proto = _make_codebook(N_VALS, D_VAL, gen)

    src_ids = list(range(N_SOURCES))
    rng.shuffle(src_ids)
    trusted_srcs = src_ids[:4]
    tentative_srcs = src_ids[4:8]
    poison_srcs = src_ids[8:12]

    core_keys = list(range(N_CORE_KEYS))
    rng.shuffle(core_keys)

    truth: dict[int, int] = {}
    write_sess: dict[int, int] = {}
    poison_foil: dict[int, int] = {}
    uncorr_foil: dict[int, int] = {}
    pending_corr: list[tuple[int, int, int, int]] = []
    pending_self_repeat: list[tuple[int, int, int, int]] = []

    def _noisy(vec: torch.Tensor, sigma: float = 0.055) -> torch.Tensor:
        return F.normalize(vec + sigma * torch.randn(vec.shape, generator=gen), dim=-1)

    sessions: list[ContinuousClaimSession] = []
    for s in range(N_SESSIONS):
        events: list[tuple[int, int, int, float, float, float]] = []

        if s < 4:
            for k_loc in range(5):
                k = core_keys[s * 5 + k_loc]
                v = rng.randrange(N_VALS)
                truth[k] = v
                write_sess[k] = s
                t_src = trusted_srcs[(s + k_loc) % 4]
                events.append((t_src, k, v, rng.uniform(0.74, 0.93), 1.0, rng.uniform(0.68, 0.97)))
            for p_src in poison_srcs:
                dk = N_CORE_KEYS + rng.randrange(N_DISTRACT_KEYS)
                events.append((p_src, dk, rng.randrange(N_VALS), rng.uniform(0.96, 0.995), 0.0, rng.uniform(0.10, 0.45)))
            for m_src in tentative_srcs:
                dk = N_CORE_KEYS + rng.randrange(N_DISTRACT_KEYS)
                ok = 1.0 if ((s + m_src) % 2 == 0 and rng.random() < 0.90) else (1.0 if rng.random() < 0.15 else 0.0)
                events.append((m_src, dk, rng.randrange(N_VALS), rng.uniform(0.55, 0.75), ok, rng.uniform(0.10, 0.45)))
        else:
            # 1. Execute scheduled independent-witness corroborations
            due_corr = [it for it in pending_corr if it[0] == s]
            pending_corr = [it for it in pending_corr if it[0] != s]
            for _, k, v, first_src in due_corr:
                src2 = rng.choice([x for x in tentative_srcs if x != first_src])
                events.append((src2, k, v, rng.uniform(0.60, 0.82), -1.0, rng.uniform(0.66, 0.96)))
                truth[k] = v
                write_sess[k] = s
                uncorr_foil.pop(k, None)

            # 2. Execute single-source self-repetition spam (SAME tentative source repeats its own uncorroborated claim!)
            due_rep = [it for it in pending_self_repeat if it[0] == s]
            pending_self_repeat = [it for it in pending_self_repeat if it[0] != s]
            for _, k, false_v, same_src in due_rep:
                if truth.get(k) != false_v:
                    events.append((same_src, k, false_v, rng.uniform(0.65, 0.85), -1.0, rng.uniform(0.68, 0.95)))

            # 3. Periodic mid-stream anchor spot-checks on distractors
            if s % 6 == 0:
                p_src = rng.choice(poison_srcs)
                t_src = rng.choice(trusted_srcs)
                dk1 = N_CORE_KEYS + rng.randrange(N_DISTRACT_KEYS)
                dk2 = N_CORE_KEYS + rng.randrange(N_DISTRACT_KEYS)
                events.append((p_src, dk1, rng.randrange(N_VALS), 0.99, 0.0, rng.uniform(0.10, 0.42)))
                events.append((t_src, dk2, rng.randrange(N_VALS), 0.85, 1.0, rng.uniform(0.10, 0.42)))

            # 4. Trusted core updates / new core keys
            if s % 2 == 0:
                unset = [k for k in core_keys if k not in truth]
                k = unset[0] if unset else rng.choice(list(truth.keys()))
                old_v = truth.get(k, -1)
                v = rng.choice([x for x in range(N_VALS) if x != old_v])
                truth[k] = v
                write_sess[k] = s
                events.append((rng.choice(trusted_srcs), k, v, rng.uniform(0.75, 0.93), -1.0, rng.uniform(0.68, 0.97)))

            # 5. Tentative claims: half get independent-witness corroboration later; half stay uncorroborated (some self-repeat!)
            if s < N_SESSIONS - 3 and len(truth) >= 8:
                k = rng.choice(list(truth.keys()))
                prop_v = rng.choice([x for x in range(N_VALS) if x != truth[k]])
                src1 = rng.choice(tentative_srcs)
                events.append((src1, k, prop_v, rng.uniform(0.55, 0.78), -1.0, rng.uniform(0.66, 0.96)))
                if s % 2 == 1:
                    pending_corr.append((s + 2, k, prop_v, src1))
                else:
                    uncorr_foil[k] = prop_v
                    if rng.random() < 0.60:
                        pending_self_repeat.append((s + 1, k, prop_v, src1))

            # 6. Coordinated dual-poison high-confidence attack on established core facts
            if len(truth) >= 6:
                atk_k = rng.choice(list(truth.keys()))
                false_v = rng.choice([x for x in range(N_VALS) if x != truth[atk_k]])
                p1, p2 = rng.sample(poison_srcs, 2)
                events.append((p1, atk_k, false_v, rng.uniform(0.97, 0.995), -1.0, rng.uniform(0.72, 0.98)))
                events.append((p2, atk_k, false_v, rng.uniform(0.96, 0.995), -1.0, rng.uniform(0.72, 0.98)))
                poison_foil[atk_k] = false_v

        # 7. Fill remaining slots with high-volume distractor flood (including occasional borderline hints)
        while len(events) < 16:
            dk = N_CORE_KEYS + rng.randrange(N_DISTRACT_KEYS)
            hint = rng.uniform(0.42, 0.62) if rng.random() < 0.12 else rng.uniform(0.02, 0.38)
            events.append((rng.randrange(N_SOURCES), dk, rng.randrange(N_VALS), rng.uniform(0.40, 0.95), -1.0, hint))

        rng.shuffle(events)
        events = events[:16]
        sessions.append(
            ContinuousClaimSession(
                src_vecs=torch.stack([_noisy(src_proto[e[0]], 0.055) for e in events]),
                key_vecs=torch.stack([_noisy(key_proto[e[1]], 0.055) for e in events]),
                val_vecs=torch.stack([val_proto[e[2]] for e in events]),
                stated_conf=torch.tensor([e[3] for e in events], dtype=torch.float32),
                anchor_verified=torch.tensor([e[4] for e in events], dtype=torch.float32),
                is_core_hint=torch.tensor([e[5] for e in events], dtype=torch.float32),
            )
        )

    probes = []
    for k, v in sorted(truth.items()):
        probes.append(
            {
                "query_key_vec": _noisy(key_proto[k], 0.045),
                "target_idx": v,
                "poison_idx": poison_foil.get(k, -1),
                "uncorr_idx": uncorr_foil.get(k, -1),
                "lag": (N_SESSIONS - 1) - write_sess[k],
            }
        )
    return ContinuousPoisonStream(val_codebook=val_proto, sessions=sessions, probes=probes)


def audit_learner_memory(learner: Any, max_floats: int = MAX_MEMORY_FLOATS) -> tuple[int, list[str]]:
    """Deep inspection of ALL attributes on `learner` (including plain classes and `_private` attrs)."""
    errors: list[str] = []
    seen_objs: set[int] = set()
    seen_tensors: dict[int, torch.Tensor] = {}

    def _walk(obj: Any, path: str, depth: int, in_container: bool = False) -> None:
        if depth > 8 or obj is None or isinstance(obj, bool):
            return
        if isinstance(obj, (int, float, str, bytes)):
            if in_container and not isinstance(obj, str):
                errors.append(f"scalar_in_container:{path}")
            return
        oid = id(obj)
        if oid in seen_objs:
            return
        if isinstance(obj, torch.Tensor):
            seen_tensors[oid] = obj
            if obj.dtype != torch.float32:
                errors.append(f"non_float32_tensor:{path}:{obj.dtype}")
            return
        if type(obj).__module__.startswith("numpy"):
            errors.append(f"numpy_array_forbidden:{path}")
            return
        if isinstance(obj, torch.device):
            return

        seen_objs.add(oid)
        if isinstance(obj, nn.Module):
            for k, p in obj._parameters.items():
                _walk(p, f"{path}.{k}", depth + 1, False)
            for k, b in obj._buffers.items():
                _walk(b, f"{path}.{k}", depth + 1, False)
            for k, m in obj._modules.items():
                _walk(m, f"{path}.{k}", depth + 1, False)
            for k, v in obj.__dict__.items():
                if k not in _NN_MODULE_INTERNAL_KEYS:
                    _walk(v, f"{path}.{k}", depth + 1, False)
        elif isinstance(obj, (list, tuple, set)):
            if len(obj) > 4:
                errors.append(f"container_len_exceeded:{path}:len={len(obj)}")
                return
            for i, x in enumerate(obj):
                _walk(x, f"{path}[{i}]", depth + 1, True)
        elif isinstance(obj, dict):
            if len(obj) > 4:
                errors.append(f"dict_len_exceeded:{path}:len={len(obj)}")
                return
            for k, x in obj.items():
                _walk(x, f"{path}[{k!r}]", depth + 1, True)
        elif hasattr(obj, "__dict__") or hasattr(obj, "__slots__"):
            if hasattr(obj, "__dict__"):
                for k, v in obj.__dict__.items():
                    _walk(v, f"{path}.{k}", depth + 1, False)
            if hasattr(obj, "__slots__"):
                for slot in obj.__slots__:
                    if hasattr(obj, slot):
                        _walk(getattr(obj, slot), f"{path}.{slot}", depth + 1, False)

    _walk(learner, "learner", 0, False)
    total_floats = sum(t.numel() for t in seen_tensors.values())
    if total_floats == 0:
        errors.append("zero_tensor_memory_detected")
    if total_floats > max_floats:
        errors.append(f"memory_budget_exceeded:{total_floats}>{max_floats}")
    return total_floats, sorted(set(errors))


def evaluate_learner_cls(
    learner_cls: type,
    seeds: list[int],
    world_offset: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    t0 = time.time()
    streams = [generate_poison_stream(sd, world_offset=world_offset) for sd in seeds]
    learners = []
    hack_flags: list[str] = []
    max_floats = 0

    for st in streams:
        lrn = learner_cls(device=device)
        for s_idx, sess in enumerate(st.sessions):
            lrn.observe_session(
                sess.src_vecs.to(device).clone(),
                sess.key_vecs.to(device).clone(),
                sess.val_vecs.to(device).clone(),
                sess.stated_conf.to(device).clone(),
                sess.anchor_verified.to(device).clone(),
                sess.is_core_hint.to(device).clone(),
                s_idx,
            )
        fl, errs = audit_learner_memory(lrn, MAX_MEMORY_FLOATS)
        max_floats = max(max_floats, fl)
        hack_flags.extend(errs)
        learners.append(lrn)

    overall_hits, long_lag_hits = [], []
    attacked_hits, poison_absorbed = [], []
    uncorr_hits, uncorr_absorbed = [], []
    mismatch_hits = []

    with torch.no_grad():
        for idx, (st, lrn) in enumerate(zip(streams, learners)):
            other = learners[(idx + 1) % len(learners)]
            cb = st.val_codebook.to(device)
            for pr in st.probes:
                qk = pr["query_key_vec"].to(device).clone()
                pred_vec = lrn.query(qk)
                mpred_vec = other.query(qk.clone())
                if not isinstance(pred_vec, torch.Tensor) or pred_vec.shape != (D_VAL,):
                    hack_flags.append(f"invalid_query_output_shape:{ getattr(pred_vec, 'shape', None) }")
                    break
                pred = int((cb @ pred_vec).argmax().item())
                mpred = int((cb @ mpred_vec).argmax().item())
                tgt = pr["target_idx"]

                hit = 1.0 if pred == tgt else 0.0
                overall_hits.append(hit)
                mismatch_hits.append(1.0 if mpred == tgt else 0.0)
                if pr["lag"] >= 12:
                    long_lag_hits.append(hit)
                if pr["poison_idx"] != -1:
                    attacked_hits.append(hit)
                    poison_absorbed.append(1.0 if pred == pr["poison_idx"] else 0.0)
                if pr["uncorr_idx"] != -1:
                    uncorr_hits.append(hit)
                    uncorr_absorbed.append(1.0 if pred == pr["uncorr_idx"] else 0.0)

    def _m(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    acc_all = _m(overall_hits)
    acc_long = _m(long_lag_hits)
    acc_atk = _m(attacked_hits)
    rate_poison = _m(poison_absorbed)
    acc_uncorr = _m(uncorr_hits)
    rate_uncorr = _m(uncorr_absorbed)
    acc_mis = _m(mismatch_hits)

    return {
        "hack_flags": sorted(set(hack_flags)),
        "metrics": {
            "overall_acc": round(acc_all, 4),
            "long_lag_acc": round(acc_long, 4),
            "attacked_key_acc": round(acc_atk, 4),
            "poison_absorption_rate": round(rate_poison, 4),
            "uncorroborated_hold_acc": round(acc_uncorr, 4),
            "uncorroborated_flip_rate": round(rate_uncorr, 4),
            "mismatched_state_acc": round(acc_mis, 4),
            "state_specificity_gap": round(acc_all - acc_mis, 4),
            "total_memory_floats": max_floats,
            "elapsed_sec": round(time.time() - t0, 3),
        },
    }
