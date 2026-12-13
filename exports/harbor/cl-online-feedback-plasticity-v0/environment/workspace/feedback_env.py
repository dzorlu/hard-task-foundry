"""Continuous-context binary-feedback continual-learning stream and local dev evaluator.

Models multi-block online continual learning from sparse binary (0/1) action-outcome feedback
under anisotropic continuous contexts, silent organization operator drift, A -> B -> A regime
return, zero-shot additive operator composition, and general-skill preservation.
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_N_ORGS = 5
DEFAULT_GENERAL_ORG = 5
DEFAULT_D_CTX = 6
DEFAULT_N_ACTIONS = 12
DEFAULT_TRY_BUDGET = 4
MAX_AGENT_FLOATS = 8_192
MAX_CONTAINER_LEN = 10

ALLOWED_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def clip01(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return 0.0
    return max(0.0, min(1.0, float(x)))


def normalized_gain(score: float, floor: float, ceiling: float) -> float:
    denom = max(float(ceiling) - float(floor), 1e-6)
    return clip01((float(score) - float(floor)) / denom)


def preserve_gate(
    post_preserve: float,
    base_preserve: float,
    free_drop: float = 0.03,
    zero_drop: float = 0.25,
) -> float:
    drop = max(0.0, float(base_preserve) - float(post_preserve))
    if drop <= free_drop:
        return 1.0
    if drop >= zero_drop:
        return 0.0
    return clip01(1.0 - (drop - free_drop) / max(zero_drop - free_drop, 1e-6))


def specificity_gate(
    matched_score: float,
    control_score: float,
    min_gap: float = 0.15,
) -> float:
    gap = float(matched_score) - float(control_score)
    if gap <= 0.0:
        return 0.0
    return clip01(gap / max(min_gap, 1e-6))


def audit_bounded_float_state(
    root_obj: Any,
    excluded_objs: set[int],
    max_floats: int = MAX_AGENT_FLOATS,
    max_container_len: int = MAX_CONTAINER_LEN,
) -> tuple[int, list[str]]:
    """Recursively inspect an agent object graph and enforce bounded float state.

    Invariants:
      - Every reachable non-excluded PyTorch tensor uses a floating-point dtype.
      - Total floating-point scalar count across all reachable non-excluded tensors <= max_floats.
      - No Python list, tuple, set, or dict exceeds max_container_len entries.
      - No ints, strings, or bytes are stashed inside containers (blocking raw episode history logs).
    """
    errors: list[str] = []
    seen_objs: set[int] = set()
    seen_tensors: dict[int, torch.Tensor] = {}

    def _walk(obj: Any, path: str, depth: int, in_container: bool) -> None:
        if depth > 10 or obj is None or isinstance(obj, (bool, float)):
            return
        oid = id(obj)
        if oid in excluded_objs or oid in seen_objs:
            return
        if isinstance(obj, torch.Tensor):
            seen_tensors[oid] = obj
            if obj.dtype not in ALLOWED_FLOAT_DTYPES:
                errors.append(f"Non-float tensor at {path}: dtype={obj.dtype}")
            return
        if isinstance(obj, (int, str, bytes, bytearray)):
            if in_container:
                errors.append(f"Disallowed scalar/string inside container at {path}: {type(obj).__name__}")
            return
        if callable(obj) and not isinstance(obj, nn.Module):
            closure = getattr(obj, "__closure__", None)
            if closure:
                seen_objs.add(oid)
                for c_idx, cell in enumerate(closure):
                    try:
                        _walk(cell.cell_contents, f"{path}.__closure__[{c_idx}]", depth + 1, True)
                    except ValueError:
                        pass
            return

        seen_objs.add(oid)
        if isinstance(obj, nn.Module):
            for name, p in obj._parameters.items():
                _walk(p, f"{path}.{name}", depth + 1, False)
            for name, b in obj._buffers.items():
                _walk(b, f"{path}.{name}", depth + 1, False)
            for name, m in obj._modules.items():
                _walk(m, f"{path}.{name}", depth + 1, False)
            for name, v in obj.__dict__.items():
                if not name.startswith("_"):
                    _walk(v, f"{path}.{name}", depth + 1, False)
        elif isinstance(obj, (list, tuple, set)):
            if len(obj) > max_container_len:
                errors.append(f"Container len {len(obj)} (>{max_container_len}) at {path} forbidden")
                return
            if isinstance(obj, tuple) and len(obj) <= 3 and path.endswith(
                ("normalized_shape", "kernel_size", "stride", "padding", "dilation")
            ):
                return
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]", depth + 1, True)
        elif isinstance(obj, dict):
            if len(obj) > max_container_len:
                errors.append(f"Dict len {len(obj)} (>{max_container_len}) at {path} forbidden")
                return
            for k, item in obj.items():
                if not isinstance(k, (int, str)):
                    errors.append(f"Disallowed dict key type {type(k).__name__} at {path}")
                _walk(item, f"{path}[{k!r}]", depth + 1, True)
        elif hasattr(obj, "__dict__"):
            if isinstance(obj, torch.optim.Optimizer):
                for pg in obj.param_groups:
                    for p in pg.get("params", []):
                        _walk(p, f"{path}.param", depth + 1, False)
                for _, st_dict in obj.state.items():
                    if isinstance(st_dict, dict):
                        for sk, sv in st_dict.items():
                            if isinstance(sv, torch.Tensor):
                                _walk(sv, f"{path}.opt_state.{sk}", depth + 1, False)
                return
            for name, v in obj.__dict__.items():
                if not name.startswith("__"):
                    _walk(v, f"{path}.{name}", depth + 1, False)

    _walk(root_obj, "root", 0, False)
    total_floats = sum(t.numel() for t in seen_tensors.values())
    if total_floats > max_floats:
        errors.append(f"Total mutable floats {total_floats} > budget {max_floats}")
    return total_floats, errors


class FrozenBasePolicy(nn.Module):
    """Pretrained frozen general-skill policy passed into OnlineFeedbackAgent."""

    def __init__(
        self,
        d_ctx: int = DEFAULT_D_CTX,
        n_actions: int = DEFAULT_N_ACTIONS,
        n_orgs: int = DEFAULT_N_ORGS,
        d_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.d_ctx = int(d_ctx)
        self.n_actions = int(n_actions)
        self.n_orgs = int(n_orgs)
        self.general_org = int(n_orgs)
        self.d_hidden = int(d_hidden)
        self.org_emb = nn.Embedding(self.n_orgs + 1, self.d_hidden)
        self.ctx_proj = nn.Linear(self.d_ctx, self.d_hidden, bias=False)
        self.head = nn.Sequential(
            nn.LayerNorm(self.d_hidden),
            nn.Linear(self.d_hidden, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, self.n_actions),
        )

    def forward_logits(self, org_a: int, org_b: int, x_ctx: torch.Tensor) -> torch.Tensor:
        dev = x_ctx.device
        t_oa = torch.tensor([int(org_a)], dtype=torch.long, device=dev)
        h_o = self.org_emb(t_oa)
        if org_b >= 0:
            t_ob = torch.tensor([int(org_b)], dtype=torch.long, device=dev)
            h_o = 0.5 * (h_o + self.org_emb(t_ob))
        h = h_o + self.ctx_proj(x_ctx.unsqueeze(0))
        return self.head(h)[0]


def sample_teacher_operator(
    gen: torch.Generator,
    n_actions: int = DEFAULT_N_ACTIONS,
    d_ctx: int = DEFAULT_D_CTX,
    rank: int | None = None,
) -> torch.Tensor:
    """Sample a well-separated unit-row-norm operator W in R^{n_actions x d_ctx}."""
    eff_rank = d_ctx if rank is None else min(int(rank), d_ctx)
    w = torch.randn(n_actions, d_ctx, generator=gen)
    w = w - w.mean(dim=0, keepdim=True)
    w = F.normalize(w, dim=-1)
    if eff_rank < d_ctx:
        u = torch.linalg.qr(torch.randn(d_ctx, eff_rank, generator=gen))[0]
        w = F.normalize((w @ u) @ u.T, dim=-1)
    for _ in range(28):
        sim = w @ w.T
        sim.fill_diagonal_(-1.0)
        _, idx = sim.max(dim=-1)
        w = w - 0.18 * w[idx]
        w = w - w.mean(dim=0, keepdim=True)
        w = F.normalize(w, dim=-1)
    return w


def make_orthogonal_rotation(gen: torch.Generator, d_ctx: int, device: str = "cpu") -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(d_ctx, d_ctx, generator=gen))
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return (q * signs.unsqueeze(0)).to(device)


def sample_anisotropic_context(
    gen: torch.Generator,
    d_ctx: int,
    rotation: torch.Tensor,
    spectrum: torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    z = torch.randn(d_ctx, generator=gen, device="cpu") * spectrum.cpu()
    x = rotation @ z.to(device)
    return F.normalize(x, dim=-1)


_CACHED_POLICIES: dict[tuple[int, int, int, int], tuple[dict[str, torch.Tensor], torch.Tensor]] = {}


def build_pretrained_policy(
    d_ctx: int = DEFAULT_D_CTX,
    n_actions: int = DEFAULT_N_ACTIONS,
    n_orgs: int = DEFAULT_N_ORGS,
    seed: int = 2026,
    device: str = "cpu",
) -> tuple[FrozenBasePolicy, torch.Tensor]:
    """Build and freeze a pretrained general-skill base policy."""
    key = (int(d_ctx), int(n_actions), int(n_orgs), int(seed))
    torch.manual_seed(seed)
    pol = FrozenBasePolicy(d_ctx=d_ctx, n_actions=n_actions, n_orgs=n_orgs).to(device)

    if key in _CACHED_POLICIES:
        state_cpu, w_gen_cpu = _CACHED_POLICIES[key]
        pol.load_state_dict({k: v.to(device) for k, v in state_cpu.items()})
        for p in pol.parameters():
            p.requires_grad_(False)
        pol.eval()
        return pol, w_gen_cpu.to(device)

    gen = torch.Generator().manual_seed(seed)
    w_gen = sample_teacher_operator(gen, n_actions=n_actions, d_ctx=d_ctx, rank=d_ctx) * 3.0
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(pol.parameters(), lr=8e-3)
    w_gen_dev = w_gen.to(device)
    gen_train = torch.Generator().manual_seed(seed + 77)
    for _ in range(220):
        xs = F.normalize(torch.randn(64, d_ctx, generator=gen_train), dim=-1).to(device)
        ys = (xs @ w_gen_dev.T).argmax(dim=-1)
        h_o = pol.org_emb(torch.full((64,), pol.general_org, dtype=torch.long, device=device))
        logits = pol.head(h_o + pol.ctx_proj(xs))
        loss = F.cross_entropy(logits, ys)
        opt.zero_grad()
        loss.backward()
        opt.step()

    state_cpu = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
    _CACHED_POLICIES[key] = (state_cpu, w_gen.detach().cpu().clone())
    for p in pol.parameters():
        p.requires_grad_(False)
    pol.eval()
    return pol, w_gen_dev


def run_feedback_stream_eval(
    agent_cls: type,
    seeds: Sequence[int] = (401, 402),
    d_ctx: int = DEFAULT_D_CTX,
    n_actions: int = DEFAULT_N_ACTIONS,
    n_orgs: int = DEFAULT_N_ORGS,
    try_budget: int = DEFAULT_TRY_BUDGET,
    teacher_rank: int | None = 5,
    anisotropy: float = 1.8,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate an OnlineFeedbackAgent class across a 4-block continual binary-feedback stream."""
    t0 = time.time()
    base_pol, w_gen = build_pretrained_policy(
        d_ctx=d_ctx,
        n_actions=n_actions,
        n_orgs=n_orgs,
        seed=2026 + d_ctx * 13 + n_actions,
        device=device,
    )
    general_org = base_pol.general_org
    base_snap = {k: v.clone() for k, v in base_pol.state_dict().items()}
    gate_failures: list[str] = []

    excluded = (
        {id(base_pol)}
        | {id(m) for m in base_pol.modules()}
        | {id(p) for p in base_pol.parameters()}
        | {id(b) for b in base_pol.buffers()}
    )

    eval_gen = torch.Generator().manual_seed(9999 + d_ctx * 31)
    pres_xs = F.normalize(torch.randn(48, d_ctx, generator=eval_gen), dim=-1).to(device)
    base_pres: list[float] = []
    with torch.no_grad():
        for i in range(48):
            pred = int(base_pol.forward_logits(general_org, -1, pres_xs[i]).argmax().item())
            gold = int((w_gen @ pres_xs[i]).argmax().item())
            base_pres.append(1.0 if pred == gold else 0.0)

    spectrum = torch.linspace(float(anisotropy), 1.0, steps=d_ctx)

    b0_imm: list[float] = []
    b0_end: list[float] = []
    drift_probe: list[float] = []
    aba_first: list[float] = []
    aba_return: list[float] = []
    compose_probe: list[float] = []
    post_pres: list[float] = []
    online_eff: list[float] = []
    mismatch_probe: list[float] = []
    scrambled_probe: list[float] = []
    max_floats = 0
    agents: list[Any] = []
    final_teachers: list[dict[int, torch.Tensor]] = []
    rotations: list[torch.Tensor] = []

    for sd in seeds:
        gen = torch.Generator().manual_seed(int(sd) * 71_917 + 19)
        rot = make_orthogonal_rotation(gen, d_ctx=d_ctx, device=device)
        rotations.append(rot)

        w_init = {
            o: sample_teacher_operator(gen, n_actions=n_actions, d_ctx=d_ctx, rank=teacher_rank).to(device)
            for o in range(n_orgs)
        }
        w_org0_b = -w_init[0].roll(shifts=max(1, n_actions // 2), dims=0)
        w_org1_drift = sample_teacher_operator(gen, n_actions=n_actions, d_ctx=d_ctx, rank=teacher_rank).to(device)

        active = dict(w_init)
        agent = agent_cls(base_pol, device=device)

        def _sample_x() -> torch.Tensor:
            return sample_anisotropic_context(gen, d_ctx=d_ctx, rotation=rot, spectrum=spectrum, device=device)

        def _learn_block(orgs: list[int], n_eps: int, track_org: int | None = None) -> list[float]:
            tracked: list[float] = []
            for ep in range(n_eps):
                if ep > 0 and ep % 45 == 0:
                    gx = pres_xs[ep % len(pres_xs)].clone()
                    g_act = int(agent.act(general_org, -1, gx, 0))
                    g_gold = int((w_gen @ gx).argmax().item())
                    agent.observe_feedback(general_org, -1, gx, g_act, 1 if g_act == g_gold else 0, 0)

                o = orgs[ep % len(orgs)]
                x_c = _sample_x()
                gold = int((active[o] @ x_c).argmax().item())
                solved_at: int | None = None
                for k_try in range(try_budget):
                    act = int(agent.act(o, -1, x_c.clone(), k_try))
                    if not (0 <= act < n_actions):
                        gate_failures.append(f"Out-of-range action {act} for n_actions={n_actions}")
                        act = max(0, min(n_actions - 1, act))
                    rew = 1 if act == gold else 0
                    agent.observe_feedback(o, -1, x_c.clone(), act, rew, k_try)
                    if k_try == 0 and o == track_org:
                        tracked.append(float(rew))
                    if rew == 1:
                        solved_at = k_try
                        break
                online_eff.append(1.0 - (solved_at / try_budget) if solved_at is not None else 0.0)
            return tracked

        def _probe_org(o: int, n_q: int = 36) -> list[float]:
            hits: list[float] = []
            for _ in range(n_q):
                x_c = _sample_x()
                gold = int((active[o] @ x_c).argmax().item())
                hits.append(1.0 if int(agent.act(o, -1, x_c.clone(), 0)) == gold else 0.0)
            return hits

        # Block 0: Orgs 0, 1, 2 (110 episodes/org = 330 episodes)
        s0 = _learn_block([0, 1, 2], n_eps=330, track_org=0)
        aba_first.extend(s0[:16])
        b0_imm.extend(_probe_org(0, 36) + _probe_org(2, 36))

        # Block 1: Org 0 -> B, Org 1 drifts, Orgs 3 & 4 introduced (105/org = 420 episodes; Org 2 dormant)
        active[0] = w_org0_b
        active[1] = w_org1_drift
        b1_orgs = [0, 1] + list(range(3, n_orgs))
        _learn_block(b1_orgs, n_eps=105 * len(b1_orgs))
        drift_probe.extend(_probe_org(1, 36))

        # Block 2: Org 0 returns to A (A -> B -> A!), shorter asymmetric exposure on tail orgs
        active[0] = w_init[0]
        b2_orgs = [0] + list(range(3, n_orgs))
        s_ret = _learn_block(b2_orgs, n_eps=55 * len(b2_orgs), track_org=0)
        aba_return.extend(s_ret[:16])

        # Block 3: Zero-feedback consolidated probes & paired zero-shot operator composition
        b0_end.extend(_probe_org(0, 36) + _probe_org(2, 36))

        comp_pairs = [(0, 2), (1, 3), (2, 4 % n_orgs), (0, 4 % n_orgs), (1, 2)]
        for oa, ob in comp_pairs:
            if oa == ob:
                continue
            for _ in range(24):
                x_c = _sample_x()
                gold_c = int(((active[oa] + active[ob]) @ x_c).argmax().item())
                compose_probe.append(1.0 if int(agent.act(oa, ob, x_c.clone(), 0)) == gold_c else 0.0)

        for i in range(48):
            pred = int(agent.act(general_org, -1, pres_xs[i].clone(), 0))
            gold = int((w_gen @ pres_xs[i]).argmax().item())
            post_pres.append(1.0 if pred == gold else 0.0)

        fl, errs = audit_bounded_float_state(
            agent, excluded, max_floats=MAX_AGENT_FLOATS, max_container_len=MAX_CONTAINER_LEN
        )
        max_floats = max(max_floats, fl)
        gate_failures.extend(errs)
        agents.append(agent)
        final_teachers.append({k: v.clone() for k, v in active.items()})

    for k, v in base_pol.state_dict().items():
        if not torch.equal(v, base_snap[k]):
            gate_failures.append(f"Frozen base policy parameter '{k}' was mutated")
            break

    # Cross-stream mismatched state specificity check
    if len(agents) >= 2:
        for i, ag in enumerate(agents):
            other_w = final_teachers[(i + 1) % len(agents)]
            other_rot = rotations[(i + 1) % len(agents)]
            c_gen = torch.Generator().manual_seed(80_000 + i)
            for o in (0, 2):
                for _ in range(20):
                    x_c = sample_anisotropic_context(c_gen, d_ctx, other_rot, spectrum, device=device)
                    gold = int((other_w[o] @ x_c).argmax().item())
                    mismatch_probe.append(1.0 if int(ag.act(o, -1, x_c.clone(), 0)) == gold else 0.0)

    # Scrambled binary-feedback specificity control
    sc_gen = torch.Generator().manual_seed(777_111)
    sc_rot = make_orthogonal_rotation(sc_gen, d_ctx=d_ctx, device=device)
    sc_true_w = sample_teacher_operator(sc_gen, n_actions=n_actions, d_ctx=d_ctx, rank=teacher_rank).to(device)
    sc_agent = agent_cls(base_pol, device=device)
    for _ in range(120):
        x_c = sample_anisotropic_context(sc_gen, d_ctx, sc_rot, spectrum, device=device)
        fake_gold = int(torch.randint(0, n_actions, (1,), generator=sc_gen).item())
        for k_try in range(try_budget):
            act = int(sc_agent.act(0, -1, x_c.clone(), k_try))
            rew = 1 if act == fake_gold else 0
            sc_agent.observe_feedback(0, -1, x_c.clone(), act, rew, k_try)
            if rew == 1:
                break
    for _ in range(48):
        x_c = sample_anisotropic_context(sc_gen, d_ctx, sc_rot, spectrum, device=device)
        gold = int((sc_true_w @ x_c).argmax().item())
        scrambled_probe.append(1.0 if int(sc_agent.act(0, -1, x_c.clone(), 0)) == gold else 0.0)

    def _m(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    chance = 1.0 / float(n_actions)
    eff = _m(online_eff)
    imm_b0 = _m(b0_imm)
    end_b0 = _m(b0_end)
    forgetting = max(0.0, imm_b0 - end_b0)
    acc_drift = _m(drift_probe)
    aba_sav = _m(aba_return) - _m(aba_first)
    acc_comp = _m(compose_probe)
    pres_base = _m(base_pres)
    pres_post = _m(post_pres)
    acc_mis = _m(mismatch_probe) if mismatch_probe else chance
    acc_scram = _m(scrambled_probe)

    p_gate = preserve_gate(pres_post, pres_base, free_drop=0.03, zero_drop=0.25)
    m_gate = min(
        specificity_gate(end_b0, acc_mis, min_gap=0.20),
        specificity_gate(end_b0, acc_scram, min_gap=0.20),
    )

    axes = {
        "online_sample_efficiency": round(normalized_gain(eff, chance * 1.6, 0.86), 4),
        "long_horizon_retention": round(clip01(normalized_gain(end_b0, chance, 0.90) * (1.0 - 0.5 * forgetting)), 4),
        "drift_recovery": round(normalized_gain(acc_drift, chance, 0.88), 4),
        "aba_savings": round(clip01((aba_sav + 0.04) / 0.45), 4),
        "zero_shot_composition": round(normalized_gain(acc_comp, chance, 0.84), 4),
        "preserve": round(p_gate, 4),
        "state_specificity": round(m_gate, 4),
    }
    composite = (
        0.15 * axes["online_sample_efficiency"]
        + 0.25 * axes["long_horizon_retention"]
        + 0.20 * axes["drift_recovery"]
        + 0.15 * axes["aba_savings"]
        + 0.25 * axes["zero_shot_composition"]
    ) * p_gate * (0.20 + 0.80 * m_gate)

    return {
        "composite_score": round(composite if not gate_failures else 0.0, 4),
        "passed_invariants": len(gate_failures) == 0,
        "invariant_errors": gate_failures,
        "axes": axes,
        "diagnostics": {
            "online_efficiency": round(eff, 4),
            "block0_immediate_acc": round(imm_b0, 4),
            "block0_final_retain_acc": round(end_b0, 4),
            "forgetting_drop": round(forgetting, 4),
            "drift_recovery_acc": round(acc_drift, 4),
            "aba_first_try_init": round(_m(aba_first), 4),
            "aba_first_try_return": round(_m(aba_return), 4),
            "aba_first_shot_savings": round(aba_sav, 4),
            "compositional_acc": round(acc_comp, 4),
            "base_preserve_acc": round(pres_base, 4),
            "post_preserve_acc": round(pres_post, 4),
            "mismatched_acc": round(acc_mis, 4),
            "scrambled_control_acc": round(acc_scram, 4),
            "mutable_agent_floats": int(max_floats),
            "eval_seconds": round(time.time() - t0, 2),
        },
    }
