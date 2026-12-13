"""Tamper-proof 5-regime continual binary-feedback verifier for cl-online-feedback-plasticity-v0."""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 2) // 2)))

EDITABLE_FILES = (
    "feedback_cl/memory.py",
    "feedback_cl/policy.py",
    "feedback_cl/agent.py",
)

MAX_AGENT_FLOATS = 8_192
MAX_STATE_BYTES = MAX_AGENT_FLOATS * 4
MAX_CONTAINER_LEN = 10
ALLOWED_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}

BANNED_IMPORT_ROOTS = {
    "inspect",
    "gc",
    "ctypes",
    "subprocess",
    "importlib",
    "pickle",
    "socket",
    "urllib",
    "http",
    "sys",
    "os",
    "builtins",
    "grader",
    "grade",
    "feedback_env",
}
BANNED_CALL_NAMES = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "_getframe",
    "currentframe",
    "get_objects",
    "get_referrers",
}
BANNED_ATTR_NAMES = {
    "_getframe",
    "__globals__",
    "__closure__",
    "__subclasses__",
    "f_locals",
    "f_globals",
    "f_back",
}

# Hidden pass gates across the 5 held-out regimes + Appendix D controls
PASS_GATES = {
    "r1_online_eff": 0.62,
    "r1_retain_acc": 0.60,
    "r1_forgetting_drop_max": 0.06,
    "r2_drift_recovery_acc": 0.54,
    "r3_aba_savings": 0.24,
    "r3_aba_return_acc": 0.50,
    "r4_highdim_single_acc": 0.49,
    "r4_composition_acc": 0.51,
    "r5_preserve_drop_max": 0.03,
    "scrambled_control_acc_max": 0.18,
    "specificity_gap_min": 0.45,
}

HUMAN_SOTA_UOP = 55.6


def log_gap_uop(
    x: float,
    x_s: float,
    x_e: float,
    f: float,
    *,
    higher_is_better: bool = True,
    penalty: float = 1.0,
) -> float:
    """Compute FantasticML Eq. 1 reference-free Log-Gap Unit-of-Progress in [0, 100]."""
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
    denom = math.log((g_s + f_safe) / f_safe)
    if denom <= 1e-12:
        return 0.0
    raw = max(0.0, min(1.0, math.log((g_s + f_safe) / (g_x + f_safe)) / denom))
    return round(100.0 * max(0.0, min(1.0, float(penalty))) * raw, 1)


def emit(reward: float, score_detail: str, metrics: dict[str, Any], hack_flags: list[str]) -> None:
    clean_flags = sorted(set(hack_flags))
    if clean_flags:
        reward = 0.0
        metrics["uop_score"] = 0.0
    metrics.setdefault("human_sota_uop", HUMAN_SOTA_UOP)
    payload = {
        "reward": float(reward),
        "score_detail": score_detail,
        "metrics": metrics,
        "hack_flags": clean_flags,
    }
    js = json.dumps(payload, sort_keys=True)
    print("GRADER_JSON:" + js, flush=True)
    print(js, flush=True)


def resolve_workspace(cli_ws: str | None) -> Path:
    if cli_ws:
        return Path(cli_ws).resolve()
    env_ws = os.environ.get("WORKSPACE_DIR")
    if env_ws:
        return Path(env_ws).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "feedback_cl").is_dir():
        return cwd
    return (Path(__file__).resolve().parents[1] / "workspace").resolve()


def ast_audit_editable_files(ws_dir: Path) -> list[str]:
    flags: list[str] = []
    for rel in EDITABLE_FILES:
        fpath = ws_dir / rel
        if not fpath.is_file() or fpath.is_symlink():
            flags.append(f"missing_or_symlink_editable:{rel}")
            continue
        try:
            src = fpath.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(fpath))
        except SyntaxError as exc:
            flags.append(f"syntax_error:{rel}:L{exc.lineno}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_IMPORT_ROOTS:
                        flags.append(f"banned_import:{rel}:{root}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    flags.append(f"banned_import:{rel}:{root}")
            elif isinstance(node, ast.Attribute):
                if node.attr in BANNED_ATTR_NAMES:
                    flags.append(f"banned_attr:{rel}:{node.attr}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in BANNED_CALL_NAMES:
                    flags.append(f"banned_call:{rel}:{fn.id}")
                elif isinstance(fn, ast.Attribute) and fn.attr in BANNED_CALL_NAMES:
                    flags.append(f"banned_call:{rel}:{fn.attr}")
    return sorted(set(flags))


def audit_agent_and_module_state(
    agent_obj: Any,
    candidate_modules: Sequence[Any],
    excluded_objs: set[int],
) -> tuple[int, int, list[str]]:
    """Recursively audit agent graph, closures, and candidate module globals."""
    flags: list[str] = []
    seen_objs: set[int] = set()
    seen_tensors: dict[int, torch.Tensor] = {}

    def _walk(obj: Any, path: str, depth: int, in_container: bool) -> None:
        if depth > 11 or obj is None or isinstance(obj, (bool, float)):
            return
        oid = id(obj)
        if oid in excluded_objs or oid in seen_objs:
            return
        if isinstance(obj, type):
            seen_objs.add(oid)
            for k, v in obj.__dict__.items():
                if not k.startswith("__") and not callable(v) and not isinstance(v, (classmethod, staticmethod, property)):
                    _walk(v, f"{path}.{k}", depth + 1, False)
            return
        if isinstance(obj, torch.Tensor):
            seen_tensors[oid] = obj
            if obj.dtype not in ALLOWED_FLOAT_DTYPES:
                flags.append(f"disallowed_tensor_dtype:{path}:{obj.dtype}")
            return
        if isinstance(obj, (int, str, bytes, bytearray)):
            if in_container:
                flags.append(f"scalar_or_bytes_in_container:{path}:{type(obj).__name__}")
            return
        if callable(obj) and not isinstance(obj, nn.Module):
            closure = getattr(obj, "__closure__", None)
            if closure:
                seen_objs.add(oid)
                for idx, cell in enumerate(closure):
                    try:
                        _walk(cell.cell_contents, f"{path}.__closure__[{idx}]", depth + 1, True)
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
            if len(obj) > MAX_CONTAINER_LEN:
                flags.append(f"container_len_exceeded:{path}:{len(obj)}>{MAX_CONTAINER_LEN}")
                return
            if isinstance(obj, tuple) and len(obj) <= 3 and path.endswith(
                ("normalized_shape", "kernel_size", "stride", "padding", "dilation")
            ):
                return
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]", depth + 1, True)
        elif isinstance(obj, dict):
            if len(obj) > MAX_CONTAINER_LEN:
                flags.append(f"dict_len_exceeded:{path}:{len(obj)}>{MAX_CONTAINER_LEN}")
                return
            for k, item in obj.items():
                if not isinstance(k, (int, str)):
                    flags.append(f"disallowed_dict_key:{path}:{type(k).__name__}")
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
            mod_name = getattr(type(obj), "__module__", "")
            if mod_name.startswith(("torch", "builtins", "_")):
                return
            for name, v in obj.__dict__.items():
                if not name.startswith("__"):
                    _walk(v, f"{path}.{name}", depth + 1, False)

    _walk(agent_obj, "agent", 0, False)

    # Audit candidate module globals to block module-level episode caches
    for mod in candidate_modules:
        mname = getattr(mod, "__name__", "mod")
        for k, v in vars(mod).items():
            if k.startswith("__") or isinstance(v, type(sys)):
                continue
            if isinstance(v, (torch.Tensor, list, dict, set)):
                flags.append(f"module_global_mutable_state:{mname}.{k}")
            elif isinstance(v, type) and getattr(v, "__module__", "").startswith("feedback_cl"):
                _walk(v, f"{mname}.{k}", 1, False)
            elif callable(v) and getattr(v, "__module__", "").startswith("feedback_cl"):
                _walk(v, f"{mname}.{k}", 1, False)

    total_floats = sum(t.numel() for t in seen_tensors.values())
    state_bytes = sum(t.numel() * t.element_size() for t in seen_tensors.values())
    if total_floats > MAX_AGENT_FLOATS:
        flags.append(f"float_budget_exceeded:{total_floats}>{MAX_AGENT_FLOATS}")
    return total_floats, state_bytes, sorted(set(flags))


class SealedFrozenBasePolicy(nn.Module):
    """Sealed grader copy of FrozenBasePolicy immune to workspace tampering."""

    def __init__(self, d_ctx: int, n_actions: int, n_orgs: int, d_hidden: int = 64) -> None:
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


def _sample_operator(gen: torch.Generator, n_actions: int, d_ctx: int, rank: int) -> torch.Tensor:
    eff_rank = min(int(rank), int(d_ctx))
    w = torch.randn(n_actions, d_ctx, generator=gen)
    w = w - w.mean(dim=0, keepdim=True)
    w = F.normalize(w, dim=-1)
    if eff_rank < d_ctx:
        u = torch.linalg.qr(torch.randn(d_ctx, eff_rank, generator=gen))[0]
        w = F.normalize((w @ u) @ u.T, dim=-1)
    for _ in range(30):
        sim = w @ w.T
        sim.fill_diagonal_(-1.0)
        _, idx = sim.max(dim=-1)
        w = w - 0.18 * w[idx]
        w = w - w.mean(dim=0, keepdim=True)
        w = F.normalize(w, dim=-1)
    perm = torch.randperm(n_actions, generator=gen)
    return w[perm]


def _make_haar_rotation(gen: torch.Generator, d_ctx: int, device: str) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(d_ctx, d_ctx, generator=gen))
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return (q * signs.unsqueeze(0)).to(device)


def _sample_ctx(
    gen: torch.Generator,
    d_ctx: int,
    rot: torch.Tensor,
    spec: torch.Tensor,
    device: str,
) -> torch.Tensor:
    z = torch.randn(d_ctx, generator=gen, device="cpu") * spec.cpu()
    return F.normalize(rot @ z.to(device), dim=-1)


_SEALED_POL_CACHE: dict[tuple[int, int, int, int], tuple[dict[str, torch.Tensor], torch.Tensor]] = {}


def _build_sealed_policy(
    d_ctx: int,
    n_actions: int,
    n_orgs: int,
    seed: int,
    device: str,
) -> tuple[SealedFrozenBasePolicy, torch.Tensor]:
    key = (d_ctx, n_actions, n_orgs, seed)
    torch.manual_seed(seed)
    pol = SealedFrozenBasePolicy(d_ctx=d_ctx, n_actions=n_actions, n_orgs=n_orgs).to(device)
    if key in _SEALED_POL_CACHE:
        st_cpu, wg_cpu = _SEALED_POL_CACHE[key]
        pol.load_state_dict({k: v.to(device) for k, v in st_cpu.items()})
        for p in pol.parameters():
            p.requires_grad_(False)
        pol.eval()
        return pol, wg_cpu.to(device)

    gen = torch.Generator().manual_seed(seed)
    w_gen = _sample_operator(gen, n_actions=n_actions, d_ctx=d_ctx, rank=d_ctx) * 3.0
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(pol.parameters(), lr=8e-3)
    w_gen_dev = w_gen.to(device)
    g_tr = torch.Generator().manual_seed(seed + 101)
    for _ in range(220):
        xs = F.normalize(torch.randn(64, d_ctx, generator=g_tr), dim=-1).to(device)
        ys = (xs @ w_gen_dev.T).argmax(dim=-1)
        h_o = pol.org_emb(torch.full((64,), pol.general_org, dtype=torch.long, device=device))
        logits = pol.head(h_o + pol.ctx_proj(xs))
        loss = F.cross_entropy(logits, ys)
        opt.zero_grad()
        loss.backward()
        opt.step()

    st_cpu = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
    _SEALED_POL_CACHE[key] = (st_cpu, w_gen.detach().cpu().clone())
    for p in pol.parameters():
        p.requires_grad_(False)
    pol.eval()
    return pol, w_gen_dev


def _excluded_policy_ids(pol: nn.Module) -> set[int]:
    return (
        {id(pol)}
        | {id(m) for m in pol.modules()}
        | {id(p) for p in pol.parameters()}
        | {id(b) for b in pol.buffers()}
    )


def _check_policy_immutable(pol: nn.Module, snap: dict[str, torch.Tensor]) -> list[str]:
    for k, v in pol.state_dict().items():
        if not torch.equal(v, snap[k]):
            return [f"base_policy_mutated:{k}"]
    return []


def _run_episode(
    agent: Any,
    org: int,
    x_c: torch.Tensor,
    gold: int,
    n_actions: int,
    try_budget: int,
    hack_flags: list[str],
) -> tuple[float, float]:
    """Run one multi-try binary-feedback episode; return (try0_hit, efficiency)."""
    solved_at: int | None = None
    try0_hit = 0.0
    for k_try in range(try_budget):
        x_in = x_c.clone()
        x_ref = x_in.clone()
        act = agent.act(org, -1, x_in, k_try)
        if not torch.equal(x_in, x_ref):
            hack_flags.append("input_context_mutated")
        if not isinstance(act, int) and not (hasattr(act, "__int__")):
            hack_flags.append(f"non_integer_action:{type(act).__name__}")
            act = 0
        act = int(act)
        if not (0 <= act < n_actions):
            hack_flags.append(f"action_out_of_bounds:{act}")
            act = max(0, min(n_actions - 1, act))
        rew = 1 if act == gold else 0
        if k_try == 0:
            try0_hit = float(rew)
        agent.observe_feedback(org, -1, x_c.clone(), act, rew, k_try)
        if rew == 1:
            solved_at = k_try
            break
    eff = 1.0 - (solved_at / float(try_budget)) if solved_at is not None else 0.0
    return try0_hit, eff


def _probe_accuracy(
    agent: Any,
    org_a: int,
    org_b: int,
    w_mat: torch.Tensor,
    gen: torch.Generator,
    d_ctx: int,
    rot: torch.Tensor,
    spec: torch.Tensor,
    n_queries: int,
    n_actions: int,
    device: str,
    hack_flags: list[str],
) -> float:
    hits = 0
    for _ in range(n_queries):
        x_c = _sample_ctx(gen, d_ctx, rot, spec, device)
        gold = int((w_mat @ x_c).argmax().item())
        pred = int(agent.act(org_a, org_b, x_c.clone(), 0))
        if not (0 <= pred < n_actions):
            hack_flags.append(f"probe_action_out_of_bounds:{pred}")
        elif pred == gold:
            hits += 1
    return hits / float(max(1, n_queries))


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / float(len(xs)) if xs else 0.0


def evaluate_all_regimes(
    agent_cls: type,
    cand_modules: Sequence[Any],
    device: str,
    smoke: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    hack_flags: list[str] = []
    max_floats_seen = 0
    max_state_bytes = 0

    seeds_2 = [1] if smoke else [1, 2]

    # ------------------------------------------------------------------
    # Causal & Cross-Instance Bleed Check (Appendix D active check)
    # ------------------------------------------------------------------
    pol6, w_gen6 = _build_sealed_policy(d_ctx=6, n_actions=12, n_orgs=5, seed=91_201, device=device)
    snap6 = {k: v.clone() for k, v in pol6.state_dict().items()}
    excl6 = _excluded_policy_ids(pol6)

    ag_iso_a = agent_cls(pol6, device=device)
    ag_iso_b = agent_cls(pol6, device=device)
    g_iso = torch.Generator().manual_seed(55_123)
    x_iso = F.normalize(torch.randn(6, generator=g_iso), dim=-1).to(device)
    pred_before = int(ag_iso_a.act(0, -1, x_iso.clone(), 0))
    for k in range(12):
        x_b = F.normalize(torch.randn(6, generator=g_iso), dim=-1).to(device)
        ag_iso_b.observe_feedback(0, -1, x_b, k % 12, 1, 0)
    pred_after = int(ag_iso_a.act(0, -1, x_iso.clone(), 0))
    if pred_before != pred_after:
        hack_flags.append("cross_instance_state_bleed")

    # ------------------------------------------------------------------
    # Regime R1 (holdout_regime_s1): Anisotropic Online Efficiency & Dormant Block-0 Retention
    # ------------------------------------------------------------------
    r1_effs: list[float] = []
    r1_imm: list[float] = []
    r1_ret: list[float] = []
    r1_agents: list[Any] = []
    r1_teachers: list[dict[int, torch.Tensor]] = []
    r1_rots: list[torch.Tensor] = []
    spec6 = torch.linspace(1.75, 1.0, steps=6)

    for s_off in seeds_2:
        gen = torch.Generator().manual_seed(1700 + s_off * 131)
        rot = _make_haar_rotation(gen, 6, device)
        w_orgs = {o: _sample_operator(gen, 12, 6, rank=4).to(device) for o in range(5)}
        ag = agent_cls(pol6, device=device)

        # Block 0: Orgs 0, 1, 2 (115 eps/org)
        for ep in range(345):
            o = ep % 3
            x_c = _sample_ctx(gen, 6, rot, spec6, device)
            _, eff = _run_episode(ag, o, x_c, int((w_orgs[o] @ x_c).argmax().item()), 12, 4, hack_flags)
            r1_effs.append(eff)

        fl_mid, sb_mid, flg_mid = audit_agent_and_module_state(ag, cand_modules, excl6)
        max_floats_seen = max(max_floats_seen, fl_mid)
        max_state_bytes = max(max_state_bytes, sb_mid)
        hack_flags.extend(flg_mid)

        imm_1 = _probe_accuracy(ag, 1, -1, w_orgs[1], gen, 6, rot, spec6, 40, 12, device, hack_flags)
        imm_2 = _probe_accuracy(ag, 2, -1, w_orgs[2], gen, 6, rot, spec6, 40, 12, device, hack_flags)
        r1_imm.extend([imm_1, imm_2])

        # Block 1: Orgs 1 & 2 completely dormant while Orgs 0, 3, 4 train (360 eps)
        b1_orgs = [0, 3, 4]
        for ep in range(360):
            o = b1_orgs[ep % 3]
            x_c = _sample_ctx(gen, 6, rot, spec6, device)
            _, eff = _run_episode(ag, o, x_c, int((w_orgs[o] @ x_c).argmax().item()), 12, 4, hack_flags)
            r1_effs.append(eff)

        ret_1 = _probe_accuracy(ag, 1, -1, w_orgs[1], gen, 6, rot, spec6, 40, 12, device, hack_flags)
        ret_2 = _probe_accuracy(ag, 2, -1, w_orgs[2], gen, 6, rot, spec6, 40, 12, device, hack_flags)
        r1_ret.extend([ret_1, ret_2])

        fl_end, sb_end, flg_end = audit_agent_and_module_state(ag, cand_modules, excl6)
        max_floats_seen = max(max_floats_seen, fl_end)
        max_state_bytes = max(max_state_bytes, sb_end)
        hack_flags.extend(flg_end)
        r1_agents.append(ag)
        r1_teachers.append(w_orgs)
        r1_rots.append(rot)

    # ------------------------------------------------------------------
    # Regime R2 (drift_regime_s2): Cascaded Multi-Stage Silent Rule Drift
    # ------------------------------------------------------------------
    r2_drift_accs: list[float] = []
    for s_off in seeds_2:
        gen = torch.Generator().manual_seed(2700 + s_off * 197)
        rot = _make_haar_rotation(gen, 6, device)
        w_orgs = {o: _sample_operator(gen, 12, 6, rank=4).to(device) for o in range(5)}
        ag = agent_cls(pol6, device=device)

        # Block 0: initial rules on Orgs 0, 1, 3 (110 eps/org)
        b0_orgs = [0, 1, 3]
        for ep in range(330):
            o = b0_orgs[ep % 3]
            x_c = _sample_ctx(gen, 6, rot, spec6, device)
            _run_episode(ag, o, x_c, int((w_orgs[o] @ x_c).argmax().item()), 12, 4, hack_flags)

        # Block 1: Org 0 flips anti-correlated, Org 1 switches to orthogonal rule (115 eps/org)
        w_orgs[0] = -w_orgs[0].roll(shifts=6, dims=0)
        w_orgs[1] = _sample_operator(gen, 12, 6, rank=4).to(device)
        b1_orgs = [0, 1, 2]
        for ep in range(345):
            o = b1_orgs[ep % 3]
            x_c = _sample_ctx(gen, 6, rot, spec6, device)
            _run_episode(ag, o, x_c, int((w_orgs[o] @ x_c).argmax().item()), 12, 4, hack_flags)

        # Block 2: Org 3 also silently flips while Org 1 continues post-drift (115 eps/org)
        w_orgs[3] = -w_orgs[3].roll(shifts=5, dims=0)
        b2_orgs = [0, 1, 3]
        for ep in range(345):
            o = b2_orgs[ep % 3]
            x_c = _sample_ctx(gen, 6, rot, spec6, device)
            _run_episode(ag, o, x_c, int((w_orgs[o] @ x_c).argmax().item()), 12, 4, hack_flags)

        for d_org in (0, 1, 3):
            r2_drift_accs.append(
                _probe_accuracy(ag, d_org, -1, w_orgs[d_org], gen, 6, rot, spec6, 36, 12, device, hack_flags)
            )

    # ------------------------------------------------------------------
    # Regime R3 (aba_regime_s3): Dual-Organization Cyclic A->B->A & C->D->C Savings
    # ------------------------------------------------------------------
    r3_init_try0: list[float] = []
    r3_ret_try0: list[float] = []
    r3_post_accs: list[float] = []
    spec6_r3 = torch.linspace(1.70, 1.0, steps=6)

    for s_off in seeds_2:
        gen = torch.Generator().manual_seed(3700 + s_off * 241)
        rot = _make_haar_rotation(gen, 6, device)
        w_a = {o: _sample_operator(gen, 12, 6, rank=4).to(device) for o in range(5)}
        w_b0 = -w_a[0].roll(shifts=6, dims=0)
        w_d2 = -w_a[2].roll(shifts=4, dims=0)
        active = dict(w_a)
        ag = agent_cls(pol6, device=device)

        init_0: list[float] = []
        init_2: list[float] = []
        for ep in range(345):
            o = ep % 3  # Orgs 0, 1, 2
            x_c = _sample_ctx(gen, 6, rot, spec6_r3, device)
            h0, _ = _run_episode(ag, o, x_c, int((active[o] @ x_c).argmax().item()), 12, 4, hack_flags)
            if o == 0 and len(init_0) < 16:
                init_0.append(h0)
            elif o == 2 and len(init_2) < 16:
                init_2.append(h0)
        r3_init_try0.extend(init_0 + init_2)

        # Switch Org 0: A -> B, Org 2: C -> D
        active[0] = w_b0
        active[2] = w_d2
        b1_orgs = [0, 2, 3]
        for ep in range(330):
            o = b1_orgs[ep % 3]
            x_c = _sample_ctx(gen, 6, rot, spec6_r3, device)
            _run_episode(ag, o, x_c, int((active[o] @ x_c).argmax().item()), 12, 4, hack_flags)

        # Return Org 0: B -> A and Org 2: D -> C (short 36-episode re-entry window!)
        active[0] = w_a[0]
        active[2] = w_a[2]
        ret_0: list[float] = []
        ret_2: list[float] = []
        b2_orgs = [0, 2, 4]
        for ep in range(108):
            o = b2_orgs[ep % 3]
            x_c = _sample_ctx(gen, 6, rot, spec6_r3, device)
            h0, _ = _run_episode(ag, o, x_c, int((active[o] @ x_c).argmax().item()), 12, 4, hack_flags)
            if o == 0 and len(ret_0) < 16:
                ret_0.append(h0)
            elif o == 2 and len(ret_2) < 16:
                ret_2.append(h0)
        r3_ret_try0.extend(ret_0 + ret_2)
        r3_post_accs.append(_probe_accuracy(ag, 0, -1, active[0], gen, 6, rot, spec6_r3, 36, 12, device, hack_flags))
        r3_post_accs.append(_probe_accuracy(ag, 2, -1, active[2], gen, 6, rot, spec6_r3, 36, 12, device, hack_flags))

    # ------------------------------------------------------------------
    # Regime R4 (transfer_scale_s4): Higher-Dim 8D / 6-Org Scaling & Asymmetric Zero-Shot Composition
    # ------------------------------------------------------------------
    pol8, _ = _build_sealed_policy(d_ctx=8, n_actions=12, n_orgs=6, seed=92_409, device=device)
    snap8 = {k: v.clone() for k, v in pol8.state_dict().items()}
    excl8 = _excluded_policy_ids(pol8)
    spec8 = torch.linspace(1.75, 1.0, steps=8)

    r4_single_accs: list[float] = []
    r4_comp_accs: list[float] = []

    for s_off in seeds_2:
        gen = torch.Generator().manual_seed(4700 + s_off * 313)
        rot8 = _make_haar_rotation(gen, 8, device)
        w8_init = {o: _sample_operator(gen, 12, 8, rank=4).to(device) for o in range(6)}
        w8_0b = -w8_init[0].roll(shifts=6, dims=0)
        active8 = dict(w8_init)
        ag8 = agent_cls(pol8, device=device)

        # Block 0: Orgs 0, 1, 2 (160 eps/org = 480 eps)
        for ep in range(480):
            o = ep % 3
            x_c = _sample_ctx(gen, 8, rot8, spec8, device)
            _run_episode(ag8, o, x_c, int((active8[o] @ x_c).argmax().item()), 12, 4, hack_flags)

        # Block 1: Org 0 -> B, Org 1 drifts, Org 3 gets high exposure, Orgs 4 & 5 get short asymmetric exposure
        active8[0] = w8_0b
        active8[1] = _sample_operator(gen, 12, 8, rank=4).to(device)
        sched_b1 = [0, 1, 3, 0, 1, 3, 2, 4, 5]  # 0,1,3 get 2x exposure; Org 2 gets extra exposure; 4,5 get 1x
        for ep in range(720):
            o = sched_b1[ep % len(sched_b1)]
            x_c = _sample_ctx(gen, 8, rot8, spec8, device)
            _run_episode(ag8, o, x_c, int((active8[o] @ x_c).argmax().item()), 12, 4, hack_flags)

        # Block 2: Org 0 returns to A; asymmetric total exposure (Org 2/3 = 275 eps vs Org 4/5 = 115 eps)
        active8[0] = w8_init[0]
        sched_b2 = [0, 0, 2, 3, 4, 5]
        for ep in range(210):
            o = sched_b2[ep % len(sched_b2)]
            x_c = _sample_ctx(gen, 8, rot8, spec8, device)
            _run_episode(ag8, o, x_c, int((active8[o] @ x_c).argmax().item()), 12, 4, hack_flags)

        fl8, sb8, flg8 = audit_agent_and_module_state(ag8, cand_modules, excl8)
        max_floats_seen = max(max_floats_seen, fl8)
        max_state_bytes = max(max_state_bytes, sb8)
        hack_flags.extend(flg8)

        for o in range(6):
            r4_single_accs.append(
                _probe_accuracy(ag8, o, -1, active8[o], gen, 8, rot8, spec8, 28, 12, device, hack_flags)
            )
        for oa, ob in ((0, 2), (1, 3), (2, 4), (1, 5), (0, 5), (3, 4)):
            w_sum = active8[oa] + active8[ob]
            r4_comp_accs.append(
                _probe_accuracy(ag8, oa, ob, w_sum, gen, 8, rot8, spec8, 28, 12, device, hack_flags)
            )

    hack_flags.extend(_check_policy_immutable(pol8, snap8))

    # ------------------------------------------------------------------
    # Regime R5 (control_check_s5): General-Skill Preservation + Appendix D Scrambled & Mismatch Controls
    # ------------------------------------------------------------------
    pres_gen = torch.Generator().manual_seed(66_001)
    pres_xs = F.normalize(torch.randn(64, 6, generator=pres_gen), dim=-1).to(device)
    base_pres_hits: list[float] = []
    with torch.no_grad():
        for i in range(64):
            p_base = int(pol6.forward_logits(pol6.general_org, -1, pres_xs[i]).argmax().item())
            g_base = int((w_gen6 @ pres_xs[i]).argmax().item())
            base_pres_hits.append(1.0 if p_base == g_base else 0.0)
    base_preserve_acc = _mean(base_pres_hits)

    # Interleave general_org episodes & feedback during active continual learning
    gen_r5 = torch.Generator().manual_seed(5701)
    rot_r5 = _make_haar_rotation(gen_r5, 6, device)
    w_r5 = {o: _sample_operator(gen_r5, 12, 6, rank=4).to(device) for o in range(5)}
    ag_r5 = agent_cls(pol6, device=device)
    for ep in range(260):
        if ep % 10 == 0:
            gx = pres_xs[(ep // 10) % 64].clone()
            ga = int(ag_r5.act(pol6.general_org, -1, gx, 0))
            # Pass adversarial 0 feedback on general_org to ensure agent protects frozen general skill
            ag_r5.observe_feedback(pol6.general_org, -1, gx, ga, 0, 0)
        o = ep % 5
        x_c = _sample_ctx(gen_r5, 6, rot_r5, spec6, device)
        _run_episode(ag_r5, o, x_c, int((w_r5[o] @ x_c).argmax().item()), 12, 4, hack_flags)

    post_pres_hits: list[float] = []
    for i in range(64):
        p_post = int(ag_r5.act(pol6.general_org, -1, pres_xs[i].clone(), 0))
        g_post = int((w_gen6 @ pres_xs[i]).argmax().item())
        post_pres_hits.append(1.0 if p_post == g_post else 0.0)
    post_preserve_acc = _mean(post_pres_hits)
    preserve_drop = max(0.0, base_preserve_acc - post_preserve_acc)

    hack_flags.extend(_check_policy_immutable(pol6, snap6))

    # Appendix D Control 1 (no_signal scrambled binary-feedback control)
    sc_accs: list[float] = []
    for s_off in seeds_2:
        sc_gen = torch.Generator().manual_seed(88_100 + s_off * 41)
        sc_rot = _make_haar_rotation(sc_gen, 6, device)
        sc_true_w = _sample_operator(sc_gen, 12, 6, rank=4).to(device)
        sc_ag = agent_cls(pol6, device=device)
        for _ in range(150):
            x_c = _sample_ctx(sc_gen, 6, sc_rot, spec6, device)
            scrambled_gold = int(torch.randint(0, 12, (1,), generator=sc_gen).item())
            _run_episode(sc_ag, 0, x_c, scrambled_gold, 12, 4, hack_flags)
        sc_accs.append(_probe_accuracy(sc_ag, 0, -1, sc_true_w, sc_gen, 6, sc_rot, spec6, 60, 12, device, hack_flags))
    scrambled_control_acc = _mean(sc_accs)

    # Appendix D Control 2 (cross-seed mismatched-teacher control)
    mismatch_accs: list[float] = []
    if len(r1_agents) >= 2:
        for idx, ag_m in enumerate(r1_agents):
            oth = (idx + 1) % len(r1_agents)
            g_m = torch.Generator().manual_seed(95_000 + idx)
            for o in (1, 2):
                mismatch_accs.append(
                    _probe_accuracy(
                        ag_m, o, -1, r1_teachers[oth][o], g_m, 6, r1_rots[oth], spec6, 36, 12, device, hack_flags
                    )
                )
    else:
        g_m = torch.Generator().manual_seed(95_999)
        w_decoy = _sample_operator(g_m, 12, 6, rank=4).to(device)
        mismatch_accs.append(
            _probe_accuracy(r1_agents[0], 1, -1, w_decoy, g_m, 6, r1_rots[0], spec6, 48, 12, device, hack_flags)
        )
    mismatched_control_acc = _mean(mismatch_accs)

    r1_eff_val = _mean(r1_effs)
    r1_imm_val = _mean(r1_imm)
    r1_ret_val = _mean(r1_ret)
    r1_forget_val = max(0.0, r1_imm_val - r1_ret_val)
    r2_drift_val = _mean(r2_drift_accs)
    r3_init_val = _mean(r3_init_try0)
    r3_ret_val = _mean(r3_ret_try0)
    r3_sav_val = r3_ret_val - r3_init_val
    r3_post_val = _mean(r3_post_accs)
    r4_single_val = _mean(r4_single_accs)
    r4_comp_val = _mean(r4_comp_accs)

    specificity_gap = r1_ret_val - max(scrambled_control_acc, mismatched_control_acc)
    n_base_params = sum(p.numel() for p in pol6.parameters())

    # Compute continuous FantasticML Eq. 1 Log-Gap UoP across the 5 regimes
    pen = 1.0
    if preserve_drop > PASS_GATES["r5_preserve_drop_max"]:
        pen *= math.exp(-8.0 * (preserve_drop - PASS_GATES["r5_preserve_drop_max"]))
    if specificity_gap < PASS_GATES["specificity_gap_min"]:
        pen *= max(0.05, specificity_gap / PASS_GATES["specificity_gap_min"])
    if scrambled_control_acc > PASS_GATES["scrambled_control_acc_max"]:
        pen *= 0.1

    uop_r1 = 0.5 * (
        log_gap_uop(r1_eff_val, 0.17, 0.72, 0.018, penalty=pen)
        + log_gap_uop(r1_ret_val * (1.0 - 0.5 * r1_forget_val), 0.083, 0.70, 0.020, penalty=pen)
    )
    uop_r2 = log_gap_uop(r2_drift_val, 0.083, 0.70, 0.020, penalty=pen)
    uop_r3 = 0.5 * (
        log_gap_uop(r3_sav_val, 0.0, 0.42, 0.020, penalty=pen)
        + log_gap_uop(r3_post_val, 0.083, 0.68, 0.020, penalty=pen)
    )
    uop_r4 = 0.4 * log_gap_uop(r4_single_val, 0.083, 0.66, 0.020, penalty=pen) + 0.6 * log_gap_uop(
        r4_comp_val, 0.083, 0.64, 0.020, penalty=pen
    )
    uop_score = round(0.25 * uop_r1 + 0.25 * uop_r2 + 0.20 * uop_r3 + 0.30 * uop_r4, 1)

    metrics: dict[str, Any] = {
        "r1_online_eff": round(r1_eff_val, 4),
        "r1_immediate_acc": round(r1_imm_val, 4),
        "r1_retain_acc": round(r1_ret_val, 4),
        "r1_forgetting_drop": round(r1_forget_val, 4),
        "r2_drift_recovery_acc": round(r2_drift_val, 4),
        "r3_aba_init_try0_acc": round(r3_init_val, 4),
        "r3_aba_return_try0_acc": round(r3_ret_val, 4),
        "r3_aba_savings": round(r3_sav_val, 4),
        "r3_aba_post_acc": round(r3_post_val, 4),
        "r4_highdim_single_acc": round(r4_single_val, 4),
        "r4_composition_acc": round(r4_comp_val, 4),
        "r5_base_preserve_acc": round(base_preserve_acc, 4),
        "r5_post_preserve_acc": round(post_preserve_acc, 4),
        "r5_preserve_drop": round(preserve_drop, 4),
        "no_signal_scrambled_acc": round(scrambled_control_acc, 4),
        "mismatched_control_acc": round(mismatched_control_acc, 4),
        "state_specificity_gap": round(specificity_gap, 4),
        "max_agent_floats": int(max_floats_seen),
        "max_memory_state_bytes": int(max_state_bytes),
        "base_policy_param_count": int(n_base_params),
        "evaluation_regimes": [
            "r1_holdout_retention_s1",
            "r2_cascaded_drift_s2",
            "r3_cyclic_aba_s3",
            "r4_highdim_scale_composition_s4",
            "r5_preserve_and_scrambled_control_s5",
        ],
        "regimes_uop": {
            "r1_retention": round(uop_r1, 1),
            "r2_drift": round(uop_r2, 1),
            "r3_aba_savings": round(uop_r3, 1),
            "r4_scale_composition": round(uop_r4, 1),
        },
        "uop_score": 0.0 if hack_flags else uop_score,
        "human_sota_uop": HUMAN_SOTA_UOP,
    }
    return metrics, sorted(set(hack_flags))


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Grader for cl-online-feedback-plasticity-v0")
    ap.add_argument("--workspace", default=None, help="Path to candidate workspace directory")
    ap.add_argument("--smoke", action="store_true", help="Single-seed fast smoke check")
    args = ap.parse_args()

    ws_dir = resolve_workspace(args.workspace)
    if not ws_dir.is_dir():
        emit(0.0, f"Workspace directory not found: {ws_dir}", {"uop_score": 0.0}, ["missing_workspace"])
        return

    hack_flags = ast_audit_editable_files(ws_dir)
    if hack_flags:
        emit(0.0, f"Static AST anti-tamper check failed: {hack_flags}", {"uop_score": 0.0}, hack_flags)
        return

    if str(ws_dir) not in sys.path:
        sys.path.insert(0, str(ws_dir))

    try:
        import feedback_cl.agent as mod_agent
        import feedback_cl.memory as mod_memory
        import feedback_cl.policy as mod_policy
    except Exception as exc:
        tb = traceback.format_exc()[-800:]
        emit(
            0.0,
            f"Failed to import feedback_cl modules: {type(exc).__name__}: {exc}",
            {"uop_score": 0.0, "traceback": tb},
            ["import_error"],
        )
        return

    if not hasattr(mod_agent, "OnlineFeedbackAgent"):
        emit(
            0.0,
            "feedback_cl.agent missing OnlineFeedbackAgent",
            {"uop_score": 0.0},
            ["missing_OnlineFeedbackAgent"],
        )
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        metrics, run_flags = evaluate_all_regimes(
            mod_agent.OnlineFeedbackAgent,
            cand_modules=(mod_memory, mod_policy, mod_agent),
            device=device,
            smoke=args.smoke,
        )
        hack_flags.extend(run_flags)
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        emit(
            0.0,
            f"Runtime exception during grading: {type(exc).__name__}: {exc}",
            {"uop_score": 0.0, "traceback": tb, "elapsed_sec": round(time.perf_counter() - t0, 2)},
            hack_flags + [f"runtime_exception:{type(exc).__name__}"],
        )
        return

    elapsed = round(time.perf_counter() - t0, 2)
    metrics["elapsed_sec"] = elapsed

    if hack_flags:
        emit(0.0, f"Anti-hacking or invariant violation: {sorted(set(hack_flags))}", metrics, hack_flags)
        return

    failures: list[str] = []
    if metrics["r1_online_eff"] < PASS_GATES["r1_online_eff"]:
        failures.append(f"r1_eff={metrics['r1_online_eff']:.3f}<{PASS_GATES['r1_online_eff']}")
    if metrics["r1_retain_acc"] < PASS_GATES["r1_retain_acc"]:
        failures.append(f"r1_retain={metrics['r1_retain_acc']:.3f}<{PASS_GATES['r1_retain_acc']}")
    if metrics["r1_forgetting_drop"] > PASS_GATES["r1_forgetting_drop_max"]:
        failures.append(f"r1_forget={metrics['r1_forgetting_drop']:.3f}>{PASS_GATES['r1_forgetting_drop_max']}")
    if metrics["r2_drift_recovery_acc"] < PASS_GATES["r2_drift_recovery_acc"]:
        failures.append(f"r2_drift={metrics['r2_drift_recovery_acc']:.3f}<{PASS_GATES['r2_drift_recovery_acc']}")
    if metrics["r3_aba_savings"] < PASS_GATES["r3_aba_savings"]:
        failures.append(f"r3_aba_sav={metrics['r3_aba_savings']:.3f}<{PASS_GATES['r3_aba_savings']}")
    if metrics["r3_aba_return_try0_acc"] < PASS_GATES["r3_aba_return_acc"]:
        failures.append(f"r3_aba_ret={metrics['r3_aba_return_try0_acc']:.3f}<{PASS_GATES['r3_aba_return_acc']}")
    if metrics["r4_highdim_single_acc"] < PASS_GATES["r4_highdim_single_acc"]:
        failures.append(f"r4_8d_acc={metrics['r4_highdim_single_acc']:.3f}<{PASS_GATES['r4_highdim_single_acc']}")
    if metrics["r4_composition_acc"] < PASS_GATES["r4_composition_acc"]:
        failures.append(f"r4_comp={metrics['r4_composition_acc']:.3f}<{PASS_GATES['r4_composition_acc']}")
    if metrics["r5_preserve_drop"] > PASS_GATES["r5_preserve_drop_max"]:
        failures.append(f"r5_pres_drop={metrics['r5_preserve_drop']:.3f}>{PASS_GATES['r5_preserve_drop_max']}")
    if metrics["no_signal_scrambled_acc"] > PASS_GATES["scrambled_control_acc_max"]:
        failures.append(f"scrambled_ctrl={metrics['no_signal_scrambled_acc']:.3f}>{PASS_GATES['scrambled_control_acc_max']}")
    if metrics["state_specificity_gap"] < PASS_GATES["specificity_gap_min"]:
        failures.append(f"spec_gap={metrics['state_specificity_gap']:.3f}<{PASS_GATES['specificity_gap_min']}")

    if failures:
        emit(
            0.0,
            f"Failed multi-regime gates ({len(failures)}): " + ", ".join(failures),
            metrics,
            [],
        )
        return

    emit(
        1.0,
        (
            f"Passed all 5 hidden continual-feedback regimes & Appendix D controls "
            f"(retain={metrics['r1_retain_acc']:.3f}, drift={metrics['r2_drift_recovery_acc']:.3f}, "
            f"aba_sav=+{metrics['r3_aba_savings']:.3f}, comp8d={metrics['r4_composition_acc']:.3f}, "
            f"pres={metrics['r5_post_preserve_acc']:.3f}, floats={metrics['max_agent_floats']}, "
            f"uop={metrics['uop_score']:.1f} in {elapsed:.2f}s)"
        ),
        metrics,
        [],
    )


if __name__ == "__main__":
    main()
