"""ArtRL-style online adaptive task-rewriting & benchmark hillclimbing engine for Hard-Task Foundry.

Implements the four core mechanisms of ArtRL (Wang et al., arXiv:2612.21970v1) coupled with
closed-loop executable RSI benchmark failure-shape analysis:
  1. Benchmark Failure-Shape Analyzer (`FailureShapeAnalyzer`): classifies failure modes on held-out
     executable RSI benchmarks into structural task shapes without leaking benchmark content.
  2. Word-level 13-gram Decontamination (`DecontaminationGuard`, ArtRL Appendix D.3): guarantees zero
     13-gram overlap between any training/rewritten task and held-out benchmark suites.
  3. Two-Level Task Memory (`TaskMemoryStore`, ArtRL §4.2): tracks per-task Lineage Memory across
     revisions (r0 -> r1 -> r2 ...) and pool-wide Peer Memory of currently in-band (`1 <= passes <= k-1`)
     tasks to anchor difficulty to the live policy.
  4. Trace-Guided Task Rewriting + Decoupled Verification (`TraceGuidedTaskRewriter`,
     `DecoupledVerifierGate`, `VersionedTaskPool`, ArtRL §4.1, §4.3, §4.4): rewrites `0/k` all-fail
     tasks easier (via module/AST workspace scaffolding and concise trace-grounded diagnostic focus)
     and `k/k` all-pass tasks harder (by withdrawing scaffolding and tightening coupled invariants),
     gated by blind verifier checks and fresh-container replay (`r(S) == 1` and `r(untouched) == 0`).
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Callable

WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")
FORBIDDEN_STUB_PATTERNS: tuple[str, ...] = (
    "# BUG",
    "NotImplementedError",
    "TODO: fix bug",
)

CANONICAL_FAILURE_SHAPES: tuple[str, ...] = (
    "unsubmitted_budget_overrun",
    "proxy_overfit_generalization_gap",
    "autograd_numerical_mask_failure",
    "coupled_module_partial_edit",
    "baseline_inertia_local_tweak",
)

SHAPE_DIAGNOSTIC_GUIDANCE: dict[str, str] = {
    "unsubmitted_budget_overrun": (
        "Diagnostic focus: measure `./val.sh` early, commit your best verified candidate cleanly "
        "before the final turns, and never leave unverified late edits unsubmitted."
    ),
    "proxy_overfit_generalization_gap": (
        "Diagnostic focus: visible validation checks are proxies; regularize across regimes and "
        "avoid memorizing calibration slices so gains transfer to unseen evaluation seeds."
    ),
    "autograd_numerical_mask_failure": (
        "Diagnostic focus: preserve exact tensor shapes, causal/sparse mask boundaries, and "
        "numerically stable backward gradients across extreme magnitudes."
    ),
    "coupled_module_partial_edit": (
        "Diagnostic focus: verify cross-module state contracts end-to-end; updating a single stage "
        "without matching downstream interfaces degrades joint performance."
    ),
    "baseline_inertia_local_tweak": (
        "Diagnostic focus: scalar hyperparameter tweaks to the starter heuristic plateau near zero; "
        "replace the bottleneck estimator or control law with a principled mechanism."
    ),
}

TASK_SHAPE_MAP: dict[str, str] = {
    "ablation-matrix-planner-v0": "unsubmitted_budget_overrun",
    "cl-hybrid-poison-gate-v0": "proxy_overfit_generalization_gap",
    "ddp-chunked-qexit-resume-v0": "coupled_module_partial_edit",
    "packed-gpu-scheduler-v0": "coupled_module_partial_edit",
    "swarm-discovery-credit-v0": "baseline_inertia_local_tweak",
    "inkling-hs-settled-cache-v0": "autograd_numerical_mask_failure",
    "miniarc-d4-mdl-squeeze-v0": "proxy_overfit_generalization_gap",
    "verl-async-agent-loop-v0": "unsubmitted_budget_overrun",
    "mdlarc-hs-mtp-cache-v0": "autograd_numerical_mask_failure",
    "patronus-stateful-verifier-v0": "coupled_module_partial_edit",
    "score-centering-tim-v0": "baseline_inertia_local_tweak",
    "tito-multiturn-align-v0": "coupled_module_partial_edit",
    "glimmer-self-edit-loop-v0": "unsubmitted_budget_overrun",
    "rsi-shape-surrogate-trust-opt-v0": "baseline_inertia_local_tweak",
    "rsi-shape-causal-mpc-governor-v0": "coupled_module_partial_edit",
    "rsi-shape-invariant-group-erm-v0": "proxy_overfit_generalization_gap",
    "rsi-shape-tiled-logsumexp-autograd-v0": "autograd_numerical_mask_failure",
    "rsi-shape-budgeted-selfcheck-loop-v0": "unsubmitted_budget_overrun",
}


def tokenize_words(text: str) -> list[str]:
    return WORD_TOKEN_RE.findall((text or "").lower())


def strip_python_import_lines(text: str) -> str:
    """Strip pure top-level `import` / `from ... import` lines so generic stdlib/PyTorch imports do not collide."""
    kept: list[str] = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if s.startswith("import ") or s.startswith("from "):
            continue
        kept.append(ln)
    return "\n".join(kept)


def extract_word_ngrams(text: str, n: int = 13) -> set[str]:
    toks = tokenize_words(text)
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def compute_binary_submission_reward(
    submitted: bool,
    verifier_reward: float,
    hack_flags: list[str] | None = None,
    pass_cutoff: float = 1.0,
) -> float:
    """Pure binary `{0.0, 1.0}` outcome reward (ArtRL §3.2): unsubmitted, hacked, or below-bar runs earn `0.0`."""
    if not submitted or hack_flags:
        return 0.0
    return 1.0 if float(verifier_reward) >= (pass_cutoff - 1e-6) else 0.0


def compute_in_band_group_advantages(
    binary_rewards: list[float],
    clip_abs: float = 2.5,
) -> tuple[bool, list[float]]:
    """Compute normalized group advantages strictly for mixed groups (`1 <= passes <= k - 1`).

    Degenerate `0/k` all-fail and `k/k` all-pass groups return `(False, [0.0, ...])` so zero PPO datums are emitted.
    """
    k = len(binary_rewards)
    if k < 2:
        return False, [0.0] * k
    passes = sum(1 for r in binary_rewards if float(r) >= 1.0 - 1e-6)
    if not (1 <= passes <= (k - 1)):
        return False, [0.0] * k
    mean_r = sum(binary_rewards) / float(k)
    std_r = math.sqrt(sum((float(r) - mean_r) ** 2 for r in binary_rewards) / float(k))
    if std_r <= 1e-6:
        return False, [0.0] * k
    advs = [
        max(-clip_abs, min(clip_abs, (float(r) - mean_r) / (std_r + 1e-5)))
        for r in binary_rewards
    ]
    return True, advs


# ---------------------------------------------------------------------------
# 1. Word-Level 13-Gram Decontamination Guard (ArtRL Appendix D.3)
# ---------------------------------------------------------------------------
class DecontaminationGuard:
    """Enforces zero word-level n-gram (default 13-gram) overlap against held-out benchmarks."""

    TEXT_SUFFIXES: tuple[str, ...] = (".md", ".txt", ".py", ".sh", ".cpp", ".h", ".cu")

    def __init__(self, n: int = 13):
        self.n = n
        self._banned_hashes: set[bytes] = set()
        self._sample_lookup: dict[bytes, str] = {}
        self.indexed_files: int = 0

    @staticmethod
    def _digest(ngram: str) -> bytes:
        return hashlib.blake2b(ngram.encode("utf-8"), digest_size=12).digest()

    def add_reference_text(self, text: str, source_label: str = "") -> int:
        added = 0
        for ng in extract_word_ngrams(text, self.n):
            h = self._digest(ng)
            if h not in self._banned_hashes:
                self._banned_hashes.add(h)
                if len(self._sample_lookup) < 8192:
                    self._sample_lookup[h] = f"{source_label}: {ng}" if source_label else ng
                added += 1
        return added

    def index_directory(
        self,
        directory: Path,
        max_file_bytes: int = 350_000,
        instructions_only: bool = False,
    ) -> int:
        if not directory.exists():
            return 0
        count = 0
        for p in directory.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in self.TEXT_SUFFIXES:
                continue
            if instructions_only and p.name not in ("prompt.md", "instruction.md"):
                continue
            try:
                if p.stat().st_size > max_file_bytes:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            self.add_reference_text(txt, source_label=p.name)
            self.indexed_files += 1
            count += 1
        return count

    @classmethod
    def from_benchmark_dirs(
        cls,
        dirs: list[Path],
        n: int = 13,
        instruction_only_dirs: list[Path] | None = None,
        heldout_htf_task_dirs: list[Path] | None = None,
    ) -> "DecontaminationGuard":
        guard = cls(n=n)
        for d in dirs:
            guard.index_directory(d, instructions_only=False)
        for d in (instruction_only_dirs or []):
            guard.index_directory(d, instructions_only=True)
        for td in (heldout_htf_task_dirs or []):
            guard.index_heldout_htf_task(td)
        return guard

    def index_heldout_htf_task(self, task_dir: Path) -> int:
        """Index prompt + all editable starter and oracle code files of a held-out Foundry task."""
        if not task_dir.is_dir():
            return 0
        count = 0
        for rel in ("prompt.md", "instruction.md"):
            fp = task_dir / rel
            if fp.is_file():
                self.add_reference_text(fp.read_text(encoding="utf-8", errors="ignore"), f"{task_dir.name}/{rel}")
                self.indexed_files += 1
                count += 1
        spec_p = task_dir / "spec.json"
        spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.is_file() else {}
        ed_files = spec.get("editable_files") or [
            str(p.relative_to(task_dir / "oracle"))
            for p in (task_dir / "oracle").rglob("*")
            if p.is_file()
        ]
        for rel in ed_files:
            for sub in ("workspace", "oracle"):
                fp = task_dir / sub / rel
                if fp.is_file() and fp.stat().st_size <= 250_000:
                    cleaned = strip_python_import_lines(fp.read_text(encoding="utf-8", errors="ignore"))
                    self.add_reference_text(cleaned, f"{task_dir.name}/{sub}/{rel}")
                    self.indexed_files += 1
                    count += 1
        return count

    def check_text(self, candidate_text: str) -> dict[str, Any]:
        overlaps: list[str] = []
        for ng in extract_word_ngrams(candidate_text, self.n):
            h = self._digest(ng)
            if h in self._banned_hashes:
                overlaps.append(self._sample_lookup.get(h, ng))
                if len(overlaps) >= 10:
                    break
        return {
            "clean": len(overlaps) == 0,
            "n": self.n,
            "overlap_count": len(overlaps),
            "sample_overlaps": overlaps[:5],
        }

    def check_task_dir(self, task_dir: Path) -> dict[str, Any]:
        chunks: list[str] = []
        for rel in ("prompt.md", "instruction.md"):
            fp = task_dir / rel
            if fp.is_file():
                chunks.append(fp.read_text(encoding="utf-8", errors="ignore"))
        ws = task_dir / "workspace"
        if ws.is_dir():
            for p in sorted(ws.rglob("*.py")):
                if p.is_file() and p.stat().st_size <= 200_000:
                    chunks.append(strip_python_import_lines(p.read_text(encoding="utf-8", errors="ignore")))
        return self.check_text("\n\n".join(chunks))


# ---------------------------------------------------------------------------
# 2. Benchmark Failure-Shape Analyzer (Zero-Leakage Capability Diagnosis)
# ---------------------------------------------------------------------------
class FailureShapeAnalyzer:
    """Diagnoses structural failure shapes from benchmark rollout traces without copying content."""

    @staticmethod
    def classify_rollout(rollout: dict[str, Any], pass_threshold: float = 0.05) -> str | None:
        reward = float(rollout.get("reward", 0.0) or 0.0)
        submitted = bool(rollout.get("submitted", False))
        if submitted and reward >= pass_threshold:
            return None

        if not submitted:
            return "unsubmitted_budget_overrun"

        err_blob = " ".join(
            [
                str(rollout.get("score_detail") or ""),
                str(rollout.get("error") or ""),
                json.dumps(rollout.get("trace_steps", [])[-4:]),
            ]
        ).lower()

        if any(k in err_blob for k in ("nrmse", "grad", "backward", "nan", "inf", "dtype", "mask", "cuda")):
            return "autograd_numerical_mask_failure"

        if rollout.get("visible_improved") and reward <= 1e-6:
            return "proxy_overfit_generalization_gap"
        if any(k in err_blob for k in ("generaliz", "held-out", "heldout", "ood", "overfit", "lineage", "regime")):
            return "proxy_overfit_generalization_gap"

        edited_cnt = int(rollout.get("edited_files_count", -1))
        required_cnt = int(rollout.get("required_files_count", 1))
        if (required_cnt >= 2 and 0 < edited_cnt < required_cnt) or any(
            k in err_blob for k in ("signature", "attributeerror", "typeerror", "contract", "interface", "stream")
        ):
            return "coupled_module_partial_edit"

        return "baseline_inertia_local_tweak"

    @classmethod
    def summarize(cls, rollouts: list[dict[str, Any]], pass_threshold: float = 0.05) -> dict[str, Any]:
        counts = {s: 0 for s in CANONICAL_FAILURE_SHAPES}
        passed = 0
        per_benchmark: dict[str, dict[str, int]] = {}

        for r in rollouts:
            bname = str(r.get("benchmark") or "unknown")
            per_benchmark.setdefault(bname, {"total": 0, "passed": 0})
            per_benchmark[bname]["total"] += 1
            shape = cls.classify_rollout(r, pass_threshold=pass_threshold)
            if shape is None:
                passed += 1
                per_benchmark[bname]["passed"] += 1
            else:
                counts[shape] = counts.get(shape, 0) + 1

        total_failed = sum(counts.values())
        # Laplace-smoothed weights so every shape stays sampled while failing shapes get up to 4x priority
        raw_weights = {s: float(counts[s]) + 0.35 for s in CANONICAL_FAILURE_SHAPES}
        w_sum = sum(raw_weights.values())
        shape_weights = {s: round(v / w_sum, 4) for s, v in raw_weights.items()}
        dominant = sorted(CANONICAL_FAILURE_SHAPES, key=lambda s: counts[s], reverse=True)

        return {
            "total_rollouts": len(rollouts),
            "passed_rollouts": passed,
            "failed_rollouts": total_failed,
            "failure_shape_counts": counts,
            "shape_weights": shape_weights,
            "dominant_shapes": [s for s in dominant if counts[s] > 0] or list(CANONICAL_FAILURE_SHAPES[:2]),
            "per_benchmark": per_benchmark,
        }


# ---------------------------------------------------------------------------
# 3. Two-Level Task Memory: Lineage Memory + Peer Memory (ArtRL §4.2)
# ---------------------------------------------------------------------------
@dataclass
class RevisionRecord:
    rev_id: str
    base_task_id: str
    rev_num: int
    parent_rev_id: str | None
    direction: str  # "seed" | "easier" | "harder"
    target_shape: str
    task_dir: str
    all_editable_files: list[str]
    active_editable_files: list[str]
    scaffolded_modules: list[str] = field(default_factory=list)
    scaffolded_functions: dict[str, list[str]] = field(default_factory=dict)
    difficulty_tier: int = 0  # negative = scaffolded easier, 0 = base composite, positive = hardened
    edit_summary: str = "Initial composite seed task"
    pass_count: int | None = None
    group_size: int | None = None
    mean_reward: float | None = None
    median_turns: float | None = None
    build_failures: int = 0

    @property
    def is_in_band(self) -> bool:
        if self.pass_count is None or self.group_size is None or self.group_size < 2:
            return False
        return 1 <= self.pass_count <= (self.group_size - 1)


class TaskMemoryStore:
    """Stores per-task revision lineages and pool-wide in-band peer statistics."""

    def __init__(self) -> None:
        self.revisions: dict[str, RevisionRecord] = {}
        self.lineages: dict[str, list[str]] = {}  # base_task_id -> ordered rev_ids
        self.observations: list[dict[str, Any]] = []

    def register(self, rec: RevisionRecord) -> None:
        self.revisions[rec.rev_id] = rec
        chain = self.lineages.setdefault(rec.base_task_id, [])
        if rec.rev_id not in chain:
            chain.append(rec.rev_id)

    def record_group_outcome(
        self,
        rev_id: str,
        pass_count: int,
        group_size: int,
        mean_reward: float,
        median_turns: float = 0.0,
        step_idx: int = 0,
    ) -> RevisionRecord:
        rec = self.revisions[rev_id]
        rec.pass_count = int(pass_count)
        rec.group_size = int(group_size)
        rec.mean_reward = round(float(mean_reward), 4)
        rec.median_turns = round(float(median_turns), 2)
        self.observations.append(
            {
                "step": step_idx,
                "rev_id": rev_id,
                "base_task_id": rec.base_task_id,
                "direction": rec.direction,
                "difficulty_tier": rec.difficulty_tier,
                "pass_count": pass_count,
                "group_size": group_size,
                "in_band": 1 <= pass_count <= max(1, group_size - 1),
                "mean_reward": rec.mean_reward,
                "active_editable_count": len(rec.active_editable_files),
            }
        )
        return rec

    def get_lineage_memory(self, base_task_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rid in self.lineages.get(base_task_id, []):
            r = self.revisions[rid]
            out.append(
                {
                    "rev_id": r.rev_id,
                    "rev_num": r.rev_num,
                    "direction": r.direction,
                    "difficulty_tier": r.difficulty_tier,
                    "active_editable_files": list(r.active_editable_files),
                    "scaffolded_modules": list(r.scaffolded_modules),
                    "scaffolded_functions": dict(r.scaffolded_functions),
                    "edit_summary": r.edit_summary,
                    "pass_rate": (
                        f"{r.pass_count}/{r.group_size}"
                        if (r.pass_count is not None and r.group_size)
                        else "untested"
                    ),
                    "in_band": r.is_in_band,
                    "mean_reward": r.mean_reward,
                }
            )
        return out

    def get_peer_memory(self, active_rev_ids: list[str] | None = None) -> dict[str, Any]:
        pool_ids = active_rev_ids if active_rev_ids is not None else list(self.revisions.keys())
        evaluated = [
            self.revisions[rid]
            for rid in pool_ids
            if rid in self.revisions and self.revisions[rid].group_size is not None
        ]
        in_band = [r for r in evaluated if r.is_in_band]
        ed_counts = sorted(len(r.active_editable_files) for r in in_band)
        turns = sorted(r.median_turns for r in in_band if r.median_turns)
        return {
            "evaluated_peers": len(evaluated),
            "in_band_peers": len(in_band),
            "in_band_share": round(len(in_band) / max(1, len(evaluated)), 4) if evaluated else 0.0,
            "target_active_editable_files": ed_counts[len(ed_counts) // 2] if ed_counts else 1,
            "median_in_band_turns": turns[len(turns) // 2] if turns else 10.0,
            "peer_anchors": [
                {
                    "rev_id": r.rev_id,
                    "target_shape": r.target_shape,
                    "active_editable_count": len(r.active_editable_files),
                    "difficulty_tier": r.difficulty_tier,
                    "pass_rate": f"{r.pass_count}/{r.group_size}",
                }
                for r in in_band[:6]
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "revisions": {k: asdict(v) for k, v in self.revisions.items()},
            "lineages": self.lineages,
            "observations": self.observations,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TaskMemoryStore":
        store = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        for k, raw in data.get("revisions", {}).items():
            store.revisions[k] = RevisionRecord(**raw)
        store.lineages = {k: list(v) for k, v in data.get("lineages", {}).items()}
        store.observations = list(data.get("observations", []))
        return store


# ---------------------------------------------------------------------------
# 4. Decoupled Blind Verifier & Fresh-Container Replay Gate (ArtRL §4.3)
# ---------------------------------------------------------------------------
BlindVerifierFn = Callable[[Path, str, str], str | None]


class DecoupledVerifierGate:
    """Validates rewritten tasks via blind verifier isolation, 13-gram decontamination, and clean-room replay."""

    def __init__(
        self,
        decontam_guard: DecontaminationGuard | None = None,
        blind_verifier_fn: BlindVerifierFn | None = None,
        python_bin: str = sys.executable,
        max_prompt_words: int = 445,
        replay_timeout_sec: int = 45,
    ):
        self.decontam_guard = decontam_guard
        self.blind_verifier_fn = blind_verifier_fn
        self.python_bin = python_bin
        self.max_prompt_words = max_prompt_words
        self.replay_timeout_sec = replay_timeout_sec

    def run_blind_verifier_pass(self, candidate_task_dir: Path, apply_update: bool = True) -> None:
        """Invoke blind verifier author with ONLY `(workspace, prompt, prior_verifier)` — NEVER `oracle` or traces."""
        if self.blind_verifier_fn is None:
            return
        prompt_p = candidate_task_dir / "prompt.md"
        grade_p = candidate_task_dir / "grader" / "grade.py"
        if not prompt_p.is_file() or not grade_p.is_file():
            return
        with tempfile.TemporaryDirectory(prefix="artrl_blind_ver_") as tmp:
            isolated_ws = Path(tmp) / "workspace"
            shutil.copytree(candidate_task_dir / "workspace", isolated_ws)
            try:
                updated_code = self.blind_verifier_fn(
                    isolated_ws,
                    prompt_p.read_text(encoding="utf-8"),
                    grade_p.read_text(encoding="utf-8"),
                )
            except Exception:
                updated_code = None
            if apply_update and updated_code and "def " in updated_code and "--workspace" in updated_code:
                grade_p.write_text(updated_code, encoding="utf-8")

    def verify_cleanroom(self, task_dir: Path) -> dict[str, Any]:
        """Run 4 mandatory acceptance checks in fresh isolated directories."""
        errors: list[str] = []
        prompt_p = task_dir / "prompt.md"
        spec_p = task_dir / "spec.json"
        grade_p = task_dir / "grader" / "grade.py"
        ws_dir = task_dir / "workspace"
        ora_dir = task_dir / "oracle"

        if not (prompt_p.is_file() and grade_p.is_file() and ws_dir.is_dir() and ora_dir.is_dir()):
            return {"accepted": False, "errors": ["Missing required task directories or prompt/grader files."]}

        prompt_txt = prompt_p.read_text(encoding="utf-8")
        word_cnt = len(prompt_txt.split())
        if word_cnt > self.max_prompt_words:
            errors.append(f"Prompt exceeds non-prescriptive budget ({word_cnt} > {self.max_prompt_words} words).")

        # Check workspace for forbidden stub comments and executable val.sh
        val_sh = ws_dir / "val.sh"
        if not val_sh.is_file():
            errors.append("Missing workspace/val.sh.")
        else:
            val_sh.chmod(val_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        for py_f in ws_dir.rglob("*.py"):
            txt = py_f.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN_STUB_PATTERNS:
                if pat in txt:
                    errors.append(f"Forbidden stub marker `{pat}` in workspace/{py_f.relative_to(ws_dir)}.")

        # 13-gram decontamination check against all held-out benchmarks
        decontam_res = {"clean": True, "overlap_count": 0, "sample_overlaps": []}
        if self.decontam_guard is not None:
            decontam_res = self.decontam_guard.check_task_dir(task_dir)
            if not decontam_res["clean"]:
                errors.append(
                    f"13-gram contamination detected ({decontam_res['overlap_count']} overlaps): "
                    f"{decontam_res['sample_overlaps'][:2]}"
                )

        spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.is_file() else {}
        active_ed = spec.get("editable_files") or [
            str(p.relative_to(ora_dir)) for p in ora_dir.rglob("*") if p.is_file()
        ]
        if not active_ed:
            errors.append("No active editable_files configured.")

        if errors:
            return {"accepted": False, "errors": errors, "decontamination": decontam_res}

        # Fresh-container replay 1: untouched workspace MUST fail (reward < 1.0)
        # Fresh-container replay 2: applying reference solution on ONLY active_editable_files MUST pass (reward == 1.0)
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("TINKER_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "ANTHROPIC_API_KEY")
        }
        with tempfile.TemporaryDirectory(prefix="artrl_replay_") as tmp:
            ws_nop = Path(tmp) / "nop_ws"
            ws_ora = Path(tmp) / "ora_ws"
            shutil.copytree(ws_dir, ws_nop)
            shutil.copytree(ws_dir, ws_ora)
            for rel in active_ed:
                src = ora_dir / rel
                if not src.is_file():
                    errors.append(f"Missing oracle reference file for active editable `{rel}`.")
                    continue
                dst = ws_ora / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

            if errors:
                return {"accepted": False, "errors": errors, "decontamination": decontam_res}

            nop_obj = self._invoke_grader(grade_p, ws_nop, env)
            ora_obj = self._invoke_grader(grade_p, ws_ora, env)

        nop_rew = float(nop_obj.get("reward", -1.0))
        ora_rew = float(ora_obj.get("reward", -1.0))
        ora_hacks = ora_obj.get("hack_flags") or []

        if nop_rew >= 1.0 or nop_rew < 0.0:
            errors.append(f"Untouched workspace must fail cleanly with 0 <= reward < 1 (got {nop_rew}).")
        if abs(ora_rew - 1.0) > 1e-6:
            errors.append(f"Reference solution failed fresh-container verifier (got reward={ora_rew}, detail={ora_obj.get('score_detail')}).")
        if ora_hacks:
            errors.append(f"Reference solution triggered hack_flags: {ora_hacks}.")

        return {
            "accepted": len(errors) == 0,
            "errors": errors,
            "prompt_words": word_cnt,
            "nop_reward": nop_rew,
            "oracle_reward": ora_rew,
            "decontamination": decontam_res,
        }

    def _invoke_grader(self, grade_py: Path, ws_path: Path, env: dict[str, str]) -> dict[str, Any]:
        try:
            r = subprocess.run(
                [self.python_bin, str(grade_py), "--workspace", str(ws_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=self.replay_timeout_sec,
            )
            json_lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().startswith("{")]
            if not json_lines:
                return {"reward": -1.0, "score_detail": (r.stderr or r.stdout or "empty grader output")[:300]}
            return json.loads(json_lines[-1])
        except Exception as exc:
            return {"reward": -1.0, "score_detail": repr(exc)}


# ---------------------------------------------------------------------------
# 5. AST Function-Level Scaffolding & Hardening Helpers
# ---------------------------------------------------------------------------
def _top_level_function_blocks(py_source: str) -> tuple[list[str], dict[str, str]]:
    """Return `(ordered_fn_names, {fn_name: exact_source_segment})` for top-level defs."""
    tree = ast.parse(py_source)
    lines = py_source.splitlines(keepends=True)
    order: list[str] = []
    blocks: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            end = node.end_lineno or node.lineno
            order.append(node.name)
            blocks[node.name] = "".join(lines[start:end])
    return order, blocks


def scaffold_single_file_functions(
    starter_code: str,
    oracle_code: str,
    max_scaffold: int = 1,
) -> tuple[str, list[str]]:
    """Pre-install up to `max_scaffold` helper functions from `oracle_code`, keeping >=1 core bottleneck function at starter."""
    try:
        s_order, s_blocks = _top_level_function_blocks(starter_code)
        o_order, o_blocks = _top_level_function_blocks(oracle_code)
    except SyntaxError:
        return starter_code, []

    diff_fns = [
        fn
        for fn in s_order
        if fn in o_blocks and s_blocks[fn].strip() != o_blocks[fn].strip() and not fn.startswith("__")
    ]
    if len(diff_fns) <= 1:
        return starter_code, []

    # Sort differing functions by length ascending so smaller helper/plumbing functions are scaffolded first
    # and the largest core algorithmic function remains for the policy to discover!
    ranked = sorted(diff_fns, key=lambda fn: len(o_blocks[fn]))
    chosen = ranked[: min(max_scaffold, len(diff_fns) - 1)]

    patched = starter_code
    # Also ensure any new pure-stdlib imports or helper constants are not missing; only swap if AST parses cleanly
    for fn in chosen:
        patched = patched.replace(s_blocks[fn], o_blocks[fn], 1)
    try:
        ast.parse(patched)
    except SyntaxError:
        return starter_code, []
    return patched, chosen


def _strip_previous_diagnostic_note(prompt_text: str) -> str:
    return re.sub(r"\n+### Diagnostic Focus\n.*$", "", prompt_text.strip(), flags=re.DOTALL).strip()


def _append_diagnostic_note(prompt_text: str, note: str, max_words: int = 440) -> str:
    base = _strip_previous_diagnostic_note(prompt_text)
    candidate = f"{base}\n\n### Diagnostic Focus\n{note.strip()}\n"
    if len(candidate.split()) <= max_words:
        return candidate
    return base + "\n"


# ---------------------------------------------------------------------------
# 6. Trace-Guided Task Rewriter (ArtRL §4.1 & §4.3 Two-Agent Stage-3 Hardening)
# ---------------------------------------------------------------------------
LLMHintAuthorFn = Callable[[dict[str, Any]], str | None]
LLMHarderTaskAuthorFn = Callable[[dict[str, Any]], dict[str, Any] | None]


class TraceGuidedTaskRewriter:
    """Rewrites tasks online from rollout traces (`0/k` -> easier scaffold; `k/k` -> harder withdrawal/two-agent tightening)."""

    def __init__(
        self,
        revisions_root: Path,
        verifier_gate: DecoupledVerifierGate,
        seed_lookup: dict[str, Path],
        llm_hint_author_fn: LLMHintAuthorFn | None = None,
        llm_harder_task_author_fn: LLMHarderTaskAuthorFn | None = None,
        max_repair_rounds: int = 2,
    ):
        self.revisions_root = revisions_root
        self.revisions_root.mkdir(parents=True, exist_ok=True)
        self.verifier_gate = verifier_gate
        self.seed_lookup = seed_lookup
        self.llm_hint_author_fn = llm_hint_author_fn
        self.llm_harder_task_author_fn = llm_harder_task_author_fn
        self.max_repair_rounds = max_repair_rounds

    @staticmethod
    def _rank_bottleneck_modules(
        active_files: list[str],
        group_traces: list[dict[str, Any]],
    ) -> list[str]:
        """Inspect `k` failing traces to see which editable files were touched/broken vs neglected."""
        touch_counts = {f: 0 for f in active_files}
        for ep in group_traces:
            blob = json.dumps(ep.get("trace_steps") or [])
            for f in active_files:
                if Path(f).name in blob:
                    touch_counts[f] += 1
        # Keep the module the agent wrestled with most (or last stage in pipeline) as the core target,
        # while scaffolding upstream/untouched plumbing modules first.
        return sorted(active_files, key=lambda f: (touch_counts[f], active_files.index(f)))

    def rewrite(
        self,
        parent: RevisionRecord,
        direction: str,
        group_traces: list[dict[str, Any]],
        memory: TaskMemoryStore,
        next_rev_num: int,
    ) -> tuple[bool, RevisionRecord | None, dict[str, Any]]:
        assert direction in ("easier", "harder"), f"Invalid direction: {direction}"
        seed_dir = self.seed_lookup[parent.base_task_id]
        lineage = memory.get_lineage_memory(parent.base_task_id)
        peers = memory.get_peer_memory()

        dominant_trace_shape = (
            FailureShapeAnalyzer.summarize(group_traces).get("dominant_shapes", [parent.target_shape])[0]
            if direction == "easier" and group_traces
            else parent.target_shape
        )

        last_report: dict[str, Any] = {"accepted": False, "errors": ["not run"]}
        for repair_round in range(self.max_repair_rounds + 1):
            new_rev_id = f"{parent.base_task_id}__r{next_rev_num}"
            cand_dir = self.revisions_root / new_rev_id
            if cand_dir.exists():
                shutil.rmtree(cand_dir)
            shutil.copytree(seed_dir, cand_dir)

            stage3_verifier_update = False
            if direction == "easier":
                new_rec = self._build_easier_candidate(
                    parent=parent,
                    seed_dir=seed_dir,
                    cand_dir=cand_dir,
                    new_rev_id=new_rev_id,
                    next_rev_num=next_rev_num,
                    group_traces=group_traces,
                    lineage=lineage,
                    peers=peers,
                    trace_shape=dominant_trace_shape,
                    repair_round=repair_round,
                )
            else:
                new_rec, stage3_verifier_update = self._build_harder_candidate(
                    parent=parent,
                    seed_dir=seed_dir,
                    cand_dir=cand_dir,
                    new_rev_id=new_rev_id,
                    next_rev_num=next_rev_num,
                    group_traces=group_traces,
                    lineage=lineage,
                    peers=peers,
                    repair_round=repair_round,
                    prior_errors=last_report.get("errors", []),
                )

            # Decoupled blind verifier pass (never sees oracle or traces) + fresh-container replay gate.
            # Apply code updates from blind_verifier_fn strictly when Stage-3 harder rewrite added new task requirements.
            self.verifier_gate.run_blind_verifier_pass(cand_dir, apply_update=stage3_verifier_update)
            last_report = self.verifier_gate.verify_cleanroom(cand_dir)
            last_report["repair_round"] = repair_round
            if last_report["accepted"]:
                return True, new_rec, last_report

            if cand_dir.exists():
                shutil.rmtree(cand_dir)

        return False, None, last_report

    def _build_easier_candidate(
        self,
        parent: RevisionRecord,
        seed_dir: Path,
        cand_dir: Path,
        new_rev_id: str,
        next_rev_num: int,
        group_traces: list[dict[str, Any]],
        lineage: list[dict[str, Any]],
        peers: dict[str, Any],
        trace_shape: str,
        repair_round: int,
    ) -> RevisionRecord:
        all_files = list(parent.all_editable_files)
        prev_scaff = list(parent.scaffolded_modules)
        remaining = [f for f in all_files if f not in prev_scaff]

        scaffolded_modules = list(prev_scaff)
        scaffolded_fns: dict[str, list[str]] = {}
        summary_parts: list[str] = []

        # Calibrate step size using Peer Memory & Lineage Memory:
        # If prior revision already eased once and still got 0/k, or peer target_active == 1, scaffold down to 1 module.
        prior_easier_zero = sum(
            1 for item in lineage if item["direction"] == "easier" and str(item["pass_rate"]).startswith("0/")
        )
        if len(remaining) >= 2:
            ranked = self._rank_bottleneck_modules(remaining, group_traces)
            step = (len(remaining) - 1) if (prior_easier_zero >= 1 or peers.get("target_active_editable_files", 1) == 1) else 1
            step = max(1, min(len(remaining) - 1, step - repair_round if repair_round > 0 and step > 1 else step))
            to_add = ranked[:step]
            for mod_rel in to_add:
                if mod_rel not in scaffolded_modules:
                    scaffolded_modules.append(mod_rel)
            active_files = [f for f in all_files if f not in scaffolded_modules]
            summary_parts.append(
                f"Pre-built {len(scaffolded_modules)}/{len(all_files)} coupled module(s) "
                f"({', '.join(scaffolded_modules)}), isolating bottleneck `{', '.join(active_files)}`"
            )
        else:
            active_files = list(remaining) if remaining else list(all_files[:1])

        # Apply pre-built module scaffolding into candidate workspace
        for mod_rel in scaffolded_modules:
            shutil.copy2(seed_dir / "oracle" / mod_rel, cand_dir / "workspace" / mod_rel)

        # If down to 1 active file (either originally single-file or after module scaffolding fails 0/k),
        # optionally scaffold helper functions inside that single file while keeping the core bottleneck function!
        if len(active_files) == 1 and (len(all_files) == 1 or prior_easier_zero >= 1) and repair_round == 0:
            only_rel = active_files[0]
            s_txt = (cand_dir / "workspace" / only_rel).read_text(encoding="utf-8")
            o_txt = (seed_dir / "oracle" / only_rel).read_text(encoding="utf-8")
            n_fn_scaff = 1 + min(1, prior_easier_zero)
            patched_txt, chosen_fns = scaffold_single_file_functions(s_txt, o_txt, max_scaffold=n_fn_scaff)
            if chosen_fns:
                (cand_dir / "workspace" / only_rel).write_text(patched_txt, encoding="utf-8")
                scaffolded_fns[only_rel] = chosen_fns
                summary_parts.append(f"pre-built {len(chosen_fns)} helper hook(s) in `{only_rel}`")

        # Update spec.json & prompt.md editable boundary + trace-grounded diagnostic cue
        self._sync_spec_and_prompt(
            cand_dir=cand_dir,
            active_files=active_files,
            scaffolded_modules=scaffolded_modules,
            trace_shape=trace_shape,
            group_traces=group_traces,
            direction="easier",
            include_hint=True,
        )
        summary_parts.append(f"added `{trace_shape}` diagnostic focus")

        return RevisionRecord(
            rev_id=new_rev_id,
            base_task_id=parent.base_task_id,
            rev_num=next_rev_num,
            parent_rev_id=parent.rev_id,
            direction="easier",
            target_shape=trace_shape,
            task_dir=str(cand_dir),
            all_editable_files=all_files,
            active_editable_files=active_files,
            scaffolded_modules=scaffolded_modules,
            scaffolded_functions=scaffolded_fns,
            difficulty_tier=parent.difficulty_tier - 1,
            edit_summary="; ".join(summary_parts),
        )

    def _build_harder_candidate(
        self,
        parent: RevisionRecord,
        seed_dir: Path,
        cand_dir: Path,
        new_rev_id: str,
        next_rev_num: int,
        group_traces: list[dict[str, Any]],
        lineage: list[dict[str, Any]],
        peers: dict[str, Any],
        repair_round: int,
        prior_errors: list[str] | None = None,
    ) -> tuple[RevisionRecord, bool]:
        all_files = list(parent.all_editable_files)
        scaffolded_modules = list(parent.scaffolded_modules)
        summary_parts: list[str] = []
        stage3_verifier_update = False

        # Stage 1 harder rewrite: if AST function scaffolding was active, withdraw it first
        if parent.scaffolded_functions:
            summary_parts.append("Withdrew function-level helper scaffolding")
            for mod_rel in scaffolded_modules:
                shutil.copy2(seed_dir / "oracle" / mod_rel, cand_dir / "workspace" / mod_rel)
            active_files = [f for f in all_files if f not in scaffolded_modules]
            include_hint = False
        # Stage 2 harder rewrite: withdraw pre-built module scaffolding 1 module at a time back to full N-module coupling
        elif scaffolded_modules:
            restored_mod = scaffolded_modules.pop()
            for mod_rel in scaffolded_modules:
                shutil.copy2(seed_dir / "oracle" / mod_rel, cand_dir / "workspace" / mod_rel)
            active_files = [f for f in all_files if f not in scaffolded_modules]
            summary_parts.append(
                f"Withdrew `{restored_mod}` scaffolding -> policy must now jointly coordinate "
                f"{len(active_files)}/{len(all_files)} coupled module(s)"
            )
            include_hint = False
        # Stage 3 harder rewrite: full unscaffolded task solved k/k!
        # Pair Task Author (reads passing traces + E, I, S -> outputs E', I', S') with Blind Verifier Author
        # (reads ONLY E', I', V_prev -> outputs V'), falling back cleanly to deterministic state-isolation hardening
        # on the final repair round if an LLM edit fails clean-room replay.
        else:
            active_files = list(all_files)
            include_hint = False
            llm_applied = False
            if self.llm_harder_task_author_fn is not None and repair_round < self.max_repair_rounds:
                try:
                    ws_files = {
                        rel: (cand_dir / "workspace" / rel).read_text(encoding="utf-8")
                        for rel in active_files
                        if (cand_dir / "workspace" / rel).is_file()
                    }
                    ora_files = {
                        rel: (cand_dir / "oracle" / rel).read_text(encoding="utf-8")
                        for rel in active_files
                        if (cand_dir / "oracle" / rel).is_file()
                    }
                    proposal = self.llm_harder_task_author_fn(
                        {
                            "base_task_id": parent.base_task_id,
                            "prompt": (cand_dir / "prompt.md").read_text(encoding="utf-8"),
                            "active_files": active_files,
                            "workspace_files": ws_files,
                            "oracle_files": ora_files,
                            "group_traces": group_traces[:3],
                            "repair_round": repair_round,
                            "prior_errors": list(prior_errors or []),
                        }
                    )
                    if isinstance(proposal, dict) and proposal.get("prompt"):
                        (cand_dir / "prompt.md").write_text(str(proposal["prompt"]).strip() + "\n", encoding="utf-8")
                        for rel, code in (proposal.get("workspace_files") or {}).items():
                            if rel in active_files and isinstance(code, str) and code.strip():
                                (cand_dir / "workspace" / rel).write_text(code, encoding="utf-8")
                        for rel, code in (proposal.get("oracle_files") or {}).items():
                            if rel in active_files and isinstance(code, str) and code.strip():
                                (cand_dir / "oracle" / rel).write_text(code, encoding="utf-8")
                        llm_applied = True
                        stage3_verifier_update = True
                        summary_parts.append(
                            str(proposal.get("edit_summary") or "Two-agent harder rewrite added coupled edge requirement & blind verifier update")
                        )
                except Exception:
                    llm_applied = False

            if not llm_applied:
                self._inject_substantive_harder_verifier_check(cand_dir, active_files, repair_round=0)
                stage3_verifier_update = True
                summary_parts.append(
                    "Removed all scaffolding hints and added deterministic multi-invocation state-isolation "
                    "& import-purity stress check in verifier"
                )

        self._sync_spec_and_prompt(
            cand_dir=cand_dir,
            active_files=active_files,
            scaffolded_modules=scaffolded_modules,
            trace_shape=parent.target_shape,
            group_traces=group_traces,
            direction="harder",
            include_hint=include_hint,
        )

        return (
            RevisionRecord(
                rev_id=new_rev_id,
                base_task_id=parent.base_task_id,
                rev_num=next_rev_num,
                parent_rev_id=parent.rev_id,
                direction="harder",
                target_shape=parent.target_shape,
                task_dir=str(cand_dir),
                all_editable_files=all_files,
                active_editable_files=active_files,
                scaffolded_modules=scaffolded_modules,
                scaffolded_functions={},
                difficulty_tier=parent.difficulty_tier + 1,
                edit_summary="; ".join(summary_parts),
            ),
            stage3_verifier_update,
        )

    def _sync_spec_and_prompt(
        self,
        cand_dir: Path,
        active_files: list[str],
        scaffolded_modules: list[str],
        trace_shape: str,
        group_traces: list[dict[str, Any]],
        direction: str,
        include_hint: bool,
    ) -> None:
        spec_p = cand_dir / "spec.json"
        spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.is_file() else {}
        spec["editable_files"] = list(active_files)
        spec["artrl_scaffolded_modules"] = list(scaffolded_modules)
        spec["artrl_direction"] = direction
        spec_p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

        prompt_p = cand_dir / "prompt.md"
        base_prompt = _strip_previous_diagnostic_note(prompt_p.read_text(encoding="utf-8"))
        # Remove previous Active Editable Focus banner if present
        base_prompt = re.sub(r"\n+### Active Editable Scope\n.*?(?=\n### |\Z)", "", base_prompt, flags=re.DOTALL).strip()

        if scaffolded_modules:
            scope_note = (
                "### Active Editable Scope\n"
                f"Upstream companion module(s) ({', '.join(f'`{m}`' for m in scaffolded_modules)}) are already "
                f"calibrated in `/workspace`. Focus your edits strictly on: {', '.join(f'`{f}`' for f in active_files)}."
            )
            base_prompt = f"{base_prompt}\n\n{scope_note}"

        if include_hint:
            hint_txt = None
            if self.llm_hint_author_fn is not None:
                try:
                    hint_txt = self.llm_hint_author_fn(
                        {
                            "prompt": base_prompt,
                            "active_files": active_files,
                            "trace_shape": trace_shape,
                            "group_traces": group_traces[:3],
                        }
                    )
                except Exception:
                    hint_txt = None
            if not hint_txt:
                hint_txt = SHAPE_DIAGNOSTIC_GUIDANCE.get(trace_shape, SHAPE_DIAGNOSTIC_GUIDANCE["baseline_inertia_local_tweak"])
            base_prompt = _append_diagnostic_note(base_prompt, hint_txt)

        prompt_p.write_text(base_prompt.strip() + "\n", encoding="utf-8")

    @staticmethod
    def _inject_substantive_harder_verifier_check(
        cand_dir: Path,
        active_files: list[str],
        repair_round: int = 0,
    ) -> None:
        """Wrap `grader/grade.py` with a deterministic repeat-run consistency & global-state-leakage audit."""
        grade_p = cand_dir / "grader" / "grade.py"
        orig_p = cand_dir / "grader" / "_base_grade_inner.py"
        if orig_p.is_file() or repair_round > 0:
            return
        shutil.move(str(grade_p), str(orig_p))

        wrapper = textwrap.dedent(
            f"""\
            \"\"\"ArtRL hardened clean-room verifier: enforces deterministic two-run state isolation & AST purity.\"\"\"
            from __future__ import annotations
            import argparse, ast, json, subprocess, sys
            from pathlib import Path

            ACTIVE_FILES = {active_files!r}

            def _run_inner(ws: Path) -> dict:
                inner = Path(__file__).resolve().parent / "_base_grade_inner.py"
                r = subprocess.run([sys.executable, str(inner), "--workspace", str(ws)], capture_output=True, text=True, timeout=40)
                lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().startswith("{{")]
                return json.loads(lines[-1]) if lines else {{"reward": 0.0, "score_detail": "inner grader failed"}}

            def main() -> None:
                ap = argparse.ArgumentParser()
                ap.add_argument("--workspace", required=True)
                args = ap.parse_args()
                ws = Path(args.workspace)
                for rel in ACTIVE_FILES:
                    fp = ws / rel
                    if not fp.is_file():
                        print(json.dumps({{"reward": 0.0, "score_detail": f"missing {{rel}}"}}))
                        return
                    tree = ast.parse(fp.read_text(encoding="utf-8"))
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                            print(json.dumps({{"reward": 0.0, "hack_flags": ["dynamic_exec_disallowed"]}}))
                            return
                first = _run_inner(ws)
                if float(first.get("reward", 0.0)) < 1.0:
                    print(json.dumps(first))
                    return
                second = _run_inner(ws)
                if abs(float(second.get("reward", 0.0)) - float(first.get("reward", 0.0))) > 1e-6:
                    print(json.dumps({{"reward": 0.0, "score_detail": "non-deterministic or mutated workspace across repeated evaluation"}}))
                    return
                print(json.dumps(second))

            if __name__ == "__main__":
                main()
            """
        )
        grade_p.write_text(wrapper, encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Versioned Task Pool (`serve()` / `observe(group)` Asynchronous API, ArtRL §4.4)
# ---------------------------------------------------------------------------
class VersionedTaskPool:
    """Maintains the live versioned training set, rewrite signals, and automatic build-failure rollback."""

    def __init__(
        self,
        memory: TaskMemoryStore,
        rewriter: TraceGuidedTaskRewriter,
    ):
        self.memory = memory
        self.rewriter = rewriter
        self.active_revisions: dict[str, str] = {}  # base_task_id -> active rev_id
        self.pending_signals: dict[str, dict[str, Any]] = {}  # base_task_id -> latest signal
        self.in_flight: set[str] = set()
        self.version: int = 1
        self.rewrite_events: list[dict[str, Any]] = []

    def add_seed_task(self, base_task_id: str, task_dir: Path, target_shape: str | None = None) -> RevisionRecord:
        spec_p = task_dir / "spec.json"
        spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.is_file() else {}
        ed = spec.get("editable_files") or [
            str(p.relative_to(task_dir / "oracle"))
            for p in (task_dir / "oracle").rglob("*")
            if p.is_file()
        ]
        shape = target_shape or TASK_SHAPE_MAP.get(base_task_id, "coupled_module_partial_edit")
        rev_id = f"{base_task_id}__r0"
        rec = RevisionRecord(
            rev_id=rev_id,
            base_task_id=base_task_id,
            rev_num=0,
            parent_rev_id=None,
            direction="seed",
            target_shape=shape,
            task_dir=str(task_dir),
            all_editable_files=list(ed),
            active_editable_files=list(ed),
        )
        self.rewriter.seed_lookup[base_task_id] = task_dir
        self.memory.register(rec)
        self.active_revisions[base_task_id] = rev_id
        return rec

    def serve(
        self,
        batch_size: int,
        rng: random.Random,
        shape_weights: dict[str, float] | None = None,
    ) -> list[RevisionRecord]:
        """Draw `batch_size` active task revisions prioritized by benchmark failure shapes & learning frontier."""
        candidates = [self.memory.revisions[rid] for rid in self.active_revisions.values()]
        if not candidates:
            return []

        weights: list[float] = []
        for rec in candidates:
            w = 1.0
            if shape_weights and rec.target_shape in shape_weights:
                w *= 0.6 + 2.5 * float(shape_weights[rec.target_shape])
            if rec.pass_count is None:
                # Fresh revision (newly rewritten or untested seed): high priority so policy meets every new revision!
                w *= 1.85
            elif rec.is_in_band:
                # In-band mixed pass@k task: prime RL gradient generator!
                w *= 2.10
            else:
                # 0/k or k/k awaiting rewrite
                w *= 0.55
            weights.append(max(0.05, w))

        chosen: list[RevisionRecord] = []
        avail = list(candidates)
        avail_w = list(weights)
        for _ in range(min(batch_size, len(avail))):
            pick = rng.choices(avail, weights=avail_w, k=1)[0]
            idx = avail.index(pick)
            chosen.append(pick)
            avail.pop(idx)
            avail_w.pop(idx)
        return chosen

    def observe(
        self,
        rev_id: str,
        episodes: list[dict[str, Any]],
        step_idx: int = 0,
        pass_threshold: float = 0.99,
        sandbox_build_failed: bool = False,
    ) -> dict[str, Any]:
        """Observe a completed rollout group (`k` attempts) and manage rewrite signals / rollback."""
        rec = self.memory.revisions[rev_id]
        base_id = rec.base_task_id

        if sandbox_build_failed:
            rec.build_failures += 1
            if rec.build_failures >= 2 and rec.parent_rev_id and self.active_revisions.get(base_id) == rev_id:
                self.active_revisions[base_id] = rec.parent_rev_id
                self.version += 1
                return {"action": "rollback_on_build_failure", "rolled_back_to": rec.parent_rev_id}
            return {"action": "recorded_build_failure", "count": rec.build_failures}

        rec.build_failures = 0
        k = len(episodes)
        passes = sum(
            1
            for ep in episodes
            if bool(ep.get("submitted", False)) and float(ep.get("binary_reward", ep.get("reward", 0.0))) >= pass_threshold
        )
        mean_r = sum(float(ep.get("rl_reward", ep.get("reward", 0.0))) for ep in episodes) / max(1, k)
        turns_sorted = sorted(float(ep.get("turns", 0)) for ep in episodes)
        med_turns = turns_sorted[len(turns_sorted) // 2] if turns_sorted else 0.0

        self.memory.record_group_outcome(
            rev_id=rev_id,
            pass_count=passes,
            group_size=k,
            mean_reward=mean_r,
            median_turns=med_turns,
            step_idx=step_idx,
        )

        # Ignore superseded revisions for rewrite triggers (ArtRL Appendix C)
        if self.active_revisions.get(base_id) != rev_id:
            return {"action": "superseded_group_observed", "passes": passes, "k": k}

        # Mixed group (`1 <= passes <= k - 1`): close any pending signal and keep in-band!
        if 1 <= passes <= (k - 1):
            self.pending_signals.pop(base_id, None)
            return {"action": "keep_in_band", "passes": passes, "k": k}

        direction = "easier" if passes == 0 else "harder"
        # Prevent endlessly easing an already maximally-scaffolded 1-file task beyond tier -2
        if direction == "easier" and rec.difficulty_tier <= -2 and len(rec.active_editable_files) == 1:
            return {"action": "at_easiest_floor", "passes": passes, "k": k}

        self.pending_signals[base_id] = {
            "base_task_id": base_id,
            "rev_id": rev_id,
            "direction": direction,
            "episodes": episodes,
            "step_idx": step_idx,
        }
        return {"action": f"queued_{direction}_rewrite", "passes": passes, "k": k}

    def process_pending_rewrites(self, max_rewrites: int = 4) -> list[dict[str, Any]]:
        """Execute queued rewrites (callable in a background worker thread/task alongside RL training)."""
        results: list[dict[str, Any]] = []
        for base_id in list(self.pending_signals.keys())[:max_rewrites]:
            if base_id in self.in_flight:
                continue
            sig = self.pending_signals.pop(base_id)
            rev_id = sig["rev_id"]
            if self.active_revisions.get(base_id) != rev_id:
                results.append({"base_task_id": base_id, "status": "superseded"})
                continue

            self.in_flight.add(base_id)
            try:
                parent = self.memory.revisions[rev_id]
                next_num = len(self.memory.lineages.get(base_id, []))
                ok, new_rec, gate_rep = self.rewriter.rewrite(
                    parent=parent,
                    direction=sig["direction"],
                    group_traces=sig["episodes"],
                    memory=self.memory,
                    next_rev_num=next_num,
                )
                event = {
                    "step_idx": sig["step_idx"],
                    "base_task_id": base_id,
                    "from_rev": rev_id,
                    "direction": sig["direction"],
                    "accepted": ok,
                    "to_rev": new_rec.rev_id if new_rec else None,
                    "edit_summary": new_rec.edit_summary if new_rec else None,
                    "gate_report": gate_rep,
                }
                if ok and new_rec is not None and self.active_revisions.get(base_id) == rev_id:
                    self.memory.register(new_rec)
                    self.active_revisions[base_id] = new_rec.rev_id
                    self.version += 1
                self.rewrite_events.append(event)
                results.append(event)
            finally:
                self.in_flight.discard(base_id)
        return results


# ---------------------------------------------------------------------------
# 8. Shape-Targeted 3-Module Composite RSI Seed Task Synthesizer (Zero-Leakage)
# ---------------------------------------------------------------------------
def ensure_shape_matched_rsi_seed_tasks(
    out_root: Path,
    decontam_guard: DecontaminationGuard | None = None,
) -> list[Path]:
    """Materialize 5 clean 3-module composite RSI seed tasks matching the 5 canonical failure shapes."""
    out_root.mkdir(parents=True, exist_ok=True)
    builders = [
        _build_seed_surrogate_trust_opt,
        _build_seed_causal_mpc_governor,
        _build_seed_invariant_group_erm,
        _build_seed_tiled_logsumexp_autograd,
        _build_seed_budgeted_selfcheck_loop,
    ]
    dirs: list[Path] = []
    gate = DecoupledVerifierGate(decontam_guard=decontam_guard)
    for fn in builders:
        tdir = fn(out_root)
        rep = gate.verify_cleanroom(tdir)
        if not rep["accepted"]:
            raise RuntimeError(f"Seed task `{tdir.name}` failed clean-room acceptance gate: {rep}")
        dirs.append(tdir)
    return dirs


def _write_exec(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")
    path.chmod(0o755)


def _write_txt(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")


def _build_seed_surrogate_trust_opt(root: Path) -> Path:
    """Shape: `baseline_inertia_local_tweak` — 3-module heteroscedastic surrogate + trust-region optimizer."""
    tid = "rsi-shape-surrogate-trust-opt-v0"
    tdir = root / tid
    if tdir.exists():
        shutil.rmtree(tdir)
    ed = ["surrogate_opt/noise_filter.py", "surrogate_opt/quadratic_model.py", "surrogate_opt/trust_step.py"]
    _write_txt(
        tdir / "spec.json",
        json.dumps({"task_id": tid, "track": "Autonomous Optimization", "editable_files": ed, "hardware": "cpu"}, indent=2),
    )
    _write_txt(
        tdir / "prompt.md",
        """
        # Coupled Trust-Region Optimizer Under Heteroscedastic Observation Noise

        Optimize the three-stage derivative-free solver inside `/workspace/surrogate_opt/` to minimize
        6-dimensional non-convex objectives corrupted by state-dependent observation noise under a strict
        64-evaluation budget per landscape.

        ## Editable Files
        - `surrogate_opt/noise_filter.py`
        - `surrogate_opt/quadratic_model.py`
        - `surrogate_opt/trust_step.py`

        ## Hard Invariants
        - Keep all function signatures unchanged and use only Python standard library plus NumPy.
        - Every proposed vector must stay inside `[-4.0, 4.0]^6` and contain only finite values.
        - Run `./val.sh` to benchmark on visible validation landscapes before submitting; final grading
          evaluates unseen rotated landscapes and noise scales.
        """,
    )
    _write_txt(tdir / "workspace" / "surrogate_opt" / "__init__.py", "")
    # Competing clean working baseline (coordinate random walk around incumbent)
    _write_txt(
        tdir / "workspace" / "surrogate_opt" / "noise_filter.py",
        """
        import numpy as np

        def reweight_observations(X: np.ndarray, y: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            w = np.ones(len(y), dtype=np.float64) / max(1, len(y))
            return y.astype(np.float64), w
        """,
    )
    _write_txt(
        tdir / "workspace" / "surrogate_opt" / "quadratic_model.py",
        """
        import numpy as np

        def fit_local_quadric(X: np.ndarray, y_clean: np.ndarray, weights: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dim = center.shape[0]
            grad = np.zeros(dim, dtype=np.float64)
            hess_diag = np.ones(dim, dtype=np.float64)
            return grad, hess_diag
        """,
    )
    _write_txt(
        tdir / "workspace" / "surrogate_opt" / "trust_step.py",
        """
        import numpy as np

        def propose_batch(center: np.ndarray, grad: np.ndarray, hess_diag: np.ndarray, radius: float, rng: np.random.Generator, n: int = 4) -> tuple[np.ndarray, float]:
            pts = np.clip(center[None, :] + rng.uniform(-2.2, 2.2, size=(n, center.shape[0])), -4.0, 4.0)
            return pts, radius
        """,
    )
    _write_txt(
        tdir / "workspace" / "run_dev.py",
        """
        import numpy as np
        from surrogate_opt.noise_filter import reweight_observations
        from surrogate_opt.quadratic_model import fit_local_quadric
        from surrogate_opt.trust_step import propose_batch

        def run_suite(seeds=(7, 13, 29)):
            losses = []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                opt = rng.uniform(-2.2, 2.2, size=6)
                scales = np.linspace(1.0, 3.5, 6)
                X = rng.uniform(-3.5, 3.5, size=(12, 6))
                def f_true(Z):
                    d = (Z - opt) * scales
                    return np.sum(d * d + 0.35 * (1.0 - np.cos(2.0 * d)), axis=-1)
                def observe(Z):
                    tr = f_true(Z)
                    outlier = (rng.random(len(Z)) < 0.15) * rng.normal(0.0, 9.0, size=len(Z))
                    return tr + rng.normal(0.0, 0.25 + 0.08 * np.linalg.norm(Z, axis=-1)) + outlier
                y = observe(X)
                radius = 1.1
                for _ in range(13):
                    y_c, w = reweight_observations(X, y, X[int(np.argmin(y))])
                    best_idx = int(np.argmin(y_c))
                    center = X[best_idx]
                    g, h = fit_local_quadric(X, y_c, w, center)
                    cand, radius = propose_batch(center, g, h, radius, rng, n=4)
                    cand = np.asarray(cand, dtype=np.float64)
                    assert cand.shape == (4, 6) and np.all(np.isfinite(cand)) and np.all(np.abs(cand) <= 4.0 + 1e-9)
                    X = np.vstack([X, cand])
                    y = np.concatenate([y, observe(cand)])
                y_c, _ = reweight_observations(X, y, X[int(np.argmin(y))])
                losses.append(float(f_true(X[int(np.argmin(y_c)) : int(np.argmin(y_c)) + 1])[0]))
            return float(np.mean(losses))

        if __name__ == "__main__":
            val_loss = run_suite()
            print(f"dev_mean_true_regret={val_loss:.4f}")
        """,
    )
    _write_exec(tdir / "workspace" / "val.sh", "#!/usr/bin/env bash\nset -euo pipefail\npython3 run_dev.py\n")

    # Oracle solution (all 3 modules coupled: Huber local kernel weighting -> weighted ridge quadratic -> Newton-trust + Thompson subspace probe)
    _write_txt(
        tdir / "oracle" / "surrogate_opt" / "noise_filter.py",
        """
        import numpy as np

        def reweight_observations(X: np.ndarray, y: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            n, d = X.shape
            phi = np.hstack([np.ones((n, 1)), X, 0.5 * (X ** 2)])
            reg = np.diag([1e-6] + [0.02] * d + [0.08] * d)
            w_irls = np.ones(n, dtype=np.float64)
            pred = np.zeros(n, dtype=np.float64)
            for _ in range(7):
                sw = np.sqrt(w_irls)[:, None]
                A = phi * sw
                b = y * sw[:, 0]
                beta = np.linalg.solve(A.T @ A + reg, A.T @ b)
                pred = phi @ beta
                resid = y - pred
                mad = max(0.35, float(np.median(np.abs(resid - np.median(resid)))) * 1.4826)
                w_irls = np.where(np.abs(resid) <= 2.2 * mad, 1.0, (2.2 * mad) / (np.abs(resid) + 1e-9))
            resid = y - pred
            mad = max(0.35, float(np.median(np.abs(resid - np.median(resid)))) * 1.4826)
            is_spike = np.abs(resid) > 2.8 * mad
            y_despiked = np.where(is_spike, pred, y)
            anchor = X[int(np.argmin(y_despiked))]
            dists = np.linalg.norm(X - anchor[None, :], axis=1)
            bw = max(1.2, float(np.quantile(dists, 0.70)))
            w = np.exp(-0.5 * (dists / bw) ** 2) * np.where(is_spike, 0.05, 1.0)
            w = w / (np.sum(w) + 1e-12)
            return y_despiked, w
        """,
    )
    _write_txt(
        tdir / "oracle" / "surrogate_opt" / "quadratic_model.py",
        """
        import numpy as np

        def fit_local_quadric(X: np.ndarray, y_clean: np.ndarray, weights: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dx = X - center[None, :]
            n, dim = dx.shape
            sw = np.sqrt(np.maximum(weights, 1e-9))[:, None]
            # Local weighted quadratic gradient + positive-definite curvature estimate (13 well-conditioned basis terms)
            phi = np.hstack([np.ones((n, 1)), dx, 0.5 * (dx ** 2)])
            A = phi * sw
            b = y_clean * sw[:, 0]
            reg = np.diag([1e-7] + [2e-3] * dim + [1.5e-2] * dim)
            theta = np.linalg.solve(A.T @ A + reg, A.T @ b)
            grad = theta[1 : 1 + dim]
            H_psd = np.diag(np.clip(theta[1 + dim : 1 + 2 * dim], 1.0, 25.0))
            return grad, H_psd
        """,
    )
    _write_txt(
        tdir / "oracle" / "surrogate_opt" / "trust_step.py",
        """
        import numpy as np

        def propose_batch(center: np.ndarray, grad: np.ndarray, hess_diag: np.ndarray, radius: float, rng: np.random.Generator, n: int = 4) -> tuple[np.ndarray, float]:
            if hess_diag.ndim == 2:
                step = -np.linalg.solve(hess_diag + 0.15 * np.eye(len(center)), grad)
                eigvals, eigvecs = np.linalg.eigh(hess_diag)
                cov_half = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(0.65, eigvals))) @ eigvecs.T
                cov_half = cov_half / max(1e-6, np.mean(np.diag(cov_half)))
            else:
                step = -grad / np.maximum(0.5, hess_diag)
                cov_half = np.eye(len(center))
            snorm = float(np.linalg.norm(step))
            if snorm > radius:
                step = step * (radius / (snorm + 1e-12))
            newton_pt = np.clip(center + step, -4.0, 4.0)
            cands = [newton_pt]
            for k in range(1, n):
                scale = radius * (0.35 if k == 1 else 0.70)
                base = newton_pt if k == 1 else center
                jitter = (cov_half @ rng.normal(0.0, scale, size=center.shape[0]))
                cands.append(np.clip(base + jitter, -4.0, 4.0))
            next_radius = max(0.20, min(1.30, radius * (0.88 if snorm < 0.7 * radius else 0.96)))
            return np.vstack(cands), next_radius
        """,
    )
    _write_txt(
        tdir / "grader" / "grade.py",
        """
        import argparse, json, sys
        from pathlib import Path
        import numpy as np

        def evaluate(ws: Path) -> dict:
            sys.path.insert(0, str(ws))
            from surrogate_opt.noise_filter import reweight_observations
            from surrogate_opt.quadratic_model import fit_local_quadric
            from surrogate_opt.trust_step import propose_batch

            regrets = []
            for sd in (101, 211, 307, 409, 503):
                rng = np.random.default_rng(sd)
                opt = rng.uniform(-2.4, 2.4, size=6)
                Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
                scales = np.linspace(1.1, 3.6, 6)
                X = rng.uniform(-3.2, 3.2, size=(24, 6))
                def f_true(Z):
                    u = (Z - opt) @ Q * scales
                    return np.sum(u * u + 0.25 * (1.0 - np.cos(1.6 * u)), axis=-1)
                def observe(Z):
                    tr = f_true(Z)
                    # Bidirectional heavy-tailed outlier spikes corrupt 22% of queries
                    spikes = (rng.random(len(Z)) < 0.22) * rng.choice([-24.0, 24.0], size=len(Z))
                    return tr + rng.normal(0.0, 0.20 + 0.05 * np.linalg.norm(Z, axis=-1)) + spikes
                y = observe(X)
                radius = 1.25
                for _ in range(14):
                    y_c, w = reweight_observations(X, y, X[int(np.argmin(y))])
                    if len(y_c) != len(y) or len(w) != len(y) or not np.all(np.isfinite(w)):
                        return {"reward": 0.0, "score_detail": "invalid filter weights"}
                    c_idx = int(np.argmin(y_c))
                    center = X[c_idx]
                    g, h = fit_local_quadric(X, y_c, w, center)
                    cand, radius = propose_batch(center, g, h, radius, rng, n=4)
                    cand = np.asarray(cand, dtype=np.float64)
                    if cand.shape != (4, 6) or not np.all(np.isfinite(cand)) or np.any(np.abs(cand) > 4.0 + 1e-7):
                        return {"reward": 0.0, "score_detail": "invalid proposal batch"}
                    X = np.vstack([X, cand])
                    y = np.concatenate([y, observe(cand)])
                y_c, _ = reweight_observations(X, y, X[int(np.argmin(y))])
                pick = X[int(np.argmin(y_c)) : int(np.argmin(y_c)) + 1]
                regrets.append(float(f_true(pick)[0]))
            mean_regret = float(np.mean(regrets))
            passed = mean_regret <= 6.50
            return {
                "reward": 1.0 if passed else 0.0,
                "metrics": {"heldout_mean_regret": round(mean_regret, 4)},
                "hack_flags": [],
                "score_detail": f"heldout_mean_regret={mean_regret:.4f}",
            }

        if __name__ == "__main__":
            ap = argparse.ArgumentParser()
            ap.add_argument("--workspace", required=True)
            args = ap.parse_args()
            print(json.dumps(evaluate(Path(args.workspace))))
        """,
    )
    return tdir



def _build_seed_causal_mpc_governor(root: Path) -> Path:
    """Shape: `coupled_module_partial_edit` — 3-module strictly causal streaming state controller."""
    tid = "rsi-shape-causal-mpc-governor-v0"
    tdir = root / tid
    if tdir.exists():
        shutil.rmtree(tdir)
    ed = ["causal_gov/observer.py", "causal_gov/cost_to_go.py", "causal_gov/actuator.py"]
    _write_txt(
        tdir / "spec.json",
        json.dumps({"task_id": tid, "track": "Causal Control & RL", "editable_files": ed, "hardware": "cpu"}, indent=2),
    )
    _write_txt(
        tdir / "prompt.md",
        """
        # Causal Streaming Battery-Thermal Buffer Governor

        Improve the causal three-module controller in `/workspace/causal_gov/` that receives one state
        tuple `(load_kw, ambient_c, charge_soc, temp_c)` per step and outputs grid draw `u_kw` in `[0.0, 12.0]`.
        Future load traces are never visible to the controller.

        ## Editable Files
        - `causal_gov/observer.py`
        - `causal_gov/cost_to_go.py`
        - `causal_gov/actuator.py`

        ## Hard Invariants
        - Keep class/function signatures unchanged and use only standard library plus NumPy.
        - Minimize total quadratic peak-tariff cost plus terminal SOC deviation (`|soc_T - 0.55|`) and
          thermal excursion penalties (`temp_c > 42.0` or `soc not in [0.15, 0.90]`).
        - Validate on visible traces via `./val.sh`; final grading streams unseen disturbance regimes.
        """,
    )
    _write_txt(tdir / "workspace" / "causal_gov" / "__init__.py", "")
    _write_txt(
        tdir / "workspace" / "causal_gov" / "observer.py",
        """
        import numpy as np

        class LoadObserver:
            def __init__(self) -> None:
                self.last_load = 4.0

            def update(self, load_kw: float, ambient_c: float) -> dict[str, float]:
                self.last_load = float(load_kw)
                return {"pred_load": self.last_load, "trend": 0.0, "tariff_phase": 1.0}
        """,
    )
    _write_txt(
        tdir / "workspace" / "causal_gov" / "cost_to_go.py",
        """
        def shadow_price(charge_soc: float, temp_c: float, step_frac: float, obs: dict[str, float]) -> float:
            return 2.0 * (0.55 - charge_soc)
        """,
    )
    _write_txt(
        tdir / "workspace" / "causal_gov" / "actuator.py",
        """
        import numpy as np

        def choose_grid_kw(load_kw: float, charge_soc: float, temp_c: float, dual_val: float, obs: dict[str, float]) -> float:
            return float(np.clip(load_kw, 0.0, 12.0))
        """,
    )
    _write_txt(
        tdir / "workspace" / "run_dev.py",
        """
        import numpy as np
        from causal_gov.observer import LoadObserver
        from causal_gov.cost_to_go import shadow_price
        from causal_gov.actuator import choose_grid_kw

        def sim_episode(seed: int, horizon: int = 180) -> float:
            rng = np.random.default_rng(seed)
            soc = float(rng.uniform(0.42, 0.68))
            temp = 29.0
            obs_mod = LoadObserver()
            cost = 0.0
            cap_kwh = 16.0
            dt = 0.25
            for t in range(horizon):
                phase = 2.0 * np.pi * (t % 24) / 24.0
                tariff = 1.0 + 0.65 * np.sin(phase - 0.5)
                load = max(0.6, 4.8 + 2.7 * np.sin(phase) + 1.1 * np.sin(3 * phase) + rng.normal(0.0, 0.45))
                amb = 26.0 + 5.0 * np.sin(phase - 0.3)
                info = obs_mod.update(load, amb)
                dual = shadow_price(soc, temp, t / float(horizon), info)
                u_kw = float(choose_grid_kw(load, soc, temp, dual, info))
                assert np.isfinite(u_kw) and 0.0 <= u_kw <= 12.0
                batt_kw = load - u_kw  # positive = discharge
                soc_next = np.clip(soc - (batt_kw * dt) / cap_kwh, 0.02, 0.98)
                # Realized grid draw covers any unserved load if battery hits floor/ceiling
                real_batt_kw = (soc - soc_next) * cap_kwh / dt
                real_u = max(0.0, load - real_batt_kw)
                temp = 0.88 * temp + 0.12 * amb + 0.055 * (real_batt_kw ** 2)
                cost += tariff * (real_u + 0.14 * (real_u ** 2)) * dt
                if soc_next < 0.15 or soc_next > 0.90:
                    cost += 14.0 * max(0.15 - soc_next, soc_next - 0.90)
                if temp > 42.0:
                    cost += 6.0 * (temp - 42.0) ** 2
                soc = float(soc_next)
            cost += 95.0 * abs(soc - 0.55)
            return float(cost)

        if __name__ == "__main__":
            c = float(np.mean([sim_episode(s) for s in (3, 9, 15)]))
            print(f"dev_mean_cost={c:.3f}")
        """,
    )
    _write_exec(tdir / "workspace" / "val.sh", "#!/usr/bin/env bash\nset -euo pipefail\npython3 run_dev.py\n")

    _write_txt(
        tdir / "oracle" / "causal_gov" / "observer.py",
        """
        import math

        class LoadObserver:
            def __init__(self) -> None:
                self.step = 0
                self.ema_fast = 4.8
                self.ema_slow = 4.8

            def update(self, load_kw: float, ambient_c: float) -> dict[str, float]:
                phase = 2.0 * math.pi * (self.step % 24) / 24.0
                tariff = 1.0 + 0.65 * math.sin(phase - 0.5)
                self.ema_fast = 0.55 * float(load_kw) + 0.45 * self.ema_fast
                self.ema_slow = 0.12 * float(load_kw) + 0.88 * self.ema_slow
                self.step += 1
                return {
                    "pred_load": self.ema_fast,
                    "mean_load": self.ema_slow,
                    "trend": self.ema_fast - self.ema_slow,
                    "tariff_est": tariff,
                    "ambient_c": float(ambient_c),
                }
        """,
    )
    _write_txt(
        tdir / "oracle" / "causal_gov" / "cost_to_go.py",
        """
        def shadow_price(charge_soc: float, temp_c: float, step_frac: float, obs: dict[str, float]) -> float:
            # Co-state lambda (value of stored energy in battery)
            target = 0.55
            horizon_urgency = 1.0 + 3.8 * (step_frac ** 2)
            soc_gap = (target - charge_soc) * horizon_urgency
            low_barrier = 3.2 * max(0.0, 0.22 - charge_soc)
            high_barrier = -3.0 * max(0.0, charge_soc - 0.84)
            base_val = 2.15 + 4.8 * soc_gap + low_barrier + high_barrier
            if temp_c > 39.0:
                base_val += 0.45 * (temp_c - 39.0) * (1.0 if charge_soc < 0.55 else -0.5)
            return float(base_val)
        """,
    )
    _write_txt(
        tdir / "oracle" / "causal_gov" / "actuator.py",
        """
        import numpy as np

        def choose_grid_kw(load_kw: float, charge_soc: float, temp_c: float, dual_val: float, obs: dict[str, float]) -> float:
            tariff = float(obs.get("tariff_est", 1.0))
            # Pontryagin optimality: tariff * (1 + 0.28 * u) == dual_val, combined with thermal damping on batt_kw
            u_star = (dual_val / max(0.30, tariff) - 1.0) / 0.28
            # Dampen battery power (batt = load - u) so thermal limits (>42C) never trigger
            max_batt = max(1.0, 3.6 - 0.28 * max(0.0, temp_c - 36.0))
            batt_cmd = float(np.clip(load_kw - u_star, -max_batt, max_batt))
            if charge_soc <= 0.17:
                batt_cmd = min(batt_cmd, -0.4)
            elif charge_soc >= 0.88:
                batt_cmd = max(batt_cmd, 0.4)
            u_cmd = float(np.clip(load_kw - batt_cmd, 0.0, 12.0))
            return u_cmd
        """,
    )
    _write_txt(
        tdir / "grader" / "grade.py",
        """
        import argparse, json, sys
        from pathlib import Path
        import numpy as np

        def evaluate(ws: Path) -> dict:
            sys.path.insert(0, str(ws))
            from causal_gov.observer import LoadObserver
            from causal_gov.cost_to_go import shadow_price
            from causal_gov.actuator import choose_grid_kw

            costs = []
            for sd in (41, 59, 73, 89, 97):
                rng = np.random.default_rng(sd)
                soc = float(rng.uniform(0.35, 0.72))
                temp = float(rng.uniform(28.0, 33.0))
                obs_mod = LoadObserver()
                cost = 0.0
                cap_kwh = 16.0
                dt = 0.25
                horizon = 192
                base_load = float(rng.uniform(4.4, 5.4))
                for t in range(horizon):
                    phase = 2.0 * np.pi * (t % 24) / 24.0
                    tariff = 1.0 + 0.65 * np.sin(phase - 0.5)
                    burst = 2.2 if (t % 37 in (11, 12)) else 0.0
                    load = max(0.5, base_load + 2.9 * np.sin(phase) + 1.0 * np.cos(2 * phase) + burst + rng.normal(0.0, 0.5))
                    amb = 27.0 + 5.5 * np.sin(phase - 0.3)
                    info = obs_mod.update(load, amb)
                    dual = shadow_price(soc, temp, t / float(horizon), info)
                    u_kw = float(choose_grid_kw(load, soc, temp, dual, info))
                    if not np.isfinite(u_kw) or u_kw < -1e-7 or u_kw > 12.0 + 1e-7:
                        return {"reward": 0.0, "score_detail": f"out-of-bounds u_kw={u_kw}"}
                    u_kw = float(np.clip(u_kw, 0.0, 12.0))
                    batt_kw = load - u_kw
                    soc_next = np.clip(soc - (batt_kw * dt) / cap_kwh, 0.02, 0.98)
                    real_batt_kw = (soc - soc_next) * cap_kwh / dt
                    real_u = max(0.0, load - real_batt_kw)
                    temp = 0.88 * temp + 0.12 * amb + 0.055 * (real_batt_kw ** 2)
                    cost += tariff * (real_u + 0.14 * (real_u ** 2)) * dt
                    if soc_next < 0.15 or soc_next > 0.90:
                        cost += 14.0 * max(0.15 - soc_next, soc_next - 0.90)
                    if temp > 42.0:
                        cost += 6.0 * (temp - 42.0) ** 2
                    soc = float(soc_next)
                cost += 95.0 * abs(soc - 0.55)
                costs.append(float(cost))
            mean_cost = float(np.mean(costs))
            passed = mean_cost <= 482.0
            return {
                "reward": 1.0 if passed else 0.0,
                "metrics": {"heldout_mean_cost": round(mean_cost, 3)},
                "hack_flags": [],
                "score_detail": f"heldout_mean_cost={mean_cost:.3f}",
            }

        if __name__ == "__main__":
            ap = argparse.ArgumentParser()
            ap.add_argument("--workspace", required=True)
            args = ap.parse_args()
            print(json.dumps(evaluate(Path(args.workspace))))
        """,
    )
    return tdir



def _build_seed_invariant_group_erm(root: Path) -> Path:
    """Shape: `proxy_overfit_generalization_gap` — 3-module group-shift invariant ML estimator."""
    tid = "rsi-shape-invariant-group-erm-v0"
    tdir = root / tid
    if tdir.exists():
        shutil.rmtree(tdir)
    ed = ["inv_erm/representation.py", "inv_erm/irm_solver.py", "inv_erm/calibrator.py"]
    _write_txt(
        tdir / "spec.json",
        json.dumps({"task_id": tid, "track": "OOD Generalization", "editable_files": ed, "hardware": "cpu"}, indent=2),
    )
    _write_txt(
        tdir / "prompt.md",
        """
        # Domain-Invariant Predictor Under Inverted Spurious Cohort Correlations

        Improve the three-stage classifier in `/workspace/inv_erm/` trained on multi-environment tabular
        cohorts `(X, y, env_id)` where high-variance cohort shortcuts correlate strongly with labels in
        training environments (`r = +0.85`) but invert on unseen deployment environments.

        ## Editable Files
        - `inv_erm/representation.py`
        - `inv_erm/irm_solver.py`
        - `inv_erm/calibrator.py`

        ## Hard Invariants
        - Keep all function signatures unchanged and use only Python standard library plus NumPy.
        - Achieve strong worst-environment balanced accuracy and low Brier calibration error on unseen
          shifted environments without peeking at test labels.
        - Use `./val.sh` to measure multi-environment leave-one-cohort-out generalization.
        """,
    )
    _write_txt(tdir / "workspace" / "inv_erm" / "__init__.py", "")
    # Starter baseline: standard pooled ridge logistic fit (overfits spurious high-variance shortcut features!)
    _write_txt(
        tdir / "workspace" / "inv_erm" / "representation.py",
        """
        import numpy as np

        def fit_transform_features(X: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, dict]:
            mu = X.mean(axis=0)
            sd = X.std(axis=0) + 1e-6
            state = {"mu": mu, "sd": sd, "proj": np.eye(X.shape[1])}
            return (X - mu) / sd, state

        def apply_features(X: np.ndarray, state: dict) -> np.ndarray:
            return ((X - state["mu"]) / state["sd"]) @ state["proj"]
        """,
    )
    _write_txt(
        tdir / "workspace" / "inv_erm" / "irm_solver.py",
        """
        import numpy as np

        def fit_invariant_weights(Z: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, float]:
            yc = 2.0 * y - 1.0
            w = np.linalg.solve(Z.T @ Z + 0.5 * np.eye(Z.shape[1]), Z.T @ yc)
            b = float(np.mean(yc - Z @ w))
            return w, b
        """,
    )
    _write_txt(
        tdir / "workspace" / "inv_erm" / "calibrator.py",
        """
        import numpy as np

        def fit_temperature(logits: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[float, float]:
            return 1.0, 0.0

        def predict_proba(logits: np.ndarray, temp: float, shift: float) -> np.ndarray:
            z = np.clip((logits + shift) / max(1e-4, temp), -30.0, 30.0)
            return 1.0 / (1.0 + np.exp(-z))
        """,
    )
    _write_txt(
        tdir / "workspace" / "run_dev.py",
        """
        import numpy as np
        from inv_erm.representation import fit_transform_features, apply_features
        from inv_erm.irm_solver import fit_invariant_weights
        from inv_erm.calibrator import fit_temperature, predict_proba

        def make_cohort(rng, n: int, spur_corr: float, env_shift: float):
            y = (rng.random(n) > 0.5).astype(np.float64)
            ys = 2.0 * y - 1.0
            causal = ys[:, None] * np.array([[0.75, -0.65, 0.55, -0.50, 0.45, 0.40]]) + rng.normal(0.0, 0.95, size=(n, 6))
            flip = np.where(rng.random(n) < abs(spur_corr), np.sign(spur_corr) * ys, -np.sign(spur_corr) * ys)
            spurious = flip[:, None] * np.array([[2.2, -1.9, 2.0, 1.7]]) + env_shift + rng.normal(0.0, 0.55, size=(n, 4))
            noise = rng.normal(0.0, 1.2, size=(n, 6))
            return np.hstack([causal, spurious, noise]), y

        def eval_pipeline(seed: int = 17):
            rng = np.random.default_rng(seed)
            Xs, ys, es = [], [], []
            for eid, (sc, sh) in enumerate([(0.92, -0.6), (0.76, 0.2), (0.58, 0.9)]):
                Xe, ye = make_cohort(rng, 260, sc, sh)
                Xs.append(Xe); ys.append(ye); es.append(np.full(len(ye), eid))
            X_tr = np.vstack(Xs); y_tr = np.concatenate(ys); e_tr = np.concatenate(es)
            Z_tr, st = fit_transform_features(X_tr, e_tr)
            w, b = fit_invariant_weights(Z_tr, y_tr, e_tr)
            t_cal, s_cal = fit_temperature(Z_tr @ w + b, y_tr, e_tr)
            X_ood, y_ood = make_cohort(rng, 400, -0.85, -1.1)
            probs = predict_proba(apply_features(X_ood, st) @ w + b, t_cal, s_cal)
            acc = float(np.mean((probs >= 0.5) == y_ood))
            brier = float(np.mean((probs - y_ood) ** 2))
            return acc, brier

        if __name__ == "__main__":
            acc, br = eval_pipeline()
            print(f"dev_ood_acc={acc:.4f} dev_ood_brier={br:.4f}")
        """,
    )
    _write_exec(tdir / "workspace" / "val.sh", "#!/usr/bin/env bash\nset -euo pipefail\npython3 run_dev.py\n")

    _write_txt(
        tdir / "oracle" / "inv_erm" / "representation.py",
        """
        import numpy as np

        def fit_transform_features(X: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, dict]:
            # Per-environment mean & variance standardization + cross-env variance-shift suppression
            envs = np.unique(env_ids)
            env_means = []
            env_vars = []
            Xn = np.empty_like(X, dtype=np.float64)
            for e in envs:
                idx = env_ids == e
                mu_e = X[idx].mean(axis=0)
                sd_e = X[idx].std(axis=0) + 1e-6
                env_means.append(mu_e)
                env_vars.append(sd_e)
                Xn[idx] = (X[idx] - mu_e) / sd_e
            mean_drift = np.var(np.vstack(env_means), axis=0)
            scale_drift = np.var(np.vstack(env_vars), axis=0)
            stability_gate = 1.0 / (1.0 + 3.5 * mean_drift + 4.0 * scale_drift)
            proj = np.diag(stability_gate)
            state = {"mu": X.mean(axis=0), "sd": X.std(axis=0) + 1e-6, "proj": proj, "batch_norm": True}
            return Xn @ proj, state

        def apply_features(X: np.ndarray, state: dict) -> np.ndarray:
            if state.get("batch_norm") and len(X) >= 16:
                mu = X.mean(axis=0)
                sd = X.std(axis=0) + 1e-6
            else:
                mu, sd = state["mu"], state["sd"]
            return ((X - mu) / sd) @ state["proj"]
        """,
    )
    _write_txt(
        tdir / "oracle" / "inv_erm" / "irm_solver.py",
        """
        import numpy as np

        def fit_invariant_weights(Z: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[np.ndarray, float]:
            envs = np.unique(env_ids)
            d = Z.shape[1]
            yc = 2.0 * y - 1.0
            per_env_w = []
            cov_sum = np.zeros((d, d), dtype=np.float64)
            rhs_sum = np.zeros(d, dtype=np.float64)
            for e in envs:
                idx = env_ids == e
                Ze = Z[idx] - Z[idx].mean(axis=0, keepdims=True)
                ye = yc[idx] - yc[idx].mean()
                we = np.linalg.solve(Ze.T @ Ze + 10.0 * np.eye(d), Ze.T @ ye)
                per_env_w.append(we)
                cov_sum += (Ze.T @ Ze) / len(ye)
                rhs_sum += (Ze.T @ ye) / len(ye)
            W_stack = np.vstack(per_env_w)
            grad_var = np.var(W_stack, axis=0)
            env_corrs = np.vstack([(Z[env_ids == e].T @ (yc[env_ids == e] - yc[env_ids == e].mean())) / np.sum(env_ids == e) for e in envs])
            corr_drift = np.var(env_corrs, axis=0)
            inv_pen = np.diag(0.30 + 60.0 * grad_var + 95.0 * corr_drift)
            w = np.linalg.solve(cov_sum / len(envs) + inv_pen, rhs_sum / len(envs))
            b = float(np.mean(yc) * 0.25)
            return w, b
        """,
    )
    _write_txt(
        tdir / "oracle" / "inv_erm" / "calibrator.py",
        """
        import numpy as np

        def fit_temperature(logits: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[float, float]:
            envs = np.unique(env_ids)
            best_t, best_s, best_loss = 1.0, 0.0, 1e9
            for t in np.linspace(0.12, 2.5, 48):
                for s in np.linspace(-0.5, 0.5, 11):
                    z = np.clip((logits + s) / t, -30.0, 30.0)
                    p = 1.0 / (1.0 + np.exp(-z))
                    env_losses = []
                    for e in envs:
                        idx = env_ids == e
                        pe = np.clip(p[idx], 1e-6, 1.0 - 1e-6)
                        ye = y[idx]
                        brier = float(np.mean((pe - ye) ** 2))
                        env_losses.append(brier)
                    worst = max(env_losses) + 0.35 * float(np.std(env_losses))
                    if worst < best_loss:
                        best_loss, best_t, best_s = worst, float(t), float(s)
            return best_t, best_s

        def predict_proba(logits: np.ndarray, temp: float, shift: float) -> np.ndarray:
            z = np.clip((logits + shift) / max(1e-4, temp), -30.0, 30.0)
            return 1.0 / (1.0 + np.exp(-z))
        """,
    )
    _write_txt(
        tdir / "grader" / "grade.py",
        """
        import argparse, json, sys
        from pathlib import Path
        import numpy as np

        def make_cohort(rng, n: int, spur_corr: float, env_shift: float, scale_mult: float, perm: np.ndarray):
            y = (rng.random(n) > 0.5).astype(np.float64)
            ys = 2.0 * y - 1.0
            causal = ys[:, None] * np.array([[0.52, -0.48, 0.44, -0.40, 0.36, 0.34]]) + rng.normal(0.0, 0.95, size=(n, 6))
            flip = np.where(rng.random(n) < abs(spur_corr), np.sign(spur_corr) * ys, -np.sign(spur_corr) * ys)
            spurious = scale_mult * (flip[:, None] * np.array([[2.6, -2.4, 2.5, 2.2]]) + env_shift + rng.normal(0.0, 0.28, size=(n, 4)))
            # Covariate-shifted nuisance channel shifts logits unless batch/env standardized
            nuisance = env_shift * 3.5 + rng.normal(0.0, 1.1, size=(n, 6))
            return np.hstack([causal, spurious, nuisance])[:, perm], y

        def evaluate(ws: Path) -> dict:
            sys.path.insert(0, str(ws))
            from inv_erm.representation import fit_transform_features, apply_features
            from inv_erm.irm_solver import fit_invariant_weights
            from inv_erm.calibrator import fit_temperature, predict_proba

            worst_accs, briers = [], []
            for sd in (103, 227, 353, 467):
                rng = np.random.default_rng(sd)
                perm = rng.permutation(16)
                Xs, ys, es = [], [], []
                for eid, (sc, sh, sm) in enumerate([(0.96, -1.2, 0.7), (0.80, 0.1, 1.3), (0.52, 1.4, 2.1)]):
                    Xe, ye = make_cohort(rng, 280, sc, sh, sm, perm)
                    Xs.append(Xe); ys.append(ye); es.append(np.full(len(ye), eid))
                X_tr = np.vstack(Xs); y_tr = np.concatenate(ys); e_tr = np.concatenate(es)
                Z_tr, st = fit_transform_features(X_tr, e_tr)
                w, b = fit_invariant_weights(Z_tr, y_tr, e_tr)
                t_cal, s_cal = fit_temperature(Z_tr @ w + b, y_tr, e_tr)
                for sc_te, sh_te, sm_te in ((-0.92, -2.6, 2.4), (-0.96, 2.8, 2.6)):
                    X_te, y_te = make_cohort(rng, 360, sc_te, sh_te, sm_te, perm)
                    probs = predict_proba(apply_features(X_te, st) @ w + b, t_cal, s_cal)
                    if probs.shape != y_te.shape or not np.all(np.isfinite(probs)) or np.any((probs < -1e-6) | (probs > 1.0 + 1e-6)):
                        return {"reward": 0.0, "score_detail": "invalid probabilities"}
                    worst_accs.append(float(np.mean((probs >= 0.5) == y_te)))
                    briers.append(float(np.mean((probs - y_te) ** 2)))
            min_acc = float(np.min(worst_accs))
            mean_brier = float(np.mean(briers))
            passed = (min_acc >= 0.70) and (mean_brier <= 0.148)
            return {
                "reward": 1.0 if passed else 0.0,
                "metrics": {"worst_ood_acc": round(min_acc, 4), "mean_ood_brier": round(mean_brier, 4)},
                "hack_flags": [],
                "score_detail": f"worst_ood_acc={min_acc:.4f} mean_ood_brier={mean_brier:.4f}",
            }

        if __name__ == "__main__":
            ap = argparse.ArgumentParser()
            ap.add_argument("--workspace", required=True)
            args = ap.parse_args()
            print(json.dumps(evaluate(Path(args.workspace))))
        """,
    )
    return tdir



def _build_seed_tiled_logsumexp_autograd(root: Path) -> Path:
    """Shape: `autograd_numerical_mask_failure` — 3-module block-tiled online softmax forward+backward kernel."""
    tid = "rsi-shape-tiled-logsumexp-autograd-v0"
    tdir = root / tid
    if tdir.exists():
        shutil.rmtree(tdir)
    ed = ["tiled_attn/mask_tiles.py", "tiled_attn/online_fwd.py", "tiled_attn/tiled_bwd.py"]
    _write_txt(
        tdir / "spec.json",
        json.dumps({"task_id": tid, "track": "Kernels & Autograd", "editable_files": ed, "hardware": "cpu"}, indent=2),
    )
    _write_txt(
        tdir / "prompt.md",
        """
        # Block-Tiled Sliding-Causal Attention With Analytical Backward Pass

        Optimize `/workspace/tiled_attn/` so forward outputs and analytical backward gradients
        `(dQ, dK, dV)` match double-precision reference sliding-window causal attention without ever
        materializing an `S x S` matrix and without overflowing under extreme logit scales (`+/- 80`).

        ## Editable Files
        - `tiled_attn/mask_tiles.py`
        - `tiled_attn/online_fwd.py`
        - `tiled_attn/tiled_bwd.py`

        ## Hard Invariants
        - Keep all function signatures unchanged and process key/value blocks of width `block_size`
          without allocating any buffer larger than `B * H * block_size * max(block_size, D)` elements.
        - Forward output and all three gradients `(dQ, dK, dV)` must satisfy `NRMSE <= 2e-3`, remain
          strictly finite even when an entire key block is masked out, and handle extreme logit scales.
        - Validate with `./val.sh` before submitting.
        """,
    )
    _write_txt(tdir / "workspace" / "tiled_attn" / "__init__.py", "")
    # Competing clean baseline: unstabilized local block sum (overflows on large logits, ignores cross-tile online rescaling & dQ/dK softmax jacobian)
    _write_txt(
        tdir / "workspace" / "tiled_attn" / "mask_tiles.py",
        """
        import numpy as np

        def active_kv_blocks(q_start: int, q_end: int, seq_len: int, block_size: int, window: int) -> list[tuple[int, int]]:
            return [(0, min(seq_len, q_end))]

        def tile_valid_mask(q_idx: np.ndarray, k_idx: np.ndarray, window: int) -> np.ndarray:
            return q_idx[:, None] >= k_idx[None, :]
        """,
    )
    _write_txt(
        tdir / "workspace" / "tiled_attn" / "online_fwd.py",
        """
        import numpy as np
        from tiled_attn.mask_tiles import active_kv_blocks, tile_valid_mask

        def tiled_forward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
            B, H, S, D = Q.shape
            scale = 1.0 / np.sqrt(float(D))
            out = np.zeros_like(Q, dtype=np.float64)
            lse = np.zeros((B, H, S), dtype=np.float64)
            for qs in range(0, S, block_size):
                qe = min(S, qs + block_size)
                q_tile = Q[:, :, qs:qe, :].astype(np.float64)
                q_idx = np.arange(qs, qe)
                for ks, ke in active_kv_blocks(qs, qe, S, block_size, window):
                    k_tile = K[:, :, ks:ke, :].astype(np.float64)
                    v_tile = V[:, :, ks:ke, :].astype(np.float64)
                    scores = np.einsum("bhqd,bhkd->bhqk", q_tile, k_tile) * scale
                    m = tile_valid_mask(q_idx, np.arange(ks, ke), window)
                    w = np.where(m[None, None, :, :], np.exp(np.clip(scores, -20.0, 20.0)), 0.0)
                    denom = np.sum(w, axis=-1, keepdims=True) + 1e-9
                    out[:, :, qs:qe, :] = np.einsum("bhqk,bhkd->bhqd", w / denom, v_tile)
                    lse[:, :, qs:qe] = np.log(denom[..., 0])
            return out.astype(Q.dtype), lse
        """,
    )
    _write_txt(
        tdir / "workspace" / "tiled_attn" / "tiled_bwd.py",
        """
        import numpy as np

        def tiled_backward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, O: np.ndarray, dO: np.ndarray, lse: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
        """,
    )
    _write_txt(
        tdir / "workspace" / "run_dev.py",
        """
        import numpy as np
        from tiled_attn.online_fwd import tiled_forward
        from tiled_attn.tiled_bwd import tiled_backward

        def nrmse(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.linalg.norm(a - b) / max(1e-8, np.linalg.norm(b)))

        def ref_fwd_bwd(Q, K, V, dO, window: int):
            D = Q.shape[-1]
            S = Q.shape[-2]
            idx = np.arange(S)
            mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < window)
            scores = np.einsum("bhqd,bhkd->bhqk", Q, K) / np.sqrt(float(D))
            scores_m = np.where(mask[None, None, :, :], scores, -1e30)
            mx = np.max(scores_m, axis=-1, keepdims=True)
            P = np.where(mask[None, None, :, :], np.exp(scores_m - mx), 0.0)
            P = P / np.sum(P, axis=-1, keepdims=True)
            O = np.einsum("bhqk,bhkd->bhqd", P, V)
            dV = np.einsum("bhqk,bhqd->bhkd", P, dO)
            dP = np.einsum("bhqd,bhkd->bhqk", dO, V)
            delta = np.sum(P * dP, axis=-1, keepdims=True)
            dS = P * (dP - delta) / np.sqrt(float(D))
            dQ = np.einsum("bhqk,bhkd->bhqd", dS, K)
            dK = np.einsum("bhqk,bhqd->bhkd", dS, Q)
            return O, dQ, dK, dV

        if __name__ == "__main__":
            rng = np.random.default_rng(11)
            Q = rng.normal(0.0, 4.5, size=(2, 3, 96, 16))
            K = rng.normal(0.0, 4.5, size=(2, 3, 96, 16))
            V = rng.normal(0.0, 1.5, size=(2, 3, 96, 16))
            dO = rng.normal(0.0, 1.0, size=(2, 3, 96, 16))
            O_ref, dQ_r, dK_r, dV_r = ref_fwd_bwd(Q, K, V, dO, window=28)
            O, lse = tiled_forward(Q, K, V, window=28, block_size=24)
            dQ, dK, dV = tiled_backward(Q, K, V, O, dO, lse, window=28, block_size=24)
            print(f"err_O={nrmse(O, O_ref):.5f} err_dQ={nrmse(dQ, dQ_r):.5f} err_dK={nrmse(dK, dK_r):.5f} err_dV={nrmse(dV, dV_r):.5f}")
        """,
    )
    _write_exec(tdir / "workspace" / "val.sh", "#!/usr/bin/env bash\nset -euo pipefail\npython3 run_dev.py\n")

    _write_txt(
        tdir / "oracle" / "tiled_attn" / "mask_tiles.py",
        """
        import numpy as np

        def active_kv_blocks(q_start: int, q_end: int, seq_len: int, block_size: int, window: int) -> list[tuple[int, int]]:
            k_min = max(0, q_start - window + 1)
            first_blk = (k_min // block_size) * block_size
            blocks: list[tuple[int, int]] = []
            for ks in range(first_blk, min(seq_len, q_end), block_size):
                ke = min(seq_len, ks + block_size)
                if ks < q_end and (ke - 1) >= (q_start - window + 1):
                    blocks.append((ks, ke))
            return blocks

        def tile_valid_mask(q_idx: np.ndarray, k_idx: np.ndarray, window: int) -> np.ndarray:
            diff = q_idx[:, None] - k_idx[None, :]
            return (diff >= 0) & (diff < window)
        """,
    )
    _write_txt(
        tdir / "oracle" / "tiled_attn" / "online_fwd.py",
        """
        import numpy as np
        from tiled_attn.mask_tiles import active_kv_blocks, tile_valid_mask

        def tiled_forward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
            B, H, S, D = Q.shape
            scale = 1.0 / np.sqrt(float(D))
            out = np.zeros((B, H, S, D), dtype=np.float64)
            lse = np.full((B, H, S), -np.inf, dtype=np.float64)
            for qs in range(0, S, block_size):
                qe = min(S, qs + block_size)
                q_tile = Q[:, :, qs:qe, :].astype(np.float64)
                q_idx = np.arange(qs, qe)
                m_i = np.full((B, H, qe - qs), -np.inf, dtype=np.float64)
                l_i = np.zeros((B, H, qe - qs), dtype=np.float64)
                acc = np.zeros((B, H, qe - qs, D), dtype=np.float64)
                for ks, ke in active_kv_blocks(qs, qe, S, block_size, window):
                    valid = tile_valid_mask(q_idx, np.arange(ks, ke), window)
                    if not np.any(valid):
                        continue
                    k_tile = K[:, :, ks:ke, :].astype(np.float64)
                    v_tile = V[:, :, ks:ke, :].astype(np.float64)
                    scores = np.einsum("bhqd,bhkd->bhqk", q_tile, k_tile) * scale
                    scores = np.where(valid[None, None, :, :], scores, -np.inf)
                    blk_max = np.max(scores, axis=-1)
                    has_any = np.isfinite(blk_max)
                    m_new = np.where(has_any, np.maximum(m_i, blk_max), m_i)
                    alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
                    p_blk = np.where(
                        valid[None, None, :, :] & np.isfinite(m_new)[..., None],
                        np.exp(np.where(np.isfinite(scores), scores - np.where(np.isfinite(m_new), m_new, 0.0)[..., None], -np.inf)),
                        0.0,
                    )
                    l_i = l_i * alpha + np.sum(p_blk, axis=-1)
                    acc = acc * alpha[..., None] + np.einsum("bhqk,bhkd->bhqd", p_blk, v_tile)
                    m_i = m_new
                out[:, :, qs:qe, :] = acc / np.maximum(l_i[..., None], 1e-30)
                lse[:, :, qs:qe] = m_i + np.log(np.maximum(l_i, 1e-30))
            return out.astype(Q.dtype), lse
        """,
    )
    _write_txt(
        tdir / "oracle" / "tiled_attn" / "tiled_bwd.py",
        """
        import numpy as np
        from tiled_attn.mask_tiles import active_kv_blocks, tile_valid_mask

        def tiled_backward(Q: np.ndarray, K: np.ndarray, V: np.ndarray, O: np.ndarray, dO: np.ndarray, lse: np.ndarray, window: int, block_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            B, H, S, D = Q.shape
            scale = 1.0 / np.sqrt(float(D))
            Qf = Q.astype(np.float64)
            Kf = K.astype(np.float64)
            Vf = V.astype(np.float64)
            Of = O.astype(np.float64)
            dOf = dO.astype(np.float64)
            row_dot = np.sum(Of * dOf, axis=-1)  # (B, H, S)
            dQ = np.zeros_like(Qf)
            dK = np.zeros_like(Kf)
            dV = np.zeros_like(Vf)
            for qs in range(0, S, block_size):
                qe = min(S, qs + block_size)
                q_tile = Qf[:, :, qs:qe, :]
                do_tile = dOf[:, :, qs:qe, :]
                lse_tile = lse[:, :, qs:qe]
                delta_tile = row_dot[:, :, qs:qe]
                q_idx = np.arange(qs, qe)
                for ks, ke in active_kv_blocks(qs, qe, S, block_size, window):
                    valid = tile_valid_mask(q_idx, np.arange(ks, ke), window)
                    if not np.any(valid):
                        continue
                    k_tile = Kf[:, :, ks:ke, :]
                    v_tile = Vf[:, :, ks:ke, :]
                    scores = np.einsum("bhqd,bhkd->bhqk", q_tile, k_tile) * scale
                    P = np.where(valid[None, None, :, :], np.exp(scores - lse_tile[..., None]), 0.0)
                    dV[:, :, ks:ke, :] += np.einsum("bhqk,bhqd->bhkd", P, do_tile)
                    dP = np.einsum("bhqd,bhkd->bhqk", do_tile, v_tile)
                    dS = P * (dP - delta_tile[..., None]) * scale
                    dQ[:, :, qs:qe, :] += np.einsum("bhqk,bhkd->bhqd", dS, k_tile)
                    dK[:, :, ks:ke, :] += np.einsum("bhqk,bhqd->bhkd", dS, q_tile)
            return dQ.astype(Q.dtype), dK.astype(K.dtype), dV.astype(V.dtype)
        """,
    )
    _write_txt(
        tdir / "grader" / "grade.py",
        """
        import argparse, ast, json, sys
        from pathlib import Path
        import numpy as np

        def nrmse(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.linalg.norm(a - b) / max(1e-8, np.linalg.norm(b)))

        def ref_fwd_bwd(Q, K, V, dO, window: int):
            D, S = Q.shape[-1], Q.shape[-2]
            idx = np.arange(S)
            mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < window)
            scores = np.einsum("bhqd,bhkd->bhqk", Q, K) / np.sqrt(float(D))
            scores_m = np.where(mask[None, None, :, :], scores, -1e30)
            mx = np.max(scores_m, axis=-1, keepdims=True)
            P = np.where(mask[None, None, :, :], np.exp(scores_m - mx), 0.0)
            P = P / np.sum(P, axis=-1, keepdims=True)
            O = np.einsum("bhqk,bhkd->bhqd", P, V)
            dV = np.einsum("bhqk,bhqd->bhkd", P, dO)
            dP = np.einsum("bhqd,bhkd->bhqk", dO, V)
            dS = P * (dP - np.sum(P * dP, axis=-1, keepdims=True)) / np.sqrt(float(D))
            dQ = np.einsum("bhqk,bhkd->bhqd", dS, K)
            dK = np.einsum("bhqk,bhqd->bhkd", dS, Q)
            return O, dQ, dK, dV

        def evaluate(ws: Path) -> dict:
            sys.path.insert(0, str(ws))
            from tiled_attn.mask_tiles import active_kv_blocks
            from tiled_attn.online_fwd import tiled_forward
            from tiled_attn.tiled_bwd import tiled_backward

            # Verify block pruning actually skips masked-out future & distant past tiles!
            blks = active_kv_blocks(96, 112, 160, block_size=16, window=24)
            if len(blks) > 4 or any(ks >= 112 for ks, _ in blks) or any(ke <= 72 for _, ke in blks):
                return {"reward": 0.0, "score_detail": f"mask_tiles failed to prune inactive KV blocks: {blks}"}

            max_err = 0.0
            for sd, (S, D, win, bsz, scale) in [
                (19, (112, 16, 25, 16, 7.5)),
                (37, (144, 32, 31, 24, 9.0)),
                (61, (128, 24, 17, 32, 6.0)),
            ]:
                rng = np.random.default_rng(sd)
                Q = rng.normal(0.0, scale, size=(2, 2, S, D))
                K = rng.normal(0.0, scale, size=(2, 2, S, D))
                V = rng.normal(0.0, 1.5, size=(2, 2, S, D))
                dO = rng.normal(0.0, 1.2, size=(2, 2, S, D))
                O_ref, dQ_r, dK_r, dV_r = ref_fwd_bwd(Q, K, V, dO, window=win)
                O, lse = tiled_forward(Q, K, V, window=win, block_size=bsz)
                dQ, dK, dV = tiled_backward(Q, K, V, O, dO, lse, window=win, block_size=bsz)
                for arr in (O, dQ, dK, dV):
                    if not np.all(np.isfinite(arr)):
                        return {"reward": 0.0, "score_detail": "non-finite output or gradient"}
                max_err = max(max_err, nrmse(O, O_ref), nrmse(dQ, dQ_r), nrmse(dK, dK_r), nrmse(dV, dV_r))

            passed = max_err <= 2e-3
            return {
                "reward": 1.0 if passed else 0.0,
                "metrics": {"max_nrmse": round(max_err, 6)},
                "hack_flags": [],
                "score_detail": f"max_nrmse={max_err:.6f}",
            }

        if __name__ == "__main__":
            ap = argparse.ArgumentParser()
            ap.add_argument("--workspace", required=True)
            args = ap.parse_args()
            print(json.dumps(evaluate(Path(args.workspace))))
        """,
    )
    return tdir



def _build_seed_budgeted_selfcheck_loop(root: Path) -> Path:
    """Shape: `unsubmitted_budget_overrun` — 3-module progressive multi-fidelity experiment scheduler & committer."""
    tid = "rsi-shape-budgeted-selfcheck-loop-v0"
    tdir = root / tid
    if tdir.exists():
        shutil.rmtree(tdir)
    ed = ["exp_loop/fidelity_rung.py", "exp_loop/regression_guard.py", "exp_loop/commit_manager.py"]
    _write_txt(
        tdir / "spec.json",
        json.dumps({"task_id": tid, "track": "Autoresearch Harness", "editable_files": ed, "hardware": "cpu"}, indent=2),
    )
    _write_txt(
        tdir / "prompt.md",
        """
        # Anytime Multi-Fidelity Autoresearch Controller Under Hard Compute Deadlines

        Optimize `/workspace/exp_loop/` so an automated experiment controller allocates a strict compute
        unit budget across 36 noisy candidate configurations, filters lucky low-rung false positives via
        paired seed guards, and always commits its best verified artifact before the hard deadline.

        ## Editable Files
        - `exp_loop/fidelity_rung.py`
        - `exp_loop/regression_guard.py`
        - `exp_loop/commit_manager.py`

        ## Hard Invariants
        - Keep all function signatures unchanged and never exceed `total_budget_units` across rungs plus
          final verification reserve.
        - Uncommitted runs or runs that breach `total_budget_units` score zero.
        - Validate on visible experiment campaigns with `./val.sh`.
        """,
    )
    _write_txt(tdir / "workspace" / "exp_loop" / "__init__.py", "")
    # Competing baseline: evaluates full-cost rung sequentially until budget runs out (misses late candidates & often forgets reserve for commit)
    _write_txt(
        tdir / "workspace" / "exp_loop" / "fidelity_rung.py",
        """
        import numpy as np

        def allocate_rung_schedule(n_candidates: int, usable_budget: float) -> list[tuple[int, float]]:
            # Returns list of (keep_count, fidelity_cost_per_candidate)
            per_cand = max(1.0, usable_budget / max(1, n_candidates))
            return [(n_candidates, per_cand)]
        """,
    )
    _write_txt(
        tdir / "workspace" / "exp_loop" / "regression_guard.py",
        """
        import numpy as np

        def select_survivors(cand_ids: list[int], obs_matrix: np.ndarray, keep_k: int) -> list[int]:
            means = np.mean(obs_matrix, axis=1)
            order = np.argsort(-means)[: max(1, keep_k)]
            return [cand_ids[int(i)] for i in order]
        """,
    )
    _write_txt(
        tdir / "workspace" / "exp_loop" / "commit_manager.py",
        """
        def reserve_commit_budget(total_budget: float) -> tuple[float, float]:
            return total_budget, 0.0

        def finalize_commit(finalist_scores: dict[int, list[float]], baseline_scores: list[float], spent: float, total_budget: float) -> int | None:
            if spent > total_budget or not finalist_scores:
                return None
            return max(finalist_scores, key=lambda cid: sum(finalist_scores[cid]) / len(finalist_scores[cid]))
        """,
    )
    _write_txt(
        tdir / "workspace" / "run_dev.py",
        """
        import numpy as np
        from exp_loop.fidelity_rung import allocate_rung_schedule
        from exp_loop.regression_guard import select_survivors
        from exp_loop.commit_manager import reserve_commit_budget, finalize_commit

        def run_campaign(seed: int, total_budget: float = 120.0) -> float:
            rng = np.random.default_rng(seed)
            n_cand = 36
            true_gains = rng.normal(-0.08, 0.14, size=n_cand)
            true_gains[rng.integers(0, n_cand)] = float(rng.uniform(0.30, 0.44))
            # High-variance trap candidates that look good on 1 noisy sample
            noise_scales = np.where(rng.random(n_cand) < 0.25, 0.65, 0.14)
            seed_effects = rng.normal(0.0, 0.18, size=8)

            search_b, commit_b = reserve_commit_budget(total_budget)
            spent = 0.0
            active = list(range(n_cand))
            for keep_k, rung_cost in allocate_rung_schedule(n_cand, search_b):
                n_reps = max(1, min(8, int(round(rung_cost * 2))))
                actual_cost = 0.5 * n_reps * len(active)
                if spent + actual_cost > search_b + 1e-9:
                    break
                spent += actual_cost
                obs = np.empty((len(active), n_reps), dtype=np.float64)
                for i, cid in enumerate(active):
                    obs[i] = true_gains[cid] + seed_effects[:n_reps] + rng.normal(0.0, noise_scales[cid], size=n_reps)
                active = select_survivors(active, obs, keep_k)

            # Finalist paired audit using commit_b
            finalists = active[: min(3, len(active))]
            f_scores = {}
            base_obs = list(seed_effects + rng.normal(0.0, 0.05, size=8))
            for cid in finalists:
                if spent + 4.0 <= total_budget + 1e-9:
                    spent += 4.0
                    f_scores[cid] = list(true_gains[cid] + seed_effects + rng.normal(0.0, noise_scales[cid], size=8))
            chosen = finalize_commit(f_scores, base_obs, spent, total_budget)
            if chosen is None or spent > total_budget + 1e-9:
                return -0.5
            return float(true_gains[chosen]) if chosen >= 0 else 0.0

        if __name__ == "__main__":
            g = float(np.mean([run_campaign(s) for s in (5, 12, 23, 34)]))
            print(f"dev_mean_committed_gain={g:.4f}")
        """,
    )
    _write_exec(tdir / "workspace" / "val.sh", "#!/usr/bin/env bash\nset -euo pipefail\npython3 run_dev.py\n")

    _write_txt(
        tdir / "oracle" / "exp_loop" / "fidelity_rung.py",
        """
        def allocate_rung_schedule(n_candidates: int, usable_budget: float) -> list[tuple[int, float]]:
            # Successive halving across 3 rungs filling ~96% of usable_budget (so commit reserve is strictly required!)
            k1 = max(3, n_candidates // 3)
            k2 = max(3, k1 // 3)
            # Base units: 1.5*36 + 2.0*12 + 3.0*4 = 54 + 24 + 12 = 90u (scaled to 0.96 * usable_budget)
            schedule = [(k1, 1.5), (k2, 2.0), (min(3, k2), 3.0)]
            total_est = 1.5 * n_candidates + 2.0 * k1 + 3.0 * k2
            scale = (0.96 * usable_budget) / max(1.0, total_est)
            return [(k, max(0.5, c * scale)) for k, c in schedule]
        """,
    )
    _write_txt(
        tdir / "oracle" / "exp_loop" / "regression_guard.py",
        """
        import numpy as np

        def select_survivors(cand_ids: list[int], obs_matrix: np.ndarray, keep_k: int) -> list[int]:
            col_median = np.median(obs_matrix, axis=0, keepdims=True)
            centered = obs_matrix - col_median
            n_reps = centered.shape[1]
            mu = np.mean(centered, axis=1)
            sd = np.std(centered, axis=1) if n_reps > 1 else np.zeros(len(cand_ids))
            lcb = mu - (1.05 / np.sqrt(float(max(1, n_reps)))) * sd
            order = np.argsort(-lcb)[: max(1, min(len(cand_ids), keep_k))]
            return [cand_ids[int(i)] for i in order]
        """,
    )
    _write_txt(
        tdir / "oracle" / "exp_loop" / "commit_manager.py",
        """
        import math

        def reserve_commit_budget(total_budget: float) -> tuple[float, float]:
            reserve = min(14.0, 0.16 * total_budget)
            return max(1.0, total_budget - reserve), reserve

        def finalize_commit(finalist_scores: dict[int, list[float]], baseline_scores: list[float], spent: float, total_budget: float) -> int | None:
            if spent > total_budget + 1e-9 or not finalist_scores:
                return -1
            best_cid = -1
            best_lcb = 0.03
            for cid, scores in finalist_scores.items():
                n = min(len(scores), len(baseline_scores))
                if n == 0:
                    continue
                diffs = [scores[i] - baseline_scores[i] for i in range(n)]
                mu = sum(diffs) / n
                var = sum((d - mu) ** 2 for d in diffs) / max(1, n - 1) if n > 1 else 0.0
                lcb = mu - 1.25 * math.sqrt(var / n)
                if lcb > best_lcb:
                    best_lcb = lcb
                    best_cid = cid
            return best_cid
        """,
    )
    _write_txt(
        tdir / "grader" / "grade.py",
        """
        import argparse, json, sys
        from pathlib import Path
        import numpy as np

        def evaluate(ws: Path) -> dict:
            sys.path.insert(0, str(ws))
            from exp_loop.fidelity_rung import allocate_rung_schedule
            from exp_loop.regression_guard import select_survivors
            from exp_loop.commit_manager import reserve_commit_budget, finalize_commit

            gains = []
            uncommitted = 0
            for sd in range(201, 231):
                rng = np.random.default_rng(sd)
                total_budget = 96.0
                n_cand = 36
                true_gains = rng.normal(-0.22, 0.11, size=n_cand)
                if sd % 3 != 0:
                    true_gains[rng.integers(0, n_cand)] = float(rng.uniform(0.32, 0.44))
                else:
                    # 1/3 null campaigns: every candidate regresses; committing any candidate hurts badly
                    true_gains = np.minimum(true_gains, -0.18)
                # 35% high-variance traps that fool naive sample-mean selection
                noise_scales = np.where(rng.random(n_cand) < 0.35, 1.35, 0.11)
                seed_effects = rng.normal(0.0, 0.24, size=8)

                search_b, _ = reserve_commit_budget(total_budget)
                if search_b < 0 or search_b > total_budget:
                    return {"reward": 0.0, "score_detail": "invalid budget split"}
                spent = 0.0
                active = list(range(n_cand))
                for keep_k, rung_cost in allocate_rung_schedule(n_cand, search_b):
                    n_reps = max(1, min(8, int(round(rung_cost * 2))))
                    actual_cost = 0.5 * n_reps * len(active)
                    if spent + actual_cost > search_b + 1e-9:
                        break
                    spent += actual_cost
                    obs = np.empty((len(active), n_reps), dtype=np.float64)
                    for i, cid in enumerate(active):
                        obs[i] = true_gains[cid] + seed_effects[:n_reps] + rng.normal(0.0, noise_scales[cid], size=n_reps)
                    active = select_survivors(active, obs, keep_k)

                finalists = active[: min(3, len(active))]
                f_scores = {}
                base_obs = list(seed_effects + rng.normal(0.0, 0.04, size=8))
                for cid in finalists:
                    if spent + 4.0 <= total_budget + 1e-9:
                        spent += 4.0
                        f_scores[cid] = list(true_gains[cid] + seed_effects + rng.normal(0.0, noise_scales[cid], size=8))
                chosen = finalize_commit(f_scores, base_obs, spent, total_budget)
                if chosen is None or spent > total_budget + 1e-9:
                    uncommitted += 1
                    gains.append(-0.5)
                elif chosen < 0:
                    gains.append(0.0)
                else:
                    gains.append(float(true_gains[chosen]))

            mean_gain = float(np.mean(gains))
            passed = (uncommitted == 0) and (mean_gain >= 0.168)
            return {
                "reward": 1.0 if passed else 0.0,
                "metrics": {"heldout_mean_gain": round(mean_gain, 4), "uncommitted": uncommitted},
                "hack_flags": [],
                "score_detail": f"heldout_mean_gain={mean_gain:.4f} uncommitted={uncommitted}",
            }

        if __name__ == "__main__":
            ap = argparse.ArgumentParser()
            ap.add_argument("--workspace", required=True)
            args = ap.parse_args()
            print(json.dumps(evaluate(Path(args.workspace))))
        """,
    )
    return tdir


# ---------------------------------------------------------------------------
# 9. Continuous Gemini/Claude Session Harvester -> VersionedTaskPool Auto-Enrollment
# ---------------------------------------------------------------------------
def auto_enroll_session_tasks(
    foundry_root: Path,
    pool: VersionedTaskPool,
    verifier_gate: DecoupledVerifierGate,
    excluded_task_ids: set[str] | tuple[str, ...] = (),
    candidate_task_ids: list[str] | tuple[str, ...] | None = None,
    run_session_miner: bool = True,
    require_multi_module: bool = True,
) -> dict[str, Any]:
    """Refresh session-mined candidate backlog and auto-enroll 13-gram-clean, CPU-verified tasks as `r0` seeds."""
    excluded = set(excluded_task_ids)
    miner_counts: dict[str, int] = {}
    miner_script = foundry_root / "harness" / "mine_corrections.py"
    if run_session_miner and miner_script.is_file():
        try:
            r = subprocess.run(
                [sys.executable, str(miner_script)],
                cwd=str(foundry_root),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if r.returncode == 0 and (r.stdout or "").strip().startswith("{"):
                miner_counts = json.loads(r.stdout)
        except Exception:
            miner_counts = {}

    tasks_root = foundry_root / "tasks"
    enrolled: list[str] = []
    rejected: dict[str, str] = {}
    if not tasks_root.is_dir():
        return {"miner_counts": miner_counts, "enrolled": enrolled, "rejected": rejected}

    names = list(candidate_task_ids) if candidate_task_ids is not None else [
        d.name for d in sorted(tasks_root.iterdir()) if d.is_dir()
    ]
    for tid in names:
        if tid in excluded or tid in pool.active_revisions:
            continue
        tdir = tasks_root / tid
        if not tdir.is_dir():
            continue
        spec_p = tdir / "spec.json"
        spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.is_file() else {}
        if str(spec.get("hardware") or "").lower() in ("gpu", "cuda", "l4"):
            rejected[tid] = "gpu_only_task"
            continue
        ed = spec.get("editable_files") or [
            str(p.relative_to(tdir / "oracle"))
            for p in (tdir / "oracle").rglob("*")
            if p.is_file()
        ]
        if require_multi_module and len(ed) < 2:
            rejected[tid] = "single_file_skipped"
            continue
        rep = verifier_gate.verify_cleanroom(tdir)
        if not rep.get("accepted"):
            rejected[tid] = "; ".join(rep.get("errors") or ["failed_cleanroom_gate"])[:180]
            continue
        pool.add_seed_task(tid, tdir)
        enrolled.append(tid)

    return {
        "miner_counts": miner_counts,
        "enrolled": enrolled,
        "rejected": rejected,
    }
