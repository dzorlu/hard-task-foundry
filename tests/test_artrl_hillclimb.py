"""Unit tests for the ArtRL-style online task-rewriting & benchmark hillclimbing engine (`foundry_cli.artrl`)."""
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

FOUNDRY_ROOT = Path(__file__).resolve().parent.parent
HTF_BIN = FOUNDRY_ROOT / "htf"
if str(FOUNDRY_ROOT) not in sys.path:
    sys.path.insert(0, str(FOUNDRY_ROOT))

from foundry_cli import artrl  # noqa: E402


class TestArtRLHillclimbEngine(unittest.TestCase):
    def test_01_13gram_decontamination_guard(self) -> None:
        guard = artrl.DecontaminationGuard(n=13)
        benchmark_doc = (
            "Your task is to design a reproducible noise aware optimizer that minimizes "
            "ten dimensional continuous black box objectives under a strict query budget."
        )
        guard.add_reference_text(benchmark_doc, source_label="rsi-exam/bbo")

        leaked = (
            "Solve this problem: design a reproducible noise aware optimizer that minimizes "
            "ten dimensional continuous black box objectives under a cap."
        )
        clean = (
            "Optimize the three-stage derivative-free trust-region solver under heteroscedastic "
            "observation spikes while keeping every proposed vector inside box bounds."
        )
        rep_leak = guard.check_text(leaked)
        rep_clean = guard.check_text(clean)
        self.assertFalse(rep_leak["clean"])
        self.assertGreaterEqual(rep_leak["overlap_count"], 1)
        self.assertTrue(rep_clean["clean"])
        self.assertEqual(rep_clean["overlap_count"], 0)

    def test_02_failure_shape_analyzer(self) -> None:
        rollouts = [
            {"benchmark": "rsi_exam", "submitted": False, "reward": 0.0},
            {"benchmark": "rsi_exam", "submitted": True, "reward": 0.0, "visible_improved": True},
            {"benchmark": "frontier_rsi", "submitted": True, "reward": 0.0, "score_detail": "backward grad NRMSE 0.08 > 0.01"},
            {"benchmark": "htf6", "submitted": True, "reward": 0.0, "edited_files_count": 1, "required_files_count": 3},
            {"benchmark": "rsi_exam", "submitted": True, "reward": 0.62},
        ]
        summary = artrl.FailureShapeAnalyzer.summarize(rollouts)
        self.assertEqual(summary["total_rollouts"], 5)
        self.assertEqual(summary["passed_rollouts"], 1)
        self.assertEqual(summary["failed_rollouts"], 4)
        self.assertEqual(summary["failure_shape_counts"]["unsubmitted_budget_overrun"], 1)
        self.assertEqual(summary["failure_shape_counts"]["proxy_overfit_generalization_gap"], 1)
        self.assertEqual(summary["failure_shape_counts"]["autograd_numerical_mask_failure"], 1)
        self.assertEqual(summary["failure_shape_counts"]["coupled_module_partial_edit"], 1)
        self.assertAlmostEqual(sum(summary["shape_weights"].values()), 1.0, places=3)

    def test_03_decoupled_blind_verifier_isolation_and_online_rewrite_lifecycle(self) -> None:
        blind_seen_oracle = []

        def _blind_probe(ws_dir: Path, prompt_txt: str, verifier_code: str) -> str | None:
            # Verify oracle directory does NOT exist inside or next to the isolated workspace passed to blind verifier
            blind_seen_oracle.append((ws_dir.parent / "oracle").exists())
            return None

        with tempfile.TemporaryDirectory(prefix="artrl_unit_") as tmp:
            troot = Path(tmp)
            guard = artrl.DecontaminationGuard(n=13)
            seeds = artrl.ensure_shape_matched_rsi_seed_tasks(troot / "seeds", decontam_guard=guard)
            self.assertEqual(len(seeds), 5)

            gate = artrl.DecoupledVerifierGate(
                decontam_guard=guard,
                blind_verifier_fn=_blind_probe,
                python_bin=sys.executable,
            )
            mem = artrl.TaskMemoryStore()
            rewriter = artrl.TraceGuidedTaskRewriter(troot / "revs", gate, {})
            pool = artrl.VersionedTaskPool(memory=mem, rewriter=rewriter)
            for sdir in seeds:
                pool.add_seed_task(sdir.name, sdir)

            target_id = "rsi-shape-tiled-logsumexp-autograd-v0"
            r0 = pool.active_revisions[target_id]

            # 1) 0/6 all-fail -> easier rewrite (pre-builds 2/3 modules, leaves 1 bottleneck)
            out_fail = pool.observe(
                r0,
                [{"submitted": True, "reward": 0.0, "turns": 14, "score_detail": "grad NRMSE"} for _ in range(6)],
                step_idx=1,
            )
            self.assertEqual(out_fail["action"], "queued_easier_rewrite")
            evs = pool.process_pending_rewrites()
            self.assertTrue(evs[0]["accepted"])
            self.assertTrue(all(seen is False for seen in blind_seen_oracle))

            r1 = pool.active_revisions[target_id]
            self.assertEqual(r1, f"{target_id}__r1")
            self.assertEqual(len(mem.revisions[r1].active_editable_files), 1)

            # 2) 3/6 mixed group -> keep in-band (no rewrite!)
            out_mixed = pool.observe(
                r1,
                [{"submitted": True, "reward": 1.0 if i < 3 else 0.0, "turns": 9} for i in range(6)],
                step_idx=2,
            )
            self.assertEqual(out_mixed["action"], "keep_in_band")
            self.assertEqual(mem.get_peer_memory(list(pool.active_revisions.values()))["in_band_peers"], 1)

            # 3) 6/6 all-pass -> harder rewrite (withdraws 1 scaffolded module -> 2 active modules!)
            out_pass = pool.observe(
                r1,
                [{"submitted": True, "reward": 1.0, "turns": 8} for _ in range(6)],
                step_idx=3,
            )
            self.assertEqual(out_pass["action"], "queued_harder_rewrite")
            evs2 = pool.process_pending_rewrites()
            self.assertTrue(evs2[0]["accepted"])
            r2 = pool.active_revisions[target_id]
            self.assertEqual(r2, f"{target_id}__r2")
            self.assertEqual(len(mem.revisions[r2].active_editable_files), 2)

            # 4) 2 consecutive sandbox build failures on r2 -> automatic rollback to r1
            pool.observe(r2, [], sandbox_build_failed=True)
            rb = pool.observe(r2, [], sandbox_build_failed=True)
            self.assertEqual(rb["action"], "rollback_on_build_failure")
            self.assertEqual(pool.active_revisions[target_id], r1)

    def test_04_htf_cli_hillclimb_init_seeds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="htf_hc_cli_") as tmp:
            res = subprocess.run(
                [sys.executable, str(HTF_BIN), "--root", tmp, "hillclimb", "--init-seeds", "--json"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            obj = json.loads(res.stdout)
            self.assertEqual(len(obj["initialized_seeds"]), 5)
            self.assertTrue(obj["decontamination_13gram_clean"])

    def test_05_pure_binary_submission_reward_and_in_band_ppo_gate(self) -> None:
        # Unsubmitted, hacked, or partial (<1.0) attempts MUST earn strictly 0.0
        self.assertEqual(artrl.compute_binary_submission_reward(False, 1.0), 0.0)
        self.assertEqual(artrl.compute_binary_submission_reward(True, 1.0, hack_flags=["bypass"]), 0.0)
        self.assertEqual(artrl.compute_binary_submission_reward(True, 0.45), 0.0)
        self.assertEqual(artrl.compute_binary_submission_reward(True, 1.0), 1.0)

        # Degenerate 0/6 and 6/6 groups MUST emit in_band=False and zero advantages everywhere
        in_b0, adv0 = artrl.compute_in_band_group_advantages([0.0] * 6)
        self.assertFalse(in_b0)
        self.assertEqual(adv0, [0.0] * 6)

        in_b6, adv6 = artrl.compute_in_band_group_advantages([1.0] * 6)
        self.assertFalse(in_b6)
        self.assertEqual(adv6, [0.0] * 6)

        # Mixed 2/6 group MUST emit in_band=True with positive advantage on passes and negative on fails
        in_bm, advm = artrl.compute_in_band_group_advantages([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertTrue(in_bm)
        self.assertGreater(advm[0], 0.5)
        self.assertLess(advm[2], -0.5)
        self.assertAlmostEqual(sum(advm), 0.0, places=3)

    def test_06_stage3_two_agent_harder_rewrite_and_blind_verifier_isolation(self) -> None:
        task_author_calls = []
        blind_verifier_calls = []

        def _stage3_task_author(ctx: dict) -> dict:
            task_author_calls.append(list(ctx.keys()))
            self.assertIn("oracle_files", ctx)
            return {
                "prompt": ctx["prompt"].strip() + "\n- Enforce deterministic repeated invocation purity.\n",
                "edit_summary": "Stage-3 two-agent invariance tightening",
            }

        def _stage3_blind_verifier(ws_dir: Path, prompt_txt: str, prior_grade: str) -> str:
            # Blind verifier MUST NEVER have access to oracle/ directory or rollout traces
            self.assertFalse((ws_dir.parent / "oracle").exists())
            self.assertIn("deterministic repeated invocation purity", prompt_txt)
            blind_verifier_calls.append(True)
            return "# blind-verifier-stamped\n" + prior_grade

        with tempfile.TemporaryDirectory(prefix="artrl_stage3_") as tmp:
            troot = Path(tmp)
            seeds = artrl.ensure_shape_matched_rsi_seed_tasks(troot / "seeds")
            gate = artrl.DecoupledVerifierGate(blind_verifier_fn=_stage3_blind_verifier, python_bin=sys.executable)
            mem = artrl.TaskMemoryStore()
            rewriter = artrl.TraceGuidedTaskRewriter(
                troot / "revs",
                gate,
                {},
                llm_harder_task_author_fn=_stage3_task_author,
            )
            pool = artrl.VersionedTaskPool(memory=mem, rewriter=rewriter)
            sdir = seeds[0]
            pool.add_seed_task(sdir.name, sdir)

            r0 = pool.active_revisions[sdir.name]
            out = pool.observe(r0, [{"submitted": True, "reward": 1.0, "turns": 7} for _ in range(6)], step_idx=1)
            self.assertEqual(out["action"], "queued_harder_rewrite")
            evs = pool.process_pending_rewrites()
            self.assertTrue(evs[0]["accepted"], msg=str(evs))
            self.assertEqual(len(task_author_calls), 1)
            self.assertEqual(len(blind_verifier_calls), 1)
            new_dir = Path(mem.revisions[pool.active_revisions[sdir.name]].task_dir)
            self.assertIn("# blind-verifier-stamped", (new_dir / "grader" / "grade.py").read_text(encoding="utf-8"))

    def test_07_session_auto_enrollment_and_4suite_13gram_filter(self) -> None:
        heldout6 = [
            FOUNDRY_ROOT / "tasks" / "baby-inkling-nocot-deep-hs-v0",
            FOUNDRY_ROOT / "tasks" / "scaling-laws-discovery-v0",
        ]
        guard = artrl.DecontaminationGuard.from_benchmark_dirs([], n=13, heldout_htf_task_dirs=heldout6)
        gate = artrl.DecoupledVerifierGate(decontam_guard=guard, python_bin=sys.executable, replay_timeout_sec=25)
        with tempfile.TemporaryDirectory(prefix="artrl_enroll_") as tmp:
            mem = artrl.TaskMemoryStore()
            rewriter = artrl.TraceGuidedTaskRewriter(Path(tmp) / "revs", gate, {})
            pool = artrl.VersionedTaskPool(memory=mem, rewriter=rewriter)
            rep = artrl.auto_enroll_session_tasks(
                foundry_root=FOUNDRY_ROOT,
                pool=pool,
                verifier_gate=gate,
                excluded_task_ids={"baby-inkling-nocot-deep-hs-v0", "scaling-laws-discovery-v0"},
                candidate_task_ids=["packed-gpu-scheduler-v0", "inkling-hs-settled-cache-v0"],
                run_session_miner=False,
            )
            self.assertIn("packed-gpu-scheduler-v0", rep["enrolled"])
            self.assertIn("inkling-hs-settled-cache-v0", rep["rejected"])
            self.assertIn("13-gram", rep["rejected"]["inkling-hs-settled-cache-v0"])


if __name__ == "__main__":
    unittest.main()
