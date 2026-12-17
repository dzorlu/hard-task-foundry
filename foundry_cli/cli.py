"""Command-line interface (`htf` / `hard-task-foundry`) for Hard-Task Foundry."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from . import artrl
from . import core
from . import daemon
from . import providers
from .installer import install_integrations
from .mcp_server import serve_stdio

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
UVX = shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx")


def _split_csv(val: str) -> list[str]:
    return [x.strip() for x in (val or "").split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="htf",
        description="Hard-Task Foundry CLI — harvest, compose, calibrate, probe (Tier-1 target -> Tier-2 validator), and export Harbor benchmarks.",
    )
    p.add_argument("--version", action="version", version=f"hard-task-foundry {__version__}")
    p.add_argument(
        "--root",
        default=os.environ.get("FOUNDRY_ROOT", str(DEFAULT_ROOT)),
        help="Foundry repository root containing tasks/, harness/, and state/.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_st = sub.add_parser("status", help="Show live suite, Harbor readiness, Tier-1/Tier-2 solve rates, and spend.")
    sp_st.add_argument("--json", action="store_true")

    sp_cfg = sub.add_parser(
        "config",
        help="View or set model-agnostic Tier-1 (target) and Tier-2 (escalation) models (<provider>:<model>).",
    )
    sp_cfg.add_argument("--tier1", default="", help="e.g. openai:gpt-5-mini, vllm:Qwen/Qwen3-32B, tinker:...")
    sp_cfg.add_argument("--tier2", default="", help="e.g. anthropic:claude-opus-5-5, openai:o3, gemini:gemini-2.5-pro, or none")
    sp_cfg.add_argument("--tier1-base-url", default="", help="Custom OpenAI-compatible base URL for Tier 1 (e.g. http://localhost:8000/v1)")
    sp_cfg.add_argument("--tier2-base-url", default="", help="Custom OpenAI-compatible base URL for Tier 2")
    sp_cfg.add_argument("--escalate-below", type=float, default=None, help="Escalate to Tier 2 when Tier 1 solve rate < threshold (default 0.50)")
    sp_cfg.add_argument("--json", action="store_true")

    sp_doc = sub.add_parser("doctor", help="Check configured model tokens, Modal auth, and background worker.")
    sp_doc.add_argument("--json", action="store_true")

    sp_bg = sub.add_parser("start", help="Start non-intrusive background evaluation worker + local web monitor UI.")
    sp_bg.add_argument("--tasks", default="", help="Comma-separated task IDs (default: auto-pick unprobed calibrated tasks).")
    sp_bg.add_argument("--k", type=int, default=2, help="Tier-1 rollouts per task (default: 2).")
    sp_bg.add_argument("--tier1", default="", help="Override Tier-1 model (<provider>:<model>).")
    sp_bg.add_argument("--tier2", default="", help="Override Tier-2 escalation model (<provider>:<model> or none).")
    sp_bg.add_argument("--backend", choices=("generic", "tinker", "opus"), default="generic")
    sp_bg.add_argument("--max-workers", type=int, default=3)
    sp_bg.add_argument("--port", type=int, default=8787)
    sp_bg.add_argument("--json", action="store_true")

    sp_mon = sub.add_parser("monitor", help="View live background worker, in-flight rollout turns, and web UI link (Ctrl-C safe).")
    sp_mon.add_argument("--watch", "-w", action="store_true", help="Refresh live every few seconds (Ctrl-C exits monitor only).")
    sp_mon.add_argument("--interval", type=float, default=3.0)
    sp_mon.add_argument("--json", action="store_true")

    sp_lg = sub.add_parser("logs", help="Show or follow background worker log output (Ctrl-C safe).")
    sp_lg.add_argument("-n", "--lines", type=int, default=30)
    sp_lg.add_argument("-f", "--follow", action="store_true")

    sp_stp = sub.add_parser("stop", help="Stop the background evaluation worker.")
    sp_stp.add_argument("--all", action="store_true", help="Also stop the local web monitor UI.")
    sp_stp.add_argument("--json", action="store_true")

    sp_ls = sub.add_parser("list", help="List active tasks and Tier-1/Tier-2 solve counts.")
    sp_ls.add_argument("--only-composite", action="store_true", help="Only tasks with >=2 editable modules.")
    sp_ls.add_argument("--only-hard", action="store_true", help="Only tasks where Tier-1 solve rate <= 50%%.")
    sp_ls.add_argument("--json", action="store_true")

    sp_in = sub.add_parser("inspect", help="Inspect a task's spec, prompt, calibration, and rollouts.")
    sp_in.add_argument("task_id")
    sp_in.add_argument("--json", action="store_true")

    sp_mn = sub.add_parser("mine", help="Run 3-loop task miner (user corrections, multi-file commits, rollout shortcuts).")
    sp_mn.add_argument("--json", action="store_true")

    sp_sc = sub.add_parser("init", help="Scaffold a new 7-gate-compliant composite multi-module task.")
    sp_sc.add_argument("task_id")
    sp_sc.add_argument("--editable", default="subsystem/stage_a.py,subsystem/stage_b.py,subsystem/stage_c.py")
    sp_sc.add_argument("--track", default="Looped & Hybrid Cores")
    sp_sc.add_argument("--source", default="active-research-session")

    sp_cp = sub.add_parser(
        "check-composability",
        help="Locally verify nop == 0.0, oracle == 1.0, and every (N-1)-of-N module ablation == 0.0.",
    )
    sp_cp.add_argument("task_id")
    sp_cp.add_argument("--python", default=sys.executable)
    sp_cp.add_argument("--no-ablations", action="store_true")
    sp_cp.add_argument("--json", action="store_true")

    sp_lt = sub.add_parser("lint", help="Run the 7-gate FantasticML / RSI-Bench / Harbor submission validator.")
    sp_lt.add_argument("--tasks", default="", help="Comma-separated task IDs (default: all active tasks).")
    sp_lt.add_argument("--json", action="store_true")

    sp_ex = sub.add_parser("export", help="Export calibrated tasks into standard Harbor packages.")
    sp_ex.add_argument("--tasks", default="", help="Comma-separated task IDs (default: all calibrated tasks).")
    sp_ex.add_argument("--out-dir", default="", help="Output directory (default: <root>/exports/harbor).")
    sp_ex.add_argument("--all", action="store_true", help="Export even if Modal L4 calibration JSON is absent.")

    sp_qc = sub.add_parser("qc", help="Run strict model-failure-only trajectory QC audit.")
    sp_qc.add_argument("--apply", action="store_true", help="Move harness-interrupted runs to quarantined_trajectories/.")

    sp_cal = sub.add_parser("calibrate", help="Run fresh-container Modal L4 dual calibration (nop=0.0 & oracle=1.0).")
    sp_cal.add_argument("--tasks", required=True, help="Comma-separated task IDs.")

    sp_ev = sub.add_parser("eval", help="Run air-gapped rollouts on any Tier-1 model (auto-escalating stumbles to Tier-2).")
    sp_ev.add_argument("--wave", type=int, required=True)
    sp_ev.add_argument("--tasks", required=True, help="Comma-separated task IDs.")
    sp_ev.add_argument("--tier1", default="", help="Override Tier-1 model (<provider>:<model>).")
    sp_ev.add_argument("--tier2", default="", help="Override Tier-2 model (<provider>:<model> or none).")
    sp_ev.add_argument("--backend", choices=("generic", "tinker", "opus", "b200"), default="generic")
    sp_ev.add_argument("--opus-model", default="claude-opus-5-5")
    sp_ev.add_argument("--k", type=int, default=2)
    sp_ev.add_argument("--max-workers", type=int, default=4)
    sp_ev.add_argument("--max-turns", type=int, default=28)
    sp_ev.add_argument("--max-rollout-sec", type=int, default=780)
    sp_ev.add_argument("--no-auto-probe-opus", action="store_true")

    sp_sv = sub.add_parser("serve", help="Launch local task & trajectory inspector web UI.")
    sp_sv.add_argument("--port", type=int, default=8787)

    sub.add_parser("mcp", help="Run the Stdio Model Context Protocol (MCP) server for agy, claude, or any MCP host.")

    sp_inst = sub.add_parser("install", help="Install Hard-Task Foundry plugin, skills, rules, and MCP config into agy or claude.")
    sp_inst.add_argument("--target", choices=("agy", "claude", "both", "generic"), default="both")
    sp_inst.add_argument("--scope", choices=("workspace", "global"), default="workspace")
    sp_inst.add_argument("--project-dir", default="", help="Workspace project directory (default: parent of foundry root).")
    sp_inst.add_argument("--python", default=sys.executable, help="Python interpreter for the MCP server entry.")
    sp_inst.add_argument("--json", action="store_true")

    sp_hc = sub.add_parser(
        "hillclimb",
        help="ArtRL-style closed-loop benchmark hillclimber: diagnose benchmark failure shapes, rewrite tasks online for mixed pass@k, and train via RL.",
    )
    sp_hc.add_argument("--init-seeds", action="store_true", help="Materialize and verify 13-gram-clean shape-matched 3-module RSI seed tasks.")
    sp_hc.add_argument("--status", action="store_true", help="Show latest hillclimbing round metrics, in-band share, and task revision lineages.")
    sp_hc.add_argument("--launch", action="store_true", help="Launch the Modal + free Tinker closed-loop ArtRL hillclimbing campaign.")
    sp_hc.add_argument("--rounds", type=int, default=2, help="Closed-loop benchmark hillclimbing rounds (default: 2).")
    sp_hc.add_argument("--steps-per-round", type=int, default=5, help="Online RL + adaptive task-rewriting steps per round (default: 5).")
    sp_hc.add_argument("--group-size", type=int, default=6, help="Rollout group size k for mixed pass@k (default: 6).")
    sp_hc.add_argument("--json", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()

    if args.cmd == "mcp":
        return serve_stdio(root)

    if args.cmd == "config":
        updates: dict = {}
        if args.tier1:
            updates["tier1"] = args.tier1
        if args.tier2:
            updates["tier2"] = args.tier2
        if args.tier1_base_url:
            updates["tier1_base_url"] = args.tier1_base_url
        if args.tier2_base_url:
            updates["tier2_base_url"] = args.tier2_base_url
        if args.escalate_below is not None:
            updates["escalate_below"] = float(args.escalate_below)
        cfg = providers.save_foundry_config(root, updates) if updates else providers.load_foundry_config(root)
        print(json.dumps(cfg, indent=2))
        return 0

    if args.cmd == "doctor":
        rep = daemon.run_doctor(root)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"Hard-Task Foundry Preflight ({rep['foundry_root']}):")
            for k, v in rep["checks"].items():
                mark = "OK " if v["ok"] else "---"
                extra = v.get("path") or v.get("model") or v.get("url") or v.get("detail") or f"pid={v.get('pid')}"
                print(f"  [{mark}] {k:20s} {extra}")
        return 0

    if args.cmd == "start":
        res = daemon.start_background(
            root=root,
            tasks_csv=args.tasks,
            k=args.k,
            backend=args.backend,
            tier1=args.tier1,
            tier2=args.tier2,
            max_workers=args.max_workers,
            port=args.port,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        elif res.get("already_running"):
            print(f"Background worker already running (PID {res['worker_pid']}).")
            print(f"  Monitor CLI: ./htf monitor --watch")
            print(f"  Monitor Web: {res['ui_url']}")
            print(f"  Log file:    {res['log_path']}")
        elif not res.get("worker_pid"):
            print(res.get("message", "Nothing queued."))
            print(f"  Monitor Web: {res['ui_url']}")
        else:
            print(f"Started background worker (PID {res['worker_pid']}, Wave {res['wave']}, nice +10):")
            print(f"  Tasks ({len(res['tasks'])}): {', '.join(res['tasks'])}")
            print(f"  Monitor CLI: ./htf monitor --watch   (or ./htf logs -f)")
            print(f"  Monitor Web: {res['ui_url']}")
            print(f"  Stop worker: ./htf stop")
        return 0

    if args.cmd == "monitor":
        import time as _time

        def _print_snap(snap: dict) -> None:
            bw = snap["background_worker"]
            ui = snap["web_ui"]
            st = snap["suite"]
            sp = st["spend"]
            w_txt = f"RUNNING (PID {bw['pid']}, up {bw['uptime_sec']}s, Wave {bw['wave']})" if bw["running"] else "IDLE"
            ui_txt = f"{ui['url']} (LIVE)" if ui["running"] else f"{ui['url']} (stopped)"
            print(f"=== Hard-Task Foundry Live Monitor ===")
            print(f"  Background Worker: {w_txt}")
            print(f"  Web Dashboard:     {ui_txt}")
            print(f"  Suite Readiness:   {st['harbor_submission_ready']}/{st['active_tasks']} Harbor 7/7 READY ({st['l4_dual_calibrated']} L4-calibrated)")
            print(f"  Solve Rates:       Tier 1 [{st['tier1_model']}] = {st['tier1_wins']}/{st['tier1_runs']} ({st['tier1_solve_pct']}%) | Tier 2 [{st['tier2_model']}] = {st['tier2_wins']}/{st['tier2_runs']} ({st['tier2_solve_pct']}%)")
            print(f"  Spend:             Modal L4 = ${sp['modal_gpu_usd']:.2f}/${sp['modal_cap_usd']:.2f} | Tier-1 API = ${sp['tinker_mini_usd']:.2f} | Tier-2 API = ${sp['claude_opus_usd']:.2f}")
            if snap["in_flight_rollouts"]:
                print(f"  In-Flight Rollouts ({len(snap['in_flight_rollouts'])}):")
                for r in snap["in_flight_rollouts"]:
                    print(f"    * [{r['model']}] {r['id']} (turn {r['turns']}): {r['detail']}")
            if snap["recent_completed"]:
                print(f"  Recent Completed:")
                for r in snap["recent_completed"][:4]:
                    print(f"    - [{r['model']}] {r['id']}: reward={r['reward']} ({r['turns']}t) {r['detail']}")

        if args.json:
            print(json.dumps(daemon.get_monitor_snapshot(root), indent=2))
            return 0
        if not args.watch:
            _print_snap(daemon.get_monitor_snapshot(root))
            return 0
        try:
            while True:
                sys.stdout.write("\033[2J\033[H")
                _print_snap(daemon.get_monitor_snapshot(root))
                print("\n  (Refreshing every {:.0f}s — press Ctrl-C to exit monitor; background worker keeps running)".format(args.interval))
                sys.stdout.flush()
                _time.sleep(max(1.0, args.interval))
        except KeyboardInterrupt:
            print("\nExited monitor (background worker untouched).")
        return 0

    if args.cmd == "logs":
        lp = root / "state" / "logs" / "foundry_bg.log"
        if not lp.is_file():
            print(f"No background log file yet at {lp}")
            return 0
        lines = lp.read_text(errors="replace").splitlines()
        for ln in lines[-max(1, args.lines) :]:
            print(ln)
        if args.follow:
            import time as _time
            try:
                with open(lp, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(0, os.SEEK_END)
                    while True:
                        ln = f.readline()
                        if ln:
                            sys.stdout.write(ln)
                            sys.stdout.flush()
                        else:
                            _time.sleep(0.5)
            except KeyboardInterrupt:
                print("\nDetached from log stream (background worker still running).")
        return 0

    if args.cmd == "stop":
        res = daemon.stop_background(root, stop_ui=args.all)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Stopped background worker: {res['stopped_worker']} (prev PID={res['previous_worker_pid']})")
        return 0

    if args.cmd == "status":
        st = core.get_foundry_status(root)
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            sp = st["spend"]
            print(f"Hard-Task Foundry ({st['foundry_root']})")
            print(f"  Active Tasks: {st['active_tasks']} ({st['l4_dual_calibrated']} L4-calibrated, {st['harbor_submission_ready']} Harbor 7/7 READY)")
            print(f"  Tier 1 Model: {st['tier1_wins']}/{st['tier1_runs']} ({st['tier1_solve_pct']}%) [{st['tier1_model']}]")
            print(f"  Tier 2 Model: {st['tier2_wins']}/{st['tier2_runs']} ({st['tier2_solve_pct']}%) [{st['tier2_model']}]")
            print(f"  Modal Spend:  ${sp['modal_gpu_usd']:.2f} / ${sp['modal_cap_usd']:.2f} | Tier-2 API: ${sp['claude_opus_usd']:.2f}")
        return 0

    if args.cmd == "list":
        rows = core.list_tasks(root, only_composite=args.only_composite, only_hard=args.only_hard)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(f"{'TASK':34s} {'FILES':>5s} {'CAL':>4s} {'TIER1':>8s} {'TIER2':>6s} {'HARBOR':>6s}")
            for r in rows:
                print(
                    f"{r['task_id']:34s} {len(r['editable_files']):5d} "
                    f"{'OK' if r['calibrated'] else '--':>4s} {r['mini_solve']:>8s} {r['opus_solve']:>6s} "
                    f"{'READY' if r['harbor_exported'] else '--':>6s}"
                )
        return 0

    if args.cmd == "inspect":
        info = core.inspect_task(root, args.task_id)
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"Task: {info['task_id']} ({info['prompt_word_count']}w prompt)")
            print(f"Editable: {info['spec'].get('editable_files')}")
            print(f"Calibration: nop={info['calibration']['nop_reward']} | oracle={info['calibration']['oracle_reward']}")
            print(f"Recorded Runs: {len(info['runs'])}")
            for r in info["runs"]:
                print(f"  - [{r['model']}] {r['id']}: reward={r['reward']} ({r['failure_class']}, {r['turns']}t) {r['score_detail'][:90]}")
        return 0

    if args.cmd == "mine":
        rep = core.mine_candidates(root)
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "init":
        ed = _split_csv(args.editable)
        tdir = core.scaffold_composite_task(root, args.task_id, editable_files=ed, track=args.track, source=args.source)
        print(json.dumps({"created": str(tdir), "task_id": args.task_id, "editable_files": ed}, indent=2))
        return 0

    if args.cmd == "check-composability":
        res = core.verify_local_composability(
            root / "tasks" / args.task_id,
            python_bin=args.python,
            check_ablations=not args.no_ablations,
        )
        print(json.dumps(res, indent=2))
        return 0 if (res["nop_ok"] and res["oracle_ok"] and res["all_modules_coupled"]) else 1

    if args.cmd == "lint":
        tids = _split_csv(args.tasks) or None
        rep = core.lint_tasks(root, task_ids=tids)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"Audited {rep['audited_count']} task(s): {rep['submission_ready_count']} Harbor 7/7 READY")
            for r in rep["tasks"]:
                st = "READY" if r["submission_ready"] else f"{r['gates_passed']}/7 (missing: {','.join(r['missing_gates'])})"
                print(f"  {r['task_id']:34s} {st}")
        return 0

    if args.cmd == "export":
        tids = _split_csv(args.tasks) or None
        out_d = Path(args.out_dir).resolve() if args.out_dir else None
        rep = core.export_harbor_bundles(root, task_ids=tids, out_dir=out_d, require_calibrated=not (args.all or bool(tids)))
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "qc":
        cmd = [sys.executable, str(root / "harness" / "qc_audit.py")] + (["--apply"] if args.apply else [])
        return subprocess.call(cmd)

    if args.cmd == "calibrate":
        runner_bin = [UVX, "--from", "modal", "python3"] if Path(UVX).is_file() else [sys.executable]
        cmd = [*runner_bin, str(root / "harness" / "verify_oracles.py"), "--tasks", args.tasks]
        return subprocess.call(cmd)

    if args.cmd == "eval":
        runner_bin = [UVX, "--from", "modal", "python3"] if Path(UVX).is_file() else [sys.executable]
        cmd = [
            *runner_bin,
            str(root / "harness" / "runner.py"),
            "--wave", str(args.wave),
            "--backend", args.backend,
            "--opus-model", args.opus_model,
            "--tasks", args.tasks,
            "--k", str(args.k),
            "--max-workers", str(args.max_workers),
            "--max-turns", str(args.max_turns),
            "--max-rollout-sec", str(args.max_rollout_sec),
        ]
        if args.tier1:
            cmd.extend(["--tier1", args.tier1])
        if args.tier2:
            cmd.extend(["--tier2", args.tier2])
        if args.no_auto_probe_opus:
            cmd.append("--no-auto-probe-opus")
        else:
            cmd.append("--auto-probe-opus")
        return subprocess.call(cmd)

    if args.cmd == "serve":
        return subprocess.call([sys.executable, str(root / "web" / "server.py"), str(args.port)])

    if args.cmd == "install":
        proj = Path(args.project_dir).resolve() if args.project_dir else None
        res = install_integrations(
            foundry_root=root,
            target=args.target,
            scope=args.scope,
            project_dir=proj,
            python_bin=args.python,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Installed Hard-Task Foundry ({res['target']}, scope={res['scope']}):")
            for fp in res["files_written"]:
                print(f"  + {fp}")
        return 0

    if args.cmd == "hillclimb":
        ext_root = root / "state" / "external_rsi_benchmarks"
        bench_dirs = [
            ext_root / "rsi_exam_1_0" / "tasks",
            ext_root / "frontier-rsi" / "tasks",
            ext_root / "scale_rsi_bench" / "tasks",
        ]
        guard = artrl.DecontaminationGuard.from_benchmark_dirs([d for d in bench_dirs if d.exists()])
        seed_dir = root / "state" / "artrl_seed_tasks"
        if args.init_seeds:
            built = artrl.ensure_shape_matched_rsi_seed_tasks(seed_dir, decontam_guard=guard)
            payload = {
                "initialized_seeds": [d.name for d in built],
                "benchmark_files_indexed": guard.indexed_files,
                "decontamination_13gram_clean": True,
            }
            print(json.dumps(payload, indent=2) if args.json else f"Initialized {len(built)} clean 3-module RSI seed tasks in {seed_dir}")
            return 0
        if args.launch:
            core.mine_candidates(root)
            artrl.ensure_shape_matched_rsi_seed_tasks(seed_dir, decontam_guard=guard)
            uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
            cmd = [
                uv_bin,
                "run",
                "--with",
                "modal",
                "modal",
                "run",
                str(root / "training" / "modal_artrl_hillclimb.py"),
                "--rounds",
                str(args.rounds),
                "--steps-per-round",
                str(args.steps_per_round),
                "--group-size",
                str(args.group_size),
            ]
            return subprocess.call(cmd)

        res_p = root / "state" / "rsi_campaign" / "artrl_hillclimb_results.json"
        summary = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else {
            "status": "ready",
            "benchmark_files_indexed": guard.indexed_files,
            "seed_tasks_dir": str(seed_dir),
        }
        print(json.dumps(summary, indent=2))
        return 0

    return 1
