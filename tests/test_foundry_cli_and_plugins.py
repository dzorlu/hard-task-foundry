"""End-to-end test suite for the deployable `htf` CLI, Stdio MCP server, and AGY/Claude plugins."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

FOUNDRY_ROOT = Path(__file__).resolve().parent.parent
HTF_BIN = FOUNDRY_ROOT / "htf"
if str(FOUNDRY_ROOT) not in sys.path:
    sys.path.insert(0, str(FOUNDRY_ROOT))

from foundry_cli import core, daemon, installer, mcp_server, providers  # noqa: E402


class TestFoundryCLIAndPlugins(unittest.TestCase):
    def _run_htf(self, *args: str, root: Path | None = None) -> subprocess.CompletedProcess[str]:
        r = root or FOUNDRY_ROOT
        cmd = [sys.executable, str(HTF_BIN), "--root", str(r), *args]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)

    def test_01_live_repo_status_list_inspect_and_free_tier(self) -> None:
        res = self._run_htf("status", "--json")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        st = json.loads(res.stdout)
        self.assertEqual(st["tier1_mini_model"], "thinkingmachines/Inkling-2-Mini:peft:65536:free")
        self.assertEqual(st["spend"]["tinker_mini_usd"], 0.0)
        self.assertEqual(st["tier2_opus_model"], "claude-opus-5-5")
        self.assertGreaterEqual(st["active_tasks"], 26)
        self.assertGreaterEqual(st["harbor_submission_ready"], 26)

        ls = self._run_htf("list", "--only-composite", "--json")
        self.assertEqual(ls.returncode, 0, msg=ls.stderr)
        comp_rows = json.loads(ls.stdout)
        self.assertGreaterEqual(len(comp_rows), 5)
        self.assertTrue(all(r["composite"] and len(r["editable_files"]) >= 2 for r in comp_rows))

        ins = self._run_htf("inspect", "baby-inkling-surgery-distill-v0", "--json")
        self.assertEqual(ins.returncode, 0, msg=ins.stderr)
        info = json.loads(ins.stdout)
        self.assertEqual(info["task_id"], "baby-inkling-surgery-distill-v0")
        self.assertEqual(info["calibration"]["nop_reward"], 0.0)
        self.assertEqual(info["calibration"]["oracle_reward"], 1.0)

    def test_02_init_composability_ablation_lint_and_harbor_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="htf_test_root_") as tmp:
            troot = Path(tmp)
            init_res = self._run_htf(
                "init",
                "coupled-demo-v0",
                "--editable",
                "pipe/stage_a.py,pipe/stage_b.py,pipe/stage_c.py",
                root=troot,
            )
            self.assertEqual(init_res.returncode, 0, msg=init_res.stderr)

            # Verify nop == 0.0, oracle == 1.0, and ALL THREE 2-of-3 partial ablations == 0.0
            comp_res = self._run_htf("check-composability", "coupled-demo-v0", "--json", root=troot)
            self.assertEqual(comp_res.returncode, 0, msg=comp_res.stdout + comp_res.stderr)
            comp = json.loads(comp_res.stdout)
            self.assertTrue(comp["nop_ok"])
            self.assertTrue(comp["oracle_ok"])
            self.assertTrue(comp["all_modules_coupled"])
            self.assertEqual(len(comp["partial_ablations"]), 3)
            for k, ab in comp["partial_ablations"].items():
                self.assertEqual(ab["reward"], 0.0, msg=f"Partial 2-of-3 ablation {k} must not pass!")

            # Record dual calibration + export Harbor package, then assert 7/7 submission gates pass
            (troot / "state").mkdir(parents=True, exist_ok=True)
            (troot / "state" / "oracle_verification.json").write_text(
                json.dumps(
                    {
                        "coupled-demo-v0": {
                            "nop": {"reward": 0.0, "hack_flags": []},
                            "oracle": {"reward": 1.0, "hack_flags": []},
                        }
                    }
                )
            )
            exp_res = self._run_htf("export", "--tasks", "coupled-demo-v0", root=troot)
            self.assertEqual(exp_res.returncode, 0, msg=exp_res.stderr)
            exp = json.loads(exp_res.stdout)
            self.assertEqual(exp["exported_count"], 1)

            lint_res = self._run_htf("lint", "--json", root=troot)
            self.assertEqual(lint_res.returncode, 0, msg=lint_res.stderr)
            lrep = json.loads(lint_res.stdout)
            self.assertEqual(lrep["submission_ready_count"], 1)
            self.assertEqual(lrep["tasks"][0]["gates_passed"], 7)

            # Verify exported Harbor package structure & executable scripts
            hb = troot / "exports" / "harbor" / "coupled-demo-v0"
            for rel in ("instruction.md", "task.toml", "environment/Dockerfile", "solution/solve.sh", "tests/test.sh"):
                self.assertTrue((hb / rel).is_file(), msg=f"Missing Harbor file: {rel}")
            self.assertTrue(os.access(hb / "solution" / "solve.sh", os.X_OK))
            self.assertTrue(os.access(hb / "tests" / "test.sh", os.X_OK))

    def test_03_mcp_stdio_subprocess_jsonrpc_newline_protocol(self) -> None:
        with tempfile.TemporaryDirectory(prefix="htf_mcp_test_") as tmp:
            troot = Path(tmp)
            proc = subprocess.Popen(
                [sys.executable, str(HTF_BIN), "--root", str(troot), "mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                def rpc(obj: dict) -> dict:
                    proc.stdin.write(json.dumps(obj) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    self.assertTrue(line, msg="Empty response from MCP server")
                    return json.loads(line)

                # 1. Initialize handshake
                r_init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
                self.assertEqual(r_init["result"]["serverInfo"]["name"], "hard-task-foundry")
                self.assertIn("tools", r_init["result"]["capabilities"])

                # 2. Notification (must NOT emit a response frame)
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
                proc.stdin.flush()

                # 3. tools/list
                r_tools = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                tool_names = {t["name"] for t in r_tools["result"]["tools"]}
                self.assertIn("foundry_status", tool_names)
                self.assertIn("foundry_scaffold_task", tool_names)
                self.assertIn("foundry_lint_tasks", tool_names)
                self.assertIn("foundry_mine_candidates", tool_names)
                self.assertIn("foundry_export_harbor", tool_names)

                # 4. tools/call -> scaffold + lint with verify_composability=True
                r_scaf = rpc({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "foundry_scaffold_task",
                        "arguments": {
                            "task_id": "mcp-coupled-v0",
                            "editable_files": ["m/s1.py", "m/s2.py", "m/s3.py"],
                        },
                    },
                })
                self.assertFalse(r_scaf["result"]["isError"])

                r_lint = rpc({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "foundry_lint_tasks",
                        "arguments": {"task_ids": ["mcp-coupled-v0"], "verify_composability": True},
                    },
                })
                self.assertFalse(r_lint["result"]["isError"])
                lint_payload = json.loads(r_lint["result"]["content"][0]["text"])
                self.assertEqual(lint_payload["audited_count"], 1)
                comp_entry = lint_payload["composability"][0]
                self.assertTrue(comp_entry["nop_ok"] and comp_entry["oracle_ok"] and comp_entry["all_modules_coupled"])

                # 5. Graceful error handling on unknown tool
                r_err = rpc({
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "nonexistent_tool", "arguments": {}},
                })
                self.assertTrue(r_err["result"]["isError"])
            finally:
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait(timeout=10)

    def test_04_mcp_content_length_framed_protocol(self) -> None:
        req_bytes = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
        in_buf = io.BytesIO(f"Content-Length: {len(req_bytes)}\r\n\r\n".encode("ascii") + req_bytes)
        out_buf = io.BytesIO()
        rc = mcp_server.serve_stdio(FOUNDRY_ROOT, stdin=in_buf, stdout=out_buf)
        self.assertEqual(rc, 0)
        raw_out = out_buf.getvalue().decode("utf-8")
        self.assertTrue(raw_out.startswith("Content-Length:"))
        body = raw_out.split("\r\n\r\n", 1)[1]
        self.assertEqual(json.loads(body), {"jsonrpc": "2.0", "id": 99, "result": {}})

    def test_05_install_agy_and_claude_plugins_and_boot_configured_mcp(self) -> None:
        with tempfile.TemporaryDirectory(prefix="htf_install_test_") as tmp:
            proj = Path(tmp) / "workspace"
            ghome = Path(tmp) / "home"
            proj.mkdir()
            ghome.mkdir()

            # Pre-populate an existing Claude .mcp.json entry to verify non-destructive merge
            (proj / ".mcp.json").write_text(json.dumps({"mcpServers": {"existing-tool": {"command": "echo", "args": ["hi"]}}}))

            res = installer.install_integrations(
                foundry_root=FOUNDRY_ROOT,
                target="both",
                scope="workspace",
                project_dir=proj,
                python_bin=sys.executable,
                global_home=ghome,
            )
            self.assertGreaterEqual(len(res["files_written"]), 7)

            # Verify AGY native plugin bundle
            agy_plug = proj / ".agents" / "plugins" / "hard-task-foundry"
            self.assertEqual(json.loads((agy_plug / "plugin.json").read_text())["name"], "hard-task-foundry")
            self.assertTrue((agy_plug / "rules" / "AGENTS.md").is_file())
            skill_txt = (agy_plug / "skills" / "hard-task-foundry" / "SKILL.md").read_text()
            self.assertTrue(skill_txt.startswith("---\nname: hard-task-foundry\n"))
            agy_mcp = json.loads((agy_plug / "mcp_config.json").read_text())["mcpServers"]["hard-task-foundry"]

            # Verify Claude Code skill, slash command, and preserved .mcp.json servers
            self.assertTrue((proj / ".claude" / "skills" / "hard-task-foundry" / "SKILL.md").is_file())
            self.assertTrue((proj / ".claude" / "commands" / "foundry.md").is_file())
            claude_mcp_all = json.loads((proj / ".mcp.json").read_text())["mcpServers"]
            self.assertIn("existing-tool", claude_mcp_all)
            self.assertIn("hard-task-foundry", claude_mcp_all)

            # Boot the exact MCP command written into AGY & Claude configs and call tools/list
            mcp_cmd = [agy_mcp["command"], *agy_mcp["args"]]
            proc = subprocess.Popen(
                mcp_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, **agy_mcp.get("env", {})},
                text=True,
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n")
                proc.stdin.flush()
                resp = json.loads(proc.stdout.readline())
                self.assertEqual(len(resp["result"]["tools"]), 7)
            finally:
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait(timeout=10)

            # Also verify global install scope works cleanly inside isolated home
            g_res = installer.install_integrations(
                foundry_root=FOUNDRY_ROOT,
                target="both",
                scope="global",
                project_dir=proj,
                python_bin=sys.executable,
                global_home=ghome,
            )
            self.assertTrue((ghome / ".gemini" / "config" / "plugins" / "hard-task-foundry" / "plugin.json").is_file())
            self.assertTrue((ghome / ".claude" / "skills" / "hard-task-foundry" / "SKILL.md").is_file())
            self.assertGreaterEqual(len(g_res["files_written"]), 7)

    def test_06_background_daemon_doctor_start_monitor_logs_and_stop(self) -> None:
        with tempfile.TemporaryDirectory(prefix="htf_daemon_test_") as tmp:
            troot = Path(tmp)
            (troot / "claude.txt").write_text("test-placeholder-token-00000000\n")

            doc_res = self._run_htf("doctor", "--json", root=troot)
            self.assertEqual(doc_res.returncode, 0, msg=doc_res.stderr)
            doc = json.loads(doc_res.stdout)
            self.assertTrue(doc["checks"]["claude_key_file"]["ok"])
            self.assertTrue(doc["checks"]["tinker_free_mini"]["ok"])

            # Spawn a harmless detached background worker (`python3 -c 'import time; print("bg_ok", flush=True); time.sleep(30)'`)
            bg = daemon.start_background(
                root=troot,
                tasks_csv="demo-bg-task",
                port=18789,
                dry_command=[sys.executable, "-c", "import time; print('bg_worker_booted', flush=True); time.sleep(30)"],
            )
            self.assertFalse(bg["already_running"])
            self.assertIsNotNone(bg["worker_pid"])
            try:
                # Duplicate start must report already_running without spawning a second process
                bg2 = daemon.start_background(root=troot, tasks_csv="demo-bg-task", port=18789)
                self.assertTrue(bg2["already_running"])
                self.assertEqual(bg2["worker_pid"], bg["worker_pid"])

                mon_res = self._run_htf("monitor", "--json", root=troot)
                self.assertEqual(mon_res.returncode, 0, msg=mon_res.stderr)
                snap = json.loads(mon_res.stdout)
                self.assertTrue(snap["background_worker"]["running"])
                self.assertEqual(snap["background_worker"]["pid"], bg["worker_pid"])

                logs_res = self._run_htf("logs", "-n", "10", root=troot)
                self.assertEqual(logs_res.returncode, 0)
                self.assertIn("htf start", logs_res.stdout)
            finally:
                stop_res = self._run_htf("stop", "--all", "--json", root=troot)
                self.assertEqual(stop_res.returncode, 0, msg=stop_res.stderr)
                stopped = json.loads(stop_res.stdout)
                self.assertTrue(stopped["stopped_worker"])

    def test_07_model_agnostic_providers_config_and_openai_compat_adapter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="htf_agnostic_test_") as tmp:
            troot = Path(tmp)

            # 1. Configure arbitrary non-Inkling Tier-1 (vLLM) & Tier-2 (OpenAI) models via CLI
            cfg_res = self._run_htf(
                "config",
                "--tier1",
                "vllm:Qwen/Qwen3-Coder-32B",
                "--tier1-base-url",
                "http://127.0.0.1:19999/v1",
                "--tier2",
                "openai:o3",
                "--escalate-below",
                "0.4",
                root=troot,
            )
            self.assertEqual(cfg_res.returncode, 0, msg=cfg_res.stderr)
            cfg = json.loads(cfg_res.stdout)
            self.assertEqual(cfg["tier1"], "vllm:Qwen/Qwen3-Coder-32B")
            self.assertEqual(cfg["tier2"], "openai:o3")
            self.assertAlmostEqual(cfg["escalate_below"], 0.4)

            st = core.get_foundry_status(troot)
            self.assertEqual(st["tier1_model"], "vllm:Qwen/Qwen3-Coder-32B")
            self.assertEqual(st["tier2_model"], "openai:o3")

            # 2. Verify OpenAIChatSession speaks the exact same step() contract as Tinker/Claude adapters
            captured_req: dict[str, object] = {}

            def _fake_urlopen(req, timeout=None):  # noqa: ANN001
                captured_req["url"] = req.full_url
                captured_req["timeout"] = timeout
                captured_req["headers"] = {k.lower(): v for k, v in req.header_items()}
                body = json.loads((req.data or b"{}").decode("utf-8"))
                captured_req["body"] = body
                reply = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": f"model={body['model']}",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "bash", "arguments": "{\"command\": \"./val.sh\"}"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 15},
                }
                buf = io.BytesIO(json.dumps(reply).encode("utf-8"))
                return buf

            spec = providers.parse_model_spec("vllm:Qwen/Qwen3-Coder-32B", base_url="http://127.0.0.1:8000/v1")
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                with providers.create_model_session(spec, FOUNDRY_ROOT) as sess:
                    out = sess.step(
                        messages=[{"role": "user", "content": "Optimize workspace"}],
                        tools=[{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
                    )
            self.assertEqual(captured_req["url"], "http://127.0.0.1:8000/v1/chat/completions")
            self.assertEqual(out["finish_reason"], "tool_calls")
            self.assertEqual(out["prompt_tokens"], 42)
            self.assertEqual(out["completion_tokens"], 15)
            self.assertEqual(out["client_message"]["tool_calls"][0]["function"]["name"], "bash")
            self.assertIn("Qwen/Qwen3-Coder-32B", out["client_message"]["reasoning_content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
