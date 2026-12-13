"""Non-intrusive background daemon manager and live monitor for Hard-Task Foundry (`htf start/monitor/logs/stop`)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import core
from . import providers

UVX = shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx")


def _daemon_state_path(root: Path) -> Path:
    return root / "state" / "daemon.json"


def _bg_log_path(root: Path) -> Path:
    p = root / "state" / "logs" / "foundry_bg.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _ui_log_path(root: Path) -> Path:
    p = root / "state" / "logs" / "web_ui.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex((host, port)) == 0


def load_daemon_state(root: Path) -> dict[str, Any]:
    p = _daemon_state_path(root)
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def save_daemon_state(root: Path, data: dict[str, Any]) -> None:
    p = _daemon_state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(p)


def find_claude_key(root: Path) -> Path | None:
    candidates = [
        Path(os.environ["CLAUDE_KEY_FILE"]) if os.environ.get("CLAUDE_KEY_FILE") else Path("/nonexistent"),
        root / "claude.txt",
        root.parent / "claude.txt",
        Path.home() / "claude.txt",
    ]
    for c in candidates:
        try:
            if c.is_file() and len(c.read_text(encoding="utf-8").strip()) >= 16:
                return c
        except PermissionError:
            continue
    return None


def find_tinker_key(root: Path) -> Path | None:
    candidates = [
        root / "tinker.txt",
        root.parent / "tinker.txt",
        Path.home() / "tinker.txt",
    ]
    for c in candidates:
        try:
            if c.is_file() and len(c.read_text(encoding="utf-8").strip()) >= 10:
                return c
        except PermissionError:
            continue
    return None


def run_doctor(root: Path) -> dict[str, Any]:
    root = root.resolve()
    ck = find_claude_key(root)
    tk = find_tinker_key(root)
    modal_toml = Path.home() / ".modal.toml"
    try:
        has_modal = modal_toml.is_file() or bool(os.environ.get("MODAL_TOKEN_ID"))
    except PermissionError:
        has_modal = Path(UVX).exists()

    ui_up = _port_open(8787)
    st = load_daemon_state(root)
    bg_alive = _pid_alive(st.get("worker_pid"))

    cfg = providers.load_foundry_config(root)
    return {
        "foundry_root": str(root),
        "tier1_model": cfg["tier1"],
        "tier2_model": cfg["tier2"],
        "checks": {
            "claude_key_file": {"ok": ck is not None, "path": str(ck) if ck else "~/claude.txt (missing)"},
            "modal_gpu_auth": {"ok": has_modal, "detail": "~/.modal.toml or MODAL_TOKEN_ID"},
            "tier1_target_model": {"ok": True, "model": cfg["tier1"]},
            "tier2_escalation_model": {"ok": True, "model": cfg["tier2"]},
            "tinker_free_mini": {
                "ok": True,
                "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free ($0.00 free tier via Modal tinker-proxy)",
                "local_key_override": str(tk) if tk else None,
            },
            "web_monitor_ui": {"ok": ui_up, "url": "http://127.0.0.1:8787"},
            "background_worker": {"ok": bg_alive, "pid": st.get("worker_pid") if bg_alive else None},
        },
    }


def ensure_web_ui(root: Path, port: int = 8787) -> dict[str, Any]:
    if _port_open(port):
        return {"running": True, "started_now": False, "url": f"http://127.0.0.1:{port}"}
    server_py = root / "web" / "server.py"
    if not server_py.is_file():
        return {"running": False, "started_now": False, "url": f"http://127.0.0.1:{port}"}

    log_f = open(_ui_log_path(root), "a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(server_py), str(port)],
        cwd=str(root),
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_f.close()
    # Intentionally detached daemon process: suppress Popen.__del__ ResourceWarning
    proc._child_created = False  # type: ignore[attr-defined]
    st = load_daemon_state(root)
    st["ui_pid"] = proc.pid
    st["ui_port"] = port
    save_daemon_state(root, st)
    return {"running": True, "started_now": True, "pid": proc.pid, "url": f"http://127.0.0.1:{port}"}


def _pick_default_unprobed_tasks(root: Path, limit: int = 4) -> list[str]:
    rows = core.list_tasks(root)
    unprobed = [r["task_id"] for r in rows if r["calibrated"] and r["mini_solve"] == "unprobed"]
    if unprobed:
        # Prioritize composite multi-file tasks first
        comp = [r["task_id"] for r in rows if r["task_id"] in unprobed and r["composite"]]
        rest = [t for t in unprobed if t not in comp]
        return (comp + rest)[:limit]
    hard = [r["task_id"] for r in rows if r["calibrated"] and r["opus_solve"] == "—"]
    return hard[:limit]


def _next_wave_number(root: Path) -> int:
    tdir = root / "state" / "trajectories"
    max_w = 11
    if tdir.exists():
        for p in tdir.glob("w*_*.json"):
            part = p.stem.split("_", 1)[0]
            if part.startswith("w") and part[1:].isdigit():
                max_w = max(max_w, int(part[1:]))
    return max_w + 1


def start_background(
    root: Path,
    tasks_csv: str = "",
    k: int = 2,
    backend: str = "generic",
    tier1: str = "",
    tier2: str = "",
    max_workers: int = 3,
    port: int = 8787,
    dry_command: list[str] | None = None,
) -> dict[str, Any]:
    """Spawn a detached, low-priority background evaluation worker + web monitor UI."""
    root = root.resolve()
    st = load_daemon_state(root)
    if _pid_alive(st.get("worker_pid")):
        return {
            "already_running": True,
            "worker_pid": st["worker_pid"],
            "tasks": st.get("tasks", []),
            "log_path": str(_bg_log_path(root)),
            "ui_url": f"http://127.0.0.1:{st.get('ui_port', port)}",
        }

    ui_info = ensure_web_ui(root, port=port)

    if dry_command is not None:
        cmd = dry_command
        chosen_tasks = [x.strip() for x in tasks_csv.split(",") if x.strip()]
        wave = st.get("wave", 1)
    else:
        chosen_tasks = [x.strip() for x in tasks_csv.split(",") if x.strip()] or _pick_default_unprobed_tasks(root)
        if not chosen_tasks:
            return {
                "already_running": False,
                "worker_pid": None,
                "message": "No calibrated tasks queued; pass --tasks <task_id> or scaffold/calibrate a new task.",
                "ui_url": ui_info["url"],
            }
        cfg = providers.load_foundry_config(root)
        eff_t1 = tier1 or cfg["tier1"]
        eff_t2 = tier2 or cfg["tier2"]
        wave = _next_wave_number(root)
        runner_bin = [UVX, "--from", "modal", "python3"] if Path(UVX).is_file() else [sys.executable]
        nice_prefix = ["nice", "-n", "10"] if Path("/usr/bin/nice").is_file() else []
        cmd = [
            *nice_prefix,
            *runner_bin,
            str(root / "harness" / "runner.py"),
            "--wave", str(wave),
            "--backend", "generic",
            "--tier1", eff_t1,
            "--tier2", eff_t2,
            "--tasks", ",".join(chosen_tasks),
            "--k", str(k),
            "--max-workers", str(max_workers),
            "--auto-probe-opus",
        ]

    log_path = _bg_log_path(root)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== [htf start @ {time.strftime('%Y-%m-%d %H:%M:%S')}] cmd={' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        proc._child_created = False  # type: ignore[attr-defined]

    state_payload = {
        "worker_pid": proc.pid,
        "started_at_unix": round(time.time(), 2),
        "wave": wave,
        "backend": backend,
        "tasks": chosen_tasks,
        "command": cmd,
        "log_path": str(log_path),
        "ui_pid": st.get("ui_pid") or ui_info.get("pid"),
        "ui_port": port,
    }
    save_daemon_state(root, state_payload)
    return {
        "already_running": False,
        "worker_pid": proc.pid,
        "wave": wave,
        "tasks": chosen_tasks,
        "log_path": str(log_path),
        "ui_url": ui_info["url"],
    }


def stop_background(root: Path, stop_ui: bool = False) -> dict[str, Any]:
    root = root.resolve()
    st = load_daemon_state(root)
    wpid = st.get("worker_pid")
    stopped_worker = False
    if _pid_alive(wpid):
        try:
            os.killpg(os.getpgid(wpid), signal.SIGTERM)
        except Exception:
            try:
                os.kill(wpid, signal.SIGTERM)
            except Exception:
                pass
        stopped_worker = True

    stopped_ui = False
    upid = st.get("ui_pid")
    if stop_ui and _pid_alive(upid):
        try:
            os.kill(upid, signal.SIGTERM)
            stopped_ui = True
        except Exception:
            pass

    st["worker_pid"] = None
    if stop_ui:
        st["ui_pid"] = None
    st["stopped_at_unix"] = round(time.time(), 2)
    save_daemon_state(root, st)
    return {"stopped_worker": stopped_worker, "previous_worker_pid": wpid, "stopped_ui": stopped_ui}


def get_monitor_snapshot(root: Path) -> dict[str, Any]:
    root = root.resolve()
    status = core.get_foundry_status(root)
    st = load_daemon_state(root)
    wpid = st.get("worker_pid")
    alive = _pid_alive(wpid)
    port = int(st.get("ui_port") or 8787)
    ui_up = _port_open(port)

    in_flight: list[dict[str, Any]] = []
    recent_done: list[dict[str, Any]] = []
    tdir = root / "state" / "trajectories"
    if tdir.exists():
        files = sorted(tdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[:25]:
            try:
                d = json.loads(p.read_text())
            except Exception:
                continue
            turns = len([s for s in d.get("steps", []) if s.get("role") == "assistant"])
            item = {
                "id": d.get("id", p.stem),
                "task_id": d.get("task_id"),
                "model": d.get("model", "Inkling-2-Mini"),
                "turns": turns,
                "reward": d.get("reward"),
                "detail": str(d.get("score_detail", ""))[:78],
            }
            if d.get("failure_class") == "in_progress":
                in_flight.append(item)
            elif len(recent_done) < 5:
                recent_done.append(item)

    log_tail: list[str] = []
    lp = _bg_log_path(root)
    if lp.is_file():
        log_tail = lp.read_text(errors="replace").splitlines()[-8:]

    uptime_s = round(time.time() - float(st.get("started_at_unix", time.time()))) if (alive and st.get("started_at_unix")) else 0
    return {
        "background_worker": {
            "running": alive,
            "pid": wpid if alive else None,
            "uptime_sec": uptime_s,
            "wave": st.get("wave"),
            "queued_tasks": st.get("tasks", []),
            "log_path": str(lp),
        },
        "web_ui": {
            "running": ui_up,
            "url": f"http://127.0.0.1:{port}",
        },
        "in_flight_rollouts": in_flight,
        "recent_completed": recent_done,
        "suite": status,
        "log_tail": log_tail,
    }
