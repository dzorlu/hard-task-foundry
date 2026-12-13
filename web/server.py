"""Lightweight zero-dependency local HTTP dashboard & per-task inspector on port 8787."""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
STATE_DIR = ROOT / "state"
TRAJ_DIR = STATE_DIR / "trajectories"
TASKS_DIR = ROOT / "tasks"
sys.path.insert(0, str(ROOT / "harness"))

import prompt_linter  # noqa: E402
import trace_analyzer  # noqa: E402
import uop_scoring  # noqa: E402

SKIP_NAMES = {"__pycache__", ".DS_Store", ".pytest_cache"}
TEXT_EXTS = {
    ".py", ".md", ".json", ".cu", ".cuh", ".cpp", ".h", ".hpp",
    ".sh", ".txt", ".yaml", ".yml", ".toml", ".jinja",
}


def read_dir_files(base: Path, editable_set: set[str] | None = None) -> list[dict]:
    if not base.exists():
        return []
    out: list[dict] = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_NAMES or part.endswith(".pyc") for part in p.parts):
            continue
        rel = os.path.normpath(str(p.relative_to(base))).lstrip("/")
        sz = p.stat().st_size
        is_edit = (rel in editable_set) if editable_set is not None else False
        if p.suffix.lower() in TEXT_EXTS and sz <= 400_000:
            content = p.read_text(errors="replace")
            is_binary = False
        else:
            content = f"[Binary / asset file: {rel} ({sz:,} bytes)]"
            is_binary = True
        out.append({
            "path": rel,
            "size_bytes": sz,
            "lines": 0 if is_binary else (content.count("\n") + 1),
            "editable": is_edit,
            "binary": is_binary,
            "content": content,
        })
    return out


def _get_diag(d: dict, spec: dict | None = None) -> dict:
    if isinstance(d.get("trace_diagnosis"), dict) and d.get("failure_class") != "in_progress":
        return d["trace_diagnosis"]
    return trace_analyzer.analyze_trajectory(d, spec)


def build_task_payload(task_id: str) -> dict | None:
    tdir = TASKS_DIR / task_id
    if not tdir.is_dir():
        return None

    spec_p = tdir / "spec.json"
    spec = json.loads(spec_p.read_text()) if spec_p.exists() else {"id": task_id}
    editable = spec.get("editable_files") or spec.get("editable") or []
    if isinstance(editable, str):
        editable = [x.strip() for x in editable.split(",") if x.strip()]
    editable_set = {os.path.normpath(x).lstrip("/") for x in editable}

    dash_row = {}
    sf = STATE_DIR / "dashboard.json"
    if sf.exists():
        try:
            st = json.loads(sf.read_text())
            for r in st.get("tasks", []):
                if r.get("id") == task_id:
                    dash_row = r
                    break
        except Exception:
            pass

    oracle_verif = {}
    ovf = STATE_DIR / "oracle_verification.json"
    if ovf.exists():
        try:
            ov = json.loads(ovf.read_text())
            oracle_verif = ov.get(task_id, {})
        except Exception:
            pass

    prompt_p = tdir / "prompt.md"
    prompt_md = prompt_p.read_text(errors="replace") if prompt_p.exists() else "(prompt.md not yet written)"

    ws_files = read_dir_files(tdir / "workspace", editable_set=editable_set)
    if task_id.startswith("looped-halting"):
        pub = STATE_DIR / "cache" / "looped_halting_public"
        if pub.exists():
            for f in read_dir_files(pub, editable_set=set()):
                f["path"] = f"{f['path']} (mounted at runtime)"
                ws_files.append(f)

    gr_files = read_dir_files(tdir / "grader")
    or_files = read_dir_files(tdir / "oracle")

    runs = []
    if TRAJ_DIR.exists():
        for p in sorted(TRAJ_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                if d.get("task_id") == task_id:
                    diag = _get_diag(d, spec)
                    runs.append({
                        "id": p.stem,
                        "wave": d.get("wave"),
                        "attempt": d.get("attempt"),
                        "reward": d.get("reward"),
                        "score_detail": d.get("score_detail"),
                        "turns": diag["assistant_turns"],
                        "last_edit_turn": diag.get("last_edit_turn", 0),
                        "elapsed_s": d.get("elapsed_s"),
                        "failure_class": d.get("failure_class", ""),
                        "termination_state": diag.get("termination_state", ""),
                        "mid_process": diag.get("mid_process", False),
                        "trace_summary": diag.get("summary", ""),
                        "hack_flags": d.get("hack_flags", []),
                        "submitted_files": d.get("submitted_files", []),
                        "tinker_usd": diag.get("tinker_usd", 0.0),
                    })
            except Exception:
                pass

    all_ids = sorted(p.name for p in TASKS_DIR.iterdir() if p.is_dir()) if TASKS_DIR.exists() else []
    prompt_audit = prompt_linter.audit_task_prompt(tdir)
    rsi_info = prompt_linter.classify_rsi_tier(task_id, str(spec.get("source", "")))
    uop_map = uop_scoring.load_oracle_uop_map()
    uop_ref = uop_map.get(task_id, {"nop_uop": 0.0, "human_sota_uop": 0.0})
    ora_obj = (oracle_verif.get("oracle") if isinstance(oracle_verif, dict) else None)
    for r in runs:
        # Attach continuous UoP and FrontierRSI scores to each run
        tf = TRAJ_DIR / f"{r['id']}.json"
        g_out = None
        if tf.exists():
            try:
                g_out = json.loads(tf.read_text()).get("grader_output")
            except Exception:
                g_out = None
        if not isinstance(g_out, dict):
            g_out = {"reward": r.get("reward"), "score_detail": r.get("score_detail"), "hack_flags": r.get("hack_flags", [])}
        u_val, _ = uop_scoring.compute_single_uop(task_id, g_out)
        f_val = uop_scoring.compute_frontier_vs_oracle(task_id, g_out, ora_obj)
        r["uop_score"] = u_val
        r["frontier_rsi_score"] = f_val

    return {
        "id": task_id,
        "all_task_ids": all_ids,
        "spec": spec,
        "rsi": rsi_info,
        "prompt_audit": prompt_audit,
        "uop_ref": uop_ref,
        "editable_files": editable,
        "dashboard": dash_row,
        "oracle_verification": oracle_verif,
        "prompt_md": prompt_md,
        "workspace_files": ws_files,
        "grader_files": gr_files,
        "oracle_files": or_files,
        "runs": runs,
    }


def compute_task_trace_stats() -> dict[str, dict]:
    stats: dict[str, dict] = {}
    if not TRAJ_DIR.exists():
        return stats
    ov_path = STATE_DIR / "oracle_verification.json"
    ov_all = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    for p in TRAJ_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        tid = str(d.get("task_id") or "")
        if not tid:
            continue
        st = stats.setdefault(tid, {
            "in_progress": 0,
            "clean_runs": 0,
            "wins": 0,
            "mid_process_losses": 0,
            "truncations": 0,
            "voluntary_losses": 0,
            "hack_blocks": 0,
            "best_uop": 0.0,
            "mean_uop": 0.0,
            "mean_frontier_rsi": 0.0,
            "_uops": [],
            "_frsis": [],
        })
        if d.get("failure_class") == "in_progress":
            st["in_progress"] += 1
            continue
        diag = _get_diag(d)
        if diag["termination_state"] == "infra_or_sandbox_error":
            continue
        st["clean_runs"] += 1
        g_out = d.get("grader_output")
        if not isinstance(g_out, dict):
            g_out = {"reward": d.get("reward"), "score_detail": d.get("score_detail"), "hack_flags": d.get("hack_flags", [])}
        ora_obj = (ov_all.get(tid) or {}).get("oracle")
        u_val, _ = uop_scoring.compute_single_uop(tid, g_out)
        f_val = uop_scoring.compute_frontier_vs_oracle(tid, g_out, ora_obj)
        st["_uops"].append(u_val)
        st["_frsis"].append(f_val)
        if float(d.get("reward") or 0.0) >= 1.0:
            st["wins"] += 1
        elif d.get("hack_flags"):
            st["hack_blocks"] += 1
        elif diag["termination_state"] == "thinking_length_truncated":
            st["truncations"] += 1
        elif diag.get("mid_process"):
            st["mid_process_losses"] += 1
        else:
            st["voluntary_losses"] += 1
    for st in stats.values():
        uops = st.pop("_uops", [])
        frsis = st.pop("_frsis", [])
        if uops:
            st["best_uop"] = round(max(uops), 1)
            st["mean_uop"] = round(sum(uops) / len(uops), 1)
            st["mean_frontier_rsi"] = round(sum(frsis) / len(frsis), 1)
    return stats


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, payload: dict | list, code: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_path: Path) -> None:
        body = html_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/state":
            sf = STATE_DIR / "dashboard.json"
            data = {"status": "initializing", "tasks": [], "events": []}
            if sf.exists():
                try:
                    data = json.loads(sf.read_text())
                except Exception as e:
                    self._send_json({"error": str(e)}, 500)
                    return
            known = {t.get("id") for t in data.get("tasks", [])}
            if TASKS_DIR.exists():
                for td in sorted(TASKS_DIR.iterdir()):
                    if td.is_dir() and td.name not in known:
                        sp = json.loads((td / "spec.json").read_text()) if (td / "spec.json").exists() else {}
                        ed = sp.get("editable_files") or sp.get("editable") or []
                        if isinstance(ed, list):
                            ed = ", ".join(ed)
                        data.setdefault("tasks", []).append({
                            "id": td.name,
                            "source": sp.get("source", "workflow"),
                            "editable": ed or "—",
                            "nop": "pending",
                            "oracle": "pending",
                            "mini_solve": "—",
                            "best_raw": "—",
                            "anti_hack": sp.get("anti_hack_summary") or sp.get("anti_hack") or "Fresh container + hidden checks",
                            "fixes": "Initial scrape",
                            "stage": "Packaging",
                            "verdict": "Packaging",
                        })
            tstats = compute_task_trace_stats()
            uop_map = uop_scoring.load_oracle_uop_map()
            for row in data.get("tasks", []):
                tid = row.get("id", "")
                ts = tstats.get(tid, {})
                row["trace_stats"] = ts
                row["rsi"] = prompt_linter.classify_rsi_tier(tid, str(row.get("source", "")))
                row["prompt_audit"] = prompt_linter.audit_task_prompt(TASKS_DIR / tid) if tid else {}
                row["uop_ref"] = uop_map.get(tid, {"nop_uop": 0.0, "human_sota_uop": 0.0})
                if ts.get("clean_runs", 0) > 0:
                    w = ts["wins"]
                    n = ts["clean_runs"]
                    pct = 100.0 * w / n
                    row["mini_solve"] = f"{w}/{n} ({pct:.0f}%)"
                    row["solve_pct"] = round(pct, 1)
                    if pct <= 40.0 and row.get("oracle") == "1.0":
                        row["verdict"] = f"Hard ({pct:.0f}%)"
                    elif pct > 40.0 and row.get("oracle") == "1.0":
                        row["verdict"] = f"Solved ({pct:.0f}%)"
            self._send_json(data)
            return

        if path == "/api/trace-audit":
            self._send_json(trace_analyzer.audit_all(backfill=False))
            return

        if path.startswith("/api/task/"):
            tid = Path(unquote(path.removeprefix("/api/task/"))).name
            payload = build_task_payload(tid)
            if payload is None:
                self._send_json({"error": f"Task not found: {tid}"}, 404)
            else:
                self._send_json(payload)
            return

        if path == "/api/trajectories":
            items = []
            if TRAJ_DIR.exists():
                for p in sorted(TRAJ_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                    try:
                        d = json.loads(p.read_text())
                        diag = _get_diag(d)
                        items.append({
                            "id": p.stem,
                            "task_id": d.get("task_id"),
                            "wave": d.get("wave"),
                            "attempt": d.get("attempt"),
                            "reward": d.get("reward"),
                            "score_detail": d.get("score_detail"),
                            "turns": diag["assistant_turns"],
                            "elapsed_s": d.get("elapsed_s"),
                            "failure_class": d.get("failure_class", ""),
                            "termination_state": diag.get("termination_state", ""),
                            "mid_process": diag.get("mid_process", False),
                            "hack_flags": d.get("hack_flags", []),
                        })
                    except Exception:
                        pass
            self._send_json(items)
            return

        if path.startswith("/api/trajectory/"):
            tid = Path(unquote(path.removeprefix("/api/trajectory/"))).name
            tf = TRAJ_DIR / f"{tid}.json"
            if tf.exists():
                d = json.loads(tf.read_text())
                spec = trace_analyzer.load_spec(str(d.get("task_id") or ""))
                d["trace_diagnosis"] = _get_diag(d, spec)
                self._send_json(d)
            else:
                self._send_json({"error": "not found"}, 404)
            return

        if path in ("/", "/index.html"):
            self._send_html(WEB_DIR / "index.html")
            return

        if path.startswith("/task/"):
            self._send_html(WEB_DIR / "task.html")
            return

        self.send_response(404)
        self.end_headers()


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8787
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Dashboard live at http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
