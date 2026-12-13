"""Dedicated B200 SGLang server for Inkling 2 Mini with exact TITO jinja rendering & token parsing.

App name: meta-task-b200-inkling (tracked by harness/budget.py).
Exposes a minimal HTTPS tunnel endpoint `/step` and `/shutdown` so the local coordinator
drives concurrent L4 sandboxes with live per-turn dashboard updates and zero idle B200 tail!
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

SGLANG_IMG = "lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de"
HERE = Path(__file__).resolve().parent

b200_image = (
    modal.Image.from_registry(SGLANG_IMG)
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_file(str(HERE / "sglang_chunked_noop.py"), "/root/noop.py", copy=True)
    .add_local_file(str(HERE / "inkling_fixed.jinja"), "/root/inkling_fixed.jinja", copy=True)
    .add_local_file(str(HERE / "inkling_parser.py"), "/root/inkling_parser.py", copy=True)
)

app = modal.App("meta-task-b200-inkling", image=b200_image)
inkling_vol = modal.Volume.from_name("inkling2-mini", create_if_missing=False)
ctrl_dict = modal.Dict.from_name("meta-task-b200-ctrl", create_if_missing=True)


@app.function(
    gpu="B200",
    cpu=16,
    memory=180 * 1024,
    timeout=3600,
    volumes={"/vol": inkling_vol},
)
def serve_inkling_wave(session_key: str, max_lifetime_sec: int = 3300) -> dict:
    """Starts SGLang on Inkling-2-Mini (NVFP4), exposes exact TITO `/step` over Modal tunnel,
    and exits within 1 second as soon as `/shutdown` (or ctrl_dict[session_key]['stop']) is set!
    """
    import jinja2
    import requests
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root")
    from inkling_parser import InklingResponseParser

    t_boot0 = time.time()
    ckpt = "/vol/models/Inkling-2-Mini"
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    parser = InklingResponseParser(tok)
    end_sampling_id = parser.ids["end_sampling"]

    tpl_src = Path("/root/inkling_fixed.jinja").read_text(encoding="utf-8")
    jenv = jinja2.Environment(undefined=jinja2.Undefined)

    def raise_exc(msg: str):
        raise ValueError(msg)

    jenv.globals["raise_exception"] = raise_exc
    jenv.filters["tojson"] = lambda obj, sort_keys=True, separators=(",", ":"): json.dumps(
        obj, ensure_ascii=False, sort_keys=sort_keys, separators=separators
    )
    chat_tpl = jenv.from_string(tpl_src)

    sgl_log = open("/tmp/sglang.log", "w")
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", ckpt,
        "--port", "30000",
        "--trust-remote-code",
        "--attention-backend", "fa4",
        "--page-size", "128",
        "--bf16-gemm-backend", "torch",
        "--mem-fraction-static", "0.82",
        "--context-length", "65536",
        "--disable-radix-cache",
        "--api-key", "local-sgl",
    ]
    proc = subprocess.Popen(cmd, stdout=sgl_log, stderr=subprocess.STDOUT)
    headers = {"Authorization": "Bearer local-sgl"}

    try:
        while time.time() - t_boot0 < 900:
            if proc.poll() is not None:
                tail = Path("/tmp/sglang.log").read_text()[-4000:]
                raise RuntimeError(f"SGLang exited early ({proc.returncode}):\n{tail}")
            try:
                r = requests.get("http://127.0.0.1:30000/health", headers=headers, timeout=4)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(3)
        else:
            raise TimeoutError("SGLang did not become healthy within 900s")

        boot_sec = round(time.time() - t_boot0, 1)
        stop_event = threading.Event()
        auth_token = secrets.token_urlsafe(24)
        stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        stats_lock = threading.Lock()

        class BridgeHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _reply(self, obj: dict, code: int = 200):
                b = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                if self.headers.get("Authorization") != f"Bearer {auth_token}":
                    self._reply({"error": "unauthorized"}, 401)
                    return
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n) or b"{}")

                if self.path == "/shutdown":
                    self._reply({"ok": True})
                    stop_event.set()
                    return

                if self.path != "/step":
                    self._reply({"error": "unknown route"}, 404)
                    return

                try:
                    rendered = chat_tpl.render(
                        messages=payload["messages"],
                        tools=payload.get("tools", []),
                        reasoning_effort=payload.get("reasoning_effort", "medium"),
                        add_generation_prompt=True,
                    )
                    input_ids = tok.encode(rendered, add_special_tokens=False)
                    if len(input_ids) > 56000:
                        self._reply({"error": f"context_overflow:{len(input_ids)}"}, 400)
                        return

                    max_new = min(int(payload.get("max_new_tokens", 12288)), 64500 - len(input_ids))
                    sgl_req = {
                        "input_ids": input_ids,
                        "sampling_params": {
                            "max_new_tokens": max_new,
                            "temperature": float(payload.get("temperature", 0.8)),
                            "stop_token_ids": [end_sampling_id],
                            "no_stop_trim": True,
                        },
                        "return_logprob": True,
                    }
                    sr = requests.post(
                        "http://127.0.0.1:30000/generate",
                        json=sgl_req,
                        headers=headers,
                        timeout=720,
                    )
                    sr.raise_for_status()
                    out = sr.json()
                    meta = out["meta_info"]
                    out_lps = meta.get("output_token_logprobs") or []
                    comp_ids = [int(tid) for _, tid, _ in out_lps]
                    finish_reason = (meta.get("finish_reason") or {}).get("type") if isinstance(meta.get("finish_reason"), dict) else str(meta.get("finish_reason"))

                    parsed = parser.parse(comp_ids, finish_reason=finish_reason)
                    with stats_lock:
                        stats["calls"] += 1
                        stats["prompt_tokens"] += len(input_ids)
                        stats["completion_tokens"] += len(comp_ids)

                    self._reply({
                        "client_message": parsed.client_message,
                        "stored_message": parsed.stored_message,
                        "parse_error": parsed.parse_error,
                        "prompt_tokens": len(input_ids),
                        "completion_tokens": len(comp_ids),
                        "finish_reason": finish_reason,
                    })
                except Exception as exc:
                    self._reply({"error": f"{type(exc).__name__}: {exc}"}, 500)

        bridge = ThreadingHTTPServer(("0.0.0.0", 30001), BridgeHandler)
        bt = threading.Thread(target=bridge.serve_forever, daemon=True)
        bt.start()

        with modal.forward(30001) as tunnel:
            ctrl_dict[session_key] = {
                "ready": True,
                "url": tunnel.url,
                "token": auth_token,
                "boot_sec": boot_sec,
                "started_at": time.time(),
            }
            print(f"READY url={tunnel.url} boot_sec={boot_sec}", flush=True)
            t_serve0 = time.time()
            while not stop_event.is_set() and (time.time() - t_serve0 < max_lifetime_sec):
                info = ctrl_dict.get(session_key, {})
                if info.get("stop"):
                    break
                time.sleep(1.5)

        bridge.shutdown()
        return {
            "boot_sec": boot_sec,
            "total_sec": round(time.time() - t_boot0, 1),
            **stats,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
