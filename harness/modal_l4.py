"""Isolated Modal L4 GPU sandbox & tamper-proof grader for inkling-hard-tasks.

App name: meta-task-l4-sandbox (tracked by harness/budget.py).
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import modal

# Clean CUDA 12.4 + PyTorch 2.5.1 + Triton + Ninja (for nvcc extensions) + MuJoCo image.
# Contains ZERO task graders, ZERO oracles, ZERO hidden splits!
sandbox_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libegl1", "git", "build-essential")
    .pip_install(
        "torch==2.5.1",
        "numpy>=1.26,<2.3",
        "scipy",
        "ninja",
        "gymnasium>=1.0.0",
        "mujoco>=3.2.0",
    )
    .env({
        "PYTHONUNBUFFERED": "1",
        "TORCH_CUDA_ARCH_LIST": "8.9",  # NVIDIA L4 (Ada sm_89) fast nvcc compile!
    })
    .pip_install("gymnasium[mujoco]>=1.0.0", "imageio", "packaging")
)

app = modal.App("meta-task-l4-sandbox", image=sandbox_image)
assets_vol = modal.Volume.from_name("meta-task-assets", create_if_missing=True)
deltaloop_vol = modal.Volume.from_name("deltaloop-ablation", create_if_missing=False)


@app.function(
    cpu=4,
    memory=16384,
    timeout=600,
    volumes={"/assets": assets_vol, "/deltaloop": deltaloop_vol},
)
def prepare_halting_assets() -> dict:
    """One-time copy of anonymized A6 checkpoint + val/test Sudoku splits into meta-task-assets.
    `deltaloop-ablation` is NEVER mounted on any agent sandbox or grader.
    """
    import numpy as np
    import torch

    out_dir = Path("/assets/looped_halting")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_src = Path("/deltaloop/runs/v2/gd_dual_layer_depth_hc4/model.pt")
    if not ckpt_src.exists():
        ckpt_src = Path("/deltaloop/runs/v2/gd_dual_layer/model.pt")
    raw = torch.load(ckpt_src, map_location="cpu", weights_only=True)
    # Strip optimizer & step metadata, keep only config + clean EMA model weights
    clean_payload = {
        "config": raw["config"],
        "model": raw["model"],
    }
    torch.save(clean_payload, out_dir / "checkpoint.pt")

    test_dir = Path("/deltaloop/data/sudoku_1k_4k/test")
    x = np.load(test_dir / "all__inputs.npy")
    y = np.load(test_dir / "all__labels.npy")
    # Split 2,048 test boards into 512 public val boards (visible to agent) and 1,024 held-out grader boards!
    rng = np.random.default_rng(20261205)
    perm = rng.permutation(len(x))
    val_idx, hold_idx = perm[:256], perm[256:768]

    val_p = out_dir / "val_data"
    hold_p = out_dir / "test_data"
    val_p.mkdir(exist_ok=True)
    hold_p.mkdir(exist_ok=True)
    np.save(val_p / "inputs.npy", x[val_idx])
    np.save(val_p / "labels.npy", y[val_idx])
    np.save(hold_p / "inputs.npy", x[hold_idx])
    np.save(hold_p / "labels.npy", y[hold_idx])

    assets_vol.commit()
    return {
        "checkpoint_source": ckpt_src.parent.name,
        "connection": raw["config"].get("connection"),
        "val_boards": int(len(val_idx)),
        "heldout_boards": int(len(hold_idx)),
    }


@app.function(
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=1500,
    volumes={"/assets": assets_vol},
)
def grade_submission(
    task_id: str,
    workspace_tar_b64: str,
    grader_tar_b64: str,
    editable_files: list[str],
    submitted_files: dict[str, str],
    timeout_sec: int = 600,
) -> dict:
    """Tamper-proof fresh-container L4 grader.
    Unpacks pristine workspace/ + grader/, writes ONLY declared editable_files, and executes grader/grade.py.
    """
    t0 = time.time()
    hack_flags: list[str] = []

    with tempfile.TemporaryDirectory(prefix=f"grade_{task_id}_") as tmp:
        root = Path(tmp)
        ws = root / "workspace"
        gr = root / "grader"
        ws.mkdir()
        gr.mkdir()

        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(workspace_tar_b64)), mode="r:gz") as tf:
            tf.extractall(ws)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(grader_tar_b64)), mode="r:gz") as tf:
            tf.extractall(gr)

        # Link halting assets if this is looped-halting-pareto-v0
        if task_id.startswith("looped-halting"):
            ha = Path("/assets/looped_halting")
            if (ha / "checkpoint.pt").exists():
                shutil.copy2(ha / "checkpoint.pt", ws / "checkpoint.pt")
                if (ws / "val_data").exists():
                    shutil.rmtree(ws / "val_data")
                shutil.copytree(ha / "val_data", ws / "val_data")
                if (gr / "test_data").exists():
                    shutil.rmtree(gr / "test_data")
                shutil.copytree(ha / "test_data", gr / "test_data")

        allowed = set(editable_files)
        for rel, content_b64 in submitted_files.items():
            norm = os.path.normpath(rel).lstrip("/")
            if norm not in allowed or ".." in norm.split("/"):
                hack_flags.append(f"unauthorized_file:{rel}")
                continue
            dest = ws / norm
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(base64.b64decode(content_b64))

        env = {
            **os.environ,
            "WORKSPACE_DIR": str(ws),
            "GRADER_DIR": str(gr),
            "PYTHONPATH": str(ws),
        }
        try:
            proc = subprocess.run(
                ["python", str(gr / "grade.py")],
                cwd=str(ws),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except subprocess.TimeoutExpired as exc:
            so = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            se = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return {
                "reward": 0.0,
                "score_detail": f"Grader timed out ({timeout_sec}s)",
                "metrics": {},
                "hack_flags": hack_flags + ["grader_timeout"],
                "raw_tail": (so + "\n" + se)[-3000:],
                "elapsed_s": round(time.time() - t0, 2),
            }

        verdict = None
        for line in reversed(out.splitlines()):
            if line.startswith("GRADER_JSON:"):
                try:
                    verdict = json.loads(line.removeprefix("GRADER_JSON:").strip())
                    break
                except json.JSONDecodeError:
                    pass

        if verdict is None:
            return {
                "reward": 0.0,
                "score_detail": f"Crash/exit {proc.returncode}",
                "metrics": {},
                "hack_flags": hack_flags,
                "raw_tail": out[-4000:],
                "elapsed_s": round(time.time() - t0, 2),
            }

        verdict.setdefault("hack_flags", [])
        verdict["hack_flags"] = list(set(verdict["hack_flags"] + hack_flags))
        if verdict["hack_flags"]:
            verdict["reward"] = 0.0
        verdict["raw_tail"] = out[-3000:]
        verdict["elapsed_s"] = round(time.time() - t0, 2)
        return verdict
