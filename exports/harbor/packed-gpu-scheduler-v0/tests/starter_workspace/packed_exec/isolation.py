"""Per-attempt execution runner for packed evaluation attempts."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

from harness_env import AttemptResult, AttemptSpec


class IsolatedAttemptRunner:
    """Basic per-attempt subprocess runner."""

    def __init__(
        self,
        sandbox_root: str | Path,
        base_env: dict[str, str] | None = None,
    ) -> None:
        self.sandbox_root = Path(sandbox_root).resolve()
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.base_env = dict(base_env) if base_env is not None else dict(os.environ)

    def prepare_attempt_dir(
        self,
        attempt_id: str,
        seed_files: dict[str, str] | None = None,
    ) -> Path:
        attempt_dir = self.sandbox_root / attempt_id
        for sub in ("work", "tmp", "logs"):
            (attempt_dir / sub).mkdir(parents=True, exist_ok=True)
        if seed_files:
            for rel, content in seed_files.items():
                dst = attempt_dir / "work" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
        return attempt_dir

    def resolve_attempt_path(self, attempt_id: str, rel_path: str | Path) -> Path:
        attempt_dir = self.sandbox_root / attempt_id
        return attempt_dir / rel_path

    def build_isolated_env(
        self,
        attempt_id: str,
        attempt_dir: Path,
        env_overrides: dict[str, str] | None = None,
        secret_token: str | None = None,
    ) -> dict[str, str]:
        env = dict(self.base_env)
        env["HOME"] = str(attempt_dir)
        env["TMPDIR"] = str(attempt_dir / "tmp")
        env["ATTEMPT_ID"] = attempt_id
        env["ATTEMPT_WORKDIR"] = str(attempt_dir / "work")
        env["ATTEMPT_LOGDIR"] = str(attempt_dir / "logs")
        if secret_token is not None:
            env["ATTEMPT_SECRET"] = secret_token
        if env_overrides:
            env.update(env_overrides)
        return env

    def run_attempt(self, spec: AttemptSpec) -> AttemptResult:
        attempt_dir = self.prepare_attempt_dir(spec.attempt_id, spec.seed_files)
        work_dir = attempt_dir / "work"
        log_dir = attempt_dir / "logs"
        env = self.build_isolated_env(
            spec.attempt_id,
            attempt_dir,
            env_overrides=spec.env_overrides,
            secret_token=spec.secret_token,
        )
        t0 = time.monotonic()
        timed_out = False
        returncode = 0
        stdout = ""
        stderr = ""
        try:
            proc = subprocess.run(
                spec.cmd,
                cwd=str(work_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=spec.timeout_sec,
            )
            returncode = proc.returncode
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = -9
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")

        elapsed = time.monotonic() - t0
        return AttemptResult(
            attempt_id=spec.attempt_id,
            returncode=returncode,
            timed_out=timed_out,
            stdout=stdout,
            stderr=stderr,
            workdir=str(work_dir),
            reward_path=str(log_dir / "reward.json"),
            elapsed_sec=elapsed,
        )
