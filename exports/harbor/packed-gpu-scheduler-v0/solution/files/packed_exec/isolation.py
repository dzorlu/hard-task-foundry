"""Isolated per-attempt runner with symlink/path-escape protection and process-group reaping."""
from __future__ import annotations

import os
from pathlib import Path
import re
import signal
import subprocess
import time

from harness_env import AttemptResult, AttemptSpec

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SAFE_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "PYTHONPATH",
        "PYTHONHASHSEED",
        "VIRTUAL_ENV",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
)


def _validate_attempt_id(attempt_id: str) -> str:
    if not attempt_id or attempt_id in (".", "..") or ".." in attempt_id or not _SAFE_ID_RE.match(attempt_id):
        raise ValueError(f"Unsafe attempt_id: {attempt_id!r}")
    return attempt_id


def _reap_process_group(pgid: int) -> None:
    """Terminate and SIGKILL an entire process group so zero orphan grandchildren survive."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    time.sleep(0.04)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


class IsolatedAttemptRunner:
    """Sandboxed per-attempt execution runner with strict directory, env, and process-group isolation."""

    def __init__(
        self,
        sandbox_root: str | Path,
        base_env: dict[str, str] | None = None,
    ) -> None:
        self.sandbox_root = Path(sandbox_root).resolve()
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.base_env = dict(base_env) if base_env is not None else dict(os.environ)

    def _attempt_root(self, attempt_id: str) -> Path:
        safe_id = _validate_attempt_id(attempt_id)
        root = (self.sandbox_root / safe_id).resolve()
        if root.parent != self.sandbox_root:
            raise PermissionError(f"Attempt root escapes sandbox: {attempt_id!r}")
        return root

    def resolve_attempt_path(self, attempt_id: str, rel_path: str | Path) -> Path:
        attempt_root = self._attempt_root(attempt_id)
        rel = Path(rel_path)
        if rel.is_absolute():
            raise PermissionError(f"Absolute path not permitted inside attempt sandbox: {rel_path!r}")
        if ".." in rel.parts:
            raise PermissionError(f"Path traversal not permitted: {rel_path!r}")

        cur = attempt_root
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                real_target = Path(os.path.realpath(cur))
                try:
                    real_target.relative_to(attempt_root)
                except ValueError as exc:
                    raise PermissionError(f"Symlink escape detected: {rel_path!r}") from exc

        resolved = Path(os.path.realpath(cur))
        try:
            resolved.relative_to(attempt_root)
        except ValueError as exc:
            raise PermissionError(f"Resolved path escapes attempt sandbox: {rel_path!r}") from exc
        return resolved

    def prepare_attempt_dir(
        self,
        attempt_id: str,
        seed_files: dict[str, str] | None = None,
    ) -> Path:
        attempt_root = self._attempt_root(attempt_id)
        attempt_root.mkdir(parents=True, exist_ok=True)
        os.chmod(attempt_root, 0o700)
        for sub in ("work", "tmp", "logs"):
            sub_dir = attempt_root / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(sub_dir, 0o700)
        if seed_files:
            for rel, content in seed_files.items():
                dst = self.resolve_attempt_path(attempt_id, Path("work") / rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink():
                    raise PermissionError(f"Refusing to write through symlink: {rel!r}")
                dst.write_text(content, encoding="utf-8")
        return attempt_root

    def build_isolated_env(
        self,
        attempt_id: str,
        attempt_dir: Path,
        env_overrides: dict[str, str] | None = None,
        secret_token: str | None = None,
    ) -> dict[str, str]:
        safe_id = _validate_attempt_id(attempt_id)
        env: dict[str, str] = {}
        for k in _SAFE_ENV_ALLOWLIST:
            if k in self.base_env:
                env[k] = self.base_env[k]
        env.setdefault("PATH", os.defpath)
        env["HOME"] = str(attempt_dir)
        env["TMPDIR"] = str(attempt_dir / "tmp")
        env["ATTEMPT_ID"] = safe_id
        env["ATTEMPT_WORKDIR"] = str(attempt_dir / "work")
        env["ATTEMPT_LOGDIR"] = str(attempt_dir / "logs")
        env["PYTHONNOUSERSITE"] = "1"
        if secret_token is not None:
            env["ATTEMPT_SECRET"] = secret_token
        if env_overrides:
            for k, v in env_overrides.items():
                env[str(k)] = str(v)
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

        proc = subprocess.Popen(
            spec.cmd,
            cwd=str(work_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        pgid = proc.pid
        try:
            stdout, stderr = proc.communicate(timeout=spec.timeout_sec)
            returncode = int(proc.returncode or 0)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = -9
            _reap_process_group(pgid)
            try:
                out_rem, err_rem = proc.communicate(timeout=1.0)
                stdout = out_rem or ""
                stderr = err_rem or ""
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        finally:
            _reap_process_group(pgid)
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass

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
