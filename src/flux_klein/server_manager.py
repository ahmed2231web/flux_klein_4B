"""Lifecycle management for the local `sd-server` subprocess."""

from __future__ import annotations

import atexit
import contextlib
import logging
import subprocess
import threading
import time
from collections import deque
from typing import Any, Self

import httpx

from flux_klein.config import AppConfig

logger = logging.getLogger(__name__)

_WINDOWS_DLL_NOT_FOUND_CODES = frozenset({3221225781, -1073741515})
_LOG_BUFFER_MAX_LINES = 200
_POLL_INTERVAL_SECONDS = 0.25


class ServerError(RuntimeError):
    """Base error raised for `sd-server` lifecycle failures."""


class ServerStartupError(ServerError):
    """Raised when `sd-server` cannot start or fails readiness checks."""


class SdServerManager:
    """Manages starting, readiness polling, log capture, and stopping `sd-server`."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._process: subprocess.Popen[str] | None = None
        self._log_buffer: deque[str] = deque(maxlen=_LOG_BUFFER_MAX_LINES)
        self._log_lock = threading.Lock()
        self._reader_thread: threading.Thread | None = None
        self._atexit_registered = False

    def start(self) -> None:
        """Start `sd-server` if not already running and wait until it is ready."""
        if self.is_running():
            return

        self.config.ensure_directories()
        missing = self.config.validate_runtime_files()
        if missing:
            missing_list = "\n".join(f"  - {item}" for item in missing)
            raise ServerStartupError(
                "Missing required runtime files:\n"
                f"{missing_list}\n"
                "Run `python scripts/setup_assets.py` to download the server binary and models."
            )

        with self._log_lock:
            self._log_buffer.clear()

        cmd = self.config.build_server_command()
        logger.info("Starting sd-server on %s", self.config.server_base_url)

        try:
            self._process = subprocess.Popen(
                cmd,
                cwd=str(self.config.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            self._process = None
            raise ServerStartupError(f"Failed to launch sd-server ({cmd[0]}): {exc}") from exc

        self._reader_thread = threading.Thread(
            target=self._drain_output,
            args=(self._process,),
            name="sd-server-log-reader",
            daemon=True,
        )
        self._reader_thread.start()

        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

        try:
            self.wait_until_ready()
        except Exception:
            self.stop()
            raise

    def wait_until_ready(self, timeout_seconds: float | None = None) -> None:
        """Poll `sd-server` readiness endpoints until HTTP 200 or failure."""
        if self._process is None:
            raise ServerStartupError("Cannot wait for readiness: sd-server is not started.")

        timeout = (
            timeout_seconds if timeout_seconds is not None else self.config.startup_timeout_seconds
        )
        deadline = time.monotonic() + timeout
        base_url = self.config.server_base_url.rstrip("/")

        with httpx.Client(timeout=2.0, trust_env=False) as client:
            while True:
                if self._probe_ready(client, base_url):
                    logger.info("sd-server is ready at %s", base_url)
                    return

                exit_code = self._process.poll()
                if exit_code is not None:
                    self._join_reader(timeout=0.5)
                    raise ServerStartupError(self._format_early_exit_message(exit_code))

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logs = self.recent_logs(40) or "(no server output captured)"
                    raise ServerStartupError(
                        f"Timed out waiting {timeout:.1f}s for sd-server at {base_url}.\n"
                        f"Recent logs:\n{logs}"
                    )

                time.sleep(min(_POLL_INTERVAL_SECONDS, remaining))

    def is_running(self) -> bool:
        """Return True when the `sd-server` subprocess is alive."""
        return self._process is not None and self._process.poll() is None

    def recent_logs(self, lines: int = 30) -> str:
        """Return up to the last `lines` lines captured from `sd-server` output."""
        if lines <= 0:
            return ""
        with self._log_lock:
            tail = list(self._log_buffer)[-lines:]
        return "\n".join(tail)

    def stop(self, grace_seconds: float = 5.0) -> None:
        """Terminate `sd-server` gracefully, falling back to kill on timeout."""
        process = self._process
        if process is None:
            return
        self._process = None

        try:
            if process.poll() is None:
                logger.info("Stopping sd-server (pid=%s)", process.pid)
                process.terminate()
                try:
                    process.wait(timeout=grace_seconds)
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "sd-server did not exit within %.1fs; killing process.",
                        grace_seconds,
                    )
                    process.kill()
                    try:
                        process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        logger.warning("sd-server process did not reap cleanly after kill.")
        finally:
            if process.stdout is not None:
                with contextlib.suppress(OSError):
                    process.stdout.close()
            self._join_reader(timeout=1.0)
            self._reader_thread = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.stop()

    def _drain_output(self, process: subprocess.Popen[str]) -> None:
        pipe = process.stdout
        if pipe is None:
            return
        try:
            for line in iter(pipe.readline, ""):
                cleaned = line.rstrip("\r\n")
                with self._log_lock:
                    self._log_buffer.append(cleaned)
                if cleaned:
                    logger.debug("sd-server: %s", cleaned)
        except (OSError, ValueError):
            # Pipe closed concurrently during shutdown.
            pass

    def _join_reader(self, timeout: float) -> None:
        thread = self._reader_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _probe_ready(self, client: httpx.Client, base_url: str) -> bool:
        try:
            status_resp = client.get(f"{base_url}/sdcpp/v1/models/status")
            if status_resp.status_code == 200:
                return True
            if status_resp.status_code == 404:
                models_resp = client.get(f"{base_url}/v1/models")
                return models_resp.status_code == 200
        except httpx.HTTPError:
            return False
        return False

    def _format_early_exit_message(self, exit_code: int) -> str:
        logs = self.recent_logs(40) or "(no server output captured)"
        lines = [
            f"sd-server exited prematurely with code {exit_code}.",
        ]
        if exit_code in _WINDOWS_DLL_NOT_FOUND_CODES:
            lines.append(
                "Hint: Exit code 0xC0000135 indicates a missing Windows DLL dependency. "
                "Install the Microsoft Visual C++ Redistributable (x64) and verify CUDA/Vulkan runtime DLLs."
            )
        lines.append(f"Recent logs:\n{logs}")
        return "\n".join(lines)
