"""Unit tests for `flux_klein.server_manager`."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from flux_klein.config import AppConfig
from flux_klein.server_manager import SdServerManager, ServerStartupError


class _FakeProcess:
    """Minimal fake `subprocess.Popen` object for deterministic lifecycle tests."""

    def __init__(
        self,
        *,
        pid: int = 4242,
        returncode: int | None = None,
        stdout_text: str = "",
        timeout_on_wait: bool = False,
    ) -> None:
        self.pid = pid
        self.returncode = returncode
        self.stdout = io.StringIO(stdout_text)
        self.timeout_on_wait = timeout_on_wait
        self.terminated = False
        self.killed = False
        self.wait_calls: list[float | None] = []

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self.timeout_on_wait:
            self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls.append(timeout)
        if self.timeout_on_wait and not self.killed:
            raise subprocess.TimeoutExpired(cmd="sd-server", timeout=timeout or 0.0)
        return 0 if self.returncode is None else self.returncode


def _create_runtime_files(config: AppConfig) -> None:
    for path in (
        config.server_executable,
        config.diffusion_model_path,
        config.text_encoder_path,
        config.vae_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")


def test_start_raises_when_required_files_missing(tmp_path: Path) -> None:
    """`start()` raises `ServerStartupError` mentioning `setup_assets.py` when files are missing."""
    config = AppConfig(project_root=tmp_path)
    manager = SdServerManager(config)

    with pytest.raises(ServerStartupError, match=r"setup_assets\.py"):
        manager.start()


def test_wait_until_ready_succeeds_on_sdcpp_status_200(tmp_path: Path) -> None:
    """`wait_until_ready()` succeeds when `/sdcpp/v1/models/status` returns HTTP 200."""
    config = AppConfig(project_root=tmp_path, server_port=1234)
    manager = SdServerManager(config)
    manager._process = _FakeProcess(returncode=None)  # type: ignore[assignment]

    with respx.mock(base_url=config.server_base_url) as router:
        status_route = router.get("/sdcpp/v1/models/status").mock(
            return_value=httpx.Response(200, json={"status": "ready"})
        )
        manager.wait_until_ready(timeout_seconds=5.0)
        assert status_route.called


def test_wait_until_ready_falls_back_to_v1_models_on_404(tmp_path: Path) -> None:
    """`wait_until_ready()` falls back to `/v1/models` when `/sdcpp/v1/models/status` returns 404."""
    config = AppConfig(project_root=tmp_path, server_port=1234)
    manager = SdServerManager(config)
    manager._process = _FakeProcess(returncode=None)  # type: ignore[assignment]

    with respx.mock(base_url=config.server_base_url) as router:
        status_route = router.get("/sdcpp/v1/models/status").mock(return_value=httpx.Response(404))
        models_route = router.get("/v1/models").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        manager.wait_until_ready(timeout_seconds=5.0)
        assert status_route.called
        assert models_route.called


@pytest.mark.parametrize(
    ("exit_code", "expect_vc_hint"),
    [
        (1, False),
        (3221225781, True),
    ],
)
def test_early_subprocess_exit_includes_logs_and_vc_redist_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exit_code: int,
    expect_vc_hint: bool,
) -> None:
    """Early exit raises `ServerStartupError` with logs and VC++ hint for `0xC0000135`."""
    config = AppConfig(project_root=tmp_path, server_port=1234)
    _create_runtime_files(config)
    fake_proc = _FakeProcess(
        returncode=exit_code,
        stdout_text="init cuda...\nerror while loading shared libraries\n",
    )

    def fake_popen(*args: Any, **kwargs: Any) -> _FakeProcess:
        return fake_proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    manager = SdServerManager(config)
    with respx.mock(base_url=config.server_base_url) as router:
        router.get("/sdcpp/v1/models/status").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        with pytest.raises(ServerStartupError) as exc_info:
            manager.start()

    message = str(exc_info.value)
    assert f"code {exit_code}" in message
    assert "error while loading shared libraries" in message
    if expect_vc_hint:
        assert "Visual C++ Redistributable" in message
        assert "0xC0000135" in message
    else:
        assert "Visual C++ Redistributable" not in message


def test_stop_is_idempotent_and_kills_on_timeout(tmp_path: Path) -> None:
    """`stop()` is safe to call repeatedly and calls `kill()` when `wait()` times out."""
    config = AppConfig(project_root=tmp_path)
    manager = SdServerManager(config)

    # Safe when never started.
    manager.stop()

    fake_proc = _FakeProcess(returncode=None, timeout_on_wait=True)
    manager._process = fake_proc  # type: ignore[assignment]

    manager.stop(grace_seconds=0.1)
    assert fake_proc.terminated is True
    assert fake_proc.killed is True
    assert manager.is_running() is False

    # Idempotent second stop call does not raise or re-terminate.
    manager.stop()
