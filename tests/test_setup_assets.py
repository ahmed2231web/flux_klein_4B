"""Unit tests for `scripts/setup_assets.py`."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import httpx
import pytest
import respx

from flux_klein.config import AppConfig


def _load_setup_assets() -> ModuleType:
    if "setup_assets" in sys.modules:
        return sys.modules["setup_assets"]
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "setup_assets.py"
    spec = importlib.util.spec_from_file_location("setup_assets", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["setup_assets"] = module
    spec.loader.exec_module(module)
    return module


setup_assets = _load_setup_assets()


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    """`compute_sha256` produces the exact hex digest of `hashlib.sha256`."""
    payload = b"flux-klein-test-bytes-" * 100
    target = tmp_path / "sample.bin"
    target.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert setup_assets.compute_sha256(target) == expected


def test_safe_extract_zip_extracts_valid_and_rejects_unsafe_paths(tmp_path: Path) -> None:
    """`safe_extract_zip` extracts normal/nested files and rejects traversal or absolute paths."""
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as archive:
        archive.writestr("sd-server.exe", b"exe-bytes")
        archive.writestr("nested/bin/cudart64_12.dll", b"dll-bytes")

    extract_dir = tmp_path / "bin"
    extracted = setup_assets.safe_extract_zip(good_zip, extract_dir)
    assert (extract_dir / "sd-server.exe").read_bytes() == b"exe-bytes"
    assert (extract_dir / "cudart64_12.dll").read_bytes() == b"dll-bytes"
    assert {p.name for p in extracted} == {"sd-server.exe", "cudart64_12.dll"}

    for bad_name in ("../evil.txt", "/etc/passwd", r"C:\evil.txt"):
        bad_zip = tmp_path / f"bad_{abs(hash(bad_name))}.zip"
        with zipfile.ZipFile(bad_zip, "w") as archive:
            archive.writestr(bad_name, b"nope")
        with pytest.raises(ValueError, match="Unsafe|escapes"):
            setup_assets.safe_extract_zip(bad_zip, tmp_path / "out_bad")


def test_select_release_assets_cuda12_vulkan_and_missing() -> None:
    """`select_release_assets` picks the expected archives per backend or raises."""
    assets = [
        "sd-master-123-bin-win-cuda12-x64.zip",
        "cudart-sd-bin-win-cu12-x64.zip",
        "sd-master-123-bin-win-vulkan-x64.zip",
        "sd-master-123-bin-linux-x64.tar.gz",
    ]

    cuda_selected = setup_assets.select_release_assets(assets, "cuda12")
    assert cuda_selected == [
        "sd-master-123-bin-win-cuda12-x64.zip",
        "cudart-sd-bin-win-cu12-x64.zip",
    ]

    vulkan_selected = setup_assets.select_release_assets(assets, "vulkan")
    assert vulkan_selected == ["sd-master-123-bin-win-vulkan-x64.zip"]

    with pytest.raises(RuntimeError, match="cudart"):
        setup_assets.select_release_assets(["sd-master-123-bin-win-cuda12-x64.zip"], "cuda12")

    with pytest.raises(RuntimeError, match="Vulkan"):
        setup_assets.select_release_assets(["sd-master-123-bin-win-cuda12-x64.zip"], "vulkan")


def test_discover_latest_sd_cpp_release_api_and_403_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`discover_latest_sd_cpp_release` handles GitHub API 200 and 403 HTML fallback."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    api_url = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
    main_zip = "sd-master-900-bin-win-cuda12-x64.zip"
    cudart_zip = "cudart-sd-bin-win-cu12-x64.zip"

    with respx.mock() as router:
        router.get(api_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "tag_name": "master-900-abc1234",
                    "assets": [
                        {
                            "name": main_zip,
                            "browser_download_url": f"https://github.com/leejet/stable-diffusion.cpp/releases/download/master-900-abc1234/{main_zip}",
                        },
                        {
                            "name": cudart_zip,
                            "browser_download_url": f"https://github.com/leejet/stable-diffusion.cpp/releases/download/master-900-abc1234/{cudart_zip}",
                        },
                    ],
                },
            )
        )
        with httpx.Client() as client:
            tag, selected = setup_assets.discover_latest_sd_cpp_release(client, "cuda12")

        assert tag == "master-900-abc1234"
        assert [name for name, _ in selected] == [main_zip, cudart_zip]

    with respx.mock() as router:
        router.get(api_url).mock(return_value=httpx.Response(403, json={"message": "rate limit"}))
        router.get("https://github.com/leejet/stable-diffusion.cpp/releases/latest").mock(
            return_value=httpx.Response(
                302,
                headers={
                    "Location": "https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-900-abc1234"
                },
            )
        )
        router.get(
            "https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-900-abc1234"
        ).mock(return_value=httpx.Response(200, text="<html>tag page</html>"))
        router.get(
            "https://github.com/leejet/stable-diffusion.cpp/releases/expanded_assets/master-900-abc1234"
        ).mock(
            return_value=httpx.Response(
                200,
                text=(
                    "<ul>"
                    f'<li><a href="/leejet/stable-diffusion.cpp/releases/download/master-900-abc1234/{main_zip}">main</a></li>'
                    f'<li><a href="/leejet/stable-diffusion.cpp/releases/download/master-900-abc1234/{cudart_zip}">cudart</a></li>'
                    "</ul>"
                ),
            )
        )

        with httpx.Client() as client:
            tag, selected = setup_assets.discover_latest_sd_cpp_release(client, "cuda12")

        assert tag == "master-900-abc1234"
        assert selected == [
            (
                main_zip,
                f"https://github.com/leejet/stable-diffusion.cpp/releases/download/master-900-abc1234/{main_zip}",
            ),
            (
                cudart_zip,
                f"https://github.com/leejet/stable-diffusion.cpp/releases/download/master-900-abc1234/{cudart_zip}",
            ),
        ]


def test_download_file_atomic_replace_and_part_cleanup(tmp_path: Path) -> None:
    """`download_file` streams bytes atomically and deletes `.part` on HTTP failure."""
    dest = tmp_path / "downloads" / "asset.zip"
    part_path = dest.with_name("asset.zip.part")

    with respx.mock() as router:
        router.get("https://example.invalid/asset.zip").mock(
            return_value=httpx.Response(
                200,
                content=b"zip-payload-12345",
                headers={"Content-Length": "17"},
            )
        )
        with httpx.Client() as client:
            result = setup_assets.download_file(client, "https://example.invalid/asset.zip", dest)

        assert result == dest
        assert dest.read_bytes() == b"zip-payload-12345"
        assert not part_path.exists()

    fail_dest = tmp_path / "downloads" / "broken.zip"
    fail_part = fail_dest.with_name("broken.zip.part")
    with respx.mock() as router:
        router.get("https://example.invalid/broken.zip").mock(return_value=httpx.Response(500))
        with httpx.Client() as client, pytest.raises(httpx.HTTPStatusError):
            setup_assets.download_file(client, "https://example.invalid/broken.zip", fail_dest)

        assert not fail_dest.exists()
        assert not fail_part.exists()


def test_check_status_missing_and_present(tmp_path: Path) -> None:
    """`check_status` returns 1 when files are missing and 0 when all assets + CUDA DLLs exist."""
    config = AppConfig(project_root=tmp_path, quant="Q3_K_S", backend="cuda12")
    assert setup_assets.check_status(config) == 1

    config.ensure_directories()
    config.server_executable.write_bytes(b"exe")
    (config.bin_dir / "cudart64_12.dll").write_bytes(b"dll")
    (config.bin_dir / "cublas64_12.dll").write_bytes(b"dll")
    config.diffusion_model_path.write_bytes(b"gguf")
    config.text_encoder_path.write_bytes(b"llm")
    config.vae_path.write_bytes(b"vae")

    assert setup_assets.check_status(config) == 0


def test_download_file_single_stream_range_resume(tmp_path: Path) -> None:
    """Single-stream download resumes from `.part` on 206 and truncates if server returns 200."""
    dest = tmp_path / "downloads" / "resume.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name("resume.zip.part")
    part_path.write_bytes(b"prefix-")

    seen_ranges: list[str | None] = []

    def _handle_resume(request: httpx.Request) -> httpx.Response:
        seen_ranges.append(request.headers.get("Range"))
        return httpx.Response(
            206,
            content=b"payload",
            headers={
                "Content-Range": "bytes 7-13/14",
                "Content-Length": "7",
            },
        )

    with respx.mock() as router:
        router.get("https://example.invalid/resume.zip").mock(side_effect=_handle_resume)
        with httpx.Client() as client:
            result = setup_assets.download_file(
                client,
                "https://example.invalid/resume.zip",
                dest,
                connections=1,
            )

    assert result == dest
    assert seen_ranges == ["bytes=7-"]
    assert dest.read_bytes() == b"prefix-payload"
    assert not part_path.exists()

    # If server ignores Range and responds with 200 OK, truncate `.part` and write from byte 0.
    dest_full = tmp_path / "downloads" / "no_range.zip"
    part_full = dest_full.with_name("no_range.zip.part")
    part_full.write_bytes(b"stale-partial-")

    with respx.mock() as router:
        router.get("https://example.invalid/no_range.zip").mock(
            return_value=httpx.Response(
                200,
                content=b"fresh-payload",
                headers={"Content-Length": "13"},
            )
        )
        with httpx.Client() as client:
            setup_assets.download_file(
                client,
                "https://example.invalid/no_range.zip",
                dest_full,
                connections=1,
            )

    assert dest_full.read_bytes() == b"fresh-payload"
    assert not part_full.exists()


def test_download_file_single_stream_retries_transport_error_and_preserves_part_on_resume_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient `TransportError` retries cleanly and HTTP errors preserve non-empty `.part`."""
    monkeypatch.setattr(setup_assets.time, "sleep", lambda _: None)

    dest = tmp_path / "downloads" / "flaky.zip"
    url = "https://example.invalid/flaky.zip"
    attempts = 0

    def _flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, content=b"recovered", headers={"Content-Length": "9"})

    with respx.mock() as router:
        router.get(url).mock(side_effect=_flaky_handler)
        with httpx.Client() as client:
            setup_assets.download_file(client, url, dest, connections=1, max_retries=2)

    assert attempts == 2
    assert dest.read_bytes() == b"recovered"

    # Existing `.part` must be preserved if a resumed download hits a hard HTTP error.
    resumed_dest = tmp_path / "downloads" / "kept.zip"
    resumed_dest.parent.mkdir(parents=True, exist_ok=True)
    resumed_part = resumed_dest.with_name("kept.zip.part")
    resumed_part.write_bytes(b"keep-me")

    with respx.mock() as router:
        router.get("https://example.invalid/kept.zip").mock(return_value=httpx.Response(500))
        with httpx.Client() as client, pytest.raises(httpx.HTTPStatusError):
            setup_assets.download_file(client, "https://example.invalid/kept.zip", resumed_dest)

    assert resumed_part.read_bytes() == b"keep-me"


def test_download_file_parallel_multi_connection_and_chunk_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel mode splits into contiguous Range chunks, supports chunk resume, and merges cleanly."""
    monkeypatch.setattr(setup_assets, "PARALLEL_MIN_BYTES", 100)

    payload = b"A" * 100 + b"B" * 100 + b"C" * 100
    url = "https://example.invalid/parallel.zip"
    dest = tmp_path / "downloads" / "parallel.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Pre-seed chunk 1 with first 40 bytes to exercise per-chunk Range resume.
    chunk1_part = dest.with_name("parallel.zip.part.1")
    chunk1_part.write_bytes(b"B" * 40)

    requested_ranges: list[str] = []

    def _range_handler(request: httpx.Request) -> httpx.Response:
        range_header = request.headers["Range"]
        requested_ranges.append(range_header)
        unit, span = range_header.split("=", 1)
        assert unit == "bytes"
        start_str, end_str = span.split("-", 1)
        start = int(start_str)
        end = int(end_str)
        slice_bytes = payload[start : end + 1]
        return httpx.Response(
            206,
            content=slice_bytes,
            headers={
                "Content-Range": f"bytes {start}-{end}/{len(payload)}",
                "Content-Length": str(len(slice_bytes)),
            },
        )

    with respx.mock() as router:
        # Return 405 on HEAD so the probe also verifies the Range: bytes=0-0 fallback path.
        router.head(url).mock(return_value=httpx.Response(405))
        router.get(url).mock(side_effect=_range_handler)

        with httpx.Client() as client:
            result = setup_assets.download_file(client, url, dest, connections=3)

    assert result == dest
    assert dest.read_bytes() == payload
    assert "bytes=0-0" in requested_ranges
    assert "bytes=0-99" in requested_ranges
    assert "bytes=140-199" in requested_ranges
    assert "bytes=200-299" in requested_ranges
    assert not dest.with_name("parallel.zip.part").exists()
    for idx in range(3):
        assert not dest.with_name(f"parallel.zip.part.{idx}").exists()


def test_print_urls_cli_outputs_urls_without_writing_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--print-urls` prints binary and HF model URLs, writes no files, and exits 0."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(
        setup_assets,
        "AppConfig",
        lambda **kwargs: AppConfig(project_root=tmp_path, **kwargs),
    )

    api_url = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
    main_zip = "sd-master-950-bin-win-cuda12-x64.zip"
    cudart_zip = "cudart-sd-bin-win-cu12-x64.zip"
    main_url = (
        f"https://github.com/leejet/stable-diffusion.cpp/releases/download/master-950/{main_zip}"
    )
    cudart_url = (
        f"https://github.com/leejet/stable-diffusion.cpp/releases/download/master-950/{cudart_zip}"
    )

    with respx.mock() as router:
        router.get(api_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "tag_name": "master-950",
                    "assets": [
                        {"name": main_zip, "browser_download_url": main_url},
                        {"name": cudart_zip, "browser_download_url": cudart_url},
                    ],
                },
            )
        )
        exit_code = setup_assets.main(["--quant", "Q3_K_S", "--backend", "cuda12", "--print-urls"])

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert main_url in stdout
    assert cudart_url in stdout
    assert (
        "https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q3_K_S.gguf"
        in stdout
    )
    assert (
        "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf" in stdout
    )
    assert (
        "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors"
        in stdout
    )
    assert list(tmp_path.iterdir()) == []
