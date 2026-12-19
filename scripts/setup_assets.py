"""Idempotent asset downloader and verifier for FLUX.2 Klein Studio."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import unquote

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Pin Hugging Face cache inside the workspace before importing huggingface_hub
# because huggingface_hub evaluates HF_HOME/HF_HUB_CACHE at import time.
_DEFAULT_HF_CACHE = PROJECT_ROOT / ".hf_cache"
os.environ.setdefault("HF_HOME", str(_DEFAULT_HF_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(_DEFAULT_HF_CACHE / "hub"))

from huggingface_hub import hf_hub_download, hf_hub_url  # noqa: E402
from tqdm import tqdm  # noqa: E402

from flux_klein.config import (  # noqa: E402
    DIFFUSION_REPO_ID,
    QUANT_FILENAMES,
    SD_CPP_GITHUB_REPO,
    TEXT_ENCODER_FILENAME,
    TEXT_ENCODER_REPO_ID,
    VAE_REPO_ID,
    VAE_REPO_PATH,
    AppConfig,
    BackendChoice,
    QuantizationChoice,
)

STATUS_DLL_NOT_FOUND_UNSIGNED = 3221225781
STATUS_DLL_NOT_FOUND_SIGNED = -1073741515
CHUNK_SIZE = 256 * 1024
PARALLEL_MIN_BYTES = 8 * 1024 * 1024
DEFAULT_CONNECTIONS = 6
MAX_CONNECTIONS = 16
RETRY_BACKOFF_BASE_SECONDS = 0.25
RETRY_BACKOFF_MAX_SECONDS = 2.0
RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


def compute_sha256(file_path: Path) -> str:
    """Compute the streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_zip(zip_path: Path, target_dir: Path) -> list[Path]:
    """Extract files from a zip archive safely into ``target_dir``.

    Rejects Zip Slip traversal paths, absolute paths, and Windows drive-qualified
    entries. Flattens subdirectory paths so executables, DLLs, and accompanying
    text files land directly in ``target_dir``.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        for info in archive.infolist():
            raw_name = info.filename
            normalized = raw_name.replace("\\", "/")
            if info.is_dir() or normalized.endswith("/"):
                continue

            if normalized.startswith("/") or PureWindowsPath(raw_name).drive:
                raise ValueError(f"Unsafe absolute path in zip archive: {raw_name!r}")

            parts = [part for part in PurePosixPath(normalized).parts if part not in ("", ".")]
            if not parts or ".." in parts:
                raise ValueError(f"Unsafe traversal path in zip archive: {raw_name!r}")

            nested_check = (resolved_target / normalized).resolve()
            if not nested_check.is_relative_to(resolved_target):
                raise ValueError(f"Zip entry escapes target directory: {raw_name!r}")

            leaf_name = parts[-1]
            if leaf_name in (".", "..") or not leaf_name:
                raise ValueError(f"Invalid filename in zip archive: {raw_name!r}")

            dest_path = (resolved_target / leaf_name).resolve()
            if dest_path == resolved_target or not dest_path.is_relative_to(resolved_target):
                raise ValueError(f"Destination escapes target directory: {raw_name!r}")

            with archive.open(info, "r") as src, dest_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=CHUNK_SIZE)

            if os.name != "nt":
                unix_mode = (info.external_attr >> 16) & 0o777
                if unix_mode & 0o111:
                    dest_path.chmod(unix_mode)

            extracted.append(dest_path)

    return extracted


def select_release_assets(asset_names: Sequence[str], backend: BackendChoice) -> list[str]:
    """Select required release archive names for the configured GPU backend."""
    candidates = sorted(asset_names)

    if backend == "cuda12":
        main_matches = [
            name
            for name in candidates
            if (
                "win" in name.lower()
                and "cuda12" in name.lower()
                and "x64" in name.lower()
                and "cudart" not in name.lower()
                and name.lower().endswith(".zip")
            )
        ]
        cudart_matches = [
            name
            for name in candidates
            if (
                "cudart" in name.lower()
                and "win" in name.lower()
                and "cu12" in name.lower()
                and name.lower().endswith(".zip")
            )
        ]
        if not main_matches or not cudart_matches:
            missing_parts: list[str] = []
            if not main_matches:
                missing_parts.append("Windows CUDA 12 x64 binary zip")
            if not cudart_matches:
                missing_parts.append("Windows CUDA 12 cudart zip")
            raise RuntimeError(
                f"Could not find {', '.join(missing_parts)} in release assets: {candidates}"
            )
        return [main_matches[0], cudart_matches[0]]

    if backend == "vulkan":
        vulkan_matches = [
            name
            for name in candidates
            if (
                "win" in name.lower()
                and "vulkan" in name.lower()
                and "x64" in name.lower()
                and name.lower().endswith(".zip")
            )
        ]
        if not vulkan_matches:
            raise RuntimeError(
                f"Could not find Windows Vulkan x64 binary zip in release assets: {candidates}"
            )
        return [vulkan_matches[0]]

    raise ValueError(f"Unsupported backend: {backend}")


def _extract_tag_from_release_url(url: str) -> str:
    marker = "/releases/tag/"
    if marker not in url:
        raise RuntimeError(f"Unable to determine release tag from redirected URL: {url}")
    tag_part = url.split(marker, 1)[1].split("?", 1)[0].split("#", 1)[0].strip("/")
    if not tag_part:
        raise RuntimeError(f"Empty release tag in redirected URL: {url}")
    return unquote(tag_part.split("/", 1)[0])


def discover_latest_sd_cpp_release(
    http_client: httpx.Client,
    backend: BackendChoice,
) -> tuple[str, list[tuple[str, str]]]:
    """Discover the latest ``stable-diffusion.cpp`` release tag and asset download URLs.

    Tries the GitHub REST API first (using ``GITHUB_TOKEN`` when available) and falls back
    to GitHub's ``releases/latest`` redirect + ``expanded_assets`` HTML endpoint on 403/429.
    """
    api_url = f"https://api.github.com/repos/{SD_CPP_GITHUB_REPO}/releases/latest"
    headers: dict[str, str] = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "flux-klein-setup",
    }
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    api_response = http_client.get(api_url, headers=headers, follow_redirects=True)
    if api_response.status_code not in (403, 429):
        api_response.raise_for_status()
        payload = api_response.json()
        tag_name = str(payload["tag_name"])
        assets_map: dict[str, str] = {}
        for asset in payload.get("assets", []):
            name = asset.get("name")
            url = asset.get("browser_download_url")
            if name and url:
                assets_map[str(name)] = str(url)
        selected_names = select_release_assets(list(assets_map.keys()), backend)
        return tag_name, [(name, assets_map[name]) for name in selected_names]

    # Fallback when GitHub REST API is rate-limited (403/429).
    latest_web_url = f"https://github.com/{SD_CPP_GITHUB_REPO}/releases/latest"
    latest_response = http_client.get(
        latest_web_url,
        headers={"User-Agent": "flux-klein-setup"},
        follow_redirects=True,
    )
    latest_response.raise_for_status()
    tag_name = _extract_tag_from_release_url(str(latest_response.url))

    expanded_url = f"https://github.com/{SD_CPP_GITHUB_REPO}/releases/expanded_assets/{tag_name}"
    expanded_response = http_client.get(
        expanded_url,
        headers={"User-Agent": "flux-klein-setup"},
        follow_redirects=True,
    )
    expanded_response.raise_for_status()

    link_pattern = re.compile(
        rf"/{re.escape(SD_CPP_GITHUB_REPO)}/releases/download/([^/\"'<>]+)/([^\s\"'<>?#]+)"
    )
    assets_map = {}
    for match in link_pattern.finditer(expanded_response.text):
        found_tag = unquote(match.group(1))
        if found_tag != tag_name:
            continue
        raw_asset_name = match.group(2)
        asset_name = unquote(raw_asset_name)
        assets_map.setdefault(asset_name, f"https://github.com{match.group(0)}")

    selected_names = select_release_assets(list(assets_map.keys()), backend)
    return tag_name, [(name, assets_map[name]) for name in selected_names]


def _parse_int_header(value: str | None) -> int:
    if not value:
        return 0
    try:
        parsed = int(value.strip())
    except ValueError:
        return 0
    return parsed if parsed > 0 else 0


def _parse_content_range_total(header_value: str | None) -> int:
    if not header_value or "/" not in header_value:
        return 0
    total_part = header_value.rsplit("/", 1)[1].strip()
    if total_part == "*":
        return 0
    return _parse_int_header(total_part)


def _retry_sleep(attempt: int) -> None:
    delay = min(RETRY_BACKOFF_MAX_SECONDS, RETRY_BACKOFF_BASE_SECONDS * (2**attempt))
    time.sleep(delay)


def _probe_range_support(
    http_client: httpx.Client,
    url: str,
    *,
    max_retries: int,
) -> tuple[bool, int]:
    """Probe whether ``url`` supports byte ranges and return ``(supports_ranges, total_bytes)``."""
    for attempt in range(max_retries + 1):
        try:
            head_resp = http_client.head(url, follow_redirects=True)
            if head_resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                _retry_sleep(attempt)
                continue
            if head_resp.status_code < 400:
                accept_ranges = head_resp.headers.get("Accept-Ranges", "").lower()
                total_bytes = _parse_int_header(head_resp.headers.get("Content-Length"))
                if "bytes" in accept_ranges and total_bytes > 0:
                    return True, total_bytes
                if "none" in accept_ranges and total_bytes > 0:
                    return False, total_bytes
                if 0 < total_bytes < PARALLEL_MIN_BYTES:
                    return False, total_bytes
            elif head_resp.status_code not in (403, 405, 501):
                head_resp.raise_for_status()

            with http_client.stream(
                "GET",
                url,
                headers={"Range": "bytes=0-0"},
                follow_redirects=True,
            ) as probe_resp:
                if probe_resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                    _retry_sleep(attempt)
                    continue
                if probe_resp.status_code == 416:
                    return False, 0
                probe_resp.raise_for_status()
                if probe_resp.status_code == 206:
                    total_bytes = _parse_content_range_total(
                        probe_resp.headers.get("Content-Range")
                    )
                    return total_bytes > 0, total_bytes
                total_bytes = _parse_int_header(probe_resp.headers.get("Content-Length"))
                return False, total_bytes
        except httpx.TransportError:
            if attempt < max_retries:
                _retry_sleep(attempt)
                continue
            raise
    return False, 0


def _compute_byte_ranges(total_bytes: int, connections: int) -> list[tuple[int, int]]:
    effective = max(1, min(connections, total_bytes))
    base_size, remainder = divmod(total_bytes, effective)
    ranges: list[tuple[int, int]] = []
    offset = 0
    for idx in range(effective):
        size = base_size + (1 if idx < remainder else 0)
        end = offset + size - 1
        ranges.append((offset, end))
        offset = end + 1
    return ranges


def _download_chunk(
    http_client: httpx.Client,
    url: str,
    chunk_path: Path,
    start: int,
    end: int,
    *,
    max_retries: int,
    progress_bar: tqdm,
    progress_lock: threading.Lock,
) -> None:
    expected_len = end - start + 1
    for attempt in range(max_retries + 1):
        existing = chunk_path.stat().st_size if chunk_path.is_file() else 0
        if existing > expected_len:
            chunk_path.unlink(missing_ok=True)
            existing = 0
        if existing == expected_len:
            return

        range_start = start + existing
        headers = {"Range": f"bytes={range_start}-{end}"}
        try:
            with http_client.stream("GET", url, headers=headers, follow_redirects=True) as response:
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                    _retry_sleep(attempt)
                    continue
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(
                        f"Expected HTTP 206 Partial Content for range {range_start}-{end}, "
                        f"got {response.status_code}."
                    )
                mode = "ab" if existing > 0 else "wb"
                with chunk_path.open(mode) as handle:
                    for data in response.iter_bytes(chunk_size=CHUNK_SIZE):
                        if not data:
                            continue
                        handle.write(data)
                        with progress_lock:
                            progress_bar.update(len(data))

            if chunk_path.stat().st_size != expected_len:
                raise httpx.ReadError(
                    f"Incomplete chunk {chunk_path.name}: "
                    f"got {chunk_path.stat().st_size} / {expected_len} bytes."
                )
            return
        except httpx.HTTPError as exc:
            is_retryable_status = (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code in RETRYABLE_STATUS_CODES
            )
            if (isinstance(exc, httpx.TransportError) or is_retryable_status) and (
                attempt < max_retries
            ):
                _retry_sleep(attempt)
                continue
            raise


def _download_parallel(
    http_client: httpx.Client,
    url: str,
    destination: Path,
    *,
    total_bytes: int,
    connections: int,
    max_retries: int,
) -> Path:
    ranges = _compute_byte_ranges(total_bytes, connections)
    chunk_paths = [
        destination.with_name(f"{destination.name}.part.{idx}") for idx in range(len(ranges))
    ]
    initial_bytes = 0
    for chunk_path, (start, end) in zip(chunk_paths, ranges, strict=True):
        expected_len = end - start + 1
        if chunk_path.is_file():
            size = chunk_path.stat().st_size
            if size > expected_len:
                chunk_path.unlink(missing_ok=True)
            else:
                initial_bytes += size

    progress_lock = threading.Lock()
    with (
        tqdm(
            total=total_bytes,
            initial=initial_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=destination.name,
            leave=True,
        ) as progress_bar,
        ThreadPoolExecutor(max_workers=len(ranges)) as executor,
    ):
        futures = [
            executor.submit(
                _download_chunk,
                http_client,
                url,
                chunk_path,
                start,
                end,
                max_retries=max_retries,
                progress_bar=progress_bar,
                progress_lock=progress_lock,
            )
            for chunk_path, (start, end) in zip(chunk_paths, ranges, strict=True)
        ]
        try:
            for future in futures:
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    for chunk_path, (start, end) in zip(chunk_paths, ranges, strict=True):
        expected_len = end - start + 1
        actual_len = chunk_path.stat().st_size if chunk_path.is_file() else -1
        if actual_len != expected_len:
            raise RuntimeError(
                f"Chunk {chunk_path.name} size mismatch: expected {expected_len}, got {actual_len}."
            )

    part_path = destination.with_name(f"{destination.name}.part")
    with part_path.open("wb") as merged:
        for chunk_path in chunk_paths:
            with chunk_path.open("rb") as src:
                shutil.copyfileobj(src, merged, length=CHUNK_SIZE)

    part_path.replace(destination)
    for chunk_path in chunk_paths:
        chunk_path.unlink(missing_ok=True)

    return destination


def _download_single_stream(
    http_client: httpx.Client,
    url: str,
    destination: Path,
    *,
    max_retries: int,
) -> Path:
    part_path = destination.with_name(f"{destination.name}.part")

    for attempt in range(max_retries + 1):
        existing = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with http_client.stream("GET", url, headers=headers, follow_redirects=True) as response:
                if response.status_code == 416 and existing > 0:
                    total_from_range = _parse_content_range_total(
                        response.headers.get("Content-Range")
                    )
                    if total_from_range > 0 and existing == total_from_range:
                        part_path.replace(destination)
                        return destination
                    part_path.unlink(missing_ok=True)
                    if attempt < max_retries:
                        continue

                response.raise_for_status()

                if existing > 0 and response.status_code == 206:
                    mode = "ab"
                    initial_bytes = existing
                    total_bytes = _parse_content_range_total(response.headers.get("Content-Range"))
                    if total_bytes == 0:
                        content_len = _parse_int_header(response.headers.get("Content-Length"))
                        total_bytes = existing + content_len if content_len > 0 else 0
                else:
                    mode = "wb"
                    initial_bytes = 0
                    total_bytes = _parse_int_header(response.headers.get("Content-Length"))

                with (
                    tqdm(
                        total=total_bytes if total_bytes > 0 else None,
                        initial=initial_bytes,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=destination.name,
                        leave=True,
                    ) as progress_bar,
                    part_path.open(mode) as handle,
                ):
                    for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        progress_bar.update(len(chunk))

            part_path.replace(destination)
            return destination
        except httpx.HTTPStatusError:
            if existing == 0:
                part_path.unlink(missing_ok=True)
            raise
        except httpx.TransportError:
            if attempt < max_retries:
                _retry_sleep(attempt)
                continue
            raise

    raise RuntimeError(f"Download failed after {max_retries + 1} attempts: {url}")


def download_file(
    http_client: httpx.Client,
    url: str,
    destination: Path,
    *,
    connections: int = 1,
    max_retries: int = 4,
) -> Path:
    """Download ``url`` with Range resume, optional parallel streams, and ``tqdm`` progress."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    effective_connections = max(1, connections)
    if effective_connections > 1:
        supports_ranges, total_bytes = _probe_range_support(
            http_client, url, max_retries=max_retries
        )
        if supports_ranges and total_bytes >= PARALLEL_MIN_BYTES:
            return _download_parallel(
                http_client,
                url,
                destination,
                total_bytes=total_bytes,
                connections=effective_connections,
                max_retries=max_retries,
            )

    return _download_single_stream(
        http_client,
        url,
        destination,
        max_retries=max_retries,
    )


def _has_required_cuda_dlls(bin_dir: Path) -> bool:
    return any(bin_dir.glob("cudart64_*.dll")) and any(bin_dir.glob("cublas64_*.dll"))


def _binaries_ready(config: AppConfig) -> bool:
    if not config.server_executable.is_file():
        return False
    return config.backend != "cuda12" or _has_required_cuda_dlls(config.bin_dir)


def _verify_server_binary(server_executable: Path) -> None:
    result = subprocess.run(
        [str(server_executable), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if result.returncode in (STATUS_DLL_NOT_FOUND_UNSIGNED, STATUS_DLL_NOT_FOUND_SIGNED):
        raise RuntimeError(
            "sd-server failed to start with Windows error 0xC0000135 (DLL not found). "
            "Install the Microsoft Visual C++ Redistributable (2015-2022 x64) from "
            "https://aka.ms/vs/17/release/vc_redist.x64.exe and re-run setup."
        )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        raise RuntimeError(f"sd-server --help failed with exit code {result.returncode}: {detail}")


def download_binaries(
    config: AppConfig,
    *,
    force: bool = False,
    dry_run: bool = False,
    connections: int = DEFAULT_CONNECTIONS,
) -> None:
    """Download, extract, hash, and smoke-verify ``stable-diffusion.cpp`` binaries."""
    if _binaries_ready(config) and not force:
        sha256 = compute_sha256(config.server_executable)
        print(f"[skip] Binaries already ready at {config.bin_dir} (sd-server sha256={sha256})")
        return

    with httpx.Client(timeout=httpx.Timeout(25.0, connect=15.0)) as http_client:
        tag_name, assets = discover_latest_sd_cpp_release(http_client, config.backend)
        if dry_run:
            print(
                f"[dry-run] Would fetch release {tag_name} ({config.backend}) into {config.bin_dir}:"
            )
            for asset_name, url in assets:
                print(f"  - {asset_name} <- {url}")
            return

        config.ensure_directories()
        print(f"[binaries] Downloading stable-diffusion.cpp {tag_name} ({config.backend})...")
        for asset_name, url in assets:
            zip_path = config.bin_dir / asset_name
            download_file(http_client, url, zip_path, connections=connections)
            safe_extract_zip(zip_path, config.bin_dir)
            zip_path.unlink(missing_ok=True)

    if not config.server_executable.is_file():
        raise RuntimeError(
            f"Expected {config.server_executable} after extraction, but it was not found."
        )
    if config.backend == "cuda12" and not _has_required_cuda_dlls(config.bin_dir):
        raise RuntimeError(
            f"Expected cudart64_*.dll and cublas64_*.dll in {config.bin_dir} after extraction."
        )

    sha256 = compute_sha256(config.server_executable)
    print(f"[ok] sd-server SHA-256: {sha256}")
    _verify_server_binary(config.server_executable)
    print(f"[ok] Verified {config.server_executable.name} --help")


def _pin_hf_cache(config: AppConfig) -> None:
    os.environ["HF_HOME"] = str(config.hf_cache_dir)
    os.environ["HF_HUB_CACHE"] = str(config.hf_cache_dir / "hub")


def download_models(config: AppConfig, *, force: bool = False, dry_run: bool = False) -> None:
    """Download FLUX.2 Klein diffusion, Qwen3-4B text encoder, and FLUX.2 VAE weights."""
    _pin_hf_cache(config)
    if not dry_run:
        config.ensure_directories()

    targets: list[tuple[str, str, Path]] = [
        (DIFFUSION_REPO_ID, config.diffusion_model_filename, config.diffusion_model_path),
        (TEXT_ENCODER_REPO_ID, TEXT_ENCODER_FILENAME, config.text_encoder_path),
        (VAE_REPO_ID, VAE_REPO_PATH, config.vae_path),
    ]

    for repo_id, repo_filename, dest_path in targets:
        if dest_path.is_file() and dest_path.stat().st_size > 0 and not force:
            size_mb = dest_path.stat().st_size / (1024 * 1024)
            print(f"[skip] {dest_path} already exists ({size_mb:.1f} MiB)")
            continue

        if dry_run:
            print(f"[dry-run] Would download {repo_id}/{repo_filename} -> {dest_path}")
            continue

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[models] Downloading {repo_id}/{repo_filename} -> {dest_path}...")
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=repo_filename,
                local_dir=str(dest_path.parent),
                force_download=force,
            )
        )
        if downloaded.resolve() != dest_path.resolve():
            shutil.move(str(downloaded), str(dest_path))

        split_wrapper = dest_path.parent / "split_files"
        if split_wrapper.exists():
            shutil.rmtree(split_wrapper, ignore_errors=True)

        if not dest_path.is_file() or dest_path.stat().st_size == 0:
            raise RuntimeError(f"Model download produced missing or empty file: {dest_path}")

        size_mb = dest_path.stat().st_size / (1024 * 1024)
        print(f"[ok] Saved {dest_path} ({size_mb:.1f} MiB)")


def check_status(config: AppConfig) -> int:
    """Print present/missing status for binaries and models and return 0 if ready, else 1."""
    rows: list[tuple[str, bool, str]] = [
        (
            "sd-server binary",
            config.server_executable.is_file(),
            str(config.server_executable),
        ),
    ]
    if config.backend == "cuda12":
        rows.append(
            (
                "CUDA 12 runtime DLLs (cudart64/cublas64)",
                _has_required_cuda_dlls(config.bin_dir),
                str(config.bin_dir),
            )
        )

    rows.extend(
        [
            (
                f"FLUX.2 Klein diffusion ({config.quant})",
                config.diffusion_model_path.is_file()
                and config.diffusion_model_path.stat().st_size > 0,
                str(config.diffusion_model_path),
            ),
            (
                "Qwen3-4B text encoder",
                config.text_encoder_path.is_file() and config.text_encoder_path.stat().st_size > 0,
                str(config.text_encoder_path),
            ),
            (
                "FLUX.2 FP16 VAE",
                config.vae_path.is_file() and config.vae_path.stat().st_size > 0,
                str(config.vae_path),
            ),
        ]
    )

    print(f"Asset status (quant={config.quant}, backend={config.backend}):")
    all_ready = True
    for label, present, location in rows:
        status = "OK" if present else "MISSING"
        if not present:
            all_ready = False
        print(f"  [{status:7s}] {label}: {location}")

    return 0 if all_ready else 1


def print_download_urls(config: AppConfig) -> int:
    """Print direct download URLs for external download managers without writing files."""
    with httpx.Client(timeout=httpx.Timeout(25.0, connect=15.0)) as http_client:
        tag_name, assets = discover_latest_sd_cpp_release(http_client, config.backend)

    print(f"Direct download URLs (quant={config.quant}, backend={config.backend}):")
    print()
    print(f"[binaries] stable-diffusion.cpp {tag_name} -> {config.bin_dir}")
    for asset_name, url in assets:
        print(f"# {asset_name}")
        print(url)

    print()
    print("[models] Hugging Face weights")
    model_targets: list[tuple[str, str, str, Path]] = [
        (
            f"FLUX.2 Klein diffusion ({config.quant})",
            DIFFUSION_REPO_ID,
            config.diffusion_model_filename,
            config.diffusion_model_path,
        ),
        (
            "Qwen3-4B text encoder",
            TEXT_ENCODER_REPO_ID,
            TEXT_ENCODER_FILENAME,
            config.text_encoder_path,
        ),
        (
            "FLUX.2 FP16 VAE",
            VAE_REPO_ID,
            VAE_REPO_PATH,
            config.vae_path,
        ),
    ]
    for label, repo_id, repo_filename, dest_path in model_targets:
        url = hf_hub_url(repo_id=repo_id, filename=repo_filename)
        print(f"# {label} -> {dest_path}")
        print(url)

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``setup_assets``."""
    parser = argparse.ArgumentParser(
        description="Download and verify stable-diffusion.cpp binaries and FLUX.2 Klein models.",
    )
    parser.add_argument(
        "--quant",
        choices=list(QUANT_FILENAMES.keys()),
        default="Q3_K_S",
        help="FLUX.2 Klein GGUF quantization profile (default: Q3_K_S).",
    )
    parser.add_argument(
        "--backend",
        choices=["cuda12", "vulkan"],
        default="cuda12",
        help="stable-diffusion.cpp Windows binary backend (default: cuda12).",
    )
    parser.add_argument(
        "--skip-binaries",
        action="store_true",
        help="Skip downloading stable-diffusion.cpp binaries.",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip downloading Hugging Face model weights.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without writing files.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print asset presence status table and exit 0 if ready or 1 if missing.",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=DEFAULT_CONNECTIONS,
        help="Parallel HTTP Range streams for GitHub release downloads (1..16, default: 6).",
    )
    parser.add_argument(
        "--print-urls",
        action="store_true",
        help="Print direct download URLs for XDM/IDM/aria2c and exit without downloading.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for asset setup and verification."""
    parser = build_parser()
    args = parser.parse_args(argv)

    quant: QuantizationChoice = args.quant
    backend: BackendChoice = args.backend
    connections = max(1, min(MAX_CONNECTIONS, args.connections))
    config = AppConfig(quant=quant, backend=backend)
    _pin_hf_cache(config)

    if args.check:
        return check_status(config)

    try:
        if args.print_urls:
            return print_download_urls(config)
        if not args.skip_binaries:
            download_binaries(
                config,
                force=args.force,
                dry_run=args.dry_run,
                connections=connections,
            )
        if not args.skip_models:
            download_models(config, force=args.force, dry_run=args.dry_run)
    except (RuntimeError, ValueError, httpx.HTTPError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if not args.dry_run and not args.skip_binaries and not args.skip_models:
        missing = config.validate_runtime_files()
        if missing:
            print("[ERROR] Missing runtime files after setup:", file=sys.stderr)
            for item in missing:
                print(f"  - {item}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
