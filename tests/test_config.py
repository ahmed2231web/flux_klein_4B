"""Unit tests for `flux_klein.config`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from flux_klein.config import (
    MAX_DIMENSION,
    MAX_SEED,
    MIN_DIMENSION,
    QUANT_FILENAMES,
    AppConfig,
    GenerationRequest,
    resolve_seed,
    snap_dimension,
)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (0, MIN_DIMENSION),
        (100, MIN_DIMENSION),
        (255, MIN_DIMENSION),
        (256, 256),
        (510, 512),
        (512, 512),
        (520, 512),
        (524, 528),
        (768, 768),
        (1024, MAX_DIMENSION),
        (1500, MAX_DIMENSION),
    ],
)
def test_snap_dimension_clamps_and_aligns(raw_value: int, expected: int) -> None:
    """`snap_dimension` clamps to [256, 1024] and rounds to multiples of 16."""
    result = snap_dimension(raw_value)
    assert result == expected
    assert result % 16 == 0


def test_resolve_seed_random_and_explicit() -> None:
    """`resolve_seed(-1)` generates a valid seed and explicit seeds pass through."""
    random_seed = resolve_seed(-1)
    assert isinstance(random_seed, int)
    assert 0 <= random_seed <= MAX_SEED

    assert resolve_seed(0) == 0
    assert resolve_seed(42) == 42
    assert resolve_seed(MAX_SEED) == MAX_SEED


@pytest.mark.parametrize("bad_seed", [-2, -999, MAX_SEED + 1])
def test_resolve_seed_out_of_range_raises(bad_seed: int) -> None:
    """Out-of-range seeds raise `ValueError`."""
    with pytest.raises(ValueError, match="Seed must be -1 or between 0 and"):
        resolve_seed(bad_seed)


def test_generation_request_validation_and_alignment() -> None:
    """`GenerationRequest` strips prompts, snaps dimensions, and enforces bounds."""
    req = GenerationRequest(
        prompt="  a ceramic coffee mug  ",
        width=510,
        height=760,
        steps=4,
        cfg_scale=1.0,
    )
    assert req.prompt == "a ceramic coffee mug"
    assert req.width == 512
    assert req.height == 768

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="")

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="   \n\t  ")

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="valid", steps=0)

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="valid", steps=21)

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="valid", cfg_scale=0.4)

    with pytest.raises(ValidationError):
        GenerationRequest(prompt="valid", cfg_scale=7.1)


def test_app_config_quant_switching_changes_diffusion_path(tmp_path: Path) -> None:
    """Switching `quant` updates `diffusion_model_filename` and `diffusion_model_path`."""
    cfg_q3 = AppConfig(project_root=tmp_path, quant="Q3_K_S")
    cfg_q4 = AppConfig(project_root=tmp_path, quant="Q4_K_S")

    assert cfg_q3.diffusion_model_filename == QUANT_FILENAMES["Q3_K_S"]
    assert cfg_q4.diffusion_model_filename == QUANT_FILENAMES["Q4_K_S"]
    assert cfg_q3.diffusion_model_path != cfg_q4.diffusion_model_path
    assert cfg_q3.diffusion_model_path.name == "flux-2-klein-4b-Q3_K_S.gguf"
    assert cfg_q4.diffusion_model_path.name == "flux-2-klein-4b-Q4_K_S.gguf"


def test_app_config_validate_runtime_files(tmp_path: Path) -> None:
    """`validate_runtime_files` reports all 4 missing files and `[]` once created."""
    cfg = AppConfig(project_root=tmp_path, quant="Q3_K_S")
    missing = cfg.validate_runtime_files()
    assert len(missing) == 4
    assert any("sd-server binary" in item for item in missing)
    assert any("diffusion model" in item for item in missing)
    assert any("text encoder" in item for item in missing)
    assert any("VAE" in item for item in missing)

    for path in (
        cfg.server_executable,
        cfg.diffusion_model_path,
        cfg.text_encoder_path,
        cfg.vae_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")

    assert cfg.validate_runtime_files() == []


def test_app_config_build_server_command_presets(tmp_path: Path) -> None:
    """`build_server_command` emits exact argv flags for each hardware preset."""
    common_prefix = lambda cfg: [  # noqa: E731
        str(cfg.server_executable),
        "--listen-ip",
        cfg.server_host,
        "--listen-port",
        str(cfg.server_port),
        "--model-dir",
        str(cfg.models_dir),
        "--output-dir",
        str(cfg.outputs_dir),
        "--diffusion-model",
        str(cfg.diffusion_model_path),
        "--llm",
        str(cfg.text_encoder_path),
        "--vae",
        str(cfg.vae_path),
    ]

    safe_cfg = AppConfig(project_root=tmp_path, preset="safe_4gb", verbose_server=True)
    assert safe_cfg.build_server_command() == [
        *common_prefix(safe_cfg),
        "--offload-to-cpu",
        "--vae-tiling",
        "--diffusion-fa",
        "--vae-on-cpu",
        "-v",
    ]

    balanced_cfg = AppConfig(project_root=tmp_path, preset="balanced_4gb", verbose_server=True)
    assert balanced_cfg.build_server_command() == [
        *common_prefix(balanced_cfg),
        "--offload-to-cpu",
        "--vae-tiling",
        "--diffusion-fa",
        "-v",
    ]

    cpu_cfg = AppConfig(project_root=tmp_path, preset="cpu_safe", verbose_server=False)
    assert cpu_cfg.build_server_command() == [
        *common_prefix(cpu_cfg),
        "--offload-to-cpu",
        "--vae-tiling",
        "--vae-on-cpu",
        "--clip-on-cpu",
    ]
