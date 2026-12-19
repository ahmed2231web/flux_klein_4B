"""Typed configuration, quantization profiles, and request models for FLUX.2 Klein Studio."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

QuantizationChoice = Literal["Q3_K_S", "Q3_K_M", "Q4_K_S", "Q4_K_M"]
HardwarePresetName = Literal["safe_4gb", "balanced_4gb", "cpu_safe"]
BackendChoice = Literal["cuda12", "vulkan"]
SamplerChoice = Literal["euler", "euler_a", "heun", "dpm2"]
GenerationMode = Literal["generate", "edit"]

MIN_DIMENSION = 256
MAX_DIMENSION = 1024
DIMENSION_MULTIPLE = 16
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512
DEFAULT_STEPS = 4
DEFAULT_CFG_SCALE = 1.0
MAX_SEED = 2_147_483_647
MAX_REFERENCE_IMAGES = 2

SD_CPP_GITHUB_REPO = "leejet/stable-diffusion.cpp"
DIFFUSION_REPO_ID = "unsloth/FLUX.2-klein-4B-GGUF"
TEXT_ENCODER_REPO_ID = "unsloth/Qwen3-4B-GGUF"
TEXT_ENCODER_FILENAME = "Qwen3-4B-Q4_K_M.gguf"
VAE_REPO_ID = "Comfy-Org/flux2-dev"
VAE_REPO_PATH = "split_files/vae/flux2-vae.safetensors"
VAE_LOCAL_FILENAME = "flux2-vae.safetensors"

QUANT_FILENAMES: dict[QuantizationChoice, str] = {
    "Q3_K_S": "flux-2-klein-4b-Q3_K_S.gguf",
    "Q3_K_M": "flux-2-klein-4b-Q3_K_M.gguf",
    "Q4_K_S": "flux-2-klein-4b-Q4_K_S.gguf",
    "Q4_K_M": "flux-2-klein-4b-Q4_K_M.gguf",
}

QUANT_SIZE_LABELS: dict[QuantizationChoice, str] = {
    "Q3_K_S": "1.96 GiB (safest 4 GB VRAM)",
    "Q3_K_M": "1.98 GiB (4 GB VRAM, slightly higher mid-layer precision)",
    "Q4_K_S": "2.41 GiB (sharper detail, tighter on 4 GB VRAM)",
    "Q4_K_M": "2.43 GiB (highest 4-bit detail, tightest on 4 GB VRAM)",
}

RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "512x512 (Fastest 4GB)": (512, 512),
    "768x768 (Balanced)": (768, 768),
    "768x512 (Landscape)": (768, 512),
    "512x768 (Portrait)": (512, 768),
    "1024x1024 (High / Tiled)": (1024, 1024),
}


class HardwarePreset(BaseModel):
    """Low-VRAM runtime flags passed to `sd-server`."""

    model_config = ConfigDict(frozen=True)

    name: HardwarePresetName
    description: str
    offload_to_cpu: bool = True
    vae_tiling: bool = True
    diffusion_fa: bool = True
    vae_on_cpu: bool = False
    clip_on_cpu: bool = False


HARDWARE_PRESETS: dict[HardwarePresetName, HardwarePreset] = {
    "safe_4gb": HardwarePreset(
        name="safe_4gb",
        description=(
            "GTX 1650 4 GB safe default: CPU offload, VAE tiling, Flash Attention, "
            "and CPU VAE decode to prevent Turing FP16 NaN outputs."
        ),
        offload_to_cpu=True,
        vae_tiling=True,
        diffusion_fa=True,
        vae_on_cpu=True,
        clip_on_cpu=False,
    ),
    "balanced_4gb": HardwarePreset(
        name="balanced_4gb",
        description=(
            "Faster 4 GB GPU decode: keeps tiled VAE on GPU alongside CPU offload "
            "and Flash Attention."
        ),
        offload_to_cpu=True,
        vae_tiling=True,
        diffusion_fa=True,
        vae_on_cpu=False,
        clip_on_cpu=False,
    ),
    "cpu_safe": HardwarePreset(
        name="cpu_safe",
        description=(
            "Maximum stability fallback: moves Qwen3-4B text encoding and VAE to CPU "
            "and disables Flash Attention."
        ),
        offload_to_cpu=True,
        vae_tiling=True,
        diffusion_fa=False,
        vae_on_cpu=True,
        clip_on_cpu=True,
    ),
}


def default_project_root() -> Path:
    """Resolve the repository root directory containing `src/`."""
    return Path(__file__).resolve().parents[2]


def snap_dimension(
    value: int,
    *,
    minimum: int = MIN_DIMENSION,
    maximum: int = MAX_DIMENSION,
    multiple: int = DIMENSION_MULTIPLE,
) -> int:
    """Clamp an image dimension and align it to the FLUX.2 latent patch multiple."""
    clamped = max(minimum, min(maximum, int(value)))
    snapped = round(clamped / multiple) * multiple
    if snapped < minimum:
        return minimum
    if snapped > maximum:
        return (maximum // multiple) * multiple
    return int(snapped)


def resolve_seed(seed: int) -> int:
    """Resolve `-1` into a concrete reproducible seed."""
    if seed == -1:
        return random.randint(0, MAX_SEED)
    if seed < 0 or seed > MAX_SEED:
        raise ValueError(f"Seed must be -1 or between 0 and {MAX_SEED}, got {seed}.")
    return seed


class AppConfig(BaseModel):
    """Top-level configuration for the local FLUX.2 Klein studio and `sd-server` backend."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    project_root: Path = Field(default_factory=default_project_root)
    quant: QuantizationChoice = "Q3_K_S"
    preset: HardwarePresetName = "safe_4gb"
    backend: BackendChoice = "cuda12"
    server_host: str = "127.0.0.1"
    server_port: int = Field(default=1234, ge=1024, le=65535)
    ui_host: str = "127.0.0.1"
    ui_port: int = Field(default=7860, ge=1024, le=65535)
    poll_interval_seconds: float = Field(default=0.35, gt=0.05, le=5.0)
    startup_timeout_seconds: float = Field(default=120.0, gt=5.0)
    request_timeout_seconds: float = Field(default=600.0, gt=10.0)
    verbose_server: bool = True

    @field_validator("project_root", mode="before")
    @classmethod
    def _coerce_root(cls, value: Path | str) -> Path:
        return Path(value).resolve()

    @property
    def bin_dir(self) -> Path:
        return self.project_root / "bin"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def outputs_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def hf_cache_dir(self) -> Path:
        return self.project_root / ".hf_cache"

    @property
    def server_executable(self) -> Path:
        exe_name = "sd-server.exe" if os.name == "nt" else "sd-server"
        return self.bin_dir / exe_name

    @property
    def cli_executable(self) -> Path:
        exe_name = "sd-cli.exe" if os.name == "nt" else "sd-cli"
        return self.bin_dir / exe_name

    @property
    def diffusion_model_filename(self) -> str:
        return QUANT_FILENAMES[self.quant]

    @property
    def diffusion_model_path(self) -> Path:
        return self.models_dir / "diffusion_models" / self.diffusion_model_filename

    @property
    def text_encoder_path(self) -> Path:
        return self.models_dir / "text_encoders" / TEXT_ENCODER_FILENAME

    @property
    def vae_path(self) -> Path:
        return self.models_dir / "vae" / VAE_LOCAL_FILENAME

    @property
    def server_base_url(self) -> str:
        return f"http://{self.server_host}:{self.server_port}"

    @property
    def hardware_preset(self) -> HardwarePreset:
        return HARDWARE_PRESETS[self.preset]

    def ensure_directories(self) -> None:
        """Create local runtime directories inside the project root."""
        for directory in (
            self.bin_dir,
            self.models_dir / "diffusion_models",
            self.models_dir / "text_encoders",
            self.models_dir / "vae",
            self.outputs_dir,
            self.hf_cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def validate_runtime_files(self) -> list[str]:
        """Return human-readable descriptions of any missing binaries or model files."""
        required: list[tuple[str, Path]] = [
            ("sd-server binary", self.server_executable),
            (f"FLUX.2 Klein diffusion model ({self.quant})", self.diffusion_model_path),
            ("Qwen3-4B Q4_K_M text encoder", self.text_encoder_path),
            ("FLUX.2 FP16 VAE", self.vae_path),
        ]
        missing: list[str] = []
        for label, path in required:
            if not path.is_file():
                missing.append(f"{label}: {path}")
        return missing

    def build_server_command(self) -> list[str]:
        """Build the exact argv list for launching `sd-server` with FLUX.2 Klein."""
        preset = self.hardware_preset
        cmd: list[str] = [
            str(self.server_executable),
            "--listen-ip",
            self.server_host,
            "--listen-port",
            str(self.server_port),
            "--model-dir",
            str(self.models_dir),
            "--output-dir",
            str(self.outputs_dir),
            "--diffusion-model",
            str(self.diffusion_model_path),
            "--llm",
            str(self.text_encoder_path),
            "--vae",
            str(self.vae_path),
        ]

        if preset.offload_to_cpu:
            cmd.append("--offload-to-cpu")
        if preset.vae_tiling:
            cmd.append("--vae-tiling")
        if preset.diffusion_fa:
            cmd.append("--diffusion-fa")
        if preset.vae_on_cpu:
            cmd.append("--vae-on-cpu")
        if preset.clip_on_cpu:
            cmd.append("--clip-on-cpu")
        if self.verbose_server:
            cmd.append("-v")

        return cmd


class GenerationRequest(BaseModel):
    """Validated parameters for a FLUX.2 Klein text-to-image or reference-edit request."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = Field(default=DEFAULT_WIDTH)
    height: int = Field(default=DEFAULT_HEIGHT)
    steps: int = Field(default=DEFAULT_STEPS, ge=1, le=20)
    cfg_scale: float = Field(default=DEFAULT_CFG_SCALE, ge=0.5, le=7.0)
    sampler: SamplerChoice = "euler"
    seed: int = Field(default=-1, ge=-1, le=MAX_SEED)
    vae_tiling: bool = True

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt cannot be empty or whitespace only.")
        return cleaned

    @field_validator("width", "height", mode="before")
    @classmethod
    def _align_dimensions(cls, value: int | float) -> int:
        return snap_dimension(int(round(value)))
