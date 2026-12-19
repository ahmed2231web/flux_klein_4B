"""End-to-end hardware smoke verification CLI for FLUX.2 Klein Studio."""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flux_klein.client import JobStatus, SdServerClient  # noqa: E402
from flux_klein.config import (  # noqa: E402
    HARDWARE_PRESETS,
    QUANT_FILENAMES,
    AppConfig,
    GenerationRequest,
    HardwarePresetName,
    QuantizationChoice,
)
from flux_klein.server_manager import SdServerManager  # noqa: E402

GENERATE_PROMPT = "a red ceramic coffee mug on a warm wooden desk, studio lighting"
EDIT_PROMPT = (
    "change the mug color to cobalt blue while keeping the wooden desk and lighting identical"
)


def _log_progress(status: JobStatus) -> None:
    progress = status.progress
    if progress is None:
        print(f"  [progress] {status.status}")
        return
    if progress.completed is not None and progress.total:
        unit = f" {progress.unit}" if progress.unit else ""
        print(f"  [progress] {progress.stage}: {progress.completed}/{progress.total}{unit}")
    else:
        detail = f" ({progress.detail})" if progress.detail else ""
        print(f"  [progress] {progress.stage}{detail}")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``smoke_test``."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end text-to-image and image-edit smoke tests against sd-server.",
    )
    parser.add_argument(
        "--quant",
        choices=list(QUANT_FILENAMES.keys()),
        default="Q3_K_S",
        help="FLUX.2 Klein GGUF quantization profile (default: Q3_K_S).",
    )
    parser.add_argument(
        "--preset",
        choices=list(HARDWARE_PRESETS.keys()),
        default="safe_4gb",
        help="Hardware preset for sd-server (default: safe_4gb).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Square image width and height in pixels (default: 512).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=4,
        help="Diffusion sampling steps (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for both generate and edit runs (default: 42).",
    )
    parser.add_argument(
        "--no-start-server",
        action="store_true",
        help="Attach to an already-running sd-server instead of launching one.",
    )
    return parser


def run_smoke_test(
    config: AppConfig, *, size: int, steps: int, seed: int, start_server: bool
) -> int:
    """Execute generate and edit smoke tests and return 0 on pass or 1 on failure."""
    if start_server:
        missing = config.validate_runtime_files()
        if missing:
            print("[FAIL] Missing required runtime files:", file=sys.stderr)
            for item in missing:
                print(f"  - {item}", file=sys.stderr)
            print(
                f"Run `python scripts/setup_assets.py --quant {config.quant}` first.",
                file=sys.stderr,
            )
            return 1

    output_dir = config.outputs_dir / "smoke_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_path = output_dir / "01_generated.png"
    edited_path = output_dir / "02_edited.png"

    server_ctx = SdServerManager(config) if start_server else contextlib.nullcontext()
    client = SdServerClient(
        config.server_base_url,
        poll_interval_seconds=config.poll_interval_seconds,
        request_timeout_seconds=config.request_timeout_seconds,
    )

    try:
        with server_ctx:
            print(
                f"[1/2] Text-to-image generate (quant={config.quant}, preset={config.preset}, "
                f"size={size}x{size}, steps={steps}, seed={seed})..."
            )
            gen_request = GenerationRequest(
                prompt=GENERATE_PROMPT,
                width=size,
                height=size,
                steps=steps,
                seed=seed,
            )
            gen_result = client.generate_or_edit(
                gen_request,
                ref_images=(),
                on_progress=_log_progress,
            )
            gen_result.image.save(generated_path)
            print(
                f"  Saved {generated_path} | elapsed={gen_result.elapsed_seconds:.2f}s | "
                f"seed={gen_result.seed} | likely_black_output={gen_result.likely_black_output}"
            )

            print(f"[2/2] Reference image edit (size={size}x{size}, steps={steps}, seed={seed})...")
            edit_request = GenerationRequest(
                prompt=EDIT_PROMPT,
                width=size,
                height=size,
                steps=steps,
                seed=seed,
            )
            edit_result = client.generate_or_edit(
                edit_request,
                ref_images=[gen_result.image],
                on_progress=_log_progress,
            )
            edit_result.image.save(edited_path)
            print(
                f"  Saved {edited_path} | elapsed={edit_result.elapsed_seconds:.2f}s | "
                f"seed={edit_result.seed} | likely_black_output={edit_result.likely_black_output}"
            )
    except Exception as exc:
        print(f"[FAIL] Smoke test encountered an error: {exc}", file=sys.stderr)
        return 1
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    gen_passed = not gen_result.likely_black_output
    edit_passed = not edit_result.likely_black_output

    print("\n=== Smoke Test Summary ===")
    print(
        f"  Generate: {'PASS' if gen_passed else 'FAIL'} "
        f"({gen_result.elapsed_seconds:.2f}s, seed={gen_result.seed}) -> {generated_path}"
    )
    print(
        f"  Edit:     {'PASS' if edit_passed else 'FAIL'} "
        f"({edit_result.elapsed_seconds:.2f}s, seed={edit_result.seed}) -> {edited_path}"
    )

    if not (gen_passed and edit_passed):
        print(
            "\nHint: Black/blank output detected (often caused by Turing FP16 overflow on GTX 1650). "
            "Try re-running with `--preset cpu_safe`."
        )
        return 1

    print("\nResult: PASS")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for end-to-end smoke verification."""
    parser = build_parser()
    args = parser.parse_args(argv)

    quant: QuantizationChoice = args.quant
    preset: HardwarePresetName = args.preset
    config = AppConfig(quant=quant, preset=preset)

    return run_smoke_test(
        config,
        size=args.size,
        steps=args.steps,
        seed=args.seed,
        start_server=not args.no_start_server,
    )


if __name__ == "__main__":
    raise SystemExit(main())
