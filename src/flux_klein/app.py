"""CLI entrypoint for launching the FLUX.2 Klein 4B Gradio 6 studio."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence

import gradio as gr

from flux_klein.client import SdServerClient
from flux_klein.config import (
    HARDWARE_PRESETS,
    QUANT_FILENAMES,
    AppConfig,
    BackendChoice,
    HardwarePresetName,
    QuantizationChoice,
)
from flux_klein.history import HistoryStore
from flux_klein.server_manager import SdServerManager, ServerStartupError
from flux_klein.ui import build_studio_ui

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the FLUX.2 Klein Studio launcher."""
    parser = argparse.ArgumentParser(
        description="Launch the local FLUX.2 Klein 4B Generate-and-Edit Gradio 6 studio.",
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
        help="Low-VRAM hardware preset for sd-server (default: safe_4gb).",
    )
    parser.add_argument(
        "--backend",
        choices=["cuda12", "vulkan"],
        default="cuda12",
        help="sd-server GPU backend (default: cuda12).",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=1234,
        help="Local port for sd-server (default: 1234).",
    )
    parser.add_argument(
        "--ui-port",
        type=int,
        default=7860,
        help="Local port for the Gradio 6 studio UI (default: 7860).",
    )
    parser.add_argument(
        "--no-start-server",
        action="store_true",
        help="Attach to an already-running sd-server at 127.0.0.1 instead of launching one.",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Automatically open the studio URL in your default web browser.",
    )
    return parser.parse_args(argv)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure concise structured console logging for the studio process."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Start `sd-server` (unless disabled), launch the Gradio 6 UI, and clean up on exit."""
    configure_logging()
    args = parse_args(argv)

    quant: QuantizationChoice = args.quant
    preset: HardwarePresetName = args.preset
    backend: BackendChoice = args.backend

    config = AppConfig(
        quant=quant,
        preset=preset,
        backend=backend,
        server_port=args.server_port,
        ui_port=args.ui_port,
    )

    os.environ.setdefault("HF_HOME", str(config.hf_cache_dir))
    config.outputs_dir.mkdir(parents=True, exist_ok=True)

    server_manager: SdServerManager | None = None
    client: SdServerClient | None = None

    try:
        if not args.no_start_server:
            server_manager = SdServerManager(config)
            try:
                server_manager.start()
            except ServerStartupError as exc:
                logger.error("Failed to start sd-server:\n%s", exc)
                return 1
        else:
            logger.info("Attaching to existing sd-server at %s", config.server_base_url)

        client = SdServerClient(
            config.server_base_url,
            poll_interval_seconds=config.poll_interval_seconds,
            request_timeout_seconds=config.request_timeout_seconds,
        )
        history_store = HistoryStore(config.outputs_dir)
        demo, custom_css = build_studio_ui(config, client, history_store)

        logger.info("Launching FLUX.2 Klein Studio at http://%s:%d", config.ui_host, config.ui_port)
        demo.launch(
            server_name=config.ui_host,
            server_port=config.ui_port,
            share=False,
            inbrowser=args.open_browser,
            theme=gr.themes.Soft(),
            css=custom_css,
            allowed_paths=[str(config.outputs_dir)],
        )
        return 0
    finally:
        if client is not None:
            client.close()
        if server_manager is not None:
            server_manager.stop()


if __name__ == "__main__":
    raise SystemExit(main())
