"""Gradio 6 studio UI and thread-safe controller for FLUX.2 Klein 4B."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from flux_klein.client import (
    GeneratedImageResult,
    JobStatus,
    SdClientError,
    SdJobCancelledError,
    SdJobFailedError,
    SdServerClient,
)
from flux_klein.config import (
    DEFAULT_CFG_SCALE,
    DEFAULT_HEIGHT,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
    DIMENSION_MULTIPLE,
    MAX_DIMENSION,
    MAX_SEED,
    MIN_DIMENSION,
    QUANT_SIZE_LABELS,
    RESOLUTION_PRESETS,
    AppConfig,
    GenerationRequest,
    SamplerChoice,
)
from flux_klein.history import (
    HistoryEntry,
    HistoryStore,
    get_entry_at,
    to_gallery_items,
)

CUSTOM_CSS = """
.flux-studio-shell {
    max-width: 1380px;
    margin: 0 auto;
}
.flux-header-bar {
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 12px;
    background: var(--background-fill-secondary);
}
.flux-status-panel {
    border: 1px solid var(--border-color-primary);
    border-radius: 8px;
    padding: 10px 14px;
    background: var(--background-fill-secondary);
}
.flux-example-row button {
    font-size: 0.85rem;
}
.flux-ref-row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: stretch;
}
.flux-ref-card {
    flex: 1 1 220px;
    min-width: 220px;
}
.flux-ref-label {
    margin-bottom: 4px !important;
    font-size: 0.9rem;
}
.flux-ref-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
}
"""

_DEFAULT_RESOLUTION_LABEL = "512x512 (Fastest 4GB)"
_SAMPLER_CHOICES: list[SamplerChoice] = ["euler", "euler_a", "heun", "dpm2"]

_QUICK_EXAMPLES: list[tuple[str, str]] = [
    (
        "Gen: Studio Mug",
        "a red ceramic coffee mug on a warm oak desk, soft natural window lighting, 35mm photo",
    ),
    (
        "Edit: Recolor Object",
        "change the main subject color to cobalt blue while keeping lighting and background identical",
    ),
]


def map_progress_fraction(status: JobStatus) -> tuple[float, str]:
    """Map an `sd-server` `JobStatus` payload to `(fraction, description)` for `gr.Progress`."""
    raw_status = status.status.strip().lower()
    if raw_status == "completed":
        return 1.0, "Completed"
    if raw_status == "cancelled":
        return 1.0, "Cancelled"
    if raw_status == "failed":
        return 1.0, "Failed"

    progress = status.progress
    stage = (progress.stage if progress is not None else raw_status).strip().lower()

    if stage == "queued":
        if status.queue_position > 0:
            return 0.05, f"Queued (position {status.queue_position})..."
        return 0.05, "Queued..."
    if stage == "preparing":
        return 0.12, "Preparing model & inputs..."
    if stage == "conditioning":
        return 0.22, "Encoding prompt conditioning..."
    if stage == "vae_encode":
        return 0.32, "Encoding reference image(s)..."
    if stage == "sampling":
        if progress is not None and progress.completed is not None and progress.total:
            ratio = max(0.0, min(1.0, progress.completed / progress.total))
            fraction = 0.35 + 0.50 * ratio
            return fraction, f"Sampling step {progress.completed}/{progress.total}..."
        return 0.55, "Sampling..."
    if stage == "vae_decode":
        return 0.90, "Decoding latent image with VAE..."
    if stage == "encoding":
        return 0.96, "Encoding PNG output..."
    if stage == "completed":
        return 1.0, "Completed"

    return 0.50, f"Processing ({stage or 'running'})..."


def apply_resolution_preset(preset_label: str) -> tuple[int, int]:
    """Return `(width, height)` for the selected resolution preset label."""
    return RESOLUTION_PRESETS.get(preset_label, (DEFAULT_WIDTH, DEFAULT_HEIGHT))


def use_canvas_as_ref1(current_canvas: Image.Image | None) -> Any:
    """Copy the current canvas image into Reference 1, or leave unchanged if empty."""
    if current_canvas is None:
        gr.Info("Generate or upload an image on the canvas first.")
        return gr.skip()
    return current_canvas.convert("RGB").copy()


def clear_references() -> tuple[None, None]:
    """Clear both reference image inputs."""
    return None, None


def clear_session_view() -> tuple[list[HistoryEntry], list[tuple[str, str]], str]:
    """Clear the visible session history list without deleting files on disk."""
    return [], [], "**Status:** Session gallery view cleared (files on disk preserved)."


class StudioController:
    """Thread-safe UI event handler coordinating `SdServerClient` and `HistoryStore`."""

    def __init__(
        self,
        config: AppConfig,
        client: SdServerClient,
        history_store: HistoryStore,
    ) -> None:
        self.config = config
        self.client = client
        self.history_store = history_store
        self._job_lock = threading.Lock()
        self._active_job_id: str | None = None

    @property
    def active_job_id(self) -> str | None:
        """Return the currently running job ID in a thread-safe manner."""
        with self._job_lock:
            return self._active_job_id

    def _set_active_job_id(self, job_id: str | None) -> None:
        with self._job_lock:
            self._active_job_id = job_id

    def check_server_health(self, *, notify: bool = False) -> str:
        """Query `sd-server` model status and format a concise health banner string."""
        started = time.perf_counter()
        checked_at = datetime.now().strftime("%H:%M:%S")
        try:
            payload = self.client.get_model_status()
        except SdClientError as exc:
            if notify:
                gr.Warning(f"sd-server unreachable at {self.config.server_base_url}")
            return f"**Server:** 🔴 Offline / Unreachable ({exc}) *(checked {checked_at})*"

        elapsed_ms = max(1, round((time.perf_counter() - started) * 1000))
        summary = self._summarize_model_status(payload)
        if notify:
            gr.Info(f"Server is online ({summary}, {elapsed_ms} ms).")
        return (
            f"**Server:** 🟢 Connected ({summary}) · `{self.config.server_base_url}` "
            f"· {elapsed_ms} ms *(checked {checked_at})*"
        )

    def check_server_health_interactive(self) -> str:
        """Handle manual Check Server button clicks with toast feedback."""
        return self.check_server_health(notify=True)

    def run_generate(
        self,
        prompt: str,
        negative_prompt: str,
        width: int | float,
        height: int | float,
        steps: int | float,
        cfg_scale: float,
        sampler: SamplerChoice,
        seed: int | float,
        history: Sequence[HistoryEntry] | None,
        progress: gr.Progress = gr.Progress(),  # noqa: B008
    ) -> tuple[Any, Any, str, Any, Any]:
        """Run text-to-image generation, save to history, and return updated UI state."""
        return self._execute_job(
            prompt=prompt,
            negative_prompt=negative_prompt,
            ref_images=(),
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            seed=seed,
            history=history,
            progress=progress,
        )

    def run_edit(
        self,
        prompt: str,
        negative_prompt: str,
        current_canvas: Image.Image | None,
        ref_image_1: Image.Image | None,
        ref_image_2: Image.Image | None,
        width: int | float,
        height: int | float,
        steps: int | float,
        cfg_scale: float,
        sampler: SamplerChoice,
        seed: int | float,
        history: Sequence[HistoryEntry] | None,
        progress: gr.Progress = gr.Progress(),  # noqa: B008
    ) -> tuple[Any, Any, str, Any, Any]:
        """Run reference-based image editing with automatic fallback to the active canvas."""
        refs = [img for img in (ref_image_1, ref_image_2) if img is not None]
        if not refs:
            if current_canvas is not None:
                refs = [current_canvas]
            else:
                raise gr.Error(
                    "Generate an image or upload at least one reference image before editing.",
                    print_exception=False,
                )

        return self._execute_job(
            prompt=prompt,
            negative_prompt=negative_prompt,
            ref_images=refs,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            seed=seed,
            history=history,
            progress=progress,
        )

    def cancel_active_job(self) -> str:
        """Cancel the currently active `sd-server` job if one is running."""
        job_id = self.active_job_id
        if job_id is None:
            return "**Status:** No active job to cancel."

        try:
            status = self.client.cancel_job(job_id)
        except SdClientError as exc:
            return f"**Status:** Failed to cancel job `{job_id}`: {exc}"

        return f"**Status:** Cancellation requested for job `{job_id}` (status: `{status.status}`)."

    def select_history_item(
        self,
        history: Sequence[HistoryEntry] | None,
        evt: gr.SelectData,
    ) -> tuple[Any, Any, Any, str]:
        """Restore the selected `HistoryEntry` image, prompt, seed, and status onto the canvas."""
        raw_index = evt.index[0] if isinstance(evt.index, (tuple, list)) else evt.index
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            return gr.skip(), gr.skip(), gr.skip(), "**Status:** Invalid history selection."

        entry = get_entry_at(history or (), index)
        if entry is None:
            return (
                gr.skip(),
                gr.skip(),
                gr.skip(),
                "**Status:** Selected history item is unavailable.",
            )

        image_path = Path(entry.image_path)
        if not image_path.is_file():
            raise gr.Error(
                f"History image file not found on disk: {image_path.name}",
                print_exception=False,
            )

        try:
            with Image.open(image_path) as opened:
                restored_image = opened.convert("RGB").copy()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise gr.Error(
                f"Could not open history image {image_path.name}: {exc}",
                print_exception=False,
            ) from exc

        mode_label = f"Edit ({entry.reference_count} ref)" if entry.mode == "edit" else "Generate"
        status_text = (
            f"**Status:** Restored `{image_path.name}` · **Mode:** {mode_label} · "
            f"**Size:** {entry.width}x{entry.height} · **Seed:** `{entry.seed}` · "
            f"**Time:** {entry.elapsed_seconds:.2f}s"
        )
        return restored_image, entry.prompt, entry.seed, status_text

    def _execute_job(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        ref_images: Sequence[Image.Image],
        width: int | float,
        height: int | float,
        steps: int | float,
        cfg_scale: float,
        sampler: SamplerChoice,
        seed: int | float,
        history: Sequence[HistoryEntry] | None,
        progress: gr.Progress | None,
    ) -> tuple[Any, Any, str, Any, Any]:
        request = self._validate_request(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            seed=seed,
        )

        if progress is not None:
            progress(0.0, desc="Submitting job to sd-server...")

        def handle_progress(status: JobStatus) -> None:
            if progress is None:
                return
            fraction, desc = map_progress_fraction(status)
            progress(fraction, desc=desc)

        try:
            result = self.client.generate_or_edit(
                request,
                ref_images=ref_images,
                on_job_created=self._set_active_job_id,
                on_progress=handle_progress,
            )
        except SdJobCancelledError:
            gr.Info("Generation job was cancelled.")
            return gr.skip(), gr.skip(), "**Status:** Job cancelled.", gr.skip(), gr.skip()
        except SdJobFailedError as exc:
            raise gr.Error(f"Generation failed: {exc}", print_exception=False) from exc
        except SdClientError as exc:
            raise gr.Error(
                f"Could not complete request with sd-server: {exc}",
                print_exception=False,
            ) from exc
        finally:
            self._set_active_job_id(None)

        entry = self.history_store.save_entry(
            result.image,
            mode=result.mode,
            prompt=request.prompt,
            seed=result.seed,
            width=result.width,
            height=result.height,
            steps=result.steps,
            cfg_scale=result.cfg_scale,
            elapsed_seconds=result.elapsed_seconds,
            reference_count=len(ref_images),
        )
        updated_history = [
            item for item in (entry, *list(history or ())) if Path(item.image_path).is_file()
        ]
        gallery_items = to_gallery_items(updated_history)
        status_markdown = self._format_result_status(
            result=result,
            sampler=request.sampler,
            entry=entry,
        )
        return result.image, result.seed, status_markdown, updated_history, gallery_items

    def _validate_request(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        width: int | float,
        height: int | float,
        steps: int | float,
        cfg_scale: float,
        sampler: SamplerChoice,
        seed: int | float,
    ) -> GenerationRequest:
        try:
            parsed_seed = -1 if seed is None else int(seed)
            return GenerationRequest(
                prompt=prompt or "",
                negative_prompt=negative_prompt or "",
                width=int(round(width)),
                height=int(round(height)),
                steps=int(round(steps)),
                cfg_scale=float(cfg_scale),
                sampler=sampler,
                seed=parsed_seed,
                vae_tiling=self.config.hardware_preset.vae_tiling,
            )
        except (ValidationError, TypeError, ValueError) as exc:
            raise gr.Error(self._format_validation_error(exc), print_exception=False) from exc

    @staticmethod
    def _format_validation_error(exc: Exception) -> str:
        if isinstance(exc, ValidationError):
            messages = [
                err.get("msg", "Invalid parameter") for err in exc.errors() if isinstance(err, dict)
            ]
            if messages:
                return f"Invalid parameters: {'; '.join(messages)}"
        return f"Invalid parameters: {exc}"

    @staticmethod
    def _summarize_model_status(payload: dict[str, Any]) -> str:
        recipe = payload.get("recipe")
        if isinstance(recipe, str) and recipe:
            return recipe

        models = payload.get("models")
        if isinstance(models, list) and models:
            loaded = [
                str(item.get("name") or item.get("id") or "model")
                for item in models
                if isinstance(item, dict)
            ]
            if loaded:
                return f"{len(loaded)} model(s) loaded: {', '.join(loaded[:3])}"
            return f"{len(models)} model(s) ready"

        status_value = payload.get("status")
        if isinstance(status_value, str) and status_value:
            return status_value

        return "Ready"

    @staticmethod
    def _format_result_status(
        *,
        result: GeneratedImageResult,
        sampler: str,
        entry: HistoryEntry,
    ) -> str:
        mode_label = f"Edit ({entry.reference_count} ref)" if result.mode == "edit" else "Generate"
        saved_name = Path(entry.image_path).name
        lines = [
            (
                f"**Status:** Completed · **Mode:** {mode_label} · "
                f"**Size:** {result.width}x{result.height} · **Steps:** {result.steps} · "
                f"**CFG:** {result.cfg_scale:.1f} · **Sampler:** `{sampler}` · "
                f"**Seed:** `{result.seed}` · **Time:** {result.elapsed_seconds:.2f}s · "
                f"**Saved:** `{saved_name}`"
            )
        ]
        if result.likely_black_output:
            lines.append(
                "\n> **Warning:** Output appears nearly pure black (possible Turing FP16 VAE NaN). "
                "Restart the studio with `--preset safe_4gb` or `--preset cpu_safe`."
            )
        return "\n".join(lines)


def _load_initial_history(history_store: HistoryStore, limit: int = 40) -> list[HistoryEntry]:
    entries = history_store.load_recent(limit=limit)
    return [entry for entry in entries if Path(entry.image_path).is_file()]


def _fill_prompt_fn(example_prompt: str) -> Any:
    def _setter() -> str:
        return example_prompt

    return _setter


def build_studio_ui(
    config: AppConfig,
    client: SdServerClient,
    history_store: HistoryStore,
) -> tuple[gr.Blocks, str]:
    """Build the Gradio 6 Blocks interface for FLUX.2 Klein 4B and return `(demo, CUSTOM_CSS)`."""
    controller = StudioController(config=config, client=client, history_store=history_store)
    initial_history = _load_initial_history(history_store, limit=40)
    initial_gallery = to_gallery_items(initial_history)
    quant_label = QUANT_SIZE_LABELS.get(config.quant, config.quant)

    with gr.Blocks(title="FLUX.2 Klein 4B Studio") as demo:
        history_state = gr.State(value=initial_history)

        with gr.Column(elem_classes=["flux-studio-shell"]):
            with gr.Row(elem_classes=["flux-header-bar"]):
                with gr.Column(scale=4):
                    gr.Markdown(
                        "## FLUX.2 Klein 4B Studio\n"
                        f"**Quantization:** `{config.quant}` ({quant_label}) · "
                        f"**Hardware Preset:** `{config.preset}` · "
                        f"**Backend:** `{config.backend}`"
                    )
                with gr.Column(scale=3):
                    server_health_md = gr.Markdown(
                        value=(
                            f"**Server:** Configured at `{config.server_base_url}` "
                            "(click Check Server to refresh)"
                        )
                    )
                with gr.Column(scale=1, min_width=130):
                    check_server_btn = gr.Button("Check Server", size="sm")

            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    prompt_input = gr.Textbox(
                        label="Prompt",
                        placeholder="Describe an image to generate, or describe how to edit the reference...",
                        lines=4,
                        max_lines=8,
                    )

                    gr.Markdown("**Quick Examples** *(click to populate prompt)*")
                    with gr.Row(elem_classes=["flux-example-row"]):
                        example_buttons: list[tuple[gr.Button, str]] = []
                        for label, example_text in _QUICK_EXAMPLES:
                            btn = gr.Button(label, size="sm")
                            example_buttons.append((btn, example_text))

                    with gr.Row():
                        generate_btn = gr.Button("Generate", variant="primary")
                        edit_btn = gr.Button("Edit", variant="secondary")
                        cancel_btn = gr.Button("Cancel", variant="stop")

                    with gr.Accordion("Reference Images (Single / Multi-Ref Edit)", open=False):
                        with gr.Row(elem_classes=["flux-ref-row"]):
                            with gr.Column(min_width=220, elem_classes=["flux-ref-card"]):
                                gr.Markdown("**Reference 1**", elem_classes=["flux-ref-label"])
                                ref_image_1 = gr.Image(
                                    label="Reference 1",
                                    show_label=False,
                                    type="pil",
                                    sources=["upload", "clipboard"],
                                    height=220,
                                )
                            with gr.Column(min_width=220, elem_classes=["flux-ref-card"]):
                                gr.Markdown(
                                    "**Reference 2 (Optional)**", elem_classes=["flux-ref-label"]
                                )
                                ref_image_2 = gr.Image(
                                    label="Reference 2 (Optional)",
                                    show_label=False,
                                    type="pil",
                                    sources=["upload", "clipboard"],
                                    height=220,
                                )
                        with gr.Row(elem_classes=["flux-ref-actions"]):
                            use_canvas_btn = gr.Button("Use Current Output as Ref 1", size="sm")
                            clear_refs_btn = gr.Button("Clear References", size="sm")

                    with gr.Accordion("Advanced Settings", open=False):
                        resolution_preset = gr.Dropdown(
                            label="Resolution Preset",
                            choices=list(RESOLUTION_PRESETS.keys()),
                            value=_DEFAULT_RESOLUTION_LABEL,
                        )
                        with gr.Row():
                            width_slider = gr.Slider(
                                label="Width",
                                minimum=MIN_DIMENSION,
                                maximum=MAX_DIMENSION,
                                step=DIMENSION_MULTIPLE,
                                value=DEFAULT_WIDTH,
                            )
                            height_slider = gr.Slider(
                                label="Height",
                                minimum=MIN_DIMENSION,
                                maximum=MAX_DIMENSION,
                                step=DIMENSION_MULTIPLE,
                                value=DEFAULT_HEIGHT,
                            )
                        with gr.Row():
                            steps_slider = gr.Slider(
                                label="Steps",
                                minimum=1,
                                maximum=20,
                                step=1,
                                value=DEFAULT_STEPS,
                            )
                            cfg_slider = gr.Slider(
                                label="CFG Scale",
                                minimum=0.5,
                                maximum=7.0,
                                step=0.1,
                                value=DEFAULT_CFG_SCALE,
                            )
                        with gr.Row():
                            sampler_dropdown = gr.Dropdown(
                                label="Sampler",
                                choices=_SAMPLER_CHOICES,
                                value="euler",
                            )
                            seed_input = gr.Number(
                                label="Seed (-1 = Random)",
                                value=-1,
                                precision=0,
                                minimum=-1,
                                maximum=MAX_SEED,
                            )
                        negative_prompt_input = gr.Textbox(
                            label="Negative Prompt",
                            placeholder="Optional negative prompt...",
                            lines=2,
                            value="",
                        )

                with gr.Column(scale=7):
                    canvas = gr.Image(
                        label="Active Canvas",
                        type="pil",
                        interactive=True,
                        height=480,
                    )
                    run_status = gr.Markdown(
                        value="**Status:** Ready.",
                        elem_classes=["flux-status-panel"],
                    )

            with gr.Row():
                gr.Markdown("### Session History *(click any thumbnail to restore)*")
                clear_history_btn = gr.Button("Clear Session View", size="sm", scale=0)

            gallery = gr.Gallery(
                label="Recent Outputs",
                value=initial_gallery,
                columns=5,
                height=260,
                allow_preview=False,
                object_fit="contain",
            )

        for btn, example_text in example_buttons:
            btn.click(
                _fill_prompt_fn(example_text),
                inputs=None,
                outputs=[prompt_input],
                queue=False,
            )

        generate_btn.click(
            controller.run_generate,
            inputs=[
                prompt_input,
                negative_prompt_input,
                width_slider,
                height_slider,
                steps_slider,
                cfg_slider,
                sampler_dropdown,
                seed_input,
                history_state,
            ],
            outputs=[canvas, seed_input, run_status, history_state, gallery],
        )

        edit_btn.click(
            controller.run_edit,
            inputs=[
                prompt_input,
                negative_prompt_input,
                canvas,
                ref_image_1,
                ref_image_2,
                width_slider,
                height_slider,
                steps_slider,
                cfg_slider,
                sampler_dropdown,
                seed_input,
                history_state,
            ],
            outputs=[canvas, seed_input, run_status, history_state, gallery],
        )

        # Bypass the concurrency_limit=1 generation queue so Cancel interrupts immediately.
        cancel_btn.click(
            controller.cancel_active_job,
            inputs=None,
            outputs=[run_status],
            concurrency_limit=None,
            queue=False,
        )

        check_server_btn.click(
            controller.check_server_health_interactive,
            inputs=None,
            outputs=[server_health_md],
            queue=False,
        )

        demo.load(
            controller.check_server_health,
            inputs=None,
            outputs=[server_health_md],
            queue=False,
        )

        resolution_preset.change(
            apply_resolution_preset,
            inputs=[resolution_preset],
            outputs=[width_slider, height_slider],
            queue=False,
        )

        use_canvas_btn.click(
            use_canvas_as_ref1,
            inputs=[canvas],
            outputs=[ref_image_1],
            queue=False,
        )

        clear_refs_btn.click(
            clear_references,
            inputs=None,
            outputs=[ref_image_1, ref_image_2],
            queue=False,
        )

        gallery.select(
            controller.select_history_item,
            inputs=[history_state],
            outputs=[canvas, prompt_input, seed_input, run_status],
            queue=False,
        )

        clear_history_btn.click(
            clear_session_view,
            inputs=None,
            outputs=[history_state, gallery, run_status],
            queue=False,
        )

        demo.queue(default_concurrency_limit=1)

    return demo, CUSTOM_CSS
