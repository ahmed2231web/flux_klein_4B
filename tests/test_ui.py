"""Unit tests for `flux_klein.ui` and Gradio 6 compatibility."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gradio as gr
import pytest
from PIL import Image

from flux_klein.client import GeneratedImageResult, JobProgress, JobStatus
from flux_klein.config import AppConfig, GenerationRequest
from flux_klein.history import HistoryEntry, HistoryStore
from flux_klein.ui import StudioController, build_studio_ui, map_progress_fraction


class _FakeClient:
    """Deterministic stub for `SdServerClient` used in `StudioController` tests."""

    def __init__(self, *, likely_black_output: bool = False) -> None:
        self.likely_black_output = likely_black_output
        self.calls: list[dict[str, Any]] = []
        self.cancelled_job_ids: list[str] = []
        self.observed_active_job_id: str | None = None
        self.controller_ref: StudioController | None = None

    def get_model_status(self) -> dict[str, Any]:
        return {"status": "ready", "models": [{"name": "flux-2-klein-4b"}]}

    def generate_or_edit(
        self,
        request: GenerationRequest,
        *,
        ref_images: Sequence[Image.Image] = (),
        on_job_created: Callable[[str], None] | None = None,
        on_progress: Callable[[JobStatus], None] | None = None,
    ) -> GeneratedImageResult:
        self.calls.append({"request": request, "ref_images": list(ref_images)})
        job_id = "job-ui-1"
        if on_job_created is not None:
            on_job_created(job_id)
        if self.controller_ref is not None:
            self.observed_active_job_id = self.controller_ref.active_job_id
        if on_progress is not None:
            on_progress(
                JobStatus(
                    id=job_id,
                    status="generating",
                    progress=JobProgress(stage="sampling", completed=2, total=4),
                )
            )

        color = (0, 0, 0) if self.likely_black_output else (40, 140, 220)
        image = Image.new("RGB", (request.width, request.height), color=color)
        mode = "edit" if ref_images else "generate"
        return GeneratedImageResult(
            job_id=job_id,
            image=image,
            seed=4242 if request.seed == -1 else request.seed,
            width=request.width,
            height=request.height,
            steps=request.steps,
            cfg_scale=request.cfg_scale,
            elapsed_seconds=1.75,
            mode=mode,
            likely_black_output=self.likely_black_output,
        )

    def cancel_job(self, job_id: str) -> JobStatus:
        self.cancelled_job_ids.append(job_id)
        return JobStatus(id=job_id, status="cancelled")


def test_map_progress_fraction_all_stages() -> None:
    """`map_progress_fraction` maps all lifecycle and sampling stages deterministically."""
    assert map_progress_fraction(JobStatus(id="1", status="queued", queue_position=2)) == (
        0.05,
        "Queued (position 2)...",
    )
    assert map_progress_fraction(
        JobStatus(id="1", status="generating", progress=JobProgress(stage="preparing"))
    ) == (0.12, "Preparing model & inputs...")
    assert map_progress_fraction(
        JobStatus(id="1", status="generating", progress=JobProgress(stage="conditioning"))
    ) == (0.22, "Encoding prompt conditioning...")
    assert map_progress_fraction(
        JobStatus(id="1", status="generating", progress=JobProgress(stage="vae_encode"))
    ) == (0.32, "Encoding reference image(s)...")

    frac, desc = map_progress_fraction(
        JobStatus(
            id="1",
            status="generating",
            progress=JobProgress(stage="sampling", completed=2, total=4),
        )
    )
    assert frac == pytest.approx(0.60)
    assert desc == "Sampling step 2/4..."

    assert map_progress_fraction(
        JobStatus(id="1", status="generating", progress=JobProgress(stage="vae_decode"))
    ) == (0.90, "Decoding latent image with VAE...")
    assert map_progress_fraction(
        JobStatus(id="1", status="generating", progress=JobProgress(stage="encoding"))
    ) == (0.96, "Encoding PNG output...")
    assert map_progress_fraction(JobStatus(id="1", status="completed")) == (1.0, "Completed")
    assert map_progress_fraction(JobStatus(id="1", status="cancelled")) == (1.0, "Cancelled")
    assert map_progress_fraction(JobStatus(id="1", status="failed")) == (1.0, "Failed")


def test_studio_controller_run_generate_persists_history_and_warns_on_black(
    tmp_path: Path,
) -> None:
    """`run_generate` persists history, clears `active_job_id`, and warns on black output."""
    config = AppConfig(project_root=tmp_path)
    history_store = HistoryStore(config.outputs_dir)
    client = _FakeClient(likely_black_output=False)
    controller = StudioController(config, client, history_store)  # type: ignore[arg-type]
    client.controller_ref = controller

    progress_updates: list[tuple[float, str]] = []
    image, seed, status, history, gallery = controller.run_generate(
        prompt="a warm wooden desk",
        negative_prompt="",
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        sampler="euler",
        seed=-1,
        history=[],
        progress=lambda frac, desc="": progress_updates.append((frac, desc)),  # type: ignore[arg-type]
    )

    assert client.calls[0]["ref_images"] == []
    assert client.observed_active_job_id == "job-ui-1"
    assert controller.active_job_id is None
    assert isinstance(image, Image.Image)
    assert seed == 4242
    assert "**Mode:** Generate" in status
    assert "Turing FP16 VAE NaN" not in status
    assert len(history) == 1
    assert isinstance(history[0], HistoryEntry)
    assert Path(history[0].image_path).is_file()
    assert len(gallery) == 1
    assert progress_updates[0] == (0.0, "Submitting job to sd-server...")
    assert progress_updates[-1] == (pytest.approx(0.60), "Sampling step 2/4...")

    # Verify Turing FP16 NaN warning appears when likely_black_output=True.
    black_client = _FakeClient(likely_black_output=True)
    black_controller = StudioController(config, black_client, history_store)  # type: ignore[arg-type]
    _, _, black_status, _, _ = black_controller.run_generate(
        prompt="dark test",
        negative_prompt="",
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        sampler="euler",
        seed=10,
        history=history,
        progress=None,  # type: ignore[arg-type]
    )
    assert "Turing FP16 VAE NaN" in black_status
    assert "--preset safe_4gb" in black_status


def test_studio_controller_run_edit_refs_canvas_fallback_and_error(tmp_path: Path) -> None:
    """`run_edit` uses explicit refs, falls back to canvas, or raises `gr.Error` when empty."""
    config = AppConfig(project_root=tmp_path)
    history_store = HistoryStore(config.outputs_dir)
    client = _FakeClient()
    controller = StudioController(config, client, history_store)  # type: ignore[arg-type]

    ref1 = Image.new("RGB", (32, 32), color=(255, 0, 0))
    ref2 = Image.new("RGB", (32, 32), color=(0, 255, 0))
    canvas_img = Image.new("RGB", (32, 32), color=(0, 0, 255))

    # Explicit [ref1, ref2] are preferred over canvas.
    _, _, status_two, history_1, _ = controller.run_edit(
        prompt="combine subjects",
        negative_prompt="",
        current_canvas=canvas_img,
        ref_image_1=ref1,
        ref_image_2=ref2,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        sampler="euler",
        seed=5,
        history=[],
        progress=None,  # type: ignore[arg-type]
    )
    assert client.calls[-1]["ref_images"] == [ref1, ref2]
    assert "Edit (2 ref)" in status_two

    # Empty refs fall back to [current_canvas].
    _, _, status_canvas, _, _ = controller.run_edit(
        prompt="shift to golden hour",
        negative_prompt="",
        current_canvas=canvas_img,
        ref_image_1=None,
        ref_image_2=None,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        sampler="euler",
        seed=6,
        history=history_1,
        progress=None,  # type: ignore[arg-type]
    )
    assert client.calls[-1]["ref_images"] == [canvas_img]
    assert "Edit (1 ref)" in status_canvas

    # Neither refs nor canvas raises gr.Error.
    with pytest.raises(gr.Error, match="upload at least one reference image"):
        controller.run_edit(
            prompt="edit nothing",
            negative_prompt="",
            current_canvas=None,
            ref_image_1=None,
            ref_image_2=None,
            width=512,
            height=512,
            steps=4,
            cfg_scale=1.0,
            sampler="euler",
            seed=7,
            history=[],
            progress=None,  # type: ignore[arg-type]
        )


def test_studio_controller_cancel_and_select_history_item(tmp_path: Path) -> None:
    """`cancel_active_job` and `select_history_item` handle idle/active jobs and restore state."""
    config = AppConfig(project_root=tmp_path)
    history_store = HistoryStore(config.outputs_dir)
    client = _FakeClient()
    controller = StudioController(config, client, history_store)  # type: ignore[arg-type]

    assert "No active job to cancel" in controller.cancel_active_job()
    assert client.cancelled_job_ids == []

    controller._set_active_job_id("job-active-9")
    cancel_msg = controller.cancel_active_job()
    assert client.cancelled_job_ids == ["job-active-9"]
    assert "job-active-9" in cancel_msg
    assert "cancelled" in cancel_msg

    saved_entry = history_store.save_entry(
        Image.new("RGB", (64, 64), color=(15, 200, 120)),
        mode="generate",
        prompt="saved prompt text",
        seed=98765,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=2.5,
    )

    restored_img, restored_prompt, restored_seed, status = controller.select_history_item(
        [saved_entry],
        SimpleNamespace(index=0),  # type: ignore[arg-type]
    )
    assert isinstance(restored_img, Image.Image)
    assert restored_img.getpixel((0, 0)) == (15, 200, 120)
    assert restored_prompt == "saved prompt text"
    assert restored_seed == 98765
    assert "Restored" in status


def test_build_studio_ui_zero_gradio_deprecation_warnings(tmp_path: Path) -> None:
    """`build_studio_ui` builds `(demo, css)` with zero Gradio `UserWarning` warnings."""
    config = AppConfig(project_root=tmp_path)
    history_store = HistoryStore(config.outputs_dir)
    client = _FakeClient()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        demo, css = build_studio_ui(config, client, history_store)  # type: ignore[arg-type]

    assert isinstance(demo, gr.Blocks)
    assert isinstance(css, str) and ".flux-studio-shell" in css

    gradio_user_warnings = [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "gradio" in (w.filename or "").lower()
    ]
    assert gradio_user_warnings == []
