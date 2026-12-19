"""HTTP client and response schemas for the `sd-server` `/sdcpp/v1` API."""

from __future__ import annotations

import base64
import binascii
import io
import time
from collections.abc import Callable, Sequence
from typing import Any, Self

import httpx
from PIL import Image, ImageStat, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from flux_klein.config import (
    MAX_REFERENCE_IMAGES,
    GenerationMode,
    GenerationRequest,
    resolve_seed,
)


class SdClientError(RuntimeError):
    """Base error raised for `sd-server` API communication or decoding failures."""


class SdJobFailedError(SdClientError):
    """Raised when `sd-server` reports that a generation job failed."""


class SdJobCancelledError(SdClientError):
    """Raised when a generation job is cancelled before completion."""


class JobProgress(BaseModel):
    """Progress metadata reported by `/sdcpp/v1/jobs/{id}`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    stage: str = "queued"
    detail: str = ""
    pass_num: int = Field(default=0, alias="pass")
    completed: int | None = None
    total: int | None = None
    unit: str | None = None
    stage_elapsed_ms: int = 0
    elapsed_ms: int = 0


class JobError(BaseModel):
    """Structured error payload attached to a failed `sd-server` job."""

    model_config = ConfigDict(extra="ignore")

    code: str = "unknown"
    message: str = ""


class JobImageItem(BaseModel):
    """Single generated image entry inside a completed job result."""

    model_config = ConfigDict(extra="ignore")

    index: int = 0
    b64_json: str


class JobResultPayload(BaseModel):
    """Completed job output payload returned by `sd-server`."""

    model_config = ConfigDict(extra="ignore")

    output_format: str = "png"
    images: list[JobImageItem] = Field(default_factory=list)


class JobStatus(BaseModel):
    """Job polling response from `/sdcpp/v1/jobs/{id}` or `/cancel`."""

    model_config = ConfigDict(extra="ignore")

    id: str
    kind: str = "img_gen"
    status: str
    queue_position: int = 0
    progress: JobProgress | None = None
    result: JobResultPayload | None = None
    error: JobError | None = None
    started: int | None = None
    completed: int | None = None


class GeneratedImageResult(BaseModel):
    """Decoded image and metadata produced by `generate_or_edit`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    job_id: str
    image: Image.Image
    seed: int
    width: int
    height: int
    steps: int
    cfg_scale: float
    elapsed_seconds: float
    mode: GenerationMode
    likely_black_output: bool = False


def pil_to_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as an RGB PNG `data:image/png;base64,...` URI."""
    rgb_image = image.convert("RGB")
    buffer = io.BytesIO()
    rgb_image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def decode_b64_image(b64_str: str) -> Image.Image:
    """Decode base64 image data (with optional data URI prefix) into an RGB PIL image."""
    payload = b64_str.strip()
    if payload.startswith("data:") and "," in payload:
        header, payload = payload.split(",", 1)
        if ";base64" not in header:
            raise SdClientError("Unsupported data URI encoding: expected base64.")

    if not payload:
        raise SdClientError("Image payload is empty.")

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SdClientError(f"Invalid base64 image payload: {exc}") from exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            return opened.convert("RGB").copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise SdClientError(f"Decoded bytes are not a valid image: {exc}") from exc


def is_near_black_image(image: Image.Image, threshold: float = 2.0) -> bool:
    """Detect nearly pure-black images caused by FP16 NaN decode artifacts."""
    stat = ImageStat.Stat(image.convert("RGB"))
    max_mean = max(stat.mean)
    max_pixel = max(extrema_hi for _, extrema_hi in stat.extrema)
    return max_mean < threshold and max_pixel <= 5


def build_img_gen_payload(
    request: GenerationRequest,
    *,
    resolved_seed: int,
    ref_images: Sequence[Image.Image] = (),
) -> dict[str, Any]:
    """Build the verified `/sdcpp/v1/img_gen` JSON request payload."""
    if len(ref_images) > MAX_REFERENCE_IMAGES:
        raise ValueError(
            f"At most {MAX_REFERENCE_IMAGES} reference images are allowed, got {len(ref_images)}."
        )

    return {
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "width": request.width,
        "height": request.height,
        "seed": resolved_seed,
        "batch_count": 1,
        "embed_image_metadata": True,
        "init_image": None,
        "ref_images": [pil_to_data_uri(img) for img in ref_images],
        "sample_params": {
            "sample_method": request.sampler,
            "sample_steps": request.steps,
            "guidance": {
                "txt_cfg": request.cfg_scale,
            },
        },
        "vae_tiling_params": {
            "enabled": request.vae_tiling,
        },
        "preview": "none",
        "output_format": "png",
        "output_compression": 100,
    }


class SdServerClient:
    """Synchronous HTTP client for `leejet/stable-diffusion.cpp` `sd-server`."""

    def __init__(
        self,
        base_url: str,
        *,
        poll_interval_seconds: float = 0.35,
        request_timeout_seconds: float = 600.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_interval_seconds = poll_interval_seconds
        self.request_timeout_seconds = request_timeout_seconds
        if http_client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=30.0,
                trust_env=False,
            )
            self._owns_client = True
        else:
            self._client = http_client
            self._owns_client = False

    def close(self) -> None:
        """Close the underlying `httpx.Client` if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()

    def get_model_status(self) -> dict[str, Any]:
        """Fetch loaded model status from `/sdcpp/v1/models/status`."""
        data = self._request_json("GET", "/sdcpp/v1/models/status")
        if not isinstance(data, dict):
            raise SdClientError("Unexpected response format from /sdcpp/v1/models/status.")
        return data

    def submit_image_job(
        self,
        request: GenerationRequest,
        *,
        ref_images: Sequence[Image.Image] = (),
    ) -> tuple[str, int]:
        """Submit an image generation or edit job and return `(job_id, resolved_seed)`."""
        resolved_seed = resolve_seed(request.seed)
        payload = build_img_gen_payload(
            request,
            resolved_seed=resolved_seed,
            ref_images=ref_images,
        )
        data = self._request_json("POST", "/sdcpp/v1/img_gen", json=payload)
        if not isinstance(data, dict):
            raise SdClientError("Unexpected response format from /sdcpp/v1/img_gen.")
        job_id = data.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise SdClientError("sd-server response missing job 'id'.")
        return job_id, resolved_seed

    def get_job_status(self, job_id: str) -> JobStatus:
        """Fetch the current status for `job_id`."""
        data = self._request_json("GET", f"/sdcpp/v1/jobs/{job_id}")
        return self._parse_job_status(data)

    def cancel_job(self, job_id: str) -> JobStatus:
        """Request cancellation of `job_id` and return the updated job status."""
        data = self._request_json("POST", f"/sdcpp/v1/jobs/{job_id}/cancel")
        return self._parse_job_status(data)

    def wait_for_job(
        self,
        job_id: str,
        *,
        on_progress: Callable[[JobStatus], None] | None = None,
    ) -> JobStatus:
        """Poll `job_id` until completion, failure, cancellation, or timeout."""
        deadline = time.monotonic() + self.request_timeout_seconds

        while True:
            status = self.get_job_status(job_id)
            if on_progress is not None:
                on_progress(status)

            if status.status == "completed":
                return status

            if status.status == "failed":
                if status.error is not None:
                    detail = status.error.message or status.error.code
                    raise SdJobFailedError(f"Job {job_id} failed ({status.error.code}): {detail}")
                raise SdJobFailedError(f"Job {job_id} failed with an unknown error.")

            if status.status == "cancelled":
                raise SdJobCancelledError(f"Job {job_id} was cancelled.")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SdClientError(
                    f"Timed out waiting for job {job_id} after {self.request_timeout_seconds:.1f}s."
                )

            time.sleep(min(self.poll_interval_seconds, remaining))

    def generate_or_edit(
        self,
        request: GenerationRequest,
        *,
        ref_images: Sequence[Image.Image] = (),
        on_job_created: Callable[[str], None] | None = None,
        on_progress: Callable[[JobStatus], None] | None = None,
    ) -> GeneratedImageResult:
        """Submit a generation or edit job, wait for completion, and decode the output image."""
        started_monotonic = time.monotonic()
        job_id, resolved_seed = self.submit_image_job(request, ref_images=ref_images)
        if on_job_created is not None:
            on_job_created(job_id)

        final_status = self.wait_for_job(job_id, on_progress=on_progress)
        if final_status.result is None or not final_status.result.images:
            raise SdClientError(f"Job {job_id} completed without any output images.")

        image = decode_b64_image(final_status.result.images[0].b64_json)

        if (
            final_status.started is not None
            and final_status.completed is not None
            and final_status.completed >= final_status.started
        ):
            elapsed_seconds = (final_status.completed - final_status.started) / 1000.0
        else:
            elapsed_seconds = max(0.0, time.monotonic() - started_monotonic)

        mode: GenerationMode = "edit" if ref_images else "generate"
        return GeneratedImageResult(
            job_id=job_id,
            image=image,
            seed=resolved_seed,
            width=request.width,
            height=request.height,
            steps=request.steps,
            cfg_scale=request.cfg_scale,
            elapsed_seconds=elapsed_seconds,
            mode=mode,
            likely_black_output=is_near_black_image(image),
        )

    def _build_url(self, path: str) -> str:
        if str(self._client.base_url):
            return path
        return f"{self.base_url}{path}"

    def _request_json(self, method: str, path: str, **kwargs: Any) -> Any:
        url = self._build_url(path)
        try:
            response = self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise SdClientError(f"Request {method} {path} failed: {exc}") from exc

        if response.is_error:
            message = self._extract_error_message(response)
            raise SdClientError(
                f"sd-server returned HTTP {response.status_code} for {path}: {message}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise SdClientError(
                f"sd-server returned invalid JSON for {method} {path}: {exc}"
            ) from exc

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            text = response.text.strip()
            return text or f"HTTP {response.status_code}"

        if isinstance(payload, dict):
            error_obj = payload.get("error")
            if isinstance(error_obj, dict):
                message = error_obj.get("message") or error_obj.get("code")
                if message:
                    return str(message)
            elif isinstance(error_obj, str) and error_obj:
                return error_obj

            for key in ("message", "detail"):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    return value

        return response.text.strip() or f"HTTP {response.status_code}"

    @staticmethod
    def _parse_job_status(data: Any) -> JobStatus:
        try:
            return JobStatus.model_validate(data)
        except ValidationError as exc:
            raise SdClientError(f"Invalid job status payload from sd-server: {exc}") from exc
