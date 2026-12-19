"""Unit tests for `flux_klein.client` using `respx` and `httpx.Client`."""

from __future__ import annotations

import base64
import json

import httpx
import pytest
import respx
from PIL import Image

from flux_klein.client import (
    JobStatus,
    SdClientError,
    SdJobCancelledError,
    SdJobFailedError,
    SdServerClient,
    build_img_gen_payload,
    decode_b64_image,
    is_near_black_image,
    pil_to_data_uri,
)
from flux_klein.config import MAX_REFERENCE_IMAGES, GenerationRequest

BASE_URL = "http://127.0.0.1:1234"


def _make_image(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> Image.Image:
    return Image.new("RGB", size, color=color)


def _image_to_raw_b64(image: Image.Image) -> str:
    data_uri = pil_to_data_uri(image)
    return data_uri.split(",", 1)[1]


def test_pil_to_data_uri_and_decode_b64_roundtrip() -> None:
    """`pil_to_data_uri` and `decode_b64_image` roundtrip both data URIs and raw base64."""
    original = _make_image((12, 180, 95), size=(24, 16))
    data_uri = pil_to_data_uri(original)
    assert data_uri.startswith("data:image/png;base64,")

    decoded_from_uri = decode_b64_image(data_uri)
    assert decoded_from_uri.size == (24, 16)
    assert decoded_from_uri.getpixel((5, 5)) == (12, 180, 95)

    raw_b64 = data_uri.split(",", 1)[1]
    decoded_from_raw = decode_b64_image(raw_b64)
    assert decoded_from_raw.size == (24, 16)
    assert decoded_from_raw.getpixel((5, 5)) == (12, 180, 95)


@pytest.mark.parametrize(
    "bad_payload",
    [
        "",
        "   ",
        "data:text/plain,hello",
        "not-valid-base64!!!",
        base64.b64encode(b"not a valid png image").decode("ascii"),
    ],
)
def test_decode_b64_image_invalid_inputs_raise_sd_client_error(bad_payload: str) -> None:
    """Invalid base64, invalid image bytes, empty payloads, or non-base64 URIs raise `SdClientError`."""
    with pytest.raises(SdClientError):
        decode_b64_image(bad_payload)


def test_is_near_black_image() -> None:
    """`is_near_black_image` flags pure black outputs while allowing dark valid images."""
    assert is_near_black_image(_make_image((0, 0, 0))) is True
    assert is_near_black_image(_make_image((20, 20, 20))) is False
    assert is_near_black_image(_make_image((180, 90, 30))) is False


def test_build_img_gen_payload_modes_and_ref_limit() -> None:
    """`build_img_gen_payload` builds exact `/sdcpp/v1/img_gen` payloads and limits refs."""
    req = GenerationRequest(
        prompt="a warm studio lamp",
        negative_prompt="blurry",
        width=512,
        height=768,
        steps=4,
        cfg_scale=1.5,
        sampler="euler_a",
        seed=99,
        vae_tiling=True,
    )

    payload_gen = build_img_gen_payload(req, resolved_seed=99)
    assert payload_gen == {
        "prompt": "a warm studio lamp",
        "negative_prompt": "blurry",
        "width": 512,
        "height": 768,
        "seed": 99,
        "batch_count": 1,
        "embed_image_metadata": True,
        "init_image": None,
        "ref_images": [],
        "sample_params": {
            "sample_method": "euler_a",
            "sample_steps": 4,
            "guidance": {"txt_cfg": 1.5},
        },
        "vae_tiling_params": {"enabled": True},
        "preview": "none",
        "output_format": "png",
        "output_compression": 100,
    }

    ref1 = _make_image((255, 0, 0), (16, 16))
    ref2 = _make_image((0, 255, 0), (16, 16))

    payload_edit_1 = build_img_gen_payload(req, resolved_seed=99, ref_images=[ref1])
    assert len(payload_edit_1["ref_images"]) == 1
    assert payload_edit_1["ref_images"][0] == pil_to_data_uri(ref1)

    payload_edit_2 = build_img_gen_payload(req, resolved_seed=99, ref_images=[ref1, ref2])
    assert payload_edit_2["ref_images"] == [pil_to_data_uri(ref1), pil_to_data_uri(ref2)]

    too_many_refs = [_make_image((i * 50, 0, 0), (8, 8)) for i in range(MAX_REFERENCE_IMAGES + 1)]
    with pytest.raises(ValueError, match="At most"):
        build_img_gen_payload(req, resolved_seed=99, ref_images=too_many_refs)


def test_client_get_model_status_happy_path_and_error_extraction() -> None:
    """`get_model_status` parses JSON on 200 and extracts JSON error messages on failure."""
    with respx.mock(base_url=BASE_URL) as router:
        router.get("/sdcpp/v1/models/status").mock(
            return_value=httpx.Response(
                200,
                json={"status": "ready", "models": [{"name": "flux-2-klein-4b"}]},
            )
        )
        with (
            httpx.Client(base_url=BASE_URL) as http_client,
            SdServerClient(BASE_URL, http_client=http_client) as client,
        ):
            status = client.get_model_status()
            assert status["status"] == "ready"
            assert status["models"][0]["name"] == "flux-2-klein-4b"

    with respx.mock(base_url=BASE_URL) as router:
        router.get("/sdcpp/v1/models/status").mock(
            return_value=httpx.Response(
                503,
                json={"error": {"code": "not_ready", "message": "model still loading"}},
            )
        )
        with (
            httpx.Client(base_url=BASE_URL) as http_client,
            SdServerClient(BASE_URL, http_client=http_client) as client,
            pytest.raises(SdClientError, match="model still loading"),
        ):
            client.get_model_status()


def test_client_generate_or_edit_full_flow_callbacks_and_black_detection() -> None:
    """`generate_or_edit` submits, polls, fires callbacks, computes elapsed, and checks black output."""
    valid_b64 = _image_to_raw_b64(_make_image((100, 150, 200), (64, 64)))
    black_b64 = _image_to_raw_b64(_make_image((0, 0, 0), (64, 64)))

    with respx.mock(base_url=BASE_URL) as router:
        submit_route = router.post("/sdcpp/v1/img_gen").mock(
            return_value=httpx.Response(202, json={"id": "job-123"})
        )
        router.get("/sdcpp/v1/jobs/job-123").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "id": "job-123",
                        "status": "queued",
                        "queue_position": 1,
                        "progress": {"stage": "queued"},
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "id": "job-123",
                        "status": "generating",
                        "progress": {"stage": "sampling", "completed": 2, "total": 4},
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "id": "job-123",
                        "status": "completed",
                        "started": 10_000,
                        "completed": 14_250,
                        "progress": {"stage": "completed"},
                        "result": {
                            "output_format": "png",
                            "images": [{"index": 0, "b64_json": valid_b64}],
                        },
                    },
                ),
            ]
        )

        created_ids: list[str] = []
        seen_statuses: list[JobStatus] = []
        req = GenerationRequest(prompt="red coffee mug", seed=777)

        with (
            httpx.Client(base_url=BASE_URL) as http_client,
            SdServerClient(
                BASE_URL,
                poll_interval_seconds=0.001,
                http_client=http_client,
            ) as client,
        ):
            result = client.generate_or_edit(
                req,
                on_job_created=created_ids.append,
                on_progress=seen_statuses.append,
            )

        assert submit_route.called
        sent_body = json.loads(submit_route.calls[0].request.content.decode("utf-8"))
        assert sent_body["ref_images"] == []
        assert sent_body["seed"] == 777

        assert created_ids == ["job-123"]
        assert [s.status for s in seen_statuses] == ["queued", "generating", "completed"]
        assert result.job_id == "job-123"
        assert result.seed == 777
        assert result.elapsed_seconds == pytest.approx(4.25)
        assert result.mode == "generate"
        assert result.likely_black_output is False
        assert result.image.getpixel((0, 0)) == (100, 150, 200)

    # Now verify edit mode + likely_black_output=True detection.
    with respx.mock(base_url=BASE_URL) as router:
        router.post("/sdcpp/v1/img_gen").mock(
            return_value=httpx.Response(202, json={"id": "job-edit-black"})
        )
        router.get("/sdcpp/v1/jobs/job-edit-black").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "job-edit-black",
                    "status": "completed",
                    "started": 1_000,
                    "completed": 2_500,
                    "result": {
                        "output_format": "png",
                        "images": [{"index": 0, "b64_json": black_b64}],
                    },
                },
            )
        )
        ref = _make_image((255, 255, 255), (16, 16))
        req = GenerationRequest(prompt="turn blue", seed=55)
        with (
            httpx.Client(base_url=BASE_URL) as http_client,
            SdServerClient(
                BASE_URL,
                poll_interval_seconds=0.001,
                http_client=http_client,
            ) as client,
        ):
            edit_result = client.generate_or_edit(req, ref_images=[ref])

        assert edit_result.mode == "edit"
        assert edit_result.elapsed_seconds == pytest.approx(1.5)
        assert edit_result.likely_black_output is True


def test_client_wait_for_job_failed_and_cancelled_and_cancel_job() -> None:
    """`wait_for_job` raises specific errors on failed/cancelled; `cancel_job` calls `/cancel`."""
    with respx.mock(base_url=BASE_URL) as router:
        router.get("/sdcpp/v1/jobs/job-fail").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "job-fail",
                    "status": "failed",
                    "error": {"code": "oom", "message": "CUDA out of memory"},
                },
            )
        )
        router.get("/sdcpp/v1/jobs/job-cancel").mock(
            return_value=httpx.Response(
                200,
                json={"id": "job-cancel", "status": "cancelled"},
            )
        )
        cancel_route = router.post("/sdcpp/v1/jobs/job-live/cancel").mock(
            return_value=httpx.Response(
                200,
                json={"id": "job-live", "status": "cancelled"},
            )
        )

        with (
            httpx.Client(base_url=BASE_URL) as http_client,
            SdServerClient(
                BASE_URL,
                poll_interval_seconds=0.001,
                http_client=http_client,
            ) as client,
        ):
            with pytest.raises(SdJobFailedError, match="CUDA out of memory"):
                client.wait_for_job("job-fail")

            with pytest.raises(SdJobCancelledError, match="cancelled"):
                client.wait_for_job("job-cancel")

            cancelled = client.cancel_job("job-live")
            assert cancel_route.called
            assert cancelled.id == "job-live"
            assert cancelled.status == "cancelled"
