"""Unit tests for `flux_klein.history`."""

from __future__ import annotations

import os
import re
from pathlib import Path

from PIL import Image

from flux_klein.history import (
    HistoryEntry,
    HistoryStore,
    format_caption,
    get_entry_at,
    to_gallery_items,
)


def _sample_image(color: tuple[int, int, int] = (20, 120, 220)) -> Image.Image:
    return Image.new("RGB", (64, 64), color=color)


def test_history_store_save_entry_uses_safe_utc_uuid_filename(tmp_path: Path) -> None:
    """`save_entry` creates PNG + JSON sidecar with safe timestamp+UUID filenames."""
    store = HistoryStore(tmp_path / "outputs")
    evil_prompt = "../../evil\\..\\payload.png; rm -rf /"
    entry = store.save_entry(
        _sample_image(),
        mode="generate",
        prompt=evil_prompt,
        seed=12345,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=3.45,
        reference_count=0,
    )

    assert re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{8}", entry.id)
    assert "evil" not in entry.id
    assert ".." not in entry.image_path

    img_path = Path(entry.image_path)
    meta_path = store.outputs_dir / f"{entry.id}.json"
    assert img_path.parent == store.outputs_dir
    assert img_path.is_file()
    assert meta_path.is_file()

    loaded_entry = HistoryEntry.model_validate_json(meta_path.read_text(encoding="utf-8"))
    assert loaded_entry == entry
    assert loaded_entry.prompt == evil_prompt


def test_history_store_load_recent_ordering_limits_and_guards(tmp_path: Path) -> None:
    """`load_recent` sorts newest-first, enforces `limit`, and guards against bad/unsafe entries."""
    outputs_dir = tmp_path / "outputs"
    store = HistoryStore(outputs_dir)

    first = store.save_entry(
        _sample_image((10, 20, 30)),
        mode="generate",
        prompt="first image",
        seed=1,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=1.1,
    )
    second = store.save_entry(
        _sample_image((40, 50, 60)),
        mode="edit",
        prompt="second image",
        seed=2,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=2.2,
        reference_count=1,
    )
    third = store.save_entry(
        _sample_image((70, 80, 90)),
        mode="generate",
        prompt="third image",
        seed=3,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=3.3,
    )

    # Set deterministic mtime_ns values so newest-first order is independent of clock resolution.
    for idx, entry in enumerate((first, second, third), start=1):
        meta_path = outputs_dir / f"{entry.id}.json"
        ts = 1_700_000_000 + idx * 10
        os.utime(meta_path, (ts, ts))

    # Corrupt JSON file should be skipped.
    corrupt_json = outputs_dir / "20260101T000000Z_corrupt.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")

    # Entry pointing to a missing PNG should be skipped.
    missing_png_entry = HistoryEntry(
        id="20260101T000001Z_missing",
        created_at="2026-01-01T00:00:01+00:00",
        mode="generate",
        prompt="missing png",
        seed=11,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=1.0,
        image_path=str(outputs_dir / "does_not_exist.png"),
    )
    (outputs_dir / f"{missing_png_entry.id}.json").write_text(
        missing_png_entry.model_dump_json(),
        encoding="utf-8",
    )

    # Entry pointing to an existing PNG *outside* outputs_dir must be rejected (path traversal).
    outside_png = tmp_path / "secret_outside.png"
    _sample_image((255, 0, 0)).save(outside_png, format="PNG")
    traversal_entry = HistoryEntry(
        id="20260101T000002Z_escape",
        created_at="2026-01-01T00:00:02+00:00",
        mode="generate",
        prompt="traversal attempt",
        seed=99,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=1.0,
        image_path=str(outputs_dir / ".." / "secret_outside.png"),
    )
    (outputs_dir / f"{traversal_entry.id}.json").write_text(
        traversal_entry.model_dump_json(),
        encoding="utf-8",
    )

    recent_all = store.load_recent(limit=10)
    assert [item.id for item in recent_all] == [third.id, second.id, first.id]

    recent_limited = store.load_recent(limit=2)
    assert [item.id for item in recent_limited] == [third.id, second.id]

    assert store.load_recent(limit=0) == []


def test_format_caption_gallery_items_and_get_entry_at(tmp_path: Path) -> None:
    """`format_caption`, `to_gallery_items`, and `get_entry_at` handle valid and edge inputs."""
    img_ok = tmp_path / "ok.png"
    _sample_image().save(img_ok, format="PNG")

    long_prompt = "word " * 20
    gen_entry = HistoryEntry(
        id="id_gen",
        created_at="2026-01-01T00:00:00+00:00",
        mode="generate",
        prompt=f"  hello\n   {long_prompt}  ",
        seed=7,
        width=512,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=4.25,
        image_path=str(img_ok),
        reference_count=0,
    )
    edit_entry = HistoryEntry(
        id="id_edit",
        created_at="2026-01-01T00:00:01+00:00",
        mode="edit",
        prompt="make it blue",
        seed=8,
        width=768,
        height=512,
        steps=4,
        cfg_scale=1.0,
        elapsed_seconds=5.5,
        image_path=str(tmp_path / "missing.png"),
        reference_count=2,
    )
    edit_no_count = edit_entry.model_copy(update={"reference_count": 0})

    gen_caption = format_caption(gen_entry)
    assert gen_caption.startswith("[GEN] 512x512 · seed 7 · 4.2s — hello ")
    assert gen_caption.endswith("...")

    edit_caption = format_caption(edit_entry)
    assert edit_caption == "[EDIT x2] 768x512 · seed 8 · 5.5s — make it blue"
    assert format_caption(edit_no_count).startswith("[EDIT] ")

    gallery = to_gallery_items([gen_entry, edit_entry])
    assert gallery == [(str(img_ok), gen_caption)]

    entries = [gen_entry, edit_entry]
    assert get_entry_at(entries, 0) == gen_entry
    assert get_entry_at(entries, 1) == edit_entry
    assert get_entry_at(entries, -1) is None
    assert get_entry_at(entries, 2) is None
