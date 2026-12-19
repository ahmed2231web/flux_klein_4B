"""Local PNG + JSON sidecar persistence and gallery formatting for generated images."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image
from pydantic import BaseModel, ValidationError

from flux_klein.config import GenerationMode

logger = logging.getLogger(__name__)

_PROMPT_PREVIEW_MAX_CHARS = 60


class HistoryEntry(BaseModel):
    """Metadata record persisted alongside each generated PNG in `outputs/`."""

    id: str
    created_at: str
    mode: GenerationMode
    prompt: str
    seed: int
    width: int
    height: int
    steps: int
    cfg_scale: float
    elapsed_seconds: float
    image_path: str
    reference_count: int = 0


class HistoryStore:
    """Stores and loads generated images and their JSON metadata sidecars."""

    def __init__(self, outputs_dir: Path) -> None:
        self.outputs_dir = Path(outputs_dir).resolve()

    def save_entry(
        self,
        image: Image.Image,
        *,
        mode: GenerationMode,
        prompt: str,
        seed: int,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        elapsed_seconds: float,
        reference_count: int = 0,
    ) -> HistoryEntry:
        """Persist `image` as PNG and a companion JSON sidecar inside `outputs_dir`."""
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now(UTC)
        entry_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
        image_path = self.outputs_dir / f"{entry_id}.png"
        meta_path = self.outputs_dir / f"{entry_id}.json"

        tmp_image_path = self.outputs_dir / f".{entry_id}.png.tmp"
        tmp_meta_path = self.outputs_dir / f".{entry_id}.json.tmp"

        try:
            image.save(tmp_image_path, format="PNG")
            os.replace(tmp_image_path, image_path)
        except Exception:
            tmp_image_path.unlink(missing_ok=True)
            raise

        entry = HistoryEntry(
            id=entry_id,
            created_at=now.isoformat(),
            mode=mode,
            prompt=prompt,
            seed=seed,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            elapsed_seconds=elapsed_seconds,
            image_path=str(image_path),
            reference_count=reference_count,
        )

        try:
            tmp_meta_path.write_text(entry.model_dump_json(indent=2), encoding="utf-8")
            os.replace(tmp_meta_path, meta_path)
        except Exception:
            tmp_meta_path.unlink(missing_ok=True)
            raise

        return entry

    def load_recent(self, limit: int = 40) -> list[HistoryEntry]:
        """Load up to `limit` valid recent history entries sorted newest-first."""
        if limit <= 0 or not self.outputs_dir.is_dir():
            return []

        candidates: list[tuple[int, str, Path]] = []
        for meta_path in self.outputs_dir.glob("*.json"):
            try:
                mtime_ns = meta_path.stat().st_mtime_ns
            except OSError:
                continue
            candidates.append((mtime_ns, meta_path.name, meta_path))

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

        entries: list[HistoryEntry] = []
        for _, _, meta_path in candidates:
            if len(entries) >= limit:
                break

            try:
                raw_json = meta_path.read_text(encoding="utf-8")
                entry = HistoryEntry.model_validate_json(raw_json)
            except (OSError, ValidationError, ValueError) as exc:
                logger.warning("Skipping corrupt history file %s: %s", meta_path.name, exc)
                continue

            if not self._is_valid_image_path(entry.image_path):
                logger.warning(
                    "Skipping history entry %s: missing or invalid image path %s",
                    meta_path.name,
                    entry.image_path,
                )
                continue

            entries.append(entry)

        return entries

    def _is_valid_image_path(self, raw_image_path: str) -> bool:
        try:
            resolved_img = Path(raw_image_path).resolve()
            resolved_img.relative_to(self.outputs_dir)
        except (OSError, ValueError):
            return False
        return resolved_img.is_file()


def format_caption(entry: HistoryEntry) -> str:
    """Format a compact gallery caption for a `HistoryEntry`."""
    if entry.mode == "edit":
        tag = f"[EDIT x{entry.reference_count}]" if entry.reference_count > 0 else "[EDIT]"
    else:
        tag = "[GEN]"

    normalized_prompt = " ".join(entry.prompt.split())
    if len(normalized_prompt) > _PROMPT_PREVIEW_MAX_CHARS:
        prompt_preview = f"{normalized_prompt[: _PROMPT_PREVIEW_MAX_CHARS - 3].rstrip()}..."
    else:
        prompt_preview = normalized_prompt

    return (
        f"{tag} {entry.width}x{entry.height} · seed {entry.seed} · "
        f"{entry.elapsed_seconds:.1f}s — {prompt_preview}"
    )


def to_gallery_items(entries: Sequence[HistoryEntry]) -> list[tuple[str, str]]:
    """Convert history entries into Gradio gallery `(image_path, caption)` tuples."""
    items: list[tuple[str, str]] = []
    for entry in entries:
        if Path(entry.image_path).is_file():
            items.append((entry.image_path, format_caption(entry)))
    return items


def get_entry_at(entries: Sequence[HistoryEntry], index: int) -> HistoryEntry | None:
    """Safely return the entry at `index`, or `None` when out of bounds."""
    if 0 <= index < len(entries):
        return entries[index]
    return None
