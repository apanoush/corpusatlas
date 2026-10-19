"""Embeddable image previews for the topic map.

A map point can stand for an image, and the hover card shows a thumbnail of it. The
thumbnail is small enough to embed in the HTML as a base64 ``data:`` URI, so the map
stays a single self-contained file that opens offline, exactly like the embedded
plotly.js bundle.

Pillow is already a dependency for the image pipeline (captioning and embedding), so no
new dependency is introduced. Decoding an image here is best-effort: a missing or
unreadable file yields ``None`` and a logged warning rather than aborting the whole map,
because one bad file should not cost the visualization.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

#: File suffixes, without the dot, treated as images. Matches the default image globs in
#: ``config.toml`` for the ``art_references`` profile.
IMAGE_SUFFIXES = frozenset({"png", "jpg", "jpeg", "webp", "tiff", "tif", "bmp", "gif"})

#: Longest edge of a thumbnail, in pixels. 160 keeps a thumbnail legible for a glance
#: while staying around 3 KB as a WebP data URI.
DEFAULT_MAX_EDGE = 160

#: WebP is used over JPEG because it is smaller at the same quality and preserves
#: transparency. All current browsers render it.
_QUALITY = 70


def is_image(file_type: str) -> bool:
    """Return True when ``file_type`` (a suffix, with or without a dot) is an image."""
    return file_type.lower().lstrip(".") in IMAGE_SUFFIXES


def thumbnail_data_uri(
    path: str,
    max_edge: int = DEFAULT_MAX_EDGE,
    quality: int = _QUALITY,
) -> str | None:
    """Downscale the image at ``path`` and return a WebP ``data:`` URI, or ``None``.

    The image is converted to RGB (WebP in this encoding path has no alpha channel) and
    scaled so neither edge exceeds ``max_edge``; an image already smaller is left as is.
    Any read or decode failure is logged and yields ``None``, so the caller can fall
    back to a card without a thumbnail.
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow ships with the image extra
        logger.warning("Pillow is unavailable; skipping thumbnails")
        return None

    try:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            image.thumbnail((max_edge, max_edge))
            buffer = io.BytesIO()
            image.save(buffer, format="WEBP", quality=quality)
    except (OSError, ValueError) as exc:
        logger.warning("Could not build a thumbnail for %s: %s", path, exc)
        return None

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{encoded}"


def thumbnails_for_paths(
    file_paths: list[str],
    file_types: list[str] | None,
    max_edge: int = DEFAULT_MAX_EDGE,
    quality: int = _QUALITY,
) -> list[str | None]:
    """Return one thumbnail data URI per path, or ``None`` for non-images and failures.

    ``file_types`` is aligned with ``file_paths`` and holds each item's suffix as stored
    in the database. When it is ``None`` the suffix is read from the path itself, which
    keeps the function usable without a database.
    """
    result: list[str | None] = []
    for index, path in enumerate(file_paths):
        suffix = file_types[index] if file_types and index < len(file_types) else ""
        if not suffix:
            suffix = Path(path).suffix
        if not is_image(suffix):
            result.append(None)
            continue
        result.append(thumbnail_data_uri(path, max_edge=max_edge, quality=quality))
    return result
