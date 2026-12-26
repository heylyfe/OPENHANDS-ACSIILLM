"""Portrait-specific helpers: subject mask and background fade.

The AsciiNet release has no face detector and its "focus" option needs a
BiRefNet matte. For portraits we already detect the face, so we can build the
subject mask ourselves: everything outside the head-and-shoulders region is
faded to empty space. This is used to build clean portrait training targets and
as a post-process for converters that keep the whole frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .ascii_art import ink_grid


def subject_mask(
    rows: int,
    cols: int,
    crop_hw: tuple[int, int],
    face_box_in_crop: list[int] | tuple[int, int, int, int] | None,
    *,
    width_scale: float = 0.95,
    top_scale: float = 0.55,
    bottom_scale: float = 1.6,
    feather: float = 2.0,
) -> np.ndarray:
    """Soft ellipse/trapezoid mask over the character grid (1 = keep, 0 = fade)."""
    mask = np.ones((rows, cols), dtype=np.float32)
    if not face_box_in_crop:
        return mask
    height, width = crop_hw
    x, y, w, h = face_box_in_crop
    cx = (x + w / 2) / width * cols
    cy = (y + h / 2) / height * rows
    rx = max(2.0, (w * width_scale) / width * cols)
    ry = max(2.0, (h * (top_scale + bottom_scale) / 2) / height * rows)
    yy, xx = np.mgrid[0:rows, 0:cols]
    # Shift the ellipse down slightly so shoulders are kept below the face.
    offset = (bottom_scale - top_scale) / 2 / height * rows * h
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy - offset) / ry) ** 2)
    mask = np.clip((1.0 - d) * feather + 0.5, 0.0, 1.0)
    return mask


def face_box_in_crop(meta: dict[str, Any]) -> list[int] | None:
    """Convert a source-space face box to crop-space coordinates."""
    face = meta.get("face_box")
    crop = meta.get("crop_box")
    if not face or not crop:
        return None
    return [face[0] - crop[0], face[1] - crop[1], face[2], face[3]]


def fade_background(text: str, mask: np.ndarray, threshold: float = 0.4) -> str:
    """Replace cells outside the subject mask with spaces, preserving line count."""
    lines = text.split("\n")
    rows = len(lines)
    if rows == 0:
        return text
    cols = max(len(line) for line in lines)
    if mask.shape != (rows, cols):
        ink, _ = ink_grid(text)
        mask = np.ones_like(ink) if mask.size == 0 else mask
    out = []
    for r, line in enumerate(lines):
        padded = line.ljust(cols)
        if r < mask.shape[0]:
            row_mask = mask[r, : min(cols, mask.shape[1])]
            chars = [ch if (ch == " " or row_mask[c] >= threshold) else " " for c, ch in enumerate(padded)]
        else:
            chars = list(padded)
        out.append("".join(chars).rstrip())
    return "\n".join(out)
