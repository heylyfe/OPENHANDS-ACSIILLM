"""Grainrad converter.

Grainrad (https://grainrad.com/) is a browser rendering tool, not a trainable
model. This converter has three back-ends:

``internal``
    A faithful reimplementation of the verified Grainrad text-export path:
    one sample per cell from 2x2 point samples, Rec.601 luminance, linear
    mapping onto a charset ramp with ``floor(brightness * len(ramp))``.
    Validated against the exports in ``experiments/grainrad/samples/``
    (92.8% identical cells, mean ramp-index error 0.07 at 214x240).

``external_command``
    Runs the real tool (e.g. the headless-Chrome driver in
    ``experiments/grainrad/reproduce/drive.mjs``) and reads back its .txt.

``external_dir``
    Consumes .txt exports already produced by Grainrad, matched by image stem.

Grainrad does not compensate for terminal cell proportions; set
``compensate_cell_aspect: true`` for dataset output that should not look
vertically stretched in a terminal.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..ascii_art import safe_ascii
from ..sources import SourceItem
from ..utils import config_hash
from .base import ConversionResult, Converter

# Charsets documented in experiments/grainrad/README.md. Only STANDARD, BLOCKS
# and CUSTOM were verified byte-for-byte; the rest are provided for parity.
GRAINRAD_CHARSETS: dict[str, str] = {
    "STANDARD": " .:-=+*#%@",
    "MINIMAL": " .:+*#@",
    "DETAILED": " .'`^\",:;Il!i~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "BLOCKS": " \u2591\u2592\u2593\u2588",
    "BLOCKS_SHADE": " \u00b7\u2591\u2592\u2593\u2588",
    "ALPHABETIC": " .:-=+*#%@ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "NUMERIC": " .:-=+*#%@0123456789",
    "BINARY": " 01",
}
VERIFIED_CHARSETS = {"STANDARD", "BLOCKS", "CUSTOM"}


def rec601(image_rgb: np.ndarray) -> np.ndarray:
    arr = image_rgb.astype(np.float32) / 255.0
    return np.clip(0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2], 0.0, 1.0)


def sample_cells(luma: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """2x2 point samples per cell, averaged (Grainrad's 'fast' match quality)."""
    small = cv2.resize(luma, (cols * 2, rows * 2), interpolation=cv2.INTER_LINEAR)
    return small.reshape(rows, 2, cols, 2).mean(axis=(1, 3))


def grid_shape(
    src_hw: tuple[int, int],
    *,
    rows: int | None = None,
    cols: int | None = None,
    compensate_cell_aspect: bool = False,
    cell_aspect: float = 2.0,
) -> tuple[int, int]:
    height, width = src_hw
    aspect = height / width
    if rows is not None and cols is None:
        cols = max(1, int(round(rows / aspect)))
    elif cols is not None and rows is None:
        rows = int(round(cols * aspect / (cell_aspect if compensate_cell_aspect else 1.0)))
    elif rows is None and cols is None:
        raise ValueError("give rows or cols")
    return max(1, int(rows)), max(1, int(cols))


def render_grainrad(
    image_rgb: np.ndarray,
    *,
    rows: int | None = None,
    cols: int | None = None,
    charset: str = "STANDARD",
    ramp: str | None = None,
    invert: bool = False,
    compensate_cell_aspect: bool = False,
    cell_aspect: float = 2.0,
    pad_lines: bool = True,
) -> tuple[str, int, int]:
    """Return (text, rows, cols)."""
    if ramp is not None:
        charset_text = ramp
        charset_name = "CUSTOM"
    else:
        if charset not in GRAINRAD_CHARSETS:
            raise ValueError(f"unknown Grainrad charset {charset!r}; known: {sorted(GRAINRAD_CHARSETS)}")
        charset_text = GRAINRAD_CHARSETS[charset]
        charset_name = charset
    rows, cols = grid_shape(
        image_rgb.shape[:2],
        rows=rows,
        cols=cols,
        compensate_cell_aspect=compensate_cell_aspect,
        cell_aspect=cell_aspect,
    )
    brightness = sample_cells(rec601(image_rgb), rows, cols)
    levels = len(charset_text)
    index = np.clip(np.floor(brightness * levels), 0, levels - 1).astype(np.int32)
    if invert:
        index = levels - 1 - index
    chars = np.array(list(charset_text))
    lines = ["".join(row) for row in chars[index]]
    if pad_lines:
        lines = [line.ljust(cols) for line in lines]
    else:
        lines = [line.rstrip() for line in lines]
    return "\n".join(lines), rows, cols


class GrainradConverter(Converter):
    type_name = "grainrad"

    def available(self) -> tuple[bool, str]:
        mode = self.config.get("renderer", "internal")
        if mode == "internal":
            return True, "internal reimplementation (validated against saved exports)"
        if mode == "external_command":
            command = self.config.get("command")
            if not command:
                return False, "renderer=external_command needs a 'command' template"
            return True, "external command configured"
        if mode == "external_dir":
            directory = self.config.get("export_dir")
            if not directory:
                return False, "renderer=external_dir needs 'export_dir'"
            if not (self.repo_root / directory).exists() and not Path(directory).exists():
                return False, f"export_dir not found: {directory}"
            return True, "external export directory"
        return False, f"unknown renderer {mode!r}"

    def _external_text(self, image_path: Path, rows: int | None, cols: int | None) -> str:
        mode = self.config.get("renderer", "internal")
        if mode == "external_dir":
            directory = Path(self.config["export_dir"])
            directory = directory if directory.is_absolute() else self.repo_root / directory
            candidate = directory / f"{image_path.stem}.txt"
            if not candidate.exists():
                raise FileNotFoundError(f"no Grainrad export for {image_path.name} in {directory}")
            return safe_ascii(candidate.read_text(encoding="utf-8"))
        template = self.config["command"]
        out_path = Path(self.config.get("tmp_dir", "/tmp")) / f"grainrad_{image_path.stem}.txt"
        command = template.format(
            input=str(image_path), output=str(out_path),
            rows=rows or "", cols=cols or "", charset=self.config.get("charset", "STANDARD"),
        )
        subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        if not out_path.exists():
            raise RuntimeError(f"external Grainrad command produced no output at {out_path}")
        return safe_ascii(out_path.read_text(encoding="utf-8"))

    def convert(self, image: np.ndarray | None, item: SourceItem) -> ConversionResult:
        mode = self.config.get("renderer", "internal")
        rows = self.config.get("rows")
        cols = self.config.get("cols")
        charset = self.config.get("charset", "STANDARD")
        compensate = bool(self.config.get("compensate_cell_aspect", True))
        if mode != "internal":
            image_path = item.resolved_path(self.repo_root)
            text = self._external_text(image_path, rows, cols)
            width = max((len(line) for line in text.split("\n")), default=0)
            return ConversionResult(
                text=text,
                rendering_mode=self.config.get("rendering_mode", "classic_ascii"),
                charset=("unicode_blocks" if charset in {"BLOCKS", "BLOCKS_SHADE"} else "ascii_grainrad"),
                converter=self.name,
                config_hash=config_hash(self.config),
                metadata={"renderer": mode, "charset": charset, "rows": len(text.split("\n")), "cols": width},
            )
        if image is None:
            raise ValueError(f"{item.id}: Grainrad needs an image")
        text, out_rows, out_cols = render_grainrad(
            image,
            rows=rows,
            cols=cols,
            charset=charset,
            ramp=self.config.get("ramp"),
            invert=bool(self.config.get("invert", False)),
            compensate_cell_aspect=compensate,
            cell_aspect=float(self.config.get("cell_aspect", 2.0)),
            pad_lines=bool(self.config.get("pad_lines", True)),
        )
        return ConversionResult(
            text=text,
            rendering_mode=self.config.get("rendering_mode", "classic_ascii"),
            charset=("unicode_blocks" if charset in {"BLOCKS", "BLOCKS_SHADE"} else "ascii_grainrad"),
            converter=self.name,
            config_hash=config_hash(self.config),
            ink_polarity="light_on_dark",
            metadata={
                "renderer": "internal",
                "charset": charset,
                "verified_charset": charset in VERIFIED_CHARSETS,
                "rows": out_rows,
                "cols": out_cols,
                "compensate_cell_aspect": compensate,
            },
        )
