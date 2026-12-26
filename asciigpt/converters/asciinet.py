"""AsciiNet converter: the released model and fine-tuned variants.

Wraps the pinned upstream implementation (``SamuelReeder/text-to-ascii-ai``)
rather than reimplementing it, so the released weights and our fine-tune run
through exactly the same inference code. The upstream clone lives in
``vendor/text-to-ascii-ai`` at a pinned commit; see ``scripts/setup_asciinet.sh``.

Two converter names are configured by default:

``asciinet_general``          released weights (the original model)
``asciinet_face_finetuned``   portrait fine-tune, separate checkpoint

The original checkpoint is never modified: fine-tunes are written to new files.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..sources import SourceItem
from ..utils import config_hash, sha256_file
from .base import ConversionResult, Converter

PINNED_COMMIT = "5ab4da6fb83553ea2a7c6f1296a83d74ea172e90"


def normalise_grid(text: str, cols: int) -> str:
    """Pad every row back to ``cols`` and drop trailing empty rows.

    Upstream output is right-trimmed, so a portrait on a white background
    reports a width well below the requested grid. The dataset stores a fixed
    grid instead, which keeps every example the same shape for training.
    """
    lines = [line[:cols].ljust(cols) for line in text.split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


class AsciiNetConverter(Converter):
    type_name = "asciinet"

    def __init__(self, name: str, config: dict[str, Any], repo_root):
        super().__init__(name, config, repo_root)
        self.repo_path = Path(self.config.get("repo", "vendor/text-to-ascii-ai"))
        if not self.repo_path.is_absolute():
            self.repo_path = self.repo_root / self.repo_path
        self.checkpoint = self.config.get("checkpoint")
        if self.checkpoint:
            ckpt = Path(self.checkpoint)
            self.checkpoint = ckpt if ckpt.is_absolute() else self.repo_root / ckpt
        self.device = self.config.get("device", "cpu")
        self._converter = None

    def available(self) -> tuple[bool, str]:
        if self.checkpoint and not Path(self.checkpoint).exists():
            return False, f"checkpoint not found: {self.checkpoint}"
        if not (self.repo_path / "asciiart" / "neural.py").exists():
            return False, (
                f"upstream AsciiNet code not found at {self.repo_path}; "
                "run scripts/setup_asciinet.sh (pins commit "
                f"{PINNED_COMMIT[:7]})"
            )
        return True, "released weights" if not self.checkpoint else f"checkpoint {Path(self.checkpoint).name}"

    def _load(self):
        if self._converter is not None:
            return self._converter
        ok, reason = self.available()
        if not ok:
            raise RuntimeError(f"{self.name}: {reason}")
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))
        from ..asciinet import ensure_glyph_font

        ensure_glyph_font(self.repo_root)
        from asciiart.neural import NeuralConverter  # type: ignore

        self._converter = NeuralConverter(ckpt=self.checkpoint, device=self.device)
        return self._converter

    def convert(self, image: np.ndarray | None, item: SourceItem) -> ConversionResult:
        if image is None:
            raise ValueError(f"{item.id}: AsciiNet needs an image")
        converter = self._load()
        from asciiart.pipeline import Options  # type: ignore

        pil = Image.fromarray(np.ascontiguousarray(image).astype(np.uint8), mode="RGB")
        if self.config.get("grayscale", True):
            pil = pil.convert("L").convert("RGB")
        cols = int(self.config.get("cols", 128))
        max_cols = int(self.config.get("max_cols", 384))
        if cols > max_cols:
            raise ValueError(f"{item.id}: cols={cols} exceeds max_cols={max_cols}")
        options = Options(
            cols=cols,
            background=self.config.get("background", "light"),
            invert=self.config.get("invert", "auto"),
            focus=self.config.get("focus", "auto"),
            keep_background=float(self.config.get("keep_background", 0.0)),
        )
        text = converter.text(pil, options)
        if self.config.get("normalise_whitespace", True):
            text = normalise_grid(text, cols)
        charset = "".join(converter.chars)
        metadata = {
            "model": "AsciiNet",
            "upstream_commit": PINNED_COMMIT,
            "checkpoint": str(self.checkpoint) if self.checkpoint else "released:SamuelReeder/asciinet@55c4588a",
            "step": getattr(converter, "step", None),
            "params": sum(p.numel() for p in converter.model.parameters()),
            "charset": charset,
            "cols": cols,
            "background": options.background,
            "invert": options.invert,
            "focus": options.focus,
            "grayscale": bool(self.config.get("grayscale", True)),
        }
        if self.checkpoint and Path(self.checkpoint).exists():
            metadata["checkpoint_sha256"] = sha256_file(self.checkpoint)[:16]
        return ConversionResult(
            text=text,
            rendering_mode="classic_ascii",
            charset="asciinet_release",
            converter=self.name,
            config_hash=config_hash({**self.config, "checkpoint": metadata["checkpoint"]}),
            ink_polarity="dark_on_light" if options.background == "light" else "light_on_dark",
            metadata=metadata,
        )
