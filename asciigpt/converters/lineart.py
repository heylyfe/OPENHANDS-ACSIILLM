"""Line-art converter: imports existing human-created ASCII artwork unchanged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..ascii_art import safe_ascii, unknown_chars
from ..sources import SourceItem
from ..utils import config_hash
from .base import ConversionResult, Converter

ASCII_PRINTABLE = "".join(chr(c) for c in range(0x20, 0x7F))


class LineArtConverter(Converter):
    type_name = "lineart"

    def available(self) -> tuple[bool, str]:
        return True, "human artwork is imported as-is"

    def convert(self, image: np.ndarray | None, item: SourceItem) -> ConversionResult:
        path = item.resolved_path(self.repo_root)
        if not path.exists():
            raise FileNotFoundError(f"{item.id}: artwork file missing: {path}")
        text = safe_ascii(path.read_text(encoding="utf-8"))
        if not text.strip():
            raise ValueError(f"{item.id}: artwork is empty")
        unknown = unknown_chars(text, allowed_extra=self.config.get("allowed_extra_chars", ""))
        strict = bool(self.config.get("strict_charset", True))
        non_ascii = sorted({ch for ch in text if ord(ch) > 126 or (ord(ch) < 32 and ch not in "\n\t")})
        if non_ascii and strict:
            raise ValueError(f"{item.id}: non-ASCII characters in line art {non_ascii[:10]}")
        mode = item.rendering_mode or self.config.get("rendering_mode", "line_art")
        charset = self.config.get("charset", "ascii_printable")
        if mode == "unicode_art":
            charset = "unicode_mixed"
        width = max((len(line) for line in text.split("\n")), default=0)
        return ConversionResult(
            text=text,
            rendering_mode=mode,
            charset=charset,
            converter=self.name,
            config_hash=config_hash(self.config),
            ink_polarity="light_on_dark",
            metadata={
                "source_file": str(path.relative_to(self.repo_root)) if path.is_relative_to(self.repo_root) else str(path),
                "rows": len(text.split("\n")),
                "cols": width,
                "unknown_chars": unknown[:20],
                "imported": True,
            },
        )
