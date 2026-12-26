"""Canonical training-example schema and JSONL serialisation."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

CATEGORIES = ("face", "general_object", "detailed_shading", "line_art")
RENDERING_MODES = ("classic_ascii", "unicode_blocks", "unicode_art", "line_art")

REQUIRED_FIELDS = (
    "id",
    "category",
    "caption",
    "ascii_output",
    "source",
    "rendering_mode",
    "width",
    "height",
    "quality_score",
)

# Provenance fields that are always written, even when empty.
OPTIONAL_FIELDS = (
    "source_image",
    "converter",
    "converter_config_hash",
    "caption_provider",
    "license",
    "license_url",
    "attribution",
    "charset",
    "cell_aspect",
    "metrics",
    "created_at",
    "provenance",
)


def ascii_dims(text: str) -> tuple[int, int]:
    """(width, height) of an ASCII block; trailing blank lines do not count."""
    from .ascii_art import text_grid

    _, width, height = text_grid(text)
    return width, height


@dataclass
class Example:
    id: str
    category: str
    caption: str
    ascii_output: str
    source: str
    rendering_mode: str
    width: int
    height: int
    quality_score: float | None = None
    source_image: str | None = None
    converter: str | None = None
    converter_config_hash: str | None = None
    caption_provider: str | None = None
    license: str | None = None
    license_url: str | None = None
    attribution: str | None = None
    charset: str | None = None
    cell_aspect: float = 2.0
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        for key in REQUIRED_FIELDS + OPTIONAL_FIELDS:
            record.setdefault(key, None)
        return {key: record[key] for key in REQUIRED_FIELDS + OPTIONAL_FIELDS}

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Example":
        missing = [k for k in REQUIRED_FIELDS if k not in record]
        if missing:
            raise ValueError(f"record missing required fields: {missing}")
        known = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)
        extra = {k: v for k, v in record.items() if k not in known}
        kwargs: dict[str, Any] = {k: record[k] for k in known if k in record}
        kwargs.setdefault("cell_aspect", 2.0)
        kwargs.setdefault("metrics", {})
        if extra:
            kwargs["provenance"] = {**(kwargs.get("provenance") or {}), "extra": extra}
        ex = cls(**kwargs)
        ex.check_types()
        return ex

    def check_types(self) -> None:
        if not isinstance(self.ascii_output, str) or not self.ascii_output.strip():
            raise ValueError(f"{self.id}: ascii_output must be a non-empty string")
        if not isinstance(self.caption, str) or not self.caption.strip():
            raise ValueError(f"{self.id}: caption must be a non-empty string")
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.id}: invalid category {self.category!r}; expected one of {CATEGORIES}")
        if self.rendering_mode not in RENDERING_MODES:
            raise ValueError(f"{self.id}: invalid rendering_mode {self.rendering_mode!r}; expected {RENDERING_MODES}")
        for key in ("width", "height"):
            value = getattr(self, key)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{self.id}: {key} must be a positive int, got {value!r}")
        if self.quality_score is not None and not isinstance(self.quality_score, (int, float)):
            raise ValueError(f"{self.id}: quality_score must be a number or null")
        if self.quality_score is not None and not (0.0 <= float(self.quality_score) <= 1.0):
            raise ValueError(f"{self.id}: quality_score must be within [0, 1]")

    def actual_dims(self) -> tuple[int, int]:
        return ascii_dims(self.ascii_output)
