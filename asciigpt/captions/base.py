"""Caption provider interface shared by sidecar, VLM and heuristic providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..sources import SourceItem


@dataclass
class CaptionContext:
    item: SourceItem
    image: np.ndarray
    repo_root: Path  # RGB uint8, already cropped for the category
    category: str
    stats: dict[str, Any] = field(default_factory=dict)
    face_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaptionResult:
    text: str
    provider: str
    needs_review: bool = False
    attributes: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


class CaptionProvider(ABC):
    name = "base"

    @abstractmethod
    def caption(self, context: CaptionContext) -> CaptionResult | None:
        """Return a caption, or None when this provider has nothing to say."""

    def captions(self, context: CaptionContext) -> list[CaptionResult]:
        """Return all captions this provider has for a source (default: one)."""
        result = self.caption(context)
        return [result] if result else []

    def available(self) -> bool:
        return True
