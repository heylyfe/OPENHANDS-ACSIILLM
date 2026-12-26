"""Converter interface: every converter is independently configured."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..schema import ascii_dims
from ..sources import SourceItem


@dataclass
class ConversionResult:
    text: str
    rendering_mode: str
    charset: str
    converter: str
    config_hash: str
    ink_polarity: str = "dark_on_light"  # or light_on_dark
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return ascii_dims(self.text)[0]

    @property
    def height(self) -> int:
        return ascii_dims(self.text)[1]


class Converter(ABC):
    type_name = "base"

    def __init__(self, name: str, config: dict[str, Any], repo_root):
        self.name = name
        self.config = dict(config or {})
        self.repo_root = repo_root

    def available(self) -> tuple[bool, str]:
        return True, "ok"

    @abstractmethod
    def convert(self, image: np.ndarray | None, item: SourceItem) -> ConversionResult:
        """Produce ASCII for one source item."""

    def describe(self) -> dict[str, Any]:
        ok, reason = self.available()
        return {"name": self.name, "type": self.type_name, "available": ok, "reason": reason}
