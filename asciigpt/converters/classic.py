"""Deterministic density-ramp converter (baseline and teacher for experiments)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..ascii_art import RenderParams, render_ascii
from ..sources import SourceItem
from ..utils import config_hash
from .base import ConversionResult, Converter


class ClassicConverter(Converter):
    type_name = "classic"

    def convert(self, image: np.ndarray | None, item: SourceItem) -> ConversionResult:
        if image is None:
            raise ValueError(f"{item.id}: classic converter needs an image")
        params = RenderParams.from_config(
            {
                "cols": self.config.get("cols", 100),
                "rows": self.config.get("rows"),
                "cell_aspect": self.config.get("cell_aspect", 2.0),
                "ramp": self.config.get("ramp", "classic"),
                "gamma": self.config.get("gamma", 1.0),
                "invert": self.config.get("invert", False),
                "dither": self.config.get("dither"),
                "clahe": self.config.get("clahe"),
                "edge_glyphs": self.config.get("edge_glyphs", False),
                "edge_threshold": self.config.get("edge_threshold", 0.35),
            }
        )
        result = render_ascii(image, params)
        return ConversionResult(
            text=result.text,
            rendering_mode=self.config.get("rendering_mode", "classic_ascii"),
            charset=result.charset,
            converter=self.name,
            config_hash=config_hash(self.config),
            ink_polarity="light_on_dark",
            metadata={
                "cols": result.cols,
                "rows": result.height,
                "ramp": params.ramp,
                "gamma": params.gamma,
                "dither": params.dither,
                "clahe": params.clahe,
                "edge_glyphs": params.edge_glyphs,
            },
        )
