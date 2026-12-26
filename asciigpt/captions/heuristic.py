"""Conservative captions built only from measurable image facts.

This provider never names a subject it cannot verify. It is a fallback for
sources without a curated caption or a VLM run, and every caption it emits is
flagged for review so it cannot silently become training data.
"""

from __future__ import annotations

from typing import Any

from .base import CaptionContext, CaptionProvider, CaptionResult


def _framing(stats: dict[str, Any], face_info: dict[str, Any]) -> str:
    if face_info.get("face_detected"):
        box = face_info.get("face_box")
        if box:
            h = box[3] / max(1, stats.get("height", 1))
            if h > 0.45:
                return "head-and-shoulders framing"
            if h > 0.2:
                return "upper-body framing"
        return "a visible face in the frame"
    return "a single subject filling most of the frame"


def _lighting(stats: dict[str, Any]) -> str:
    brightness = stats.get("brightness", 0.5)
    contrast = stats.get("contrast", 0.2)
    light = stats.get("lighting", {})
    side = light.get("left_vs_right", 0.0)
    if contrast < 0.08:
        base = "flat, low-contrast lighting"
    elif contrast > 0.28:
        base = "high-contrast lighting"
    else:
        base = "moderate, even lighting"
    if abs(side) > 0.08:
        base += ", brighter on the " + ("left" if side > 0 else "right") + " side"
    if brightness > 0.7:
        base += ", overall bright"
    elif brightness < 0.3:
        base += ", overall dark"
    return base


def _background(stats: dict[str, Any]) -> str:
    if stats.get("border_edge_density", 1.0) < 0.02 and stats.get("border_contrast", 1.0) < 0.12:
        return "a plain, uncluttered background"
    return "a detailed background with visible structure"


def _colour(stats: dict[str, Any]) -> str:
    if stats.get("is_grayscale"):
        return "black-and-white"
    hues = stats.get("dominant_hues") or {}
    if not hues:
        return "muted colour"
    dominant = max(hues, key=hues.get)
    return f"predominantly {dominant} tones"


class HeuristicCaptioner(CaptionProvider):
    name = "heuristic"

    def caption(self, context: CaptionContext) -> CaptionResult:
        stats = context.stats or {}
        face_info = context.face_info or {}
        colour = _colour(stats)
        if context.category == "face":
            subject = "A portrait photograph of one person"
        elif context.category == "general_object":
            subject = "A photograph of an object"
        elif context.category == "detailed_shading":
            subject = "A photograph with a broad tonal range"
        else:
            subject = "An ASCII line-art drawing"
        text = (
            f"{subject}, {_framing(stats, face_info)}, shown in {colour}, "
            f"with {_lighting(stats)} and {_background(stats)}."
        )
        return CaptionResult(
            text=" ".join(text.split()),
            provider=self.name,
            needs_review=True,
            attributes={"auto_generated": True, "category": context.category},
            notes="heuristic caption from measurable image statistics; no subject identity",
        )
