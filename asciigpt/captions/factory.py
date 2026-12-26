"""Caption provider selection.

Order for ``auto``: curated sidecars -> local VLM (if installed and enabled) ->
conservative heuristic. Curated captions are never overwritten.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils import get_logger
from .base import CaptionProvider
from .heuristic import HeuristicCaptioner
from .sidecar import SidecarCaptions
from .vlm import VlmCaptioner

log = get_logger("captions")


def build_provider(
    name: str,
    config: dict[str, Any],
    repo_root: str | Path,
    caption_indexes: list[str | Path] | None = None,
) -> CaptionProvider:
    name = (name or "auto").lower()
    if name in {"sidecar", "curated", "human"}:
        return SidecarCaptions(caption_indexes)
    if name in {"heuristic", "facts"}:
        return HeuristicCaptioner()
    if name in {"vlm", "blip", "vlm_blip"}:
        vlm_cfg = config.get("vlm", {}) if config else {}
        return VlmCaptioner(
            model_name=vlm_cfg.get("model", "Salesforce/blip-image-captioning-base"),
            device=vlm_cfg.get("device", "cpu"),
            prompt=vlm_cfg.get("prompt", "a photograph of"),
            max_new_tokens=vlm_cfg.get("max_new_tokens", 40),
            cache_dir=vlm_cfg.get("cache_dir"),
        )
    if name == "auto":
        chain = provider_chain(config, repo_root, caption_indexes)
        return chain[0]
    raise ValueError(f"unknown caption provider {name!r}")


def provider_chain(
    config: dict[str, Any],
    repo_root: str | Path,
    caption_indexes: list[str | Path] | None = None,
    allow_vlm: bool | None = None,
) -> list[CaptionProvider]:
    """Ordered providers; the first one that returns a caption wins."""
    captions_cfg = config.get("captions", {}) if config else {}
    if allow_vlm is None:
        allow_vlm = bool(captions_cfg.get("allow_vlm", True))
    chain: list[CaptionProvider] = [SidecarCaptions(caption_indexes)]
    if allow_vlm:
        vlm_cfg = captions_cfg.get("vlm", {})
        vlm = VlmCaptioner(
            model_name=vlm_cfg.get("model", "Salesforce/blip-image-captioning-base"),
            device=vlm_cfg.get("device", "cpu"),
            prompt=vlm_cfg.get("prompt", "a photograph of"),
            max_new_tokens=vlm_cfg.get("max_new_tokens", 40),
            cache_dir=vlm_cfg.get("cache_dir"),
        )
        if vlm.available():
            chain.append(vlm)
        else:
            log.warning("VLM captioning unavailable (transformers/torch missing); falling back to heuristic")
    chain.append(HeuristicCaptioner())
    return chain
