"""Caption providers: curated sidecars, a local VLM, and a conservative fallback."""

from .base import CaptionContext, CaptionProvider, CaptionResult
from .factory import build_provider, provider_chain

__all__ = ["CaptionContext", "CaptionProvider", "CaptionResult", "build_provider", "provider_chain"]
