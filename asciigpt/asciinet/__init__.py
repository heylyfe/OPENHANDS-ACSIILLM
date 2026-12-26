"""asciigpt.asciinet"""

from __future__ import annotations

from pathlib import Path

# DejaVu Sans Mono, the font upstream AsciiNet was rendered with. Downloaded by
# scripts/setup_asciinet.sh for machines that have no system fonts installed.
FONT_RELATIVE = Path(".cache/fonts/DejaVuSansMono.ttf")


def ensure_glyph_font(repo_root: str | Path) -> str:
    """Return a monospace font path usable by asciiart.glyphs.

    Upstream ``asciiart.glyphs.find_font`` only checks three hard-coded system
    paths and raises on a bare Linux container with no fonts. Fall back to the
    pinned copy fetched by the setup script so conversion works there too.
    """
    import asciiart.glyphs as glyphs  # type: ignore

    try:
        return glyphs.find_font()
    except FileNotFoundError:
        pass
    cached = Path(repo_root) / FONT_RELATIVE
    if not cached.exists():
        raise FileNotFoundError(
            f"No monospace font found and {cached} is missing; run scripts/setup_asciinet.sh"
        )
    glyph_path = str(cached)
    glyphs.find_font = lambda: glyph_path
    return glyph_path
