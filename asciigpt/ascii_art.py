"""ASCII rendering primitives shared by all converters.

The renderer is deliberately font-free: it maps a luminance grid of
``rows x cols`` cells onto characters.  Glyph rasterisation (for previews
and for Haar-based face metrics) is a separate, optional step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Dark -> dense ordering (classic ASCII art convention).
RAMPS: dict[str, str] = {
    "classic": " .:-=+*#%@",
    "minimal": " .:+#@",
    "dense": " .'`^\",:;Il!i~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "lineart": " .-_=+*#%@",
    "blocks": " \u2591\u2592\u2593\u2588",          # ░▒▓█
    "blocks_shade": " \u00b7\u2591\u2592\u2593\u2588",  # ·░▒▓█
    "quadrants": " \u2598\u259d\u2596\u2597\u258c\u2590\u2580\u2584\u2588",
}

EDGE_CHARS = {"vertical": "|", "horizontal": "_", "diag_up": "/", "diag_down": "\\"}
EDGE_DENSITY = {
    "|": 0.35, "_": 0.25, "/": 0.30, "\\": 0.30,
    "-": 0.25, "=": 0.35, "+": 0.40, "*": 0.55, "#": 0.70, "%": 0.80, "@": 0.90,
    "(": 0.25, ")": 0.25, "[": 0.25, "]": 0.25, "{": 0.25, "}": 0.25,
    "<": 0.20, ">": 0.20, "^": 0.15, "~": 0.15, "'": 0.05, "`": 0.05,
    ",": 0.05, ";": 0.10, ":": 0.10, "!": 0.15, "?": 0.20, ".": 0.05,
    '"': 0.10, "o": 0.40, "O": 0.55, "0": 0.55, "x": 0.45, "X": 0.55,
}

CHARSET_NAMES = {
    "classic": "ascii_classic",
    "minimal": "ascii_minimal",
    "dense": "ascii_dense",
    "lineart": "ascii_lineart",
    "blocks": "unicode_blocks",
    "blocks_shade": "unicode_blocks_shade",
    "quadrants": "unicode_quadrants",
}

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)


def resolve_ramp(name_or_literal: str) -> tuple[str, str]:
    """Return (ramp_string, charset_name) for a configured ramp name."""
    if name_or_literal in RAMPS:
        return RAMPS[name_or_literal], CHARSET_NAMES[name_or_literal]
    if len(name_or_literal) >= 2:
        return name_or_literal, "custom"
    raise ValueError(f"unknown ramp {name_or_literal!r} (known: {sorted(RAMPS)})")


def is_unicode_charset(charset: str) -> bool:
    return charset.startswith("unicode")


def grid_rows_for(cols: int, image_hw: tuple[int, int], cell_aspect: float = 2.0) -> int:
    height, width = image_hw
    return max(1, int(round(cols * (height / width) / cell_aspect)))


def to_gray01(image_rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luma in [0, 1] from an RGB uint8/float image."""
    arr = image_rgb.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2], 0.0, 1.0)


def resize_gray(gray: np.ndarray, cols: int, rows: int) -> np.ndarray:
    return cv2.resize(gray.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Local contrast equalisation on a [0,1] float grid."""
    u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    tile = max(2, int(grid))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile, tile))
    return clahe.apply(u8).astype(np.float32) / 255.0


def floyd_steinberg(levels: np.ndarray, max_level: int) -> np.ndarray:
    """Error-diffusion quantisation of a float level field; returns int levels."""
    work = levels.astype(np.float32).copy()
    rows, cols = work.shape
    out = np.zeros_like(work, dtype=np.int32)
    for r in range(rows):
        order = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        step = 1 if r % 2 == 0 else -1
        for c in order:
            old = work[r, c]
            new = float(np.clip(np.round(old), 0, max_level))
            out[r, c] = int(new)
            err = old - new
            if 0 <= c + step < cols:
                work[r, c + step] += err * 7 / 16
            if r + 1 < rows:
                work[r + 1, c] += err * 5 / 16
                if 0 <= c - step < cols:
                    work[r + 1, c - step] += err * 3 / 16
                if 0 <= c + step < cols:
                    work[r + 1, c + step] += err * 1 / 16
    return out


def edge_fields(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel magnitude (0..1, robust normalised) and direction class grid."""
    g = gray.astype(np.float32)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(dx, dy)
    scale = float(np.percentile(mag, 95)) or 1.0
    mag_n = np.clip(mag / scale, 0.0, 1.0)
    # direction class: 0 vertical '|', 1 horizontal '_', 2 '/', 3 '\'
    direction = np.zeros_like(g, dtype=np.int32)
    horizontal = np.abs(dx) < np.abs(dy) * 0.5   # gradient mostly vertical -> horizontal edge
    diagonal = (np.abs(dx) >= np.abs(dy) * 0.5) & (np.abs(dx) <= np.abs(dy) * 2.0)
    direction[horizontal] = 1
    direction[diagonal] = np.where((dx * dy)[diagonal] > 0, 2, 3)
    return mag_n, direction


_DIR_NAMES = ("vertical", "horizontal", "diag_up", "diag_down")


@dataclass
class RenderParams:
    cols: int = 100
    rows: int | None = None
    cell_aspect: float = 2.0
    ramp: str = "classic"
    gamma: float = 1.0
    invert: bool = False
    dither: str | None = None
    clahe: dict[str, Any] | None = None
    edge_glyphs: bool = False
    edge_threshold: float = 0.35
    edge_min_density: float = 0.08

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "RenderParams":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in cfg.items() if k in known})


@dataclass
class RenderResult:
    text: str
    cols: int
    rows: int
    chars: list[str]
    cell_gray: np.ndarray
    charset: str
    params: RenderParams = field(default_factory=RenderParams)

    @property
    def width(self) -> int:
        return max((len(line) for line in self.text.split("\n")), default=0)

    @property
    def height(self) -> int:
        return len(self.text.split("\n"))


def _prepare_cells(image_rgb: np.ndarray, params: RenderParams) -> tuple[np.ndarray, int, int]:
    gray_full = to_gray01(image_rgb)
    if params.invert:
        gray_full = 1.0 - gray_full
    cols = int(params.cols)
    rows = int(params.rows) if params.rows else grid_rows_for(cols, gray_full.shape, params.cell_aspect)
    gray = resize_gray(gray_full, cols, rows)
    if params.clahe:
        gray = apply_clahe(gray, clip_limit=params.clahe.get("clip_limit", 2.0), grid=params.clahe.get("grid", 8))
    return gray, cols, rows


def level_grid(gray: np.ndarray, params: RenderParams) -> tuple[np.ndarray, str, str]:
    """Quantise a cell-luminance grid to ramp indices.

    Returns (index_grid, ramp, charset). Shared by the deterministic renderer
    and by AsciiNet target generation so both use identical quantisation.
    """
    ramp, charset = resolve_ramp(params.ramp)
    max_level = len(ramp) - 1
    field = np.clip(gray, 0.0, 1.0) ** float(params.gamma) * max_level
    if params.dither == "floyd_steinberg":
        idx = floyd_steinberg(field, max_level)
    elif params.dither:
        raise ValueError(f"unknown dither mode {params.dither!r}")
    else:
        idx = np.clip(np.round(field), 0, max_level).astype(np.int32)
    return idx, ramp, charset


def render_ascii(image_rgb: np.ndarray, params: RenderParams | None = None) -> RenderResult:
    params = params or RenderParams()
    ramp, charset = resolve_ramp(params.ramp)
    gray, cols, rows = _prepare_cells(image_rgb, params)
    max_level = len(ramp) - 1
    idx, ramp, charset = level_grid(gray, params)
    chars = [[ramp[i] for i in row] for row in idx]
    if params.edge_glyphs:
        mag, direction = edge_fields(gray)
        edge_mask = (mag >= params.edge_threshold) & (idx >= max_level * params.edge_min_density)
        for r, c in zip(*np.nonzero(edge_mask)):
            chars[r][c] = EDGE_CHARS[_DIR_NAMES[int(direction[r, c])]]

    lines = ["".join(row).rstrip() for row in chars]
    while lines and not lines[-1]:
        lines.pop()
    text = "\n".join(lines)
    flat = [ch for line in lines for ch in line]
    return RenderResult(text=text, cols=cols, rows=len(lines), chars=flat,
                        cell_gray=gray, charset=charset, params=params)


def render_gray(gray01: np.ndarray, params: RenderParams) -> RenderResult:
    """Render from an already grayscale [0,1] image (no resampling of colour)."""
    rgb = np.repeat(gray01[..., None], 3, axis=2)
    return render_ascii(rgb, params)


def pad_lines(lines: Iterable[str]) -> list[str]:
    lines = list(lines)
    width = max((len(line) for line in lines), default=0)
    return [line.ljust(width) for line in lines]


def text_grid(text: str) -> tuple[list[str], int, int]:
    lines = [line.rstrip("\r") for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    width = max((len(line) for line in lines), default=0)
    return lines, width, len(lines)


@lru_cache(maxsize=1)
def _documented_lookup() -> dict[str, float]:
    """Glyphs with an explicit density: converter ramps and edge glyphs."""
    lookup: dict[str, float] = {}
    for ramp in RAMPS.values():
        for i, ch in enumerate(ramp):
            lookup.setdefault(ch, i / max(1, len(ramp) - 1))
    lookup.update(EDGE_DENSITY)
    lookup["\t"] = 0.0
    return lookup


def _fallback_density(ch: str) -> float:
    """Rough ink coverage for printable ASCII outside the converter ramps.

    Human line art uses letters, digits and punctuation. Treating those as zero
    ink made every letter-heavy drawing hash to the same empty layout, so the
    near-duplicate check rejected distinct artworks. Generated converters never
    emit these glyphs, so their metrics do not change.
    """
    if ch.isupper():
        return 0.45
    if ch.islower():
        return 0.32
    if ch.isdigit():
        return 0.5
    return 0.25


@lru_cache(maxsize=1)
def _density_lookup() -> dict[str, float]:
    lookup = dict(_documented_lookup())
    for code in range(0x20, 0x7F):
        lookup.setdefault(chr(code), _fallback_density(chr(code)))
    return lookup


def char_density(ch: str, charset: str | None = None) -> float:
    lookup = _density_lookup()
    if ch in lookup:
        return lookup[ch]
    return 0.0


def unknown_chars(text: str, allowed_extra: str = "") -> list[str]:
    # Strict on purpose: generated converters may only emit ramps and edge glyphs.
    # Categories that accept free-form ASCII (line art) pass it via allowed_extra.
    lookup = _documented_lookup()
    allowed = set(lookup) | set(allowed_extra)
    return sorted({ch for ch in text if ch not in allowed and ch not in "\n"})


def ink_grid(text: str) -> tuple[np.ndarray, int]:
    """Ink-density grid of an ASCII block; also returns count of unknown chars."""
    lines, width, height = text_grid(text)
    grid = np.zeros((max(1, height), max(1, width)), dtype=np.float32)
    unknown = 0
    lookup = _density_lookup()
    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch in lookup:
                grid[r, c] = lookup[ch]
            elif ch != " ":
                unknown += 1
                grid[r, c] = 0.0
    return grid, unknown


def ink_ratio(text: str) -> float:
    grid, _ = ink_grid(text)
    if grid.size == 0:
        return 0.0
    return float((grid > 0.05).mean())


def density_image(grid: np.ndarray, scale: int = 6, cell_aspect: float = 2.0) -> Image.Image:
    """Font-free appearance approximation: ink density upsampled to a bitmap."""
    img = np.clip(1.0 - grid, 0.0, 1.0)  # ink -> dark
    h, w = img.shape
    out = cv2.resize(img, (max(1, w * scale), max(1, int(h * scale * cell_aspect))), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray((out * 255).astype(np.uint8), mode="L")


@lru_cache(maxsize=4)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def glyph_image(text: str, size: int = 14, fg: int = 235, bg: int = 8) -> Image.Image:
    """Render ASCII text with a real monospace font (previews / reports)."""
    lines, width, height = text_grid(text)
    font = _load_font(size)
    tmp = Image.new("L", (10, 10))
    draw = ImageDraw.Draw(tmp)
    bbox = draw.textbbox((0, 0), "M" * max(1, width), font=font)
    char_w = max(1, int(round((bbox[2] - bbox[0]) / max(1, width))))
    ascent, descent = font.getmetrics()
    line_h = max(1, ascent + descent)
    img = Image.new("L", (char_w * max(1, width) + 8, line_h * max(1, height) + 8), color=bg)
    draw = ImageDraw.Draw(img)
    for r, line in enumerate(lines):
        draw.text((4, 4 + r * line_h), line, font=font, fill=fg)
    return img


def safe_ascii(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def crop_to_aspect(image: Image.Image, aspect: float) -> Image.Image:
    w, h = image.size
    target_h = int(round(w / aspect))
    if target_h <= h:
        top = (h - target_h) // 2
        return image.crop((0, top, w, top + target_h))
    target_w = int(round(h * aspect))
    left = (w - target_w) // 2
    return image.crop((left, 0, left + target_w, h))
