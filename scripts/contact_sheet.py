#!/usr/bin/env python3
"""Build a labelled contact sheet so a human can inspect sources or outputs.

Usage:
    python scripts/contact_sheet.py data/sources/portraits/images --out /tmp/sheet.png
    python scripts/contact_sheet.py data/sources/portraits/images --cols 4 --thumb 320
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.imaging import IMAGE_SUFFIXES  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_CANDIDATES = (
    FONT,
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def load_font(size: int = 14):
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--out", default="/tmp/contact_sheet.png")
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--thumb", type=int, default=260)
    parser.add_argument("--pattern", default="*")
    args = parser.parse_args()

    files = sorted(
        p for p in Path(args.directory).rglob(args.pattern)
        if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
    )
    if not files:
        raise SystemExit(f"no images under {args.directory}")
    cols = max(1, args.cols)
    rows = math.ceil(len(files) / cols)
    cell_w, cell_h = args.thumb, args.thumb + 26
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    font = load_font(14)
    for index, path in enumerate(files):
        r, c = divmod(index, cols)
        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((cell_w - 8, cell_h - 32))
            x = c * cell_w + (cell_w - img.width) // 2
            y = r * cell_h + 24
            sheet.paste(img, (x, y))
        label = f"{index:02d} {path.stem[:30]}"
        draw.text((c * cell_w + 6, r * cell_h + 5), label, font=font, fill=(240, 240, 240))
    sheet.save(args.out)
    print(f"{len(files)} images -> {args.out} ({sheet.width}x{sheet.height})")
    for index, path in enumerate(files):
        print(f"{index:02d} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
