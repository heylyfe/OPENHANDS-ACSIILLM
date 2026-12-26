#!/usr/bin/env python3
"""Render a Grainrad .txt export to PNG and run byte-level checks.

Usage: python3 render.py <file.txt> [output-prefix]

Grainrad grids have cols:rows == image aspect (no cell-aspect compensation),
so two renders are produced:
  <out>-sq.png    square cells (natural aspect; how the data 'should' look)
  <out>-term.png  2:1 terminal cells (how a typical terminal shows it: stretched)
Also prints byte-level verification (printable ASCII vs Unicode, ink coverage).
Requires Pillow and DejaVu Sans Mono.
"""
import sys
from PIL import Image, ImageDraw, ImageFont

def main(path, out=None):
    raw = open(path, 'rb').read()
    txt = raw.decode('utf-8')
    lines = txt.split('\n')
    if lines and lines[-1] == '':
        lines = lines[:-1]
    rows = len(lines)
    cols = max(len(l) for l in lines)
    allc = ''.join(lines)
    nonascii = sum(1 for b in raw if b > 0x7E)
    ctrl = sum(1 for b in raw if b < 0x20 and b != 0x0A)
    ink = sum(1 for c in allc if c != ' ') / len(allc) * 100
    print(f'{path}: {cols}x{rows} grid, {len(raw)} bytes, '
          f'non-ASCII bytes={nonascii}, control bytes={ctrl}, '
          f'distinct chars={len(set(allc))}, ink={ink:.1f}%')

    out = out or path.replace('.txt', '')
    F = 16
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', F)
    cw = font.getlength('M')
    asc, desc = font.getmetrics()
    ch = asc + desc
    img = Image.new('RGB', (int(cols * cw) + 8, rows * ch + 8), (0, 0, 0))
    d = ImageDraw.Draw(img)
    for y, line in enumerate(lines):
        d.text((4, 4 + y * ch), line, font=font, fill=(255, 255, 255))
    img.save(out + '-term.png')
    sq = img.resize((img.width, int(img.height * cw / ch)), Image.LANCZOS)
    sq.save(out + '-sq.png')
    print('wrote', out + '-term.png', 'and', out + '-sq.png')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
