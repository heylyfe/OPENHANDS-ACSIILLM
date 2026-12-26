#!/usr/bin/env python3
"""Experiment 004: Can the SAME pretrained AsciiNet weights produce decent shaded faces?

Experiment 002 found that AsciiNet (SamuelReeder/asciinet, step 20000) fails on
portraits: eyes, nose and mouth are not legible and shading is blotchy. This
experiment tests whether input cropping (face-filling vs full portrait) and
settings changes (focus, invert, background, gamma, contrast) — without any
retraining — can close the gap to the two reference targets.

Phases:
  1. Crop comparison: full portrait vs face-filling crop, widths 64/128/192/256,
     default settings (background=dark, invert=auto, focus=auto).
  2. Settings sweep on the face crop (Obama): focus {auto,off} x invert
     {auto,yes,no} x background {dark,light} at 128 and 192 cols.
  3. Preprocessing sweep on the face crop: gamma {0.6,0.8,1.0,1.3,1.6} and
     contrast stretch {1.0,1.3,1.6} at the best settings from phase 2.
  4. Validation: best settings applied to a second public portrait
     (side-lit Dietrich) to check generalization.

The neural net only consumes (background, invert, focus) as conditioning —
fill/local_contrast/edge_* are pipeline-only and have no effect on net output.
Gamma and contrast are applied as image preprocessing before inference.

Reproduce from the repo root (clone, venv and HF cache live outside the repo):

  HF_HOME=/path/to/hf-cache /path/to/text-to-ascii-ai/.venv/bin/python \
      experiments/asciinet-faces/run_faces.py \
      --clone /path/to/text-to-ascii-ai

No elevated privileges needed. No training, no network access required when
the HF cache is warm.
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clone", required=True, type=Path,
                    help="path to the text-to-ascii-ai clone (contains asciiart/ and ascii.py)")
    ap.add_argument("--samples", type=Path, default=here / "samples")
    ap.add_argument("--out", type=Path, default=here / "outputs")
    ap.add_argument("--crops", type=Path, default=here / "crops")
    ap.add_argument("--scale", type=int, default=2, help="integer upscale of ASCII renders")
    ap.add_argument("--phase", default="all",
                    choices=["all", "1", "2", "3", "4"],
                    help="run only one phase (default: all)")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def gamma_correct(img, gamma):
    """Apply gamma correction: out = in^(1/gamma). gamma>1 brightens midtones."""
    if gamma == 1.0:
        return img
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.power(arr, 1.0 / gamma)
    return Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8))


def contrast_stretch(img, factor):
    """Stretch contrast around the midpoint: out = (in - 0.5) * factor + 0.5."""
    if factor == 1.0:
        return img
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) * factor + 0.5
    return Image.fromarray((arr.clip(0, 1) * 255).astype(np.uint8))


def make_face_crop(img, box, name, out_dir):
    """Crop to box=(left, top, right, bottom) as fractions, save, return path."""
    w, h = img.size
    l, t, r, b = box
    crop = img.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
    path = out_dir / f"{name}.png"
    crop.save(path)
    return path, crop


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def load_font(size):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "/usr/share/fonts/dejavu/DejaVuSansMono.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def compare_panel(img_path, ascii_img, label, font):
    """Original photo (left) beside the ASCII render (right), same height, labeled."""
    from PIL import Image, ImageDraw
    orig = Image.open(img_path).convert("RGB")
    h = ascii_img.height
    orig = orig.resize((max(1, round(orig.width * h / orig.height)), h), Image.LANCZOS)
    pad, bar = 12, 30
    w = orig.width + ascii_img.width + pad * 3
    out = Image.new("RGB", (w, h + bar + pad), (24, 24, 24))
    d = ImageDraw.Draw(out)
    d.text((pad, 7), label, fill=(230, 230, 230), font=font)
    out.paste(orig, (pad, bar))
    out.paste(ascii_img.convert("RGB"), (pad * 2 + orig.width, bar))
    return out


def grid_panel(images, labels, font, cols=4, pad=8, bg=24):
    """Grid of labeled render thumbnails for quick visual comparison."""
    from PIL import Image, ImageDraw
    if not images:
        return None
    # scale all to same height
    H = 300
    scaled = []
    for im in images:
        w = max(1, round(im.width * H / im.height))
        scaled.append(im.convert("RGB").resize((w, H), Image.LANCZOS))
    ncol = min(cols, len(scaled))
    nrow = (len(scaled) + ncol - 1) // ncol
    colw = [0] * ncol
    for i, im in enumerate(scaled):
        colw[i % ncol] = max(colw[i % ncol], im.width)
    W = sum(colw) + pad * (ncol + 1)
    row_h = H + 24
    out = Image.new("RGB", (W, row_h * nrow + pad), (bg, bg, bg))
    d = ImageDraw.Draw(out)
    for i, (im, label) in enumerate(zip(scaled, labels)):
        r, c = divmod(i, ncol)
        x = pad + sum(colw[:c]) + pad * c
        y = pad + r * row_h
        d.text((x, y), label, fill=(230, 230, 230), font=font)
        out.paste(im, (x, y + 20))
    return out


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_one(net, img_path, opt, out_dir, stem, font, scale=2, save_compare=True):
    """Run one inference, save raw text + render + compare panel, return metrics."""
    from asciiart.core import grid_rows
    from PIL import Image

    img = Image.open(img_path)
    text = net.text(img_path, opt)
    lines = text.split("\n")
    actual_cols = max(len(l) for l in lines) if lines else 0
    cells = len(lines) * actual_cols
    ink = sum(len(l.replace(" ", "")) for l in lines)
    used = sorted(set(text) - {"\n"})
    ok = all(c == "\n" or 32 <= ord(c) <= 126 for c in text)

    (out_dir / f"{stem}.txt").write_text(text + "\n")
    render = net.png(img_path, opt, scale=scale)
    render.save(out_dir / f"{stem}_render.png")

    if save_compare:
        label = f"{stem} · {opt.cols}c x {len(lines)}r"
        compare_panel(img_path, render, label, font).save(
            out_dir / f"{stem}_compare.png")

    return {
        "stem": stem,
        "source": str(img_path.name),
        "cols": opt.cols,
        "rows": len(lines),
        "actual_cols": actual_cols,
        "cells": cells,
        "ink_fraction": round(ink / max(cells, 1), 4),
        "unique_chars": len(used),
        "chars_used": "".join(used),
        "all_printable_ascii": ok,
        "background": opt.background,
        "invert": opt.invert,
        "focus": opt.focus,
        "outputs": [f"{stem}.txt", f"{stem}_render.png"] + (
            [f"{stem}_compare.png"] if save_compare else []),
    }


def main():
    args = parse_args()
    clone = args.clone.resolve()
    sys.path.insert(0, str(clone))
    args.out.mkdir(parents=True, exist_ok=True)
    args.crops.mkdir(parents=True, exist_ok=True)

    import torch
    from asciiart.neural import HF_REPO, HF_REVISION, NeuralConverter
    from asciiart.pipeline import Options
    from PIL import Image

    t0 = time.perf_counter()
    net = NeuralConverter(device="cpu")
    load_s = time.perf_counter() - t0
    params = sum(p.numel() for p in net.model.parameters())
    print(f"weights: {HF_REPO}@{HF_REVISION[:12]} step={net.step} "
          f"params={params:,} load={load_s:.1f}s", flush=True)
    print(f"charset ({len(net.chars)}): {repr(net.chars)}", flush=True)
    print(f"torch {torch.__version__} threads={torch.get_num_threads()}", flush=True)

    font = load_font(14)
    metrics = {
        "model": {"repo": HF_REPO, "revision": HF_REVISION, "step": net.step,
                  "params": params, "charset": net.chars,
                  "charset_size": len(net.chars), "load_s": round(load_s, 2)},
        "hardware": {"cpu_count": __import__("os").cpu_count(),
                     "torch_version": torch.__version__,
                     "torch_num_threads": torch.get_num_threads(), "device": "cpu"},
        "runs": [],
    }

    # -- Samples -----------------------------------------------------------
    front_path = args.samples / "portrait_front.jpg"   # Obama, front, even light
    sidelit_path = args.samples / "portrait_sidelit.png"  # Dietrich, side-lit

    front_img = Image.open(front_path)
    sidelit_img = Image.open(sidelit_path)
    print(f"front: {front_img.size}, sidelit: {sidelit_img.size}", flush=True)

    # -- Face crops --------------------------------------------------------
    # Obama 1280x1599: face occupies roughly x=[0.27,0.73], y=[0.03,0.40]
    # Crop a bit wider to include full head + some neck/shoulder context.
    front_crop_path, front_crop = make_face_crop(
        front_img, (0.22, 0.02, 0.78, 0.45), "front_face", args.crops)
    # Dietrich 600x750: face fills most of frame; crop tight to head.
    sidelit_crop_path, sidelit_crop = make_face_crop(
        sidelit_img, (0.08, 0.02, 0.92, 0.82), "sidelit_face", args.crops)
    print(f"front crop: {front_crop.size}, sidelit crop: {sidelit_crop.size}",
          flush=True)

    DEFAULT = Options(cols=128)  # background=dark, invert=auto, focus=auto

    # =====================================================================
    # Phase 1: full portrait vs face-filling crop, default settings
    # =====================================================================
    if args.phase in ("all", "1"):
        print("\n=== Phase 1: full vs face crop, default settings ===", flush=True)
        for width in (64, 128, 192, 256):
            opt = replace(DEFAULT, cols=width)
            # Full portraits
            for name, path in (("front_full", front_path),
                               ("sidelit_full", sidelit_path)):
                stem = f"p1_{name}_{width}c"
                m = run_one(net, path, opt, args.out, stem, font, args.scale)
                metrics["runs"].append(m)
                print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                      f"chars={m['unique_chars']}", flush=True)
            # Face crops
            for name, path in (("front_face", front_crop_path),
                               ("sidelit_face", sidelit_crop_path)):
                stem = f"p1_{name}_{width}c"
                m = run_one(net, path, opt, args.out, stem, font, args.scale)
                metrics["runs"].append(m)
                print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                      f"chars={m['unique_chars']}", flush=True)

        # Contact sheet: face crop at all widths for quick comparison
        renders, labels = [], []
        for width in (64, 128, 192, 256):
            p = args.out / f"p1_front_face_{width}c_render.png"
            if p.exists():
                renders.append(Image.open(p))
                labels.append(f"face {width}c")
        sheet = grid_panel(renders, labels, font, cols=4)
        if sheet:
            sheet.save(args.out / "p1_front_face_widths.png")

    # =====================================================================
    # Phase 2: settings sweep on face crop (Obama), 128 and 192 cols
    # =====================================================================
    if args.phase in ("all", "2"):
        print("\n=== Phase 2: settings sweep on front face crop ===", flush=True)
        for width in (128, 192):
            for focus in ("auto", "off"):
                for invert in ("auto", "yes", "no"):
                    for bg in ("dark", "light"):
                        opt = Options(cols=width, background=bg,
                                      invert=invert, focus=focus)
                        stem = (f"p2_front_face_{width}c"
                                f"_bg{bg[0]}_inv{invert[:2]}_foc{focus[:2]}")
                        m = run_one(net, front_crop_path, opt, args.out, stem,
                                    font, args.scale, save_compare=False)
                        metrics["runs"].append(m)
                        print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                              f"chars={m['unique_chars']} "
                              f"set={m['chars_used'][:20]}", flush=True)

        # Contact sheet of all phase-2 variants at 128c
        renders, labels = [], []
        for focus in ("auto", "off"):
            for invert in ("auto", "yes", "no"):
                for bg in ("dark", "light"):
                    stem = (f"p2_front_face_128c"
                            f"_bg{bg[0]}_inv{invert[:2]}_foc{focus[:2]}")
                    p = args.out / f"{stem}_render.png"
                    if p.exists():
                        renders.append(Image.open(p))
                        labels.append(f"{bg}/{invert}/{focus}")
        sheet = grid_panel(renders, labels, font, cols=4)
        if sheet:
            sheet.save(args.out / "p2_settings_grid_128c.png")

    # =====================================================================
    # Phase 3: preprocessing sweep (gamma, contrast) on face crop
    # =====================================================================
    if args.phase in ("all", "3"):
        print("\n=== Phase 3: gamma/contrast preprocessing sweep ===", flush=True)
        # Use a middle-ground setting: dark bg, auto invert, focus off
        # (focus=off shown in phase 2 to preserve facial shading)
        base_opt = Options(cols=192, background="dark", invert="auto", focus="off")

        # Gamma sweep
        for gamma in (0.6, 0.8, 1.0, 1.3, 1.6):
            img = gamma_correct(front_crop, gamma)
            gp = args.crops / f"front_face_g{gamma}.png"
            img.save(gp)
            for width in (128, 192):
                opt = replace(base_opt, cols=width)
                stem = f"p3_front_face_{width}c_g{gamma}"
                m = run_one(net, gp, opt, args.out, stem, font, args.scale,
                            save_compare=False)
                m["gamma"] = gamma
                metrics["runs"].append(m)
                print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                      f"chars={m['unique_chars']}", flush=True)

        # Contrast sweep
        for cf in (1.0, 1.3, 1.6, 2.0):
            img = contrast_stretch(front_crop, cf)
            cp = args.crops / f"front_face_c{cf}.png"
            img.save(cp)
            for width in (128, 192):
                opt = replace(base_opt, cols=width)
                stem = f"p3_front_face_{width}c_c{cf}"
                m = run_one(net, cp, opt, args.out, stem, font, args.scale,
                            save_compare=False)
                m["contrast"] = cf
                metrics["runs"].append(m)
                print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                      f"chars={m['unique_chars']}", flush=True)

        # Combined: best-guess gamma + contrast
        for gamma, cf in ((1.3, 1.3), (1.6, 1.3), (1.3, 1.6), (0.8, 1.6)):
            img = gamma_correct(front_crop, gamma)
            img = contrast_stretch(img, cf)
            cp = args.crops / f"front_face_g{gamma}_c{cf}.png"
            img.save(cp)
            for width in (128, 192, 256):
                opt = replace(base_opt, cols=width)
                stem = f"p3_front_face_{width}c_g{gamma}_c{cf}"
                m = run_one(net, cp, opt, args.out, stem, font, args.scale,
                            save_compare=False)
                m["gamma"] = gamma
                m["contrast"] = cf
                metrics["runs"].append(m)
                print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                      f"chars={m['unique_chars']}", flush=True)

        # Contact sheet: gamma variants at 192c
        renders, labels = [], []
        for gamma in (0.6, 0.8, 1.0, 1.3, 1.6):
            p = args.out / f"p3_front_face_192c_g{gamma}_render.png"
            if p.exists():
                renders.append(Image.open(p))
                labels.append(f"gamma={gamma}")
        for cf in (1.0, 1.3, 1.6, 2.0):
            p = args.out / f"p3_front_face_192c_c{cf}_render.png"
            if p.exists():
                renders.append(Image.open(p))
                labels.append(f"contrast={cf}")
        sheet = grid_panel(renders, labels, font, cols=3)
        if sheet:
            sheet.save(args.out / "p3_preprocessing_grid_192c.png")

    # =====================================================================
    # Phase 4: validation on second portrait (side-lit Dietrich)
    # =====================================================================
    if args.phase in ("all", "4"):
        print("\n=== Phase 4: validation on side-lit portrait ===", flush=True)
        # Apply the same settings matrix to the side-lit face crop
        for width in (128, 192, 256):
            for focus in ("auto", "off"):
                for invert in ("auto", "yes"):
                    opt = Options(cols=width, background="dark",
                                  invert=invert, focus=focus)
                    stem = (f"p4_sidelit_face_{width}c"
                            f"_inv{invert[:2]}_foc{focus[:2]}")
                    m = run_one(net, sidelit_crop_path, opt, args.out, stem,
                                font, args.scale)
                    metrics["runs"].append(m)
                    print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                          f"chars={m['unique_chars']}", flush=True)

        # Also try gamma/contrast on side-lit
        for gamma, cf in ((1.0, 1.0), (1.3, 1.3), (1.6, 1.6)):
            img = gamma_correct(sidelit_crop, gamma)
            img = contrast_stretch(img, cf)
            cp = args.crops / f"sidelit_face_g{gamma}_c{cf}.png"
            img.save(cp)
            for width in (192, 256):
                opt = Options(cols=width, background="dark",
                              invert="auto", focus="off")
                stem = f"p4_sidelit_face_{width}c_g{gamma}_c{cf}"
                m = run_one(net, cp, opt, args.out, stem, font, args.scale)
                m["gamma"] = gamma
                m["contrast"] = cf
                metrics["runs"].append(m)
                print(f"  {stem}: {m['rows']}r ink={m['ink_fraction']:.1%} "
                      f"chars={m['unique_chars']}", flush=True)

        # Contact sheet for phase 4
        renders, labels = [], []
        for width in (128, 192, 256):
            for focus in ("auto", "off"):
                p = args.out / f"p4_sidelit_face_{width}c_inau_foc{focus[:2]}_render.png"
                if p.exists():
                    renders.append(Image.open(p))
                    labels.append(f"{width}c focus={focus}")
        sheet = grid_panel(renders, labels, font, cols=3)
        if sheet:
            sheet.save(args.out / "p4_sidelit_grid.png")

    # -- Write metrics -----------------------------------------------------
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nwrote {args.out / 'metrics.json'} "
          f"({len(metrics['runs'])} runs)", flush=True)


if __name__ == "__main__":
    main()
