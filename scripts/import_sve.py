#!/usr/bin/env python3
"""Import line art from the pinned SVE dataset.

Dataset: p-hoep/ascii-art-sve-10k, revision 6a4f4b75..., CC BY-NC 4.0
(see experiments/sve-audit/README.md for the audit and the checksum).

Only original (non-augmented) drawings that use printable ASCII and fit the
canvas are imported. Captions are *not* invented: SVE has no captions. Rows are
registered with ``caption_state: missing`` and stay out of the exported dataset
until a caption exists. Pass ``--caption-vlm`` to draft captions by rendering
each drawing and asking the local VLM; those are flagged for review.

Usage:
    python scripts/import_sve.py --limit 12
    python scripts/import_sve.py --limit 6 --caption-vlm
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.ascii_art import safe_ascii  # noqa: E402
from asciigpt.sources import LICENSES, SourceItem, SourceManifest  # noqa: E402

REVISION = "6a4f4b75df9cf6457de8c8314a328ba040e8999c"
URL = (
    f"https://huggingface.co/datasets/p-hoep/ascii-art-sve-10k/resolve/{REVISION}/"
    "data/train-00000-of-00001.parquet"
)
EXPECTED_SHA = "ad30e514350d30058aad0af5f81bd57327ca49be1abac10930defe9c37e959f4"
DATASET_URL = "https://huggingface.co/datasets/p-hoep/ascii-art-sve-10k"


def download_parquet(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    urlretrieve(URL, path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", default=str(ROOT / "data/sve-train.parquet"))
    parser.add_argument("--out", default=str(ROOT / "data/sve_lineart"))
    parser.add_argument("--manifest", default=str(ROOT / "data/sources/manifest.jsonl"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--min-quality", type=int, default=4, help="dataset rating floor (0-5)")
    parser.add_argument("--canvas", default="80x40", help="max canvas as WxH")
    parser.add_argument("--caption-vlm", action="store_true", help="draft captions with the local VLM (flagged)")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    parquet = download_parquet(Path(args.parquet))
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise SystemExit(f"checksum mismatch for {parquet}: {digest}")
    width, height = (int(v) for v in args.canvas.lower().split("x"))

    rows = pq.read_table(parquet, columns=["ascii_art", "augmentation", "quality_score"]).to_pylist()
    originals = {
        row["ascii_art"]: int(row["quality_score"] or 0)
        for row in rows
        if row["augmentation"] == "original"
    }
    candidates = []
    for art, score in originals.items():
        if score < args.min_quality:
            continue
        if not all(ch == "\n" or " " <= ch <= "~" for ch in art):
            continue
        lines = art.split("\n")
        if len(lines) > height or any(len(line) > width for line in lines):
            continue
        candidates.append((score, art))
    candidates.sort(key=lambda item: (-item[0], -len(item[1])))
    print(f"{len(originals):,} originals, {len(candidates):,} fit {width}x{height} with rating >= {args.min_quality}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = SourceManifest(args.manifest, ROOT)

    captioner = None
    if args.caption_vlm:
        from asciigpt.captions.vlm import VlmCaptioner

        captioner = VlmCaptioner()
        if not captioner.available():
            raise SystemExit("VLM captioning requested but transformers/torch are unavailable")

    written = 0
    for index, (score, art) in enumerate(candidates[: args.limit]):
        item_id = f"lineart_sve_{index:05d}"
        text = safe_ascii(art)
        path = out_dir / f"{item_id}.txt"
        path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        caption = None
        provider = None
        if captioner is not None:
            from PIL import Image

            from asciigpt.ascii_art import glyph_image
            from asciigpt.captions.base import CaptionContext
            from asciigpt.imaging import image_stats

            image = __import__("numpy").asarray(glyph_image(text, size=8).convert("RGB"))
            context = CaptionContext(
                item=SourceItem(id=item_id, path=str(path), category="line_art", license="research_only"),
                image=image, category="line_art", repo_root=ROOT, stats=image_stats(image),
            )
            result = captioner.caption(context)
            if result:
                caption, provider = result.text, result.provider
        manifest.upsert(
            SourceItem(
                id=item_id,
                path=str(path.relative_to(ROOT)),
                category="line_art",
                kind="ascii",
                license="research_only",
                license_url=LICENSES["research_only"]["url"],
                attribution="p-hoep/ascii-art-sve-10k (CC BY-NC 4.0)",
                source_url=DATASET_URL,
                rendering_mode="line_art",
                caption=caption,
                notes=f"SVE rating {score}/5",
                extra={
                    "sve_quality": score,
                    "rows": len(text.split("\n")),
                    "cols": max(len(line) for line in text.split("\n")),
                    "caption_state": "vlm_draft" if caption else "missing",
                    "caption_provider": provider,
                },
            )
        )
        written += 1
    manifest.save()
    print(f"imported {written} artworks to {out_dir} (captions: {'vlm draft' if args.caption_vlm else 'none'})")
    print("Non-commercial licence: these rows are marked research_only and must not be redistributed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
