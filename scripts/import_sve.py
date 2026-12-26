#!/usr/bin/env python3
"""Import line art from the pinned SVE dataset.

Dataset: p-hoep/ascii-art-sve-10k, revision 6a4f4b75..., CC BY-NC 4.0
(see experiments/sve-audit/README.md for the audit and the checksum).

Only original (non-augmented) drawings that use printable ASCII and fit the
canvas are imported. SVE's ``description`` column is used as the source
caption (``caption_source: sve_description``); curated sidecar captions in
``data/sources/lineart/captions.jsonl`` still win over it. Pass
``--caption-vlm`` to draft captions with the local VLM instead; those are
flagged for review. Use ``--all --min-quality 0 --canvas 64x32`` for the full
12,122-original research-only import.

Usage:
    python scripts/import_sve.py --limit 12
    python scripts/import_sve.py --ids asciitune_6184 apehex_3178
    python scripts/import_sve.py --limit 6 --caption-vlm
    python scripts/import_sve.py --all --min-quality 0 --canvas 64x32

The manifest row id is ``lineart_sve_<dataset id>``, so a specific drawing can be
re-imported on a clean checkout with ``--ids``. The pinned revision and the
dataset id are stored on every row, and curated captions live in
``data/sources/lineart/captions.jsonl`` keyed by that id. Those rows are
marked ``research_only`` (non-redistributable) and must stay out of git.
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


def select_candidates(
    rows: list[dict],
    *,
    min_quality: int = 4,
    max_width: int = 80,
    max_height: int = 40,
    ids: list[str] | None = None,
) -> list[dict]:
    """Pick original drawings that fit the canvas, by rating then size.

    When ``ids`` is given only those SVE dataset ids are kept and the rating
    floor is ignored: an explicit list is a curation decision.
    """
    wanted = set(ids) if ids else None
    originals: dict[str, dict] = {}
    for row in rows:
        if row.get("augmentation") != "original":
            continue
        originals.setdefault(row["ascii_art"], row)
    candidates: list[dict] = []
    for art, row in originals.items():
        score = int(row.get("quality_score") or 0)
        if wanted is None and score < min_quality:
            continue
        if wanted is not None and row.get("id") not in wanted:
            continue
        if not all(ch == "\n" or " " <= ch <= "~" for ch in art):
            continue
        lines = art.split("\n")
        if len(lines) > max_height or any(len(line) > max_width for line in lines):
            continue
        candidates.append(row)
    candidates.sort(key=lambda r: (-int(r.get("quality_score") or 0), -len(r["ascii_art"])))
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", default=str(ROOT / "data/sve-train.parquet"))
    parser.add_argument("--out", default=str(ROOT / "data/sve_lineart"))
    parser.add_argument("--manifest", default=str(ROOT / "data/sources/manifest.jsonl"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--all", action="store_true", help="import every matching original (ignores --limit)")
    parser.add_argument("--min-quality", type=int, default=4, help="dataset rating floor (0-5)")
    parser.add_argument("--canvas", default="80x40", help="max canvas as WxH")
    parser.add_argument("--caption-vlm", action="store_true", help="draft captions with the local VLM (flagged)")
    parser.add_argument("--ids", nargs="*", default=None,
                        help="import only these SVE dataset ids (e.g. asciitune_6184)")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    parquet = download_parquet(Path(args.parquet))
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise SystemExit(f"checksum mismatch for {parquet}: {digest}")
    width, height = (int(v) for v in args.canvas.lower().split("x"))

    columns = ["id", "ascii_art", "augmentation", "quality_score", "category", "source", "description"]
    rows = pq.read_table(parquet, columns=columns).to_pylist()
    candidates = select_candidates(
        rows,
        min_quality=args.min_quality,
        max_width=width,
        max_height=height,
        ids=args.ids,
    )
    print(f"{len(candidates):,} candidates fit {width}x{height}"
          + (f" for ids {len(args.ids)}" if args.ids else f" with rating >= {args.min_quality}"))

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
    selected = candidates if (args.ids or args.all) else candidates[: args.limit]
    for row in selected:
        art = row["ascii_art"]
        score = int(row.get("quality_score") or 0)
        sve_id = str(row["id"])
        item_id = f"lineart_sve_{sve_id}"
        text = safe_ascii(art)
        path = out_dir / f"{item_id}.txt"
        path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        description = " ".join(str(row.get("description") or "").split()) or None
        caption = description
        caption_source = "sve_description" if description else None
        provider = caption_source
        caption_state = "source_description" if description else "missing"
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
                caption_source = "vlm"
                caption_state = "vlm_draft"
        try:
            rel_path = str(path.relative_to(ROOT))
        except ValueError:
            rel_path = str(path)
        manifest.upsert(
            SourceItem(
                id=item_id,
                path=rel_path,
                category="line_art",
                kind="ascii",
                license="research_only",
                license_url=LICENSES["research_only"]["url"],
                attribution="p-hoep/ascii-art-sve-10k (CC BY-NC 4.0)",
                source_url=DATASET_URL,
                rendering_mode="line_art",
                caption=caption,
                caption_source=caption_source,
                notes=f"SVE rating {score}/5",
                extra={
                    "sve_id": sve_id,
                    "sve_quality": score,
                    "sve_category": row.get("category"),
                    "sve_source": row.get("source"),
                    "sve_description": row.get("description"),
                    "dataset_revision": REVISION,
                    "dataset_url": DATASET_URL,
                    "rows": len(text.split("\n")),
                    "cols": max(len(line) for line in text.split("\n")),
                    "caption_state": caption_state,
                    "caption_provider": provider,
                },
            )
        )
        written += 1
    manifest.save()
    print(
        f"imported {written} artworks to {out_dir} "
        f"(captions: {'vlm draft' if args.caption_vlm else 'SVE descriptions'})"
    )
    print("Non-commercial licence: these rows are marked research_only and must not be redistributed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
