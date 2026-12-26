#!/usr/bin/env python3
"""Import existing ASCII artwork as line-art rows.

Scans a directory of .txt artworks, reads an optional sidecar caption
(``<name>.caption.txt`` or an entry in ``captions.jsonl`` next to the files),
and registers each file in the source manifest so the generation pipeline can
pass it through the ``lineart_human`` converter.

Line art has no source image, so captions must be curated: artwork cannot be
captioned reliably from its own text. Files without a caption are registered
with ``caption_state: missing`` and will be rejected by validation until a
caption is written.

Usage:
    python scripts/import_lineart.py data/human_lineart --license project_authored
    python scripts/import_lineart.py path/to/art --license research_only --attribution "SVE dataset"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.ascii_art import safe_ascii  # noqa: E402
from asciigpt.sources import LICENSES, SourceItem, SourceManifest  # noqa: E402
from asciigpt.utils import read_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--manifest", default=str(ROOT / "data/sources/manifest.jsonl"))
    parser.add_argument("--category", default="line_art")
    parser.add_argument("--license", default="project_authored", choices=sorted(LICENSES))
    parser.add_argument("--attribution", default="Authored for this project")
    parser.add_argument("--source-url", default=None)
    parser.add_argument("--id-prefix", default="lineart")
    args = parser.parse_args()

    directory = Path(args.directory)
    if not directory.exists():
        raise SystemExit(f"no such directory: {directory}")
    manifest = SourceManifest(args.manifest, ROOT)
    captions = {record["id"]: record.get("caption", "") for record in read_jsonl(directory / "captions.jsonl")}

    added = 0
    for path in sorted(directory.glob("*.txt")):
        if path.name.endswith(".caption.txt"):
            continue
        item_id = f"{args.id_prefix}_{path.stem}"
        sidecar = path.with_name(path.stem + ".caption.txt")
        caption = captions.get(item_id) or (sidecar.read_text().strip() if sidecar.exists() else "")
        text = safe_ascii(path.read_text(encoding="utf-8"))
        width = max((len(line) for line in text.split("\n")), default=0)
        manifest.upsert(
            SourceItem(
                id=item_id,
                path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                category=args.category,
                kind="ascii",
                license=args.license,
                license_url=LICENSES[args.license]["url"],
                attribution=args.attribution,
                source_url=args.source_url,
                rendering_mode="line_art",
                notes=caption or None,
                caption=caption or None,
                extra={
                    "rows": len(text.split("\n")),
                    "cols": width,
                    "caption_state": "curated" if caption else "missing",
                },
            )
        )
        added += 1
        print(f"{'captioned' if caption else 'NO CAPTION':<11} {item_id:<40} {width}x{len(text.split(chr(10)))}")
    manifest.save()
    print(f"\n{added} artworks registered in {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
