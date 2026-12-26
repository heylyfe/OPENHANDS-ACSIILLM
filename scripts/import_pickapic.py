#!/usr/bin/env python3
"""Import the Pickapic ASCII art dataset into the captioned source manifest.

Dataset: wendlerc/pickapic-ascii-art-small, pinned revision
``91f84f172bf3b8ed05fd70fe95c910a6fcd2d9bc`` (10,000 rows; parquet SHA-256
``ed3dd5c6...``). The Hugging Face card declares no licence, so the rows are
marked ``research_only`` (non-redistributable) and both the revision and the
missing licence are recorded in provenance. The source image URL in each row is
kept as provenance but images are not downloaded; only extracted ASCII text is
written under ``data/sources/pickapic/ascii/`` which stays out of git.

Quality checks applied before import:
- caption non-empty, 6-90 words (matches validator), no placeholder phrases,
  and no unsupported/explicit-content keywords;
- artwork printable ASCII only, 4-120 rows, max width 200 columns;
- exact duplicate ASCII artwork is rejected (first occurrence kept);
- at least 2% non-space ink.

Usage:
    python scripts/import_pickapic.py
    python scripts/import_pickapic.py --limit 100 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.sources import LICENSES, SourceItem, SourceManifest  # noqa: E402
from asciigpt.quality.validator import BLOCKED_CAPTION_PATTERNS, PLACEHOLDER_TOKENS  # noqa: E402

DATASET_ID = "wendlerc/pickapic-ascii-art-small"
REVISION = "91f84f172bf3b8ed05fd70fe95c910a6fcd2d9bc"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
URL = f"{DATASET_URL}/resolve/{REVISION}/pickapic-ascii-train.parquet"
EXPECTED_SHA = "ed3dd5c6e53175d8190be44c976bbf8b0ccdead86ecee8427556fc43ed05ffea"
LICENCE_NOTE = "not stated by uploader; research use only, not redistributable"
ATTRIBUTION = f"{DATASET_ID} (licence {LICENCE_NOTE})"

MIN_CAPTION_WORDS = 6
MAX_CAPTION_WORDS = 90
MAX_WIDTH = 200
MIN_ROWS = 4
MAX_ROWS = 120
MIN_INK_RATIO = 0.02

_UNSAFE_CAPTION_RE = re.compile(
    r"\b(nude|naked|sex|sexual|sexually|slutty|porn|pornographic|nsfw|erotic|breast|breasts|boob|boobs|"
    r"penis|vagina|orgasm|fuck|fucked|fucking|shit|shitty|cunt|dick|cock|pussy|whore|rape|raped|"
    r"nigger|nigga|faggot|retard)\b",
    re.IGNORECASE,
)


def download_parquet(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    urlretrieve(URL, path)
    return path


def normalize_art(text: str) -> str:
    art = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in art.split("\n")).strip("\n")


def select_rows(
    rows: list[dict],
    *,
    max_width: int = MAX_WIDTH,
    max_height: int = MAX_ROWS,
) -> tuple[list[dict], Counter]:
    """Filter raw Pickapic rows and return (accepted rows with index, rejection counts)."""
    accepted: list[dict] = []
    rejected: Counter = Counter()
    seen_art: set[str] = set()
    for index, row in enumerate(rows):
        caption = " ".join(str(row.get("caption") or "").split())
        art = normalize_art(row.get("asciiart") or "")
        reasons: list[str] = []
        if not caption:
            reasons.append("caption_missing")
        else:
            words = len(caption.split())
            if words < MIN_CAPTION_WORDS:
                reasons.append("caption_too_short")
            elif words > MAX_CAPTION_WORDS:
                reasons.append("caption_too_long")
            lowered = caption.lower()
            if any(token in lowered for token in PLACEHOLDER_TOKENS + BLOCKED_CAPTION_PATTERNS):
                reasons.append("caption_placeholder")
            if _UNSAFE_CAPTION_RE.search(caption):
                reasons.append("caption_unsafe")
        if not art.strip():
            reasons.append("empty_art")
        else:
            if any(not (ch == "\n" or " " <= ch <= "~") for ch in art):
                reasons.append("non_printable_ascii")
            lines = art.split("\n")
            width = max((len(line) for line in lines), default=0)
            if width > max_width:
                reasons.append("too_wide")
            if len(lines) < MIN_ROWS:
                reasons.append("too_few_rows")
            if len(lines) > max_height:
                reasons.append("too_many_rows")
            nonspace = sum(ch != " " and ch != "\n" for ch in art)
            if nonspace / max(len(art), 1) < MIN_INK_RATIO:
                reasons.append("too_little_ink")
            if art in seen_art:
                reasons.append("duplicate_art")
        if reasons:
            for reason in reasons:
                rejected[reason] += 1
            rejected["rejected_rows"] += 1
            continue
        seen_art.add(art)
        accepted.append({"index": index, "caption": caption, "art": art, "row": row})
    rejected["accepted_rows"] = len(accepted)
    return accepted, rejected


def import_rows(
    accepted: list[dict],
    *,
    manifest: SourceManifest,
    out_dir: Path,
    repo_root: Path = ROOT,
    licence_note: str = LICENCE_NOTE,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for entry in accepted:
        index = int(entry["index"])
        row = entry["row"]
        item_id = f"pickapic_{index:05d}"
        path = out_dir / f"{item_id}.txt"
        art = entry["art"]
        path.write_text(art + "\n", encoding="utf-8")
        lines = art.split("\n")
        url = str(row.get("url") or "")
        uid = str(row.get("best_image_uid") or "")
        try:
            rel = str(path.relative_to(repo_root))
        except ValueError:
            rel = str(path)
        manifest.upsert(
            SourceItem(
                id=item_id,
                path=rel,
                category="line_art",
                kind="ascii",
                license="research_only",
                license_url=LICENSES["research_only"]["url"],
                attribution=ATTRIBUTION,
                source_url=url or DATASET_URL,
                rendering_mode="line_art",
                caption=entry["caption"],
                caption_source="source_caption",
                notes=f"Pickapic ASCII row {index}; licence {licence_note}",
                extra={
                    "pickapic_row": index,
                    "pickapic_image_uid": uid,
                    "pickapic_image_url": url,
                    "dataset_id": DATASET_ID,
                    "dataset_revision": REVISION,
                    "dataset_url": DATASET_URL,
                    "dataset_sha256": EXPECTED_SHA,
                    "source_license": licence_note,
                    "rows": len(lines),
                    "cols": max(len(line) for line in lines),
                    "caption_state": "source_caption",
                    "caption_provider": "source_caption",
                },
            )
        )
        written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", default=str(ROOT / "data/raw/pickapic-ascii-train.parquet"))
    parser.add_argument("--out", default=str(ROOT / "data/sources/pickapic/ascii"))
    parser.add_argument("--manifest", default=str(ROOT / "data/sources/manifest.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    parquet = download_parquet(Path(args.parquet))
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise SystemExit(f"checksum mismatch for {parquet}: {digest}")
    rows = pq.read_table(parquet, columns=["caption", "asciiart", "best_image_uid", "url"]).to_pylist()
    if args.limit is not None:
        rows = rows[: args.limit]
    accepted, rejected = select_rows(rows)
    print(f"scanned {len(rows):,} rows; accepted {len(accepted):,}")
    print("rejections:", ", ".join(f"{key}={value}" for key, value in sorted(rejected.items()) if key != "accepted_rows"))
    if args.dry_run:
        return 0
    manifest = SourceManifest(args.manifest, ROOT)
    written = import_rows(accepted, manifest=manifest, out_dir=Path(args.out), repo_root=ROOT)
    manifest.save()
    print(f"imported {written:,} captioned ASCII artworks to {args.out}")
    print(f"Licence: {LICENCE_NOTE}. Rows are research_only and stay out of git.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
