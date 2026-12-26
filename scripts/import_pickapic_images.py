#!/usr/bin/env python3
"""Pair imported Pickapic ASCII rows with their source images (pinned).

The ASCII targets come from the already imported ``wendlerc/pickapic-ascii-art-small``
rows (pinned revision ``91f84f172bf3b8ed05fd70fe95c910a6fcd2d9bc``). Their S3 image
URLs now return 403, so this importer reads the matching JPEGs from the pinned
``pickapic-anonymous/pickapic_v1`` parquet shards at revision
``8e69b58d729339cb7771133c70ee18b527fd4ae3``. Only the parquet columns needed for
the match and the two JPEG columns are read, with HTTP range requests.

Licence: neither uploader states a licence for the images; rows are marked
``research_only`` (non-redistributable) and both revisions are stored in the
provenance of every new accepted row. Held-out line-art ids are skipped so the
untouched split stays clean.

Usage:
    python scripts/import_pickapic_images.py --index data/raw/pickapic_v1_uid_index.json
    python scripts/import_pickapic_images.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.quality.metrics import text_metrics  # noqa: E402
from asciigpt.utils import now_iso  # noqa: E402

DATASET_ID = "pickapic-anonymous/pickapic_v1"
REVISION = "8e69b58d729339cb7771133c70ee18b527fd4ae3"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
ASCII_DATASET_ID = "wendlerc/pickapic-ascii-art-small"
ASCII_REVISION = "91f84f172bf3b8ed05fd70fe95c910a6fcd2d9bc"
LICENCE_NOTE = "not stated by uploader; research use only, not redistributable"
ATTRIBUTION = (
    f"{ASCII_DATASET_ID} + {DATASET_ID} "
    f"(licence {LICENCE_NOTE}; revisions {ASCII_REVISION[:12]}/{REVISION[:12]})"
)

# Keyword rules used to tag the Pickapic prompts as portrait, object or shading.
# They only choose the style token; the target ASCII artwork is unchanged.
PORTRAIT_WORDS = (
    "portrait", "selfie", "face", "headshot", "man", "men", "woman", "women",
    "girl", "boy", "person", "people", "human", "lady", "gentleman", "guy",
    "child", "baby", "kid", "character", "warrior", "knight", "princess",
    "prince", "king", "queen", "wizard", "witch", "soldier", "samurai", "ninja",
    "pirate", "astronaut", "scientist", "doctor", "chef", "robot", "android",
    "cyborg", "angel", "demon", "vampire", "zombie", "hero", "heroine",
    "villager", "elder", "monk", "priest", "nun", "clown", "jester", "fairy",
    "elf", "dwarf", "orc", "goblin", "alien", "superhero", "batman", "superman",
    "anime", "manga", "girlfriend", "boyfriend", "couple", "friends", "family",
    "mother", "father", "sister", "brother", "daughter", "son", "artist",
    "painter", "musician", "singer", "dancer", "athlete", "player", "officer",
    "captain", "pilot", "nurse", "teacher", "student", "worker", "farmer",
    "fisherman", "hunter", "rider", "jockey", "cowboy", "cowgirl", "indian",
    "native", "viking", "gladiator", "emperor", "empress", "pharaoh",
    "president", "politician", "celebrity", "actor", "actress", "model",
    "bride", "groom", "grandma", "grandfather", "grandmother", "grandpa",
)
OBJECT_WORDS = (
    "object", "bottle", "chair", "table", "desk", "lamp", "clock", "book",
    "cup", "mug", "teapot", "vase", "bowl", "plate", "spoon", "fork", "knife",
    "sword", "dagger", "shield", "helmet", "armor", "armour", "crown", "ring",
    "necklace", "watch", "phone", "computer", "laptop", "keyboard", "camera",
    "car", "truck", "bus", "train", "airplane", "plane", "ship", "boat",
    "motorcycle", "bicycle", "bike", "vehicle", "rocket", "spaceship", "house",
    "building", "tower", "castle", "bridge", "lighthouse", "windmill", "cabin",
    "cottage", "temple", "church", "mosque", "cathedral", "pyramid", "tree",
    "flower", "rose", "sunflower", "mushroom", "cactus", "plant", "fruit",
    "apple", "banana", "orange", "strawberry", "cherry", "watermelon",
    "pineapple", "hamburger", "pizza", "cake", "donut", "coffee", "cocktail",
    "guitar", "violin", "piano", "drum", "trumpet", "harp", "toy", "doll",
    "teddy", "bear", "cat", "dog", "wolf", "fox", "lion", "tiger", "elephant",
    "horse", "bird", "owl", "eagle", "butterfly", "fish", "shark", "whale",
    "dragon", "dinosaur", "skull", "mask", "hat", "shoe", "boot", "dress",
    "coat", "jacket", "bag", "backpack", "umbrella", "key", "lock", "candle",
    "lantern", "mirror", "painting", "statue", "sculpture", "gem", "diamond",
    "crystal", "ball", "telescope", "microscope", "globe", "map", "compass",
    "anchor", "gear", "wrench", "hammer", "tool", "chest", "treasure",
    "trophy", "medal", "coin", "dollar", "money",
)
_PORTRAIT_SET = set(PORTRAIT_WORDS)
_OBJECT_SET = set(OBJECT_WORDS)

STYLE_TO_CATEGORY = {
    "portrait": "face",
    "object": "general_object",
    "shading": "detailed_shading",
}


def classify_pickapic_style(caption: str) -> str:
    """Return ``portrait``, ``object`` or ``shading`` for a Pickapic prompt."""
    import re

    words = set(re.findall(r"[a-z]+", (caption or "").lower()))
    if words & _PORTRAIT_SET:
        return "portrait"
    if words & _OBJECT_SET:
        return "object"
    return "shading"


class HTTPRangeFile(io.RawIOBase):
    """Read-only seekable HTTP file using Range requests (no extra packages)."""

    def __init__(self, url: str, timeout: int = 120):
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            self.url = response.geturl()
            self.size = int(response.headers["Content-Length"])
        self.timeout = timeout
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = int(offset)
        elif whence == 1:
            self.pos += int(offset)
        else:
            self.pos = self.size + int(offset)
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.pos
        if size <= 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + size) - 1
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            data = response.read()
        self.pos += len(data)
        return data


def load_pickapic_uid_map(dataset_path: Path) -> dict[str, dict[str, Any]]:
    """Map Pickapic image UIDs to imported line-art accepted rows."""
    mapping: dict[str, dict[str, Any]] = {}
    with dataset_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("category") != "line_art":
                continue
            provenance = row.get("provenance") or {}
            url = str(provenance.get("source_url") or "")
            if "text-to-image-human-preferences" not in url:
                continue
            uid = os.path.basename(url).rsplit(".", 1)[0]
            if uid:
                mapping[uid] = row
    return mapping


def choose_hits(
    hits: list[dict[str, Any]], uid_map: dict[str, dict[str, Any]], held_ids: set[str]
) -> list[dict[str, Any]]:
    """Keep hits that map to a non-held-out imported Pickapic ASCII row."""
    chosen: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    seen_ascii: set[str] = set()
    for hit in hits:
        uid = str(hit.get("uid") or "")
        ascii_row = uid_map.get(uid)
        if not uid or ascii_row is None or uid in seen_uids:
            continue
        accepted_id = str(ascii_row.get("id") or "")
        if accepted_id in held_ids or str(hit.get("accepted_id") or "") in held_ids:
            continue
        if accepted_id in seen_ascii:
            continue
        seen_uids.add(uid)
        seen_ascii.add(accepted_id)
        chosen.append({**hit, "ascii_row": ascii_row})
    return chosen


def build_image_row(
    hit: dict[str, Any],
    *,
    image_rel: str,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build one accepted JSONL row for a Pickapic image/ASCII pair."""
    ascii_row = hit["ascii_row"]
    art = str(ascii_row.get("ascii_output") or "")
    lines = art.split("\n")
    caption = str(ascii_row.get("caption") or "").strip()
    style = classify_pickapic_style(caption)
    category = STYLE_TO_CATEGORY[style]
    uid = str(hit.get("uid") or "")
    ascii_id = str(ascii_row.get("id") or "")
    row_id = "pickapic_img_" + (ascii_id.replace("lineart_", "") or uid[:12])
    metrics = text_metrics(art)
    metrics.setdefault("findings", [])
    return {
        "id": row_id,
        "category": category,
        "caption": caption,
        "ascii_output": art,
        "source": "pickapic_image_pair",
        "rendering_mode": "line_art",
        "width": len(lines[0]) if lines else 0,
        "height": len(lines),
        "quality_score": None,
        "source_image": image_rel,
        "style": style,
        "converter": "pickapic_ascii",
        "converter_config_hash": "pickapic_v1",
        "caption_provider": "source_caption",
        "license": "research_only",
        "license_url": None,
        "attribution": ATTRIBUTION,
        "charset": "ascii_printable",
        "cell_aspect": 2.0,
        "metrics": metrics,
        "created_at": created_at or now_iso(),
        "provenance": {
            "source_item_id": row_id,
            "source_url": str((ascii_row.get("provenance") or {}).get("source_url") or ""),
            "commons_title": None,
            "crop": {},
            "converter_metadata": {
                "source_file": f"data/sources/pickapic/ascii/{(ascii_row.get('provenance') or {}).get('source_item_id', '')}.txt",
                "rows": len(lines),
                "cols": max((len(line) for line in lines), default=0),
                "unknown_chars": [],
                "imported": True,
            },
            "caption_attributes": {},
            "caption_notes": "",
            "ink_polarity": "light_on_dark",
            "requested_cols": 100,
            "pickapic_ascii_id": ascii_id,
            "pickapic_ascii_source_item_id": (ascii_row.get("provenance") or {}).get("source_item_id"),
            "pickapic_image_uid": uid,
            "pickapic_v1_dataset": DATASET_ID,
            "pickapic_v1_revision": REVISION,
            "pickapic_v1_shard": hit.get("shard"),
            "pickapic_v1_row": hit.get("row_idx"),
            "pickapic_v1_match_col": hit.get("match_col"),
            "pickapic_v1_caption": hit.get("pickapic_caption"),
            "pickapic_ascii_dataset": ASCII_DATASET_ID,
            "pickapic_ascii_revision": ASCII_REVISION,
            "style_rule": "caption_keywords",
        },
    }


def extract_shard_images(
    shard: str,
    hits: list[dict[str, Any]],
    *,
    image_dir: Path,
    repo_root: Path,
    timeout: int = 120,
) -> tuple[list[dict[str, Any]], Counter]:
    """Download one parquet shard, save matched JPEGs and return accepted rows."""
    import pyarrow.parquet as pq
    from PIL import Image

    url = f"{DATASET_URL}/resolve/{REVISION}/{shard}"
    table = pq.ParquetFile(HTTPRangeFile(url, timeout=timeout)).read(
        columns=["best_image_uid", "image_0_uid", "image_1_uid", "jpg_0", "jpg_1"]
    )
    best = table.column("best_image_uid").to_pylist()
    image0 = table.column("image_0_uid").to_pylist()
    image1 = table.column("image_1_uid").to_pylist()
    jpg0 = table.column("jpg_0")
    jpg1 = table.column("jpg_1")
    rows: list[dict[str, Any]] = []
    rejected: Counter = Counter()
    image_dir.mkdir(parents=True, exist_ok=True)
    seen_rows: set[int] = set()
    for hit in hits:
        row_idx = int(hit.get("row_idx", -1))
        if row_idx < 0 or row_idx >= table.num_rows or row_idx in seen_rows:
            rejected["bad_row_index"] += 1
            continue
        seen_rows.add(row_idx)
        uid = str(hit.get("uid") or "")
        if not uid:
            rejected["missing_uid"] += 1
            continue
        payload: bytes | None = None
        source_column = None
        if uid == image0[row_idx]:
            payload = jpg0[row_idx].as_py()
            source_column = "jpg_0"
        elif uid == image1[row_idx]:
            payload = jpg1[row_idx].as_py()
            source_column = "jpg_1"
        if payload is None and best[row_idx] == uid:
            # The chosen best image was removed from the JPEG columns.
            rejected["best_image_no_jpeg"] += 1
            continue
        if not payload:
            rejected["empty_jpeg"] += 1
            continue
        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.verify()
            with Image.open(io.BytesIO(payload)) as image:
                width, height = image.size
                if width < 32 or height < 32:
                    raise ValueError("image too small")
        except Exception:
            rejected["invalid_image"] += 1
            continue
        path = image_dir / f"{uid}.jpg"
        path.write_bytes(payload)
        try:
            rel = str(path.relative_to(repo_root))
        except ValueError:
            rel = str(path)
        row = build_image_row(hit, image_rel=rel)
        row["provenance"]["pickapic_v1_source_column"] = source_column
        row["provenance"]["pickapic_v1_jpeg_sha256"] = hashlib.sha256(payload).hexdigest()
        row["provenance"]["image_size"] = [width, height]
        rows.append(row)
    return rows, rejected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default=str(ROOT / "data/raw/pickapic_v1_uid_index.json"))
    parser.add_argument("--dataset", default=str(ROOT / "data/dataset/accepted.jsonl"))
    parser.add_argument("--image-dir", default=str(ROOT / "data/sources/pickapic/images"))
    parser.add_argument(
        "--held-out-file", default=str(ROOT / "data/state/held_out_lineart.json")
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shards", nargs="*", default=None, help="only these shard paths")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    dataset_path = Path(args.dataset)
    index_path = Path(args.index)
    if not index_path.exists():
        raise SystemExit(f"index not found: {index_path}; run the UID scan first")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("revision") not in (None, REVISION):
        raise SystemExit(f"index revision {index.get('revision')} != pinned {REVISION}")
    held_payload = json.loads(Path(args.held_out_file).read_text(encoding="utf-8"))
    held_ids = {str(item) for item in (held_payload.get("ids") or [])}
    uid_map = load_pickapic_uid_map(dataset_path)
    hits = choose_hits(index.get("hits") or [], uid_map, held_ids)
    if args.shards:
        allowed = set(args.shards)
        hits = [hit for hit in hits if hit.get("shard") in allowed]
    if args.limit is not None:
        hits = hits[: args.limit]
    style_counts = Counter(classify_pickapic_style(str((hit["ascii_row"]).get("caption") or "")) for hit in hits)
    print(f"matched UID hits: {len(index.get('hits') or [])}; usable after held-out filter: {len(hits)}")
    print(f"style split before image decode: {dict(style_counts)}")
    if args.dry_run:
        return 0
    existing_ids: set[str] = set()
    with dataset_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                existing_ids.add(str(json.loads(line).get("id")))
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for hit in hits:
        by_shard.setdefault(str(hit.get("shard")), []).append(hit)
    new_rows: list[dict[str, Any]] = []
    rejected_total: Counter = Counter()
    for shard in sorted(by_shard):
        shard_hits = [hit for hit in by_shard[shard] if f"pickapic_img_{str(hit['accepted_id']).replace('lineart_', '')}" not in existing_ids]
        if not shard_hits:
            continue
        print(f"reading {shard}: {len(shard_hits)} hits", flush=True)
        rows, rejected = extract_shard_images(
            shard, shard_hits, image_dir=Path(args.image_dir), repo_root=ROOT
        )
        for row in rows:
            if row["id"] in existing_ids:
                continue
            existing_ids.add(row["id"])
            new_rows.append(row)
        rejected_total.update(rejected)
        print(f"  accepted {len(rows)} images; rejected {dict(rejected)}", flush=True)
    if new_rows:
        with dataset_path.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    style_new = Counter(row["style"] for row in new_rows)
    category_new = Counter(row["category"] for row in new_rows)
    report = {
        "created_at": now_iso(),
        "pickapic_v1_dataset": DATASET_ID,
        "pickapic_v1_revision": REVISION,
        "pickapic_ascii_dataset": ASCII_DATASET_ID,
        "pickapic_ascii_revision": ASCII_REVISION,
        "licence_note": LICENCE_NOTE,
        "hits_in_index": len(index.get("hits") or []),
        "usable_after_held_out": len(hits),
        "rows_added": len(new_rows),
        "styles_added": dict(style_new),
        "categories_added": dict(category_new),
        "rejected": dict(rejected_total),
        "held_out_file": str(args.held_out_file),
        "held_out_excluded": sum(
            1
            for hit in (index.get("hits") or [])
            if str(hit.get("accepted_id") or "") in held_ids
        ),
    }
    report_path = ROOT / "data/reports/asciigpt/pickapic_image_import.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"added {len(new_rows)} image-backed rows: styles={dict(style_new)} categories={dict(category_new)}")
    print(f"saved {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
