#!/usr/bin/env python3
"""Import pinned free human ASCII art with captions/tags into accepted JSONL.

Sources (all pinned by revision or commit):

- ``apehex/ascii-art`` ``asciiart`` config, revision
  ``0669726cf305d48dd0e02426d136c9e92a2f476e``, licence AGPL-3.0: human ASCII
  art from asciiart.eu with category labels and some artist captions.
- ``Csplk/The.ASCII.Art.Emporium.labelled`` ``pieces/train-00000.parquet``,
  revision ``e1c6a6be514b7803b8afe651865eef42a9595cfe``, licence CC BY-NC-SA 4.0:
  human archive pieces with category, labels, title, artist and caption fields.
- ``amwhoi/ascii-bin`` commit ``dcf36ba643ee607916e899e3a756fa679e52153a``,
  data licence CC0 1.0 (LICENSE-DATA): public-domain collection database.

All rows stay in ``data/`` (gitignored). Sources are downloaded only when the
local pinned files are missing.

Usage:
    python scripts/import_ascii_sources.py
    python scripts/import_ascii_sources.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.ascii_art import safe_ascii  # noqa: E402
from asciigpt.quality.validator import BLOCKED_CAPTION_PATTERNS, PLACEHOLDER_TOKENS  # noqa: E402
from asciigpt.utils import now_iso  # noqa: E402

APHEX_DATASET = "apehex/ascii-art"
APHEX_REVISION = "0669726cf305d48dd0e026d136c9e92a2f476e"
APHEX_URL = f"https://huggingface.co/datasets/{APHEX_DATASET}"
CSPLK_DATASET = "Csplk/The.ASCII.Art.Emporium.labelled"
CSPLK_REVISION = "e1c6a6be514b7803b8afe651865eef42a9595cfe"
CSPLK_URL = f"https://huggingface.co/datasets/{CSPLK_DATASET}"
CSPLK_SHARD = "pieces/train-00000.parquet"
AMWHOI_COMMIT = "dcf36ba643ee607916e899e3a756fa679e52153a"
AMWHOI_URL = f"https://github.com/amwhoi/ascii-bin/blob/{AMWHOI_COMMIT}/asciiart_db.txt"
AMWHOI_RAW = f"https://raw.githubusercontent.com/amwhoi/ascii-bin/{AMWHOI_COMMIT}/asciiart_db.txt"

MIN_ROWS, MAX_ROWS, MIN_WIDTH, MAX_WIDTH, MIN_INK = 4, 120, 4, 200, 0.02

_UNSAFE_RE = re.compile(
    r"\b(nude|naked|sex|sexual|sexually|slutty|porn|pornographic|nsfw|erotic|breast|breasts|"
    r"boob|boobs|penis|vagina|orgasm|fuck|fucked|fucking|shit|shitty|cunt|dick|cock|pussy|"
    r"whore|rape|raped|nigger|nigga|faggot|retard)\b",
    re.IGNORECASE,
)

APHEX_PORTRAIT_CATEGORIES = {"People"}
APHEX_OBJECT_CATEGORIES = {
    "Animals", "Buildings and places", "Clothing and accessories", "Computers",
    "Electronics", "Food and drinks", "Plants", "Sports and outdoors", "Toys",
    "Vehicles", "Weapons",
}
CSPLK_PORTRAIT_CATEGORIES = {"people", "cartchar", "anime"}
CSPLK_OBJECT_CATEGORIES = {
    "animals", "objects", "cars", "vehicles", "transportation", "electronics",
    "food", "plants", "weapons", "building", "clothing", "flowers", "cats",
    "cows", "birds", "dogs", "horses", "fish", "insects", "space", "toys",
}
CSPLK_WANTED_CATEGORIES = CSPLK_PORTRAIT_CATEGORIES | CSPLK_OBJECT_CATEGORIES


def normalize_art(text: str) -> str:
    """Normalize line endings/tabs and trim trailing spaces/newlines."""
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def printable_ascii_art(text: str) -> str | None:
    """Return normalized printable ASCII art or None when it fails basic checks."""
    art = normalize_art(text)
    if not art.strip():
        return None
    if any(not (ch == "\n" or " " <= ch <= "~") for ch in art):
        return None
    lines = art.split("\n")
    if len(lines) < MIN_ROWS or len(lines) > MAX_ROWS:
        return None
    width = max((len(line) for line in lines), default=0)
    if width < MIN_WIDTH or width > MAX_WIDTH:
        return None
    ink = sum(ch not in " \n" for ch in art) / max(len(art), 1)
    if ink < MIN_INK:
        return None
    return art


def safe_caption(text: str, *, min_words: int = 6, max_words: int = 90) -> bool:
    """Apply the caption length, placeholder and unsafe-content checks."""
    words = str(text or "").split()
    if not min_words <= len(words) <= max_words:
        return False
    lowered = str(text).lower()
    if any(token in lowered for token in PLACEHOLDER_TOKENS + BLOCKED_CAPTION_PATTERNS):
        return False
    if _UNSAFE_RE.search(str(text)):
        return False
    return True


def clean_artist(text: str) -> str:
    value = str(text or "").strip().strip(".,;:- ")
    value = re.sub(r"(?i)^art\s+by\s+", "", value)
    return value


def apehex_style(top_category: str) -> str:
    if top_category in APHEX_PORTRAIT_CATEGORIES:
        return "portrait"
    if top_category in APHEX_OBJECT_CATEGORIES:
        return "object"
    return "line_art"


def apehex_caption(labels: str, original_caption: str) -> str:
    """Build a descriptive caption from asciiart.eu labels and artist notes."""
    parts = [part.strip() for part in str(labels or "").split(",") if part.strip()]
    top = parts[0] if parts else "Miscellaneous"
    sub_labels = parts[1:] if len(parts) > 1 else []
    subject = sub_labels[0].lower() if sub_labels else top.lower()
    original = " ".join(str(original_caption or "").split())
    artist = ""
    if original.lower().startswith("art by "):
        artist = clean_artist(original)
        original = ""
    elif re.search(r"\bby\s+\S", original) and len(original.split()) <= 10:
        match = re.search(r"(?i)\bby\s+(.+)$", original)
        if match:
            artist = clean_artist(match.group(1))
    if original:
        subject_text = original.rstrip(" .")
    else:
        subject_text = subject
    if sub_labels and len(parts) > 1:
        category_text = f"{top} / {', '.join(sub_labels)}"
    else:
        category_text = top
    if artist and artist.lower() not in subject_text.lower():
        caption = (
            f"Human-made ASCII art of {subject_text} by {artist}, "
            f"in the {category_text} category from asciiart.eu."
        )
    else:
        caption = (
            f"Human-made ASCII art of {subject_text}, "
            f"in the {category_text} category from asciiart.eu."
        )
    return " ".join(caption.split())


def csplk_style(category: str) -> str:
    category = str(category or "").lower()
    if category in CSPLK_PORTRAIT_CATEGORIES:
        return "portrait"
    if category in CSPLK_OBJECT_CATEGORIES:
        return "object"
    return "line_art"


def csplk_caption(row: dict[str, Any]) -> str:
    category = str(row.get("category") or "misc").strip()
    title = " ".join(str(row.get("title") or "").split())
    artist = clean_artist(str(row.get("artist") or ""))
    original = " ".join(str(row.get("caption") or "").split())
    labels = [str(item).strip() for item in (row.get("labels") or []) if str(item).strip()]
    if original and len(original.split()) >= 6 and safe_caption(original):
        caption = f"Human-made ASCII art titled {original!r} from the {category} category of the ASCII Art Emporium archive."
    elif title:
        caption = f"Human-made ASCII art titled {title!r} from the {category} category of the ASCII Art Emporium archive."
    elif labels:
        caption = (
            f"Human-made ASCII art with tags {', '.join(labels[:6])} "
            f"from the {category} category of the ASCII Art Emporium archive."
        )
    else:
        caption = f"Human-made ASCII art from the {category} category of the ASCII Art Emporium archive."
    if artist and artist.lower() not in caption.lower():
        caption += f" Artist: {artist}."
    if not safe_caption(caption):
        caption = f"Human-made ASCII art from the {category} category of the ASCII Art Emporium archive."
    return " ".join(caption.split())


def _text_metrics(art: str) -> dict[str, Any]:
    from asciigpt.quality.metrics import text_metrics

    metrics = text_metrics(art)
    metrics.setdefault("findings", [])
    return metrics


def build_human_row(
    *,
    row_id: str,
    art: str,
    caption: str,
    style: str,
    source: str,
    license_key: str,
    license_url: str | None,
    attribution: str,
    source_url: str | None,
    tags: list[str],
    title: str | None = None,
    artist: str | None = None,
    original_caption: str | None = None,
    dataset_id: str,
    revision: str,
    caption_provider: str,
    created_at: str | None = None,
) -> dict[str, Any]:
    lines = art.split("\n")
    return {
        "id": row_id,
        "category": "line_art",
        "caption": caption,
        "ascii_output": art,
        "source": source,
        "rendering_mode": "line_art",
        "width": max((len(line) for line in lines), default=0),
        "height": len(lines),
        "quality_score": None,
        "source_image": None,
        "style": style,
        "converter": "lineart_human",
        "converter_config_hash": f"human_archive_{source}",
        "caption_provider": caption_provider,
        "license": license_key,
        "license_url": license_url,
        "attribution": attribution,
        "charset": "ascii_printable",
        "cell_aspect": 2.0,
        "metrics": _text_metrics(art),
        "created_at": created_at or now_iso(),
        "provenance": {
            "source_item_id": row_id,
            "source_url": source_url,
            "commons_title": title,
            "crop": {},
            "converter_metadata": {
                "source_file": f"{source}:{row_id}",
                "rows": len(lines),
                "cols": max((len(line) for line in lines), default=0),
                "unknown_chars": [],
                "imported": True,
            },
            "caption_attributes": {"tags": tags, "artist": artist, "title": title},
            "caption_notes": original_caption or "",
            "ink_polarity": "light_on_dark",
            "requested_cols": 100,
            "dataset_id": dataset_id,
            "dataset_revision": revision,
        },
    }


def download_if_missing(url: str, path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "asciigpt-importer"})
    with urllib.request.urlopen(req, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def load_apehex_rows(apehex_dir: Path, *, download: bool = True) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    files = sorted(apehex_dir.glob("*.parquet"))
    if not files and download:
        tree = json.load(
            urllib.request.urlopen(
                f"https://huggingface.co/api/datasets/{APHEX_DATASET}/tree/{APHEX_REVISION}/asciiart/train",
                timeout=60,
            )
        )
        for entry in tree:
            rel_path = entry["path"]
            url = f"{APHEX_URL}/resolve/{APHEX_REVISION}/{quote(rel_path)}"
            download_if_missing(url, apehex_dir / Path(rel_path).name)
        files = sorted(apehex_dir.glob("*.parquet"))
    rows: list[dict[str, Any]] = []
    for file in files:
        rows.extend(pq.read_table(file).to_pylist())
    return rows


def build_apehex_rows(rows: list[dict[str, Any]], *, limit: int | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    rejected: Counter = Counter()
    for index, row in enumerate(rows):
        art = printable_ascii_art(row.get("content") or "")
        if art is None:
            rejected["invalid_art"] += 1
            continue
        if art in seen:
            rejected["duplicate_art"] += 1
            continue
        labels = str(row.get("labels") or "")
        parts = [part.strip() for part in labels.split(",") if part.strip()]
        top = parts[0] if parts else "Miscellaneous"
        caption = apehex_caption(labels, str(row.get("caption") or ""))
        if not safe_caption(caption):
            rejected["invalid_caption"] += 1
            continue
        seen.add(art)
        out.append(
            build_human_row(
                row_id=f"apehex_{index:05d}",
                art=art,
                caption=caption,
                style=apehex_style(top),
                source="human_ascii_apehex",
                license_key="agpl_3_0",
                license_url="https://www.gnu.org/licenses/agpl-3.0.html",
                attribution=f"{APHEX_DATASET} asciiart (AGPL-3.0), human art from asciiart.eu",
                source_url=f"{APHEX_URL}/tree/{APHEX_REVISION}",
                tags=parts,
                artist=clean_artist(str(row.get("caption") or "")) if "by" in str(row.get("caption") or "").lower() else None,
                original_caption=str(row.get("caption") or ""),
                dataset_id=APHEX_DATASET,
                revision=APHEX_REVISION,
                caption_provider="source_tags",
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def load_csplk_rows(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    columns = [
        "category", "labels", "title", "artist", "caption", "kind", "nsfw",
        "has_ansi", "text", "sha1",
    ]
    return pq.read_table(path, columns=columns).to_pylist()


def build_csplk_rows(
    rows: list[dict[str, Any]], *, limit: int | None = 2500, seen_art: set[str] | None = None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_art = set(seen_art or ())
    seen_sha: set[str] = set()
    for row in rows:
        if row.get("nsfw") or row.get("has_ansi") or str(row.get("kind")) != "art":
            continue
        category = str(row.get("category") or "").lower()
        if category not in CSPLK_WANTED_CATEGORIES:
            continue
        art = printable_ascii_art(row.get("text") or "")
        if art is None or art in seen_art:
            continue
        sha = str(row.get("sha1") or "")
        if sha and sha in seen_sha:
            continue
        caption = csplk_caption(row)
        if not safe_caption(caption):
            continue
        seen_art.add(art)
        if sha:
            seen_sha.add(sha)
        labels = [str(item).strip() for item in (row.get("labels") or []) if str(item).strip()]
        title = str(row.get("title") or "").strip() or None
        artist = clean_artist(str(row.get("artist") or "")) or None
        out.append(
            build_human_row(
                row_id=f"csplk_{len(out):05d}",
                art=art,
                caption=caption,
                style=csplk_style(category),
                source="human_ascii_csplk",
                license_key="cc_by_nc_sa_4_0",
                license_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
                attribution=f"{CSPLK_DATASET} (CC BY-NC-SA 4.0), archive of ascii.mozz.us",
                source_url=f"{CSPLK_URL}/tree/{CSPLK_REVISION}",
                tags=labels or ([category] if category else []),
                title=title,
                artist=artist,
                original_caption=str(row.get("caption") or "") or None,
                dataset_id=CSPLK_DATASET,
                revision=CSPLK_REVISION,
                caption_provider="archive_metadata",
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def parse_amwhoi_blocks(text: str) -> list[dict[str, Any]]:
    """Parse ascii-bin's ``===EOF===`` separated database into pieces."""
    pieces: list[dict[str, Any]] = []
    for block in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("===EOF==="):
        lines = block.strip("\n").split("\n")
        art_lines: list[str] = []
        tags: list[str] = []
        description: list[str] = []
        mode = "art"
        for line in lines:
            stripped = line.strip()
            if stripped == "tags:":
                mode = "tags"
                continue
            if stripped == "description:":
                mode = "description"
                continue
            if mode == "art":
                art_lines.append(line)
            elif mode == "tags":
                if stripped:
                    tags.extend(part.strip() for part in stripped.split(",") if part.strip())
            else:
                if stripped:
                    description.append(stripped)
        while art_lines and not art_lines[-1].strip():
            art_lines.pop()
        while art_lines and not art_lines[0].strip():
            art_lines.pop(0)
        if art_lines:
            pieces.append(
                {"art": "\n".join(art_lines), "tags": tags, "description": " ".join(description)}
            )
    return pieces


def build_amwhoi_rows(text: str, *, seen_art: set[str] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen = set(seen_art or ())
    for index, piece in enumerate(parse_amwhoi_blocks(text)):
        art = printable_ascii_art(piece["art"])
        if art is None or art in seen:
            continue
        description = piece.get("description") or ""
        tags = [str(tag) for tag in piece.get("tags") or []]
        if description and safe_caption(description):
            caption = f"Human-made ASCII art: {description.rstrip('.')} (ascii-bin CC0 collection)."
        elif tags:
            caption = f"Human-made ASCII art tagged {', '.join(tags[:6])} from the ascii-bin CC0 collection."
        else:
            caption = f"Public-domain human ASCII art piece {index} from the ascii-bin CC0 collection."
        if not safe_caption(caption):
            caption = f"Public-domain human ASCII art piece {index} from the ascii-bin CC0 collection."
        seen.add(art)
        out.append(
            build_human_row(
                row_id=f"amwhoi_{index:04d}",
                art=art,
                caption=caption,
                style="line_art",
                source="human_ascii_amwhoi",
                license_key="cc0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                attribution=f"amwhoi/ascii-bin commit {AMWHOI_COMMIT[:12]} (data CC0 1.0)",
                source_url=AMWHOI_URL,
                tags=tags,
                original_caption=description or None,
                dataset_id="amwhoi/ascii-bin",
                revision=AMWHOI_COMMIT,
                caption_provider="collection",
            )
        )
    return out


def append_rows(dataset_path: Path, rows: list[dict[str, Any]]) -> int:
    existing_ids: set[str] = set()
    if dataset_path.exists():
        with dataset_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    existing_ids.add(str(json.loads(line).get("id")))
    new_rows = [row for row in rows if row["id"] not in existing_ids]
    if new_rows:
        with dataset_path.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(new_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "data/dataset/accepted.jsonl"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data/raw"))
    parser.add_argument("--apehex-limit", type=int, default=None)
    parser.add_argument("--csplk-limit", type=int, default=2500)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    raw = Path(args.raw_dir)
    dataset_path = Path(args.dataset)
    existing_art: set[str] = set()
    if dataset_path.exists():
        with dataset_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    existing_art.add(str(json.loads(line).get("ascii_output") or ""))
    apehex_raw = load_apehex_rows(raw / "apehex_asciiart")
    apehex_rows = [row for row in build_apehex_rows(apehex_raw, limit=args.apehex_limit) if row["ascii_output"] not in existing_art]
    print(f"apehex: {len(apehex_raw)} raw -> {len(apehex_rows)} usable new rows", flush=True)
    csplk_path = download_if_missing(
        f"{CSPLK_URL}/resolve/{CSPLK_REVISION}/{CSPLK_SHARD}",
        raw / "csplk" / "pieces-train-00000.parquet",
    )
    csplk_raw = load_csplk_rows(csplk_path)
    csplk_rows = build_csplk_rows(csplk_raw, limit=args.csplk_limit, seen_art=existing_art)
    print(f"csplk: {len(csplk_raw)} raw -> {len(csplk_rows)} usable new rows", flush=True)
    amwhoi_path = download_if_missing(AMWHOI_RAW, raw / "ascii-bin" / "asciiart_db.txt")
    amwhoi_rows = build_amwhoi_rows(
        amwhoi_path.read_text(encoding="utf-8", errors="replace"), seen_art=existing_art
    )
    print(f"amwhoi: {len(amwhoi_rows)} usable new rows", flush=True)
    rows = apehex_rows + csplk_rows + amwhoi_rows
    styles = Counter(row["style"] for row in rows)
    sources = Counter(row["source"] for row in rows)
    if args.dry_run:
        print("dry run styles", dict(styles), "sources", dict(sources))
        return 0
    added = append_rows(dataset_path, rows)
    report = {
        "created_at": now_iso(),
        "rows_added": added,
        "styles_added": dict(styles),
        "sources_added": dict(sources),
        "sources": {
            "apehex": {"dataset": APHEX_DATASET, "revision": APHEX_REVISION, "license": "AGPL-3.0"},
            "csplk": {"dataset": CSPLK_DATASET, "revision": CSPLK_REVISION, "file": CSPLK_SHARD, "license": "CC BY-NC-SA 4.0"},
            "amwhoi": {"repo": "amwhoi/ascii-bin", "commit": AMWHOI_COMMIT, "license": "CC0 1.0 (data)"},
        },
        "per_source": {
            "apehex": len(apehex_rows),
            "csplk": len(csplk_rows),
            "amwhoi": len(amwhoi_rows),
        },
    }
    report_path = ROOT / "data/reports/asciigpt/human_ascii_import.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"added {added} human ASCII rows; styles={dict(styles)} sources={dict(sources)}")
    print(f"saved {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
