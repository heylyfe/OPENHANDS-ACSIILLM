#!/usr/bin/env python3
"""Fetch licensed source images from Wikimedia Commons and record provenance.

Usage:
    python scripts/fetch_sources.py configs/sources/portraits.json
    python scripts/fetch_sources.py configs/sources/objects.json --dry-run

Each config lists Commons file titles plus the category they feed. The script
queries the Commons API for a thumbnail URL and the file's licence metadata,
refuses anything that is not public domain / CC0 / CC BY(-SA), downloads the
thumbnail, and writes one manifest row per image (path, licence, attribution,
source URL, pixel size). Nothing is downloaded twice.

Run from the repository root. Needs only the standard library plus Pillow
(for dimension checks).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.sources import LICENSES, SourceItem, SourceManifest  # noqa: E402
from asciigpt.utils import relative_to  # noqa: E402

USER_AGENT = "ascii-llm-dataset-pipeline/0.2 (https://github.com/heylyfe/OPENHANDS-ACSIILLM; research)"
API = "https://commons.wikimedia.org/w/api.php"
API_PAUSE = 1.2  # seconds between metadata queries

LICENSE_RULES = (
    ("public domain", "public_domain"),
    ("pd-", "public_domain"),
    ("pd ", "public_domain"),
    ("cc0", "cc0"),
    ("cc by-sa 2.0", "cc_by_sa_2_0"),
    ("cc by-sa 2.5", "cc_by_sa_2_5"),
    ("cc by-sa 3.0", "cc_by_sa_3_0"),
    ("cc by-sa 4.0", "cc_by_sa_4_0"),
    ("cc by 2.0", "cc_by_2_0"),
    ("cc by 2.5", "cc_by_2_5"),
    ("cc by 3.0", "cc_by_3_0"),
    ("cc by 4.0", "cc_by_4_0"),
)


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", unescape(text or ""))
    return re.sub(r"\s+", " ", text).strip()


def map_license(short_name: str) -> str | None:
    lowered = (short_name or "").lower()
    for needle, licence in LICENSE_RULES:
        if needle in lowered:
            return licence
    return None


RETRYABLE_API_ERRORS = (
    "too-busy",
    "ratelimited",
    "rate-limited",
    "timeout",
    "internal-error",
    "readonly",
    "maxlag",
)


def api_get(params: dict, attempts: int = 5) -> dict:
    url = f"{API}?{urllib.parse.urlencode({**params, 'format': 'json'})}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
            continue
        error = data.get("error") if isinstance(data, dict) else None
        if error:
            code = str(error.get("code", "")).lower()
            # Wikimedia answers HTTP 200 with an error object when the search
            # cluster is busy. Returning it as data made search_files look like
            # "no results", so batches silently added nothing.
            retryable = any(marker in code for marker in RETRYABLE_API_ERRORS)
            if retryable and attempt < attempts - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"Commons API error for {params.get('titles') or params.get('gsrsearch')!r}: {error.get('code')}: {error.get('info')}")
        return data
    raise RuntimeError("unreachable")


def fetch_info(title: str, width: int) -> dict:
    time.sleep(API_PAUSE)
    data = api_get(
        {
            "action": "query",
            "prop": "imageinfo|revisions",
            "iiprop": "url|mime|extmetadata|size|timestamp|sha1",
            "rvprop": "ids|timestamp",
            "rvlimit": "1",
            "iiurlwidth": str(width),
            "titles": f"File:{title}" if not title.lower().startswith("file:") else title,
        }
    )
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        info = (page.get("imageinfo") or [None])[0]
        if info:
            revision = (page.get("revisions") or [{}])[0]
            info["revid"] = revision.get("revid")
            info["revision_timestamp"] = revision.get("timestamp")
            return info
    raise LookupError(f"no imageinfo for {title}")


def search_files(query: str, width: int, limit: int = 8) -> list[tuple[str, dict]]:
    """Commons full-text search restricted to the File namespace."""
    time.sleep(API_PAUSE)
    data = api_get(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": str(limit),
            "prop": "imageinfo|revisions",
            "iiprop": "url|mime|extmetadata|size|timestamp|sha1",
            "rvprop": "ids|timestamp",
            "iiurlwidth": str(width),
        }
    )
    pages = data.get("query", {}).get("pages", {})
    out: list[tuple[str, dict]] = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        info = (page.get("imageinfo") or [None])[0]
        if info:
            revision = (page.get("revisions") or [{}])[0]
            info["revid"] = revision.get("revid")
            info["revision_timestamp"] = revision.get("timestamp")
            out.append((page["title"], info))
    return out


def download(url: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    dest.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def process_candidate(
    title: str,
    info: dict,
    *,
    category: str,
    out_dir: Path,
    manifest: SourceManifest,
    config: dict,
    dry_run: bool,
    notes: str | None = None,
) -> str:
    """Validate one candidate and (unless dry-run) download + record it. Returns a status word."""
    stem = re.sub(r"[^A-Za-z0-9]+", "_", title.replace("File:", "")).strip("_")[:60]
    suffix = Path(urllib.parse.urlparse(info.get("url", "")).path).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png"}:
        return f"REJECT {title}: unsupported format {suffix}"
    dest = out_dir / f"{stem}.jpg" if suffix in {".jpg", ".jpeg"} else out_dir / f"{stem}.png"
    item_id = f"{config.get('id_prefix', category)}_{stem[:40]}"
    if manifest.get(item_id) is not None and dest.exists():
        return f"skip {title}"
    meta = info.get("extmetadata", {})
    short = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
    licence = map_license(short)
    if licence is None:
        return f"REJECT {title}: unrecognised licence {short!r}"
    if info.get("width", 0) < 400 or info.get("height", 0) < 400:
        return f"REJECT {title}: too small ({info.get('width')}x{info.get('height')})"
    if info.get("mime") not in {"image/jpeg", "image/png"}:
        return f"REJECT {title}: mime {info.get('mime')}"
    artist = strip_html(meta.get("Artist", {}).get("value", "")) or None
    credit = strip_html(meta.get("Credit", {}).get("value", "")) or None
    description = strip_html(meta.get("ImageDescription", {}).get("value", ""))[:400] or None
    attribution = artist or credit or f"Wikimedia Commons: {title}"
    line = f"OK     {title} [{short} -> {licence}] {info.get('thumbwidth')}x{info.get('thumbheight')}"
    if dry_run:
        return line
    url = info.get("thumburl") or info.get("url")
    try:
        digest = download(url, dest)
    except Exception as exc:
        return f"REJECT {title}: download failed: {type(exc).__name__}: {exc}"
    manifest.upsert(
        SourceItem(
            id=item_id,
            path=relative_to(dest, ROOT),
            category=category,
            kind="image",
            license=licence,
            license_url=LICENSES[licence]["url"],
            attribution=attribution,
            source_url=info.get("descriptionurl"),
            notes=notes or description,
            extra={
                "commons_title": title,
                "sha256": digest,
                "license_short": short,
                "commons_revid": info.get("revid"),
                "commons_revision_timestamp": info.get("revision_timestamp"),
                "commons_file_timestamp": info.get("timestamp"),
                "commons_file_sha1": info.get("sha1"),
            },
        )
    )
    return line


def restore_missing_files(
    manifest: SourceManifest,
    *,
    category: str,
    width: int,
    root: Path = ROOT,
) -> tuple[int, int]:
    """Download files for manifest rows whose image is missing from the checkout.

    The tracked manifest records the exact Commons title and licence for every
    accepted row. On a clean checkout, re-running the configs can miss rows
    because live Commons search results or file titles change; restoring by the
    recorded title keeps the manifest reproducible from the repo itself.
    """
    restored = failed = 0
    for item in manifest.items(category):
        if item.kind != "image":
            continue
        dest = item.resolved_path(root)
        if dest.exists():
            continue
        title = (item.extra or {}).get("commons_title")
        if not title:
            continue
        try:
            info = fetch_info(title, width)
            url = info.get("thumburl") or info.get("url")
            if not url:
                raise ValueError("imageinfo has no download URL")
            digest = download(url, dest)
        except Exception as exc:
            print(f"RESTORE-FAIL {item.id}: {type(exc).__name__}: {exc}")
            failed += 1
            continue
        extra = dict(item.extra or {})
        extra["sha256"] = digest
        if info.get("revid"):
            extra["commons_revid"] = info.get("revid")
            extra["commons_revision_timestamp"] = info.get("revision_timestamp")
        item.extra = extra
        restored += 1
        print(f"RESTORED {item.id} <- {title}")
    return restored, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="JSON list of sources (see configs/sources/)")
    parser.add_argument("--manifest", default=str(ROOT / "data/sources/manifest.jsonl"))
    parser.add_argument("--width", type=int, default=900, help="thumbnail width to download")
    parser.add_argument("--dry-run", action="store_true", help="resolve metadata but download nothing")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    category = config["category"]
    out_dir = ROOT / config.get("out_dir", f"data/sources/{category}/images")
    manifest = SourceManifest(args.manifest, ROOT)

    added = skipped = rejected = 0
    for entry in config.get("files", []):
        title = entry["title"]
        try:
            info = fetch_info(title, args.width)
        except Exception as exc:
            print(f"REJECT {title}: {type(exc).__name__}: {exc}")
            rejected += 1
            continue
        status = process_candidate(
            title, info, category=category, out_dir=out_dir, manifest=manifest,
            config=config, dry_run=args.dry_run, notes=entry.get("notes"),
        )
        print(status)
        if status.startswith("REJECT"):
            rejected += 1
        elif status.startswith("skip"):
            skipped += 1
        else:
            added += 1

    for search in config.get("searches", []):
        picked = 0
        target = int(search.get("pick", 3))
        try:
            candidates = search_files(search["query"], args.width)
        except Exception as exc:
            print(f"REJECT search {search['query']!r}: {type(exc).__name__}: {exc}")
            rejected += 1
            continue
        for title, info in candidates:
            if picked >= target:
                break
            status = process_candidate(
                title, info, category=category, out_dir=out_dir, manifest=manifest,
                config=config, dry_run=args.dry_run, notes=search.get("notes"),
            )
            print(status)
            if status.startswith("OK"):
                picked += 1
                added += 1
            elif status.startswith("skip"):
                picked += 1
                skipped += 1
            else:
                rejected += 1

    restored = restore_failed = 0
    if not args.dry_run:
        restored, restore_failed = restore_missing_files(
            manifest, category=category, width=args.width
        )
        manifest.save()
    problems = manifest.validate()
    print(
        f"\nadded={added} skipped={skipped} rejected={rejected} "
        f"restored={restored} restore_failed={restore_failed} "
        f"manifest={len(manifest)} problems={len(problems)}"
    )
    for problem in problems[:10]:
        print("  problem:", problem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
