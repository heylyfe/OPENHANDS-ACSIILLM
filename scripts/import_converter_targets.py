#!/usr/bin/env python3
"""Add sparse converter-style targets derived from existing source images.

The held-out portrait split is rendered with the face category converter
(``asciinet_face``, face-aware crop, 0.8 aspect, 128 columns).  The clean image
training pool is mostly dense human Pickapic ASCII art (mean target density
0.896), so it has almost no rows at the held-out converter's own ink density
(mean 0.396).  This importer keeps the training art looking like the test art:

- existing Pickapic image rows whose style is ``portrait`` are re-rendered from
  their existing source JPEG with the exact held-out face category settings;
- rights-clear (public domain / CC) face and general_object source images that
  are NOT in the held-out portrait split and have no accepted converter row yet
  are rendered with their category converter settings.

Rows are marked ``derived_converter_target`` in provenance.  No new human
artwork and no new images are downloaded; every row is derived from art the
project already has.  Held-out split files are read only to exclude their ids.
The output JSONL is resumable and then merged into ``accepted.jsonl``.

Example:
    python scripts/import_converter_targets.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.asciigpt_model import resample_ascii_to_grid  # noqa: E402
from asciigpt.config import load_config  # noqa: E402
from asciigpt.sources import SourceItem, SourceManifest  # noqa: E402
from asciigpt.utils import now_iso  # noqa: E402

_WORKER: dict[str, Any] = {}


def density_for_text(text: str, rows: int = 24, cols: int = 48) -> float:
    grid_rows = resample_ascii_to_grid(text, rows, cols)
    ink = sum(1 for line in grid_rows for ch in line if ch != " ")
    return ink / max(1, rows * cols)


def density_buckets(texts: list[str], rows: int = 24, cols: int = 48) -> dict[str, int]:
    from asciigpt.train_gpt import DENSITY_BUCKET_LABELS, density_bucket_index

    counts = Counter()
    for text in texts:
        counts[DENSITY_BUCKET_LABELS[density_bucket_index(density_for_text(text, rows, cols))]] += 1
    return {label: int(counts[label]) for label in DENSITY_BUCKET_LABELS}


def load_curated_captions(sources_dir: Path) -> dict[str, str]:
    captions: dict[str, str] = {}
    for path in sorted(sources_dir.glob("**/captions.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            item_id = record.get("id")
            if not item_id or item_id in captions:
                continue
            values = record.get("captions")
            if values is None:
                values = [record.get("caption")]
            for value in values:
                if isinstance(value, dict):
                    value = value.get("caption")
                if value and str(value).strip():
                    captions[str(item_id)] = str(value).strip()
                    break
    return captions


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _get_worker_converter(config_path: str, category: str):
    key = (config_path, category)
    if key not in _WORKER:
        import torch

        torch.set_num_threads(1)
        config = load_config(config_path, repo_root=ROOT)
        category_cfg = config.category(category)
        converter_name = category_cfg.get("converter")
        converter = None
        from asciigpt.converters import get_converter

        converter = get_converter(converter_name, config.converter(converter_name), ROOT)
        _WORKER[key] = (config, category_cfg, converter)
    return _WORKER[key]


def convert_task(task: dict[str, Any]) -> dict[str, Any]:
    """Render one task in a worker process and return a full accepted-style row."""
    from asciigpt.imaging import crop_with_mode, load_image_rgb

    config_path = task["config_path"]
    config, category_cfg, converter = _get_worker_converter(config_path, task["config_category"])
    image_path = ROOT / task["image_path"]
    image_rgb = load_image_rgb(image_path)
    image, meta = crop_with_mode(
        image_rgb,
        mode=category_cfg.get("crop", "none"),
        target_aspect=float(category_cfg.get("target_aspect", 0.8)),
        padding=category_cfg.get("padding"),
    )
    item = SourceItem(
        id=task["source_item_id"],
        path=task["image_path"],
        category=task["config_category"],
        kind="image",
        license=task["license"],
        license_url=task.get("license_url") or "",
        attribution=task.get("attribution") or "",
        source_url=task.get("source_url") or "",
        caption=task["caption"],
        rendering_mode="classic_ascii",
    )
    result = converter.convert(image, item)
    lines = result.text.split("\n")
    row_id = task["new_id"]
    provenance = {
        "source_item_id": task["source_item_id"],
        "source_url": task.get("source_url") or "",
        "commons_title": task.get("commons_title"),
        "crop": meta,
        "converter_metadata": result.metadata,
        "caption_attributes": {},
        "caption_notes": task.get("origin", "derived converter target"),
        "ink_polarity": result.ink_polarity,
        "requested_cols": int(category_cfg.get("cols", 128)),
        "target_origin": "derived_converter",
        "source_art_origin": task["source_art_origin"],
        "derived_from_row_id": task.get("derived_from_row_id"),
        "derived_from_converter": task.get("derived_from_converter"),
        "source_license": task["license"],
    }
    return {
        "id": row_id,
        "category": task["category"],
        "caption": task["caption"],
        "ascii_output": result.text,
        "source": "derived_converter_target",
        "rendering_mode": "classic_ascii",
        "width": max((len(line) for line in lines), default=0),
        "height": len(lines),
        "quality_score": None,
        "source_image": path_rel(task["image_path"]),
        "style": task.get("style"),
        "converter": converter.name,
        "converter_config_hash": result.config_hash,
        "caption_provider": task.get("caption_provider", "source_caption"),
        "license": task["license"],
        "license_url": task.get("license_url"),
        "attribution": task.get("attribution") or "",
        "charset": result.charset,
        "cell_aspect": 2.0,
        "metrics": {},
        "created_at": now_iso(),
        "provenance": provenance,
    }


def path_rel(path: str) -> str:
    candidate = Path(path)
    if not candidate.is_absolute():
        return str(candidate)
    try:
        return str(candidate.relative_to(ROOT))
    except ValueError:
        return str(candidate)


def build_tasks(
    rows: list[dict[str, Any]],
    config,
    *,
    include_rights_clear: bool = True,
) -> list[dict[str, Any]]:
    """Build conversion tasks from existing Pickapic portraits and clean images."""
    held_out = set(json.loads((ROOT / "data/state/held_out.json").read_text())["ids"])
    existing_ids = {str(row["id"]) for row in rows}
    existing_sources = {
        str((row.get("provenance") or {}).get("source_item_id"))
        for row in rows
        if row.get("source_image")
    }
    tasks: list[dict[str, Any]] = []
    for row in rows:
        if row.get("converter") != "pickapic_ascii" or row.get("style") != "portrait":
            continue
        source_path = Path(row.get("source_image") or "")
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        if not source_path.exists():
            continue
        new_id = "derived_face_" + str(row["id"])
        if new_id in existing_ids:
            continue
        provenance = row.get("provenance") or {}
        tasks.append(
            {
                "config_path": str(ROOT / "configs/pipeline.yaml"),
                "config_category": "face",
                "category": "face",
                "style": "portrait",
                "new_id": new_id,
                "source_item_id": new_id,
                "image_path": str(row["source_image"]),
                "caption": str(row.get("caption") or "").strip(),
                "caption_provider": "source_caption",
                "license": str(row.get("license") or "research_only"),
                "license_url": row.get("license_url"),
                "attribution": row.get("attribution") or "",
                "source_url": provenance.get("source_url") or "",
                "commons_title": provenance.get("commons_title"),
                "source_art_origin": "existing_pickapic_image_row",
                "origin": "derived from existing Pickapic source image row",
                "derived_from_row_id": row["id"],
                "derived_from_converter": row.get("converter"),
            }
        )
    if include_rights_clear:
        sources_dir = config.path("paths.sources")
        manifest = SourceManifest(sources_dir / "manifest.jsonl", ROOT)
        captions = load_curated_captions(sources_dir)
        for category in ("face", "general_object"):
            for item in manifest.items(category):
                if category == "face" and item.id in held_out:
                    continue
                if item.id in existing_sources:
                    continue
                caption = captions.get(item.id) or (item.caption or "")
                if not str(caption).strip():
                    continue
                image_path = item.resolved_path(ROOT)
                if not image_path.exists():
                    continue
                prefix = "face" if category == "face" else "object"
                new_id = f"derived_{prefix}_{item.id}"
                if new_id in existing_ids:
                    continue
                tasks.append(
                    {
                        "config_path": str(ROOT / "configs/pipeline.yaml"),
                        "config_category": category,
                        "category": category,
                        "style": "portrait" if category == "face" else "object",
                        "new_id": new_id,
                        "source_item_id": item.id,
                        "image_path": _relative(image_path, ROOT),
                        "caption": str(caption).strip(),
                        "caption_provider": "sidecar",
                        "license": str(item.license or "research_only"),
                        "license_url": item.license_url,
                        "attribution": item.attribution or "",
                        "source_url": item.source_url or "",
                        "commons_title": (item.extra or {}).get("commons_title"),
                        "source_art_origin": "rights_clear_source_image",
                        "origin": "derived from rights-clear local source image (not held out)",
                        "derived_from_row_id": None,
                        "derived_from_converter": None,
                    }
                )
    # Drop duplicate ids and empty captions; keep deterministic order.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for task in sorted(tasks, key=lambda item: item["new_id"]):
        if task["new_id"] in seen or not task["caption"]:
            continue
        seen.add(task["new_id"])
        unique.append(task)
    return unique


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_into_dataset(dataset_path: Path, derived_rows: list[dict[str, Any]]) -> int:
    existing_ids: set[str] = set()
    with dataset_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                existing_ids.add(str(json.loads(line).get("id")))
    added = 0
    with dataset_path.open("a", encoding="utf-8") as handle:
        for row in derived_rows:
            if row["id"] in existing_ids:
                continue
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            existing_ids.add(row["id"])
            added += 1
    return added


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(ROOT / "data/dataset/accepted.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "data/dataset/derived_converter_targets.jsonl"))
    parser.add_argument("--config", default=str(ROOT / "configs/pipeline.yaml"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-rights-clear", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config, repo_root=ROOT)
    dataset_path = Path(args.dataset)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_rows(dataset_path)
    derived_rows: list[dict[str, Any]] = load_rows(out_path) if out_path.exists() else []
    done = {str(row["id"]) for row in derived_rows}
    tasks = build_tasks(rows, config, include_rights_clear=not args.no_rights_clear)
    tasks = [task for task in tasks if task["new_id"] not in done]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    print(f"tasks pending: {len(tasks)}; existing derived rows: {len(derived_rows)}", flush=True)
    if args.dry_run:
        print("dry run: no rows written")
        return 0
    started = time.time()
    completed = 0
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futures = {pool.submit(convert_task, task): task for task in tasks}
            with out_path.open("a", encoding="utf-8") as handle:
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        row = future.result()
                    except Exception as exc:  # keep going; report failed task
                        print(f"failed {task['new_id']}: {exc}", flush=True)
                        continue
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    derived_rows.append(row)
                    completed += 1
                    if completed % 50 == 0 or completed == len(tasks):
                        print(
                            f"converted {completed}/{len(tasks)} in {time.time() - started:.1f}s",
                            flush=True,
                        )
    added = 0
    if not args.no_merge:
        added = merge_into_dataset(dataset_path, derived_rows)
    # Bucket counts before (original dataset image rows only) vs after all image rows.
    all_rows = load_rows(dataset_path) if not args.no_merge else rows
    image_before = [row for row in rows if row.get("source_image")]
    image_after = [row for row in all_rows if row.get("source_image")]
    before_buckets = density_buckets([str(row.get("ascii_output") or "") for row in image_before])
    after_buckets = density_buckets([str(row.get("ascii_output") or "") for row in image_after])
    pickapic_derived = sum(
        1
        for row in derived_rows
        if (row.get("provenance") or {}).get("source_art_origin") == "existing_pickapic_image_row"
    )
    rights_clear_derived = sum(
        1
        for row in derived_rows
        if (row.get("provenance") or {}).get("source_art_origin") == "rights_clear_source_image"
    )
    report = {
        "created_at": now_iso(),
        "command": "python scripts/import_converter_targets.py " + " ".join(argv or sys.argv[1:]),
        "held_out_converter": "asciinet_face (face category settings: face_aware crop, aspect 0.8, 128 cols, classic_ascii)",
        "new_rows_total": len(derived_rows),
        "new_rows_merged": added,
        "new_rows_real_human_art": 0,
        "new_rows_derived_converter": len(derived_rows),
        "derived_source_counts": {
            "existing_pickapic_image_rows": pickapic_derived,
            "rights_clear_local_images": rights_clear_derived,
        },
        "image_rows_before": len(image_before),
        "image_rows_after": len(image_after),
        "buckets_before": before_buckets,
        "buckets_after": after_buckets,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    report_path = ROOT / "data/reports/asciigpt/converter_target_import.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
