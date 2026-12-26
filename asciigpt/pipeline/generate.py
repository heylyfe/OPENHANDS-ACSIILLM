"""Batch, resumable dataset generation.

One source item flows through: crop -> caption -> converter -> staging record.
Every step is recorded in the state file, so an interrupted batch resumes
without regenerating finished items, and failures can be retried explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..captions import CaptionContext, CaptionResult
from ..captions.factory import provider_chain
from ..converters import get_converter
from ..imaging import crop_with_mode, image_stats, load_image_rgb
from ..portrait import face_box_in_crop, fade_background, subject_mask
from ..schema import ascii_dims
from ..sources import SourceItem
from ..utils import append_jsonl, config_hash, get_logger, now_iso, relative_to, stable_id
from .state import StateStore

log = get_logger("pipeline.generate")


def _resolve_captions(
    item: SourceItem,
    image: np.ndarray | None,
    category: str,
    chain,
    repo_root: Path,
    stats: dict[str, Any],
    face_meta: dict[str, Any],
) -> list[CaptionResult]:
    context = CaptionContext(
        item=item,
        image=image if image is not None else np.zeros((8, 8, 3), dtype=np.uint8),
        category=category,
        repo_root=repo_root,
        stats=stats,
        face_info=face_meta,
    )
    for provider in chain:
        try:
            if hasattr(provider, "captions"):
                results = list(provider.captions(context) or [])
            else:
                result = provider.caption(context)
                results = [result] if result else []
        except Exception as exc:  # a broken provider must not kill the batch
            log.warning("%s: caption provider %s failed: %s", item.id, provider.name, exc)
            continue
        results = [result for result in results if result and result.text.strip()]
        if results:
            return results
    return [
        CaptionResult(
            text="", provider="none", needs_review=True, notes="no caption provider produced text"
        )
    ]


def _resolve_caption(
    item: SourceItem,
    image: np.ndarray | None,
    category: str,
    chain,
    repo_root: Path,
    stats: dict[str, Any],
    face_meta: dict[str, Any],
) -> CaptionResult:
    """Backward-compatible single-caption helper (returns the first caption)."""
    return _resolve_captions(item, image, category, chain, repo_root, stats, face_meta)[0]


def generate(
    config,
    *,
    categories: list[str] | None = None,
    limit_per_category: int | None = None,
    force: bool = False,
    retry_failed: bool = False,
    allow_vlm: bool = True,
    provider_override: str | None = None,
    only_ids: list[str] | None = None,
) -> dict[str, Any]:
    repo_root = Path(config.repo_root)
    manifest_path = config.path("paths.sources") / "manifest.jsonl"
    from ..sources import SourceManifest

    manifest = SourceManifest(manifest_path, repo_root)
    staging = config.path("paths.staging")
    staging.mkdir(parents=True, exist_ok=True)
    candidates_path = staging / "candidates.jsonl"
    state = StateStore(config.path("paths.state") / "generation_state.jsonl")
    caption_indexes = sorted((config.path("paths.sources")).glob("**/captions.jsonl"))

    categories = categories or config.categories()
    summary: dict[str, Any] = {"categories": {}, "candidates": str(candidates_path)}

    for category in categories:
        cat_cfg = config.category(category)
        converter_name = cat_cfg.get("converter")
        if not converter_name:
            log.warning("category %s has no converter configured; skipping", category)
            continue
        converter_cfg = config.converter(converter_name)
        converter = get_converter(converter_name, converter_cfg, repo_root)
        converter_key_hash = config_hash(converter_cfg)
        ok, reason = converter.available()
        if not ok:
            summary["categories"][category] = {"skipped": reason}
            log.warning("%s: converter %s unavailable: %s", category, converter_name, reason)
            continue
        chain = provider_chain(
            config.raw,
            repo_root,
            caption_indexes,
            allow_vlm=allow_vlm,
        )
        if provider_override:
            from ..captions.factory import build_provider

            chain = [build_provider(provider_override, config.raw, repo_root, caption_indexes)]
        # Manifest captions (imported artwork, hand-written metadata) act as sidecars.
        from ..captions.sidecar import SidecarCaptions

        if chain and isinstance(chain[0], SidecarCaptions):
            chain[0].add_entries(
                [
                    {
                        "id": item.id,
                        "caption": item.caption,
                        "caption_provider": item.caption_source or item.extra.get("caption_provider"),
                    }
                    for item in manifest.items(category)
                    if item.caption
                ],
                overwrite=False,
            )

        items = manifest.items(category)
        if only_ids:
            items = [item for item in items if item.id in set(only_ids)]
        counts = {"done": 0, "skipped": 0, "failed": 0, "total": len(items), "candidates": 0}
        for item in items:
            if limit_per_category is not None and counts["done"] >= limit_per_category:
                break
            base_key = StateStore.make_key(item.id, converter_name, converter_key_hash, cat_cfg.get("cols"))

            def variant_key(index: int, text: str, total: int) -> str:
                # Keep the legacy key for a single caption so existing state resumes.
                if total <= 1:
                    return base_key
                return f"{base_key}|caption:{index}:{stable_id('cap', text, length=8)}"

            preview_texts: list[str] | None = None
            first_provider = chain[0] if chain else None
            if first_provider is not None and hasattr(first_provider, "captions_for_id"):
                try:
                    preview_texts = list(first_provider.captions_for_id(item.id))
                except Exception:
                    preview_texts = None
            multi = preview_texts is not None and len(preview_texts) > 1
            preview_keys = (
                [variant_key(index, text, len(preview_texts)) for index, text in enumerate(preview_texts)]
                if multi and preview_texts is not None
                else []
            )
            if not multi:
                status = state.status(base_key)
                if status == "done" and not force:
                    counts["skipped"] += 1
                    continue
                if status == "failed" and not (retry_failed or force):
                    counts["skipped"] += 1
                    continue
            else:
                pending = []
                for key in preview_keys:
                    status = state.status(key)
                    if status == "done" and not force:
                        continue
                    if status == "failed" and not (retry_failed or force):
                        continue
                    pending.append(key)
                if not pending:
                    counts["skipped"] += 1
                    continue

            jobs: list[tuple[int, CaptionResult, str]] = []
            try:
                image = None
                meta: dict[str, Any] = {}
                stats: dict[str, Any] = {}
                if item.kind == "image":
                    source_image = load_image_rgb(item.resolved_path(repo_root))
                    image, meta = crop_with_mode(
                        source_image,
                        mode=cat_cfg.get("crop", "none"),
                        target_aspect=float(cat_cfg.get("target_aspect", 0.8)),
                        padding=cat_cfg.get("padding"),
                    )
                    stats = image_stats(image)
                captions = _resolve_captions(
                    item, image, category, chain, repo_root, stats, meta
                )
                total_captions = len(captions)
                for index, caption in enumerate(captions):
                    key = variant_key(index, caption.text, total_captions)
                    status = state.status(key)
                    if status == "done" and not force:
                        continue
                    if status == "failed" and not (retry_failed or force):
                        continue
                    jobs.append((index, caption, key))
                if not jobs:
                    counts["skipped"] += 1
                    continue
                result = converter.convert(image, item)
                text = result.text
                if cat_cfg.get("fade_background") and meta.get("face_box"):
                    rows, cols = ascii_dims(text)[1], ascii_dims(text)[0]
                    mask = subject_mask(rows, cols, image.shape[:2], face_box_in_crop(meta))
                    text = fade_background(text, mask)
                width, height = ascii_dims(text)
                base_id = stable_id(
                    config.get("dataset.id_prefixes", {}).get(category, category),
                    item.id, converter.name, result.config_hash, width, height,
                )
                written = 0
                for index, caption, key in jobs:
                    # First caption keeps the legacy id; extra captions get stable suffixes.
                    example_id = base_id if index == 0 else f"{base_id}_c{index + 1}"
                    example = {
                        "id": example_id,
                        "category": category,
                        "caption": caption.text,
                        "ascii_output": text,
                        "source": converter.name,
                        "rendering_mode": result.rendering_mode,
                        "width": int(width),
                        "height": int(height),
                        "quality_score": None,
                        "source_image": relative_to(item.resolved_path(repo_root), repo_root) if item.kind == "image" else None,
                        "converter": converter.name,
                        "converter_config_hash": result.config_hash,
                        "caption_provider": caption.provider,
                        "license": item.license,
                        "license_url": item.license_url,
                        "attribution": item.attribution,
                        "charset": result.charset,
                        "cell_aspect": float(cat_cfg.get("cell_aspect", 2.0)),
                        "metrics": {},
                        "created_at": now_iso(),
                        "provenance": {
                            "source_item_id": item.id,
                            "source_url": item.source_url,
                            "commons_title": item.extra.get("commons_title"),
                            "crop": meta,
                            "converter_metadata": result.metadata,
                            "caption_attributes": caption.attributes,
                            "caption_notes": caption.notes,
                            "caption_index": index,
                            "caption_count": total_captions,
                            "ink_polarity": result.ink_polarity,
                            "requested_cols": cat_cfg.get("cols"),
                        },
                    }
                    candidate = {
                        "example": example,
                        "source_item_id": item.id,
                        "image_path": example["source_image"],
                        "face_box": meta.get("face_box"),
                        "crop_box": meta.get("crop_box"),
                        "polarity": result.ink_polarity,
                        "requested_cols": cat_cfg.get("cols") if item.kind == "image" else None,
                        "review_required": bool(caption.needs_review),
                        "caption_index": index,
                    }
                    append_jsonl(candidates_path, candidate)
                    state.mark(key, "done", example_id=example_id, category=category)
                    written += 1
                counts["done"] += 1
                counts["candidates"] = counts.get("candidates", 0) + written
            except Exception as exc:
                error_keys = [key for _, _, key in jobs] or preview_keys or [base_key]
                for key in error_keys:
                    state.mark(key, "failed", error=f"{type(exc).__name__}: {exc}")
                counts["failed"] += 1
                log.warning("%s: generation failed: %s", item.id, exc)
        summary["categories"][category] = counts
        log.info(
            "%s: done=%d skipped=%d failed=%d",
            category, counts["done"], counts["skipped"], counts["failed"],
        )
    summary["state"] = state.summary()
    return summary
