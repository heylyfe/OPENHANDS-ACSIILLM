"""Curated captions: per-image text files and a JSONL keyed by source id.

A sidecar record may hold one caption (``caption``) or several captions:

    {"id": "item", "captions": ["First caption.", "Second caption."]}

Captions can also be objects with ``text``/``caption`` and optional
``caption_provider``, ``needs_review``, ``attributes`` and ``notes``. Multiple
JSONL records with the same id accumulate, in order. The first caption is the
legacy single-caption result; ``captions()`` returns every caption for callers
that generate one example per caption.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from ..utils import read_jsonl
from .base import CaptionContext, CaptionProvider, CaptionResult

SIDECAR_SUFFIXES = (".caption.txt", ".txt")


class SidecarCaptions(CaptionProvider):
    """Human-curated captions always win over generated ones."""

    name = "human_curated"

    def __init__(self, index_paths: list[str | Path] | None = None, extra_dirs: list[str | Path] | None = None):
        self.entries: dict[str, list[dict[str, Any]]] = {}
        for path in index_paths or []:
            for record in read_jsonl(path):
                self._append_record(record)
        self.extra_dirs = [Path(p) for p in (extra_dirs or [])]

    def _normalize_record(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        if not record.get("id"):
            return []
        base_provider = record.get("caption_provider")
        base_needs_review = bool(record.get("needs_review", False))
        base_attributes = record.get("attributes") or {}
        base_notes = record.get("notes", "")
        raw_captions: Any
        if "captions" in record and isinstance(record.get("captions"), list):
            raw_captions = record["captions"]
        elif record.get("caption"):
            raw_captions = [record["caption"]]
        else:
            raw_captions = []
        normalized: list[dict[str, Any]] = []
        for item in raw_captions:
            if isinstance(item, str):
                text = item
                provider = base_provider
                needs_review = base_needs_review
                attributes = base_attributes
                notes = base_notes
            elif isinstance(item, dict):
                text = item.get("caption") or item.get("text") or ""
                provider = item.get("caption_provider") or item.get("provider") or base_provider
                needs_review = bool(item.get("needs_review", base_needs_review))
                attributes = item.get("attributes") or base_attributes
                notes = item.get("notes", base_notes)
            else:
                continue
            text = " ".join(str(text).split())
            if not text:
                continue
            normalized.append(
                {
                    "id": str(record["id"]),
                    "caption": text,
                    "caption_provider": provider,
                    "needs_review": needs_review,
                    "attributes": dict(attributes or {}),
                    "notes": notes,
                }
            )
        return normalized

    def _append_record(self, record: dict[str, Any]) -> None:
        for entry in self._normalize_record(record):
            bucket = self.entries.setdefault(entry["id"], [])
            if not any(existing["caption"] == entry["caption"] for existing in bucket):
                bucket.append(entry)

    def _replace_record(self, record: dict[str, Any]) -> None:
        entries = self._normalize_record(record)
        if entries:
            self.entries[entries[0]["id"]] = entries

    def add_entries(self, records: list[dict[str, Any]], *, overwrite: bool = True) -> None:
        if overwrite:
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for record in records:
                if record.get("id"):
                    grouped[str(record["id"])].append(record)
            for item_id, item_records in grouped.items():
                merged: list[dict[str, Any]] = []
                for record in item_records:
                    for entry in self._normalize_record(record):
                        if not any(existing["caption"] == entry["caption"] for existing in merged):
                            merged.append(entry)
                if merged:
                    self.entries[item_id] = merged
            return
        for record in records:
            if not record.get("id"):
                continue
            if str(record["id"]) in self.entries:
                continue
            self._append_record(record)

    def captions_for_id(self, item_id: str) -> list[str]:
        return [entry["caption"] for entry in self.entries.get(item_id, [])]

    def _file_caption(self, item_path: Path) -> str | None:
        for suffix in SIDECAR_SUFFIXES:
            candidate = item_path.with_name(item_path.stem + suffix)
            if candidate.exists():
                text = candidate.read_text(encoding="utf-8").strip()
                if text:
                    return " ".join(text.split())
        return None

    @staticmethod
    def _result(record: dict[str, Any], default_provider: str) -> CaptionResult:
        return CaptionResult(
            text=record["caption"],
            provider=str(record.get("caption_provider") or default_provider),
            needs_review=bool(record.get("needs_review", False)),
            attributes=record.get("attributes") or {},
            notes=record.get("notes", ""),
        )

    def captions(self, context: CaptionContext) -> list[CaptionResult]:
        records = self.entries.get(context.item.id, [])
        if records:
            return [self._result(record, self.name) for record in records]
        path = context.item.resolved_path(context.repo_root)
        text = self._file_caption(path) if path.exists() else None
        if text:
            return [CaptionResult(text=text, provider=self.name, needs_review=False)]
        return []

    def caption(self, context: CaptionContext) -> CaptionResult | None:
        results = self.captions(context)
        return results[0] if results else None
