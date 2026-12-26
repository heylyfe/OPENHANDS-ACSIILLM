"""Curated captions: per-image text files and a JSONL keyed by source id."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils import read_jsonl
from .base import CaptionContext, CaptionProvider, CaptionResult

SIDECAR_SUFFIXES = (".caption.txt", ".txt")


class SidecarCaptions(CaptionProvider):
    """Human-curated captions always win over generated ones."""

    name = "human_curated"

    def __init__(self, index_paths: list[str | Path] | None = None, extra_dirs: list[str | Path] | None = None):
        self.entries: dict[str, dict[str, Any]] = {}
        for path in index_paths or []:
            for record in read_jsonl(path):
                if record.get("id") and record.get("caption"):
                    self.entries[record["id"]] = record
        self.extra_dirs = [Path(p) for p in (extra_dirs or [])]

    def add_entries(self, records: list[dict[str, Any]], *, overwrite: bool = True) -> None:
        for record in records:
            if record.get("id") and record.get("caption"):
                if not overwrite and record["id"] in self.entries:
                    continue
                self.entries[record["id"]] = record

    def _file_caption(self, item_path: Path) -> str | None:
        for suffix in SIDECAR_SUFFIXES:
            candidate = item_path.with_name(item_path.stem + suffix)
            if candidate.exists():
                text = candidate.read_text(encoding="utf-8").strip()
                if text:
                    return " ".join(text.split())
        return None

    def caption(self, context: CaptionContext) -> CaptionResult | None:
        record = self.entries.get(context.item.id)
        if record:
            return CaptionResult(
                text=" ".join(str(record["caption"]).split()),
                provider=str(record.get("caption_provider") or self.name),
                needs_review=bool(record.get("needs_review", False)),
                attributes=record.get("attributes") or {},
                notes=record.get("notes", ""),
            )
        path = context.item.resolved_path(context.repo_root)
        text = self._file_caption(path) if path.exists() else None
        if text:
            return CaptionResult(text=text, provider=self.name, needs_review=False)
        return None
