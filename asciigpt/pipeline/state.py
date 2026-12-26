"""Append-only generation state, so batches can be resumed safely."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils import append_jsonl, now_iso, read_jsonl


class StateStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.entries: dict[str, dict[str, Any]] = {}
        for record in read_jsonl(self.path):
            key = record.get("key")
            if key:
                self.entries[key] = record

    @staticmethod
    def make_key(item_id: str, converter: str, config_hash: str, cols: int | None) -> str:
        return f"{item_id}|{converter}|{config_hash}|{cols}"

    def status(self, key: str) -> str | None:
        entry = self.entries.get(key)
        return entry.get("status") if entry else None

    def is_done(self, key: str) -> bool:
        return self.status(key) == "done"

    def mark(self, key: str, status: str, **fields: Any) -> None:
        record = {"key": key, "status": status, "updated_at": now_iso(), **fields}
        append_jsonl(self.path, record)
        self.entries[key] = record

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries.values():
            status = entry.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
        return counts
