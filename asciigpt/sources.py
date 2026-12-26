"""Source manifest: every training example must trace back to a licensed source."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .imaging import discover_images
from .utils import ensure_dir, now_iso, read_jsonl, relative_to, write_jsonl

LICENSES: dict[str, dict[str, Any]] = {
    "public_domain": {
        "label": "Public domain",
        "url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "attribution_required": False,
    },
    "cc0": {
        "label": "CC0 1.0",
        "url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution_required": False,
    },
    "cc_by_2_0": {
        "label": "CC BY 2.0",
        "url": "https://creativecommons.org/licenses/by/2.0/",
        "attribution_required": True,
    },
    "cc_by_2_5": {
        "label": "CC BY 2.5",
        "url": "https://creativecommons.org/licenses/by/2.5/",
        "attribution_required": True,
    },
    "cc_by_3_0": {
        "label": "CC BY 3.0",
        "url": "https://creativecommons.org/licenses/by/3.0/",
        "attribution_required": True,
    },
    "cc_by_4_0": {
        "label": "CC BY 4.0",
        "url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution_required": True,
    },
    "cc_by_sa_2_0": {
        "label": "CC BY-SA 2.0",
        "url": "https://creativecommons.org/licenses/by-sa/2.0/",
        "attribution_required": True,
    },
    "cc_by_sa_2_5": {
        "label": "CC BY-SA 2.5",
        "url": "https://creativecommons.org/licenses/by-sa/2.5/",
        "attribution_required": True,
    },
    "cc_by_sa_3_0": {
        "label": "CC BY-SA 3.0",
        "url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "attribution_required": True,
    },
    "cc_by_sa_4_0": {
        "label": "CC BY-SA 4.0",
        "url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "attribution_required": True,
    },
    "cc_by_nc_sa_4_0": {
        "label": "CC BY-NC-SA 4.0",
        "url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "attribution_required": True,
    },
    "agpl_3_0": {
        "label": "AGPL-3.0",
        "url": "https://www.gnu.org/licenses/agpl-3.0.html",
        "attribution_required": True,
    },
    "project_authored": {"label": "Project-authored", "url": None, "attribution_required": False},
    "user_owned": {"label": "Owned by project owner", "url": None, "attribution_required": False},
    "research_only": {
        "label": "Research use only (not redistributable)",
        "url": None,
        "attribution_required": True,
    },
    "unknown": {"label": "Unknown licence", "url": None, "attribution_required": True},
}


@dataclass
class SourceItem:
    id: str
    path: str
    category: str
    kind: str = "image"  # image | ascii
    caption: str | None = None
    caption_source: str | None = None
    license: str = "unknown"
    license_url: str | None = None
    attribution: str | None = None
    source_url: str | None = None
    notes: str | None = None
    rendering_mode: str | None = None
    added_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "SourceItem":
        known = set(cls.__dataclass_fields__)
        kwargs = {k: record[k] for k in known if k in record}
        extra = {k: v for k, v in record.items() if k not in known}
        if extra:
            kwargs["extra"] = {**kwargs.get("extra", {}), **extra}
        return cls(**kwargs)

    def resolved_path(self, repo_root: Path) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else repo_root / p


class SourceManifest:
    """Append/update manifest of licensed sources, stored as JSONL."""

    def __init__(self, path: str | Path, repo_root: str | Path):
        self.path = Path(path)
        self.repo_root = Path(repo_root)
        self._items: dict[str, SourceItem] = {}
        for record in read_jsonl(self.path):
            item = SourceItem.from_record(record)
            self._items[item.id] = item

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterable[SourceItem]:
        return iter(self._items.values())

    def get(self, item_id: str) -> SourceItem | None:
        return self._items.get(item_id)

    def upsert(self, item: SourceItem) -> None:
        if item.license not in LICENSES:
            raise ValueError(f"{item.id}: unknown licence {item.license!r}; known: {sorted(LICENSES)}")
        item.added_at = item.added_at or now_iso()
        self._items[item.id] = item

    def items(self, category: str | None = None) -> list[SourceItem]:
        values = list(self._items.values())
        if category:
            values = [v for v in values if v.category == category]
        return sorted(values, key=lambda v: v.id)

    def save(self) -> int:
        ensure_dir(self.path.parent)
        return write_jsonl(self.path, (item.to_record() for item in self.items()))

    def add_directory(
        self,
        root: str | Path,
        category: str,
        license: str,
        *,
        license_url: str | None = None,
        attribution: str | None = None,
        source_url: str | None = None,
        kind: str = "image",
        id_prefix: str | None = None,
        rendering_mode: str | None = None,
        suffixes: tuple[str, ...] | None = None,
    ) -> int:
        root = Path(root)
        files = (
            discover_images(root)
            if kind == "image"
            else sorted(p for p in root.rglob("*") if p.is_file() and (suffixes is None or p.suffix.lower() in suffixes))
        )
        existing_paths = {str(item.resolved_path(self.repo_root)) for item in self._items.values()}
        added = 0
        for file in files:
            if str(file) in existing_paths:
                continue
            rel = relative_to(file, self.repo_root) if file.is_relative_to(self.repo_root) else str(file)
            item_id = f"{id_prefix or category}_{file.stem}"
            self.upsert(
                SourceItem(
                    id=item_id,
                    path=rel,
                    category=category,
                    kind=kind,
                    license=license,
                    license_url=license_url or LICENSES.get(license, {}).get("url"),
                    attribution=attribution,
                    source_url=source_url,
                    rendering_mode=rendering_mode,
                )
            )
            added += 1
        return added

    def validate(self) -> list[str]:
        problems: list[str] = []
        seen_paths: dict[str, str] = {}
        for item in self._items.values():
            if item.license not in LICENSES:
                problems.append(f"{item.id}: unknown licence {item.license!r}")
            if LICENSES.get(item.license, {}).get("attribution_required") and not item.attribution:
                problems.append(f"{item.id}: licence {item.license} requires attribution text")
            path = item.resolved_path(self.repo_root)
            if not path.exists():
                problems.append(f"{item.id}: missing file {path}")
            if str(path) in seen_paths:
                problems.append(f"{item.id}: duplicate path also used by {seen_paths[str(path)]}")
            seen_paths[str(path)] = item.id
            if not item.caption and item.kind == "ascii":
                problems.append(f"{item.id}: human ASCII artwork needs a caption")
        return problems
