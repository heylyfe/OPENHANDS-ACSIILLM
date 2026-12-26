"""Recorded held-out portrait split shared by the fine-tune and benchmark.

The split lives in ``data/state/held_out.json`` and is committed so a benchmark
run can be repeated by anyone. It is separate from the dataset export splits:
held-out portraits evaluate the portrait fine-tune and must not be used as
training rows for it.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

from .utils import now_iso, write_json


PORTRAIT_SPLIT_FILENAME = "held_out.json"
LINEART_SPLIT_FILENAME = "held_out_lineart.json"


def held_out_path(config, filename: str = PORTRAIT_SPLIT_FILENAME) -> Path:
    return config.path("paths.state") / filename


def load_held_out_ids(config, filename: str = PORTRAIT_SPLIT_FILENAME) -> list[str]:
    path = held_out_path(config, filename)
    if not path.exists():
        return []
    payload = json.loads(path.read_text())
    ids = payload.get("ids", []) if isinstance(payload, dict) else payload
    return [str(item_id) for item_id in (ids or [])]


def write_held_out(
    config,
    ids: Iterable[str],
    *,
    seed: int = 1337,
    note: str = "",
    category: str = "face",
    filename: str = PORTRAIT_SPLIT_FILENAME,
) -> dict[str, Any]:
    ordered = sorted(str(item_id) for item_id in ids)
    payload = {
        "category": str(category),
        "ids": ordered,
        "count": len(ordered),
        "seed": int(seed),
        "created_at": now_iso(),
        "note": note,
    }
    write_json(held_out_path(config, filename), payload)
    return payload


def select_held_out(
    items: Iterable[Any],
    *,
    size: int,
    seed: int = 1337,
    captioned_ids: Iterable[str] | None = None,
) -> list[Any]:
    """Pick a deterministic held-out set from eligible portrait items."""
    captions = set(captioned_ids) if captioned_ids is not None else None
    eligible = sorted(
        (item for item in items if captions is None or item.id in captions),
        key=lambda item: item.id,
    )
    if len(eligible) < size:
        raise ValueError(
            f"need {size} eligible portraits for the held-out split, found {len(eligible)}"
        )
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return sorted(eligible[:size], key=lambda item: item.id)


def split_portrait_items(
    config,
    items: Iterable[Any],
    *,
    seed: int = 1337,
    val_fraction: float = 0.2,
) -> tuple[list[Any], list[Any], str]:
    """Return (train_items, val_items, source) using the recorded split when present."""
    items = list(items)
    wanted = load_held_out_ids(config)
    if wanted:
        wanted_set = set(wanted)
        known = {item.id for item in items}
        missing = sorted(wanted_set - known)
        if missing:
            raise RuntimeError(
                "held-out split references ids missing from the face manifest: "
                + ", ".join(missing[:5])
            )
        val_items = sorted((item for item in items if item.id in wanted_set), key=lambda i: i.id)
        train_items = sorted((item for item in items if item.id not in wanted_set), key=lambda i: i.id)
        if len(val_items) < 2:
            raise RuntimeError("held-out split has fewer than 2 portraits")
        return train_items, val_items, "held_out_file"
    ordered = sorted(items, key=lambda item: item.id)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_val = max(2, int(round(len(ordered) * val_fraction)))
    return ordered[n_val:], ordered[:n_val], "deterministic_seed"
