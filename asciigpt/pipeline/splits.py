"""Deterministic train/val/test splits.

Splits are a pure function of the example id and a seed, so regenerating the
dataset never reshuffles existing examples. Pass ``group_key`` to keep
variants of the same source in one split.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable

from ..utils import sha256_text


def _bucket(key: str, seed: int) -> float:
    digest = sha256_text(f"{seed}:{key}")
    return int(digest[:8], 16) / 0xFFFFFFFF


def assign_split(key: str, ratios: dict[str, float], seed: int = 1337) -> str:
    point = _bucket(key, seed)
    cumulative = 0.0
    for name in ("train", "val", "test"):
        cumulative += float(ratios.get(name, 0.0))
        if point <= cumulative:
            return name
    return "train"


def split_records(
    records: Iterable[dict[str, Any]],
    ratios: dict[str, float],
    seed: int = 1337,
    group_key: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = group_key(record) if group_key else str(record.get("id"))
        groups[key].append(record)
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    buckets = {key: _bucket(key, seed) for key in groups}
    for key in sorted(groups):
        split = assign_split(key, ratios, seed)
        out.setdefault(split, []).extend(sorted(groups[key], key=lambda r: str(r.get("id"))))

    # Hash bucketing can leave a requested split empty on small datasets, which
    # silently removes the only evaluation data. Move the train group closest to
    # the empty split's bucket range so every requested split has an example.
    for name in ("val", "test"):
        if float(ratios.get(name, 0.0)) <= 0 or out[name]:
            continue
        if len(groups) < 3 or len(out["train"]) <= 1:
            break
        movable = {k for k in groups if any(r in out["train"] for r in groups[k])}
        if not movable:
            break
        key = max(movable, key=lambda k: buckets[k])
        out["train"] = [r for r in out["train"] if r not in groups[key]]
        out[name].extend(sorted(groups[key], key=lambda r: str(r.get("id"))))
    return out
