#!/usr/bin/env python3
"""Create the recorded held-out split for the human line-art corpus.

Only accepted line_art rows with a caption and ASCII art are eligible. The
split file is ``data/state/held_out_lineart.json`` (tracked in git) and has the
same shape as the portrait split ``data/state/held_out.json``. Text/style
training refuses overlap between its training rows and this held-out set.

    python scripts/make_lineart_heldout_split.py --size 2000 --seed 1337
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.config import load_config  # noqa: E402
from asciigpt.held_out import (  # noqa: E402
    LINEART_SPLIT_FILENAME,
    held_out_path,
    write_held_out,
)


def select_lineart_ids(rows: list[dict], size: int, seed: int = 1337) -> list[str]:
    """Pick a deterministic held-out set of accepted line_art row ids."""
    eligible: dict[str, dict] = {}
    for row in rows:
        if row.get("category") != "line_art":
            continue
        if not str(row.get("caption") or "").strip():
            continue
        if not str(row.get("ascii_output") or "").strip():
            continue
        eligible[str(row["id"])] = row
    if len(eligible) < size:
        raise ValueError(
            f"need {size} eligible line_art rows for the held-out split, found {len(eligible)}"
        )
    ids = sorted(eligible)
    rng = random.Random(seed)
    rng.shuffle(ids)
    return sorted(ids[:size])


def source_kind(row: dict) -> str:
    source_id = str((row.get("provenance") or {}).get("source_item_id") or row.get("id") or "")
    if source_id.startswith("pickapic"):
        return "pickapic"
    if source_id.startswith("lineart_sve"):
        return "sve"
    return "project_other"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/dataset/accepted.jsonl")
    parser.add_argument("--size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    rows = []
    with dataset.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    line_rows = [row for row in rows if row.get("category") == "line_art"]
    selected = select_lineart_ids(rows, args.size, args.seed)
    selected_set = set(selected)
    source_counts = Counter(source_kind(row) for row in line_rows if str(row["id"]) in selected_set)
    held_source_counts = Counter(source_kind(row) for row in line_rows if str(row["id"]) not in selected_set)
    config = load_config(args.config, repo_root=ROOT)
    note = args.note or (
        f"{len(selected)} accepted line_art rows held out; training pool {len(line_rows) - len(selected)} "
        f"(source mix held-out {dict(sorted(source_counts.items()))})"
    )
    payload = write_held_out(
        config,
        selected,
        seed=args.seed,
        note=note,
        category="line_art",
        filename=LINEART_SPLIT_FILENAME,
    )
    print(f"wrote {held_out_path(config, LINEART_SPLIT_FILENAME)}: {payload['count']} line_art rows (seed {args.seed})")
    print(f"held-out source mix: {dict(sorted(source_counts.items()))}")
    print(f"training source mix: {dict(sorted(held_source_counts.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
