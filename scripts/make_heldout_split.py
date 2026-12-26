#!/usr/bin/env python3
"""Create the recorded held-out portrait split used by the fine-tune benchmark.

Only face sources with an existing image and a curated sidecar caption are
eligible. The split file is ``data/state/held_out.json`` (tracked in git).

    python scripts/make_heldout_split.py --size 50 --seed 1337
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.config import load_config  # noqa: E402
from asciigpt.held_out import held_out_path, select_held_out, write_held_out  # noqa: E402
from asciigpt.sources import SourceManifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    config = load_config(args.config, repo_root=ROOT)
    manifest = SourceManifest(config.path("paths.sources") / "manifest.jsonl", ROOT)
    items = [item for item in manifest.items("face") if item.resolved_path(ROOT).exists()]
    curated: dict[str, list[str]] = {}
    for path in sorted(config.path("paths.sources").glob("**/captions.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("id"):
                values = record.get("captions") or [record.get("caption")]
                curated[str(record["id"])] = [str(v) for v in values if v]
    captioned_ids = {item_id for item_id, texts in curated.items() if texts}
    selected = select_held_out(items, size=args.size, seed=args.seed, captioned_ids=captioned_ids)
    payload = write_held_out(
        config,
        [item.id for item in selected],
        seed=args.seed,
        note=args.note or f"{len(selected)} face portraits with curated captions",
    )
    print(f"wrote {held_out_path(config)}: {payload['count']} portraits (seed {args.seed})")
    print(f"remaining unheld face sources: {len(items) - len(selected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
