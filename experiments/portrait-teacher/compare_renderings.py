"""Compare portrait renderings at 128 columns.

(a) released AsciiNet, 128 cols, direct
(b) released AsciiNet, 256 cols, pooled 2x2 down to 128 cols
(c) portrait fine-tune, 128 cols, direct
(d) Grainrad reproduction, 128 cols

The point of (b): the released model carries more facial detail at higher
resolution. If pooling its density grid down to the target grid scores better
than rendering at the target grid directly, high-resolution supervision is a
better teacher than the same model rendered at 128 columns.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from asciigpt.ascii_art import RAMPS, ink_grid
from asciigpt.config import load_config
from asciigpt.converters import get_converter
from asciigpt.imaging import crop_with_mode, load_image_rgb
from asciigpt.pipeline.benchmark import select_test_items
from asciigpt.quality.metrics import evaluate_artwork
from asciigpt.sources import SourceItem
from asciigpt.utils import write_json

RAMP = RAMPS["classic"]


def pool_density(text: str, factor: int = 2) -> str:
    grid, _ = ink_grid(text)
    rows = grid.shape[0] // factor * factor
    cols = grid.shape[1] // factor * factor
    pooled = grid[:rows, :cols].reshape(rows // factor, factor, cols // factor, factor).mean(axis=(1, 3))
    lines = []
    for row in pooled:
        lines.append("".join(RAMP[min(len(RAMP) - 1, int(round(v * (len(RAMP) - 1))))] for v in row))
    return "\n".join(line.rstrip() for line in lines)


def main() -> int:
    config = load_config("configs/pipeline.yaml", repo_root=".")
    items = select_test_items(config)
    base = get_converter("asciinet_general", config.converter("asciinet_general"), ".")
    base_hi = get_converter("asciinet_general", {**config.converter("asciinet_general"), "cols": 256}, ".")
    fine = get_converter("asciinet_face_finetuned", config.converter("asciinet_face_finetuned"), ".")
    grain = get_converter("grainrad", config.converter("grainrad"), ".")

    weights = config.get("quality.composite_weights")
    rows = []
    for item in items:
        image = load_image_rgb(item.resolved_path("."))
        crop, meta = crop_with_mode(image, mode="face_aware", target_aspect=0.8)
        variants = {
            "released_128": base.convert(crop, item),
            "released_256_pooled": type(base.convert(crop, item))(  # same dataclass, new text
                text=pool_density(base_hi.convert(crop, item).text),
                rendering_mode="classic_ascii",
                charset="asciinet_release",
                converter="asciinet_general@256x2pool",
                config_hash="pooled",
                ink_polarity="dark_on_light",
                metadata={},
            ),
            "finetuned_128": fine.convert(crop, item),
            "grainrad_128": grain.convert(crop, item),
        }
        row = {"id": item.id}
        for name, conv in variants.items():
            m = evaluate_artwork(
                str(item.resolved_path(".")),
                conv.text,
                face_box=meta.get("face_box"),
                weights=weights,
                polarity=conv.ink_polarity,
            )
            row[name] = {
                "composite": round(m["composite_score"], 4),
                "tone": round(m["tone_spearman"], 4),
                "ssim": round(m["ssim"], 4),
                "edge_f1": round(m["edge_f1"], 4),
                "face_iou": round(m.get("face_iou", 0.0), 4),
                "face_detected": bool(m.get("face_detected_in_art")),
                "rows": conv.text.count("\n") + 1,
                "cols": max(len(line) for line in conv.text.split("\n")),
            }
        rows.append(row)
        print(item.id, {k: v["composite"] for k, v in row.items() if k != "id"})

    names = ["released_128", "released_256_pooled", "finetuned_128", "grainrad_128"]
    means = {
        name: {key: round(float(np.mean([r[name][key] for r in rows])), 4) for key in rows[0][name]}
        for name in names
    }
    payload = {"items": [i.id for i in items], "per_image": rows, "means": means}
    out = Path(__file__).with_name("comparison.json")
    write_json(out, payload)
    print(json.dumps(means, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
