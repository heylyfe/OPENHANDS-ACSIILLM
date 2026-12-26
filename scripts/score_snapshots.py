"""Score fine-tune snapshots on held-out portraits with the visual metrics.

Teacher loss says how well a checkpoint imitates the teacher. This script asks
the question the dataset actually cares about: does the artwork still read as a
portrait? Every snapshot renders the same held-out portraits at the same size,
and the mean composite score, edge F1, tone correlation, SSIM and face IoU are
reported. Selection is on the composite (which includes structure), never on
face IoU.

    python scripts/score_snapshots.py data/checkpoints/snapshots/asciinet_face_finetuned
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asciigpt.config import load_config
from asciigpt.converters import get_converter
from asciigpt.imaging import crop_with_mode, load_image_rgb
from asciigpt.pipeline.benchmark import select_test_items
from asciigpt.quality.metrics import evaluate_artwork
from asciigpt.utils import write_json


def score_checkpoint(config, items, checkpoint: Path, cols: int, weights) -> dict:
    converter = get_converter(
        "asciinet_face_finetuned",
        {**config.converter("asciinet_face_finetuned"), "cols": cols, "checkpoint": str(checkpoint)},
        config.repo_root,
    )
    per_image = []
    for item in items:
        image = load_image_rgb(item.resolved_path(config.repo_root))
        crop, meta = crop_with_mode(image, mode="face_aware", target_aspect=0.8)
        conversion = converter.convert(crop, item)
        metrics = evaluate_artwork(
            str(item.resolved_path(config.repo_root)),
            conversion.text,
            face_box=meta.get("face_box"),
            weights=weights,
            polarity=conversion.ink_polarity,
        )
        per_image.append(
            {
                "id": item.id,
                "composite": round(metrics["composite_score"], 4),
                "face_iou": round(metrics.get("face_iou", 0.0), 4),
                "tone": round(metrics["tone_spearman"], 4),
                "ssim": round(metrics["ssim"], 4),
                "edge_f1": round(metrics.get("edge_f1", 0.0), 4),
            }
        )
    return {
        "checkpoint": checkpoint.name,
        "composite": round(float(np.mean([r["composite"] for r in per_image])), 4),
        "face_iou": round(float(np.mean([r["face_iou"] for r in per_image])), 4),
        "tone": round(float(np.mean([r["tone"] for r in per_image])), 4),
        "ssim": round(float(np.mean([r["ssim"] for r in per_image])), 4),
        "edge_f1": round(float(np.mean([r["edge_f1"] for r in per_image])), 4),
        "per_image": per_image,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", help="directory of step####.pt checkpoints")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--cols", type=int, default=128)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = load_config(args.config, repo_root=Path(__file__).resolve().parents[1])
    items = select_test_items(config)
    weights = config.get("quality.composite_weights")
    checkpoints = sorted(Path(args.snapshots).glob("step*.pt"))
    if not checkpoints:
        raise SystemExit(f"no snapshots in {args.snapshots}")

    rows = [score_checkpoint(config, items, ckpt, args.cols, weights) for ckpt in checkpoints]
    for row in rows:
        print(f"{row['checkpoint']:<14} composite {row['composite']:.4f}  edge_f1 {row['edge_f1']:.3f}  "
              f"tone {row['tone']:+.3f}  ssim {row['ssim']:.3f}  face_iou {row['face_iou']:.3f}")

    # Select on the composite: it is the only aggregate that includes structure.
    # Face IoU is kept as a reported column but never used for selection — it
    # rewards smooth tonal blobs, which is the regression we are trying to avoid.
    best = max(rows, key=lambda r: (r["composite"], r["edge_f1"]))
    print(f"best by composite then edge F1: {best['checkpoint']}")
    out = Path(args.out) if args.out else Path(args.snapshots) / "visual_scores.json"
    write_json(out, {"items": [i.id for i in items], "rows": rows, "best": best["checkpoint"]})
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
