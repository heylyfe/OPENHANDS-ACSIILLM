"""Score the fine-tune teacher itself on the held-out portraits.

Distillation cannot beat its teacher. Every portrait fine-tune so far renders
with edge F1 near 0.57 while the released AsciiNet scores 0.61, which suggests
the student is copying a teacher that is already weaker on structure. This
script renders the teacher text for the held-out portraits and scores it with
the same metrics as the benchmark, so the ceiling is visible:

    python scripts/score_teacher.py --cols 128
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from asciigpt.asciinet.finetune import _upstream, portrait_teacher_text
from asciigpt.config import load_config
from asciigpt.imaging import crop_with_mode, load_image_rgb
from asciigpt.pipeline.benchmark import select_test_items
from asciigpt.quality.metrics import evaluate_artwork
from asciigpt.utils import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--cols", type=int, default=128)
    parser.add_argument("--variant", default="configured",
                        help="'configured' uses asciinet_finetune.teacher; 'no_fade' disables the background fade")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = load_config(args.config, repo_root=Path(__file__).resolve().parents[1])
    _upstream(Path(config.repo_root))
    teacher = dict(config.section("asciinet_finetune").get("teacher", {}))
    teacher.setdefault("mode", "pipeline")
    if args.variant == "no_fade":
        teacher["fade_background"] = False
    weights = config.get("quality.composite_weights")

    core = _upstream(Path(config.repo_root))[0]
    per_image = []
    for item in select_test_items(config):
        image = load_image_rgb(item.resolved_path(config.repo_root))
        crop, meta = crop_with_mode(image, mode="face_aware", target_aspect=0.8)
        pil = Image.fromarray(crop)
        rows = max(1, int(round(args.cols * (1.0 / 0.8) * (core.CELL_W / core.CELL_H))))
        pil = pil.resize((args.cols * core.CELL_W, rows * core.CELL_H), Image.LANCZOS)
        text = portrait_teacher_text(pil, cols=args.cols, options=teacher)
        metrics = evaluate_artwork(
            str(item.resolved_path(config.repo_root)), text, face_box=meta.get("face_box"), weights=weights
        )
        per_image.append(
            {
                "id": item.id,
                "composite": round(metrics["composite_score"], 4),
                "edge_f1": round(metrics.get("edge_f1", 0.0), 4),
                "tone": round(metrics["tone_spearman"], 4),
                "ssim": round(metrics["ssim"], 4),
                "ink_ratio": round(metrics.get("ink_ratio", 0.0), 4),
            }
        )

    summary = {
        "variant": args.variant,
        "cols": args.cols,
        "teacher_options": teacher,
        "composite": round(float(np.mean([r["composite"] for r in per_image])), 4),
        "edge_f1": round(float(np.mean([r["edge_f1"] for r in per_image])), 4),
        "tone": round(float(np.mean([r["tone"] for r in per_image])), 4),
        "ssim": round(float(np.mean([r["ssim"] for r in per_image])), 4),
        "per_image": per_image,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=2))
    out = Path(args.out) if args.out else (
        Path(config.path("paths.reports")) / "portrait_benchmark" / f"teacher_scores_{args.variant}.json"
    )
    write_json(out, summary)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
