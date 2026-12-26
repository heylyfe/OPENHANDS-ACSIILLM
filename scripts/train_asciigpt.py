#!/usr/bin/env python3
"""Train a small ASCII-GPT baseline from source images and captions to ASCII.

The default `tiny` preset is CPU-friendly (~0.3-0.5M parameters) and predicts
an image+caption-conditioned ASCII character grid (48x24 by default). It is a
working training-loop baseline, not the proposed 500M model.

Two conditioning modes share the same model class and training loop, chosen by
one flag (``--mode``):

- ``image_caption`` (default): source image + caption -> ASCII grid.
- ``text_style``: caption + style tag only -> ASCII grid. Use this for rows
  without source images, such as the human line_art corpus.

Example (image+caption):
    python scripts/train_asciigpt.py \
      --dataset data/dataset/accepted.jsonl \
      --out data/checkpoints/asciigpt_tiny_001.pt \
      --report-dir data/reports/asciigpt/001-tiny-baseline \
      --preset tiny --epochs 12 --batch-size 8 --lr 0.003 --seed 1337

Example (text/style on line art):
    python scripts/train_asciigpt.py --mode text_style --categories line_art \
      --dataset data/dataset/accepted.jsonl \
      --out data/checkpoints/asciigpt_lineart_text.pt \
      --report-dir data/reports/asciigpt/lineart-text --epochs 1

Smoke test on a tiny synthetic batch:
    python scripts/train_asciigpt.py --smoke

Checkpoints and reports stay under data/ (gitignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asciigpt.asciigpt_model import config_for_preset  # noqa: E402
from asciigpt.train_gpt import (  # noqa: E402
    DENSITY_BUCKET_LABELS,
    DENSITY_DEFAULT_BUCKET_WEIGHTS,
    run_smoke,
    run_training,
)


def parse_density_weights(value: str) -> tuple[float, ...]:
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if len(parts) != len(DENSITY_BUCKET_LABELS):
        raise argparse.ArgumentTypeError(
            f"need {len(DENSITY_BUCKET_LABELS)} comma-separated weights (one per density bucket)"
        )
    try:
        weights = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"bad density weight: {exc}") from exc
    if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
        raise argparse.ArgumentTypeError("density weights must be non-negative and sum above zero")
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(ROOT / "data/dataset/accepted.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "data/checkpoints/asciigpt_tiny.pt"))
    parser.add_argument("--report-dir", default=str(ROOT / "data/reports/asciigpt/tiny"))
    parser.add_argument("--mode", choices=["image_caption", "text_style"], default="image_caption")
    parser.add_argument(
        "--decoder",
        choices=["masked_cell", "causal"],
        default="masked_cell",
        help=(
            "masked_cell = parallel per-cell queries with local patch cross-attention (default); "
            "causal = legacy autoregressive decoder for old checkpoints"
        ),
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="image patch size in pixels for masked_cell (default 3)",
    )
    parser.add_argument(
        "--patch-dim",
        type=int,
        default=None,
        help="patch embedding width for masked_cell (default 48)",
    )
    parser.add_argument(
        "--patch-window",
        type=int,
        default=None,
        help="patch window radius each cell may attend to for masked_cell (default 1)",
    )
    parser.add_argument(
        "--local-attention-radius",
        type=int,
        default=1,
        help="radius of nearby-cell self-attention in the masked decoder (default 1; 0 disables)",
    )
    parser.add_argument(
        "--structure-loss-weight",
        type=float,
        default=0.1,
        help="weight of the silhouette edge/gradient loss on the ink mask (default 0.1; 0 disables)",
    )
    parser.add_argument(
        "--blank-class-weight",
        type=float,
        default=0.5,
        help="cross-entropy class weight for space/PAD blank classes (default 0.5; 1.0 disables)",
    )
    parser.add_argument(
        "--blank-penalty-weight",
        type=float,
        default=0.05,
        help="weight of the blank-probability penalty on ink target cells (default 0.05; 0 disables)",
    )
    parser.add_argument(
        "--blank-logit-penalty",
        type=float,
        default=0.0,
        help="subtract this margin from space/PAD logits during argmax decode (default 0; 0 disables)",
    )
    parser.add_argument(
        "--ink-amount-weight",
        type=float,
        default=0.5,
        help="weight of the ink-amount loss (expected ink cells vs target ink cells; default 0.5)",
    )
    parser.add_argument(
        "--contour-loss-weight",
        type=float,
        default=0.3,
        help="weight of the blurred-mask contour/silhouette loss (default 0.3)",
    )
    parser.add_argument(
        "--contour-blur-kernel",
        type=int,
        default=5,
        help="odd box-blur kernel size for the contour loss (default 5)",
    )
    parser.add_argument(
        "--continuity-weight",
        type=float,
        default=0.0,
        help="weight of the local stroke-continuity loss on neighbouring cells (default 0; off)",
    )
    parser.add_argument(
        "--glyph-class-weight",
        type=float,
        default=0.0,
        help="weight of the glyph ink-weight class loss (default 0; off)",
    )
    parser.add_argument(
        "--glyph-cap",
        type=int,
        default=0,
        help=(
            "cap decoded output to space plus the top N non-blank glyph types "
            "from training targets (default 0; no cap)"
        ),
    )
    parser.add_argument(
        "--balanced-density-sampling",
        action="store_true",
        help="sample training rows evenly across ink-density buckets, weighted to sparse buckets",
    )
    parser.add_argument(
        "--density-epoch-size",
        type=int,
        default=None,
        help="draws per epoch for balanced density sampling (default: train row count)",
    )
    parser.add_argument(
        "--density-bucket-weights",
        type=parse_density_weights,
        default=DENSITY_DEFAULT_BUCKET_WEIGHTS,
        help="comma-separated weights for 0-10%,10-25%,25-50%,>50% density buckets",
    )
    parser.add_argument(
        "--density-max-row-repeats",
        type=int,
        default=None,
        help="cap on how many times one row may be drawn per balanced epoch (default: no cap)",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="stop when validation loss has not improved for this many epochs (default: off)",
    )
    parser.add_argument(
        "--spatial-latent-blocks",
        type=int,
        default=0,
        help="learned caption-conditioned spatial latent grid blocks in masked_cell (default 0)",
    )
    parser.add_argument(
        "--image-preprocessing",
        choices=["matched", "legacy"],
        default="matched",
        help=(
            "matched = stored converter crop + grayscale (default); "
            "legacy = raw RGB used by old checkpoints"
        ),
    )
    parser.add_argument("--categories", default="", help="comma-separated category filter (text_style mode)")
    parser.add_argument(
        "--split-file",
        default=None,
        help="recorded held-out split JSON (text_style mode); overlap is refused",
    )
    parser.add_argument(
        "--held-out-file",
        default=str(ROOT / "data/state/held_out.json"),
        help="held-out portrait ids file; image mode refuses rows that match it",
    )
    parser.add_argument(
        "--drop-held-out",
        action="store_true",
        help="remove rows matching --held-out-file instead of refusing them",
    )
    parser.add_argument("--preset", choices=["tiny", "small"], default="tiny")
    parser.add_argument("--grid-cols", type=int, default=None)
    parser.add_argument("--grid-rows", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None, dest="n_layers")
    parser.add_argument("--heads", type=int, default=None, dest="n_heads")
    parser.add_argument("--ff", type=int, default=None, dest="dim_feedforward")
    parser.add_argument(
        "--caption-encoder",
        choices=["legacy", "attentive"],
        default="legacy",
        help="legacy mean pool or attentive BiGRU caption encoder",
    )
    parser.add_argument(
        "--pad-token",
        "--use-pad-token",
        action="store_true",
        dest="use_pad_token",
        help="add a PAD target class for blank cells outside the artwork bounding box",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--sample-temperature", type=float, default=0.9)
    parser.add_argument("--sample-top-k", type=int, default=20)
    parser.add_argument(
        "--decode-mode",
        choices=["sample", "argmax", "confidence"],
        default="sample",
        help=(
            "sample = top-k temperature (default 0.9/20); argmax = per-cell argmax; "
            "confidence = argmax on cells with softmax confidence >= threshold, low-temp sample elsewhere"
        ),
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.6,
        help="confidence decode threshold (default 0.6); cells at or above it use argmax",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine", "plateau"],
        default="constant",
        help="learning-rate schedule across epochs (default constant)",
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
        help="minimum LR as a fraction of --lr for cosine/plateau schedules (default 0.1)",
    )
    parser.add_argument(
        "--snapshot-dir",
        default=None,
        help="directory for unique per-epoch training snapshots (resume with --resume-from)",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="resume training from a per-epoch snapshot saved with --snapshot-dir",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run a tiny synthetic smoke training instead")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = "python scripts/train_asciigpt.py " + " ".join(sys.argv[1:] if argv is None else argv)
    try:
        if args.smoke:
            run_smoke(out_path=args.out, report_dir=args.report_dir, command=command, seed=args.seed)
            return 0
        overrides = {
            "grid_cols": args.grid_cols,
            "grid_rows": args.grid_rows,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "dim_feedforward": args.dim_feedforward,
            "conditioning": args.mode,
            "caption_encoder": args.caption_encoder,
            "use_pad_token": args.use_pad_token,
            "decoder": args.decoder,
            "patch_size": args.patch_size,
            "patch_dim": args.patch_dim,
            "patch_window": args.patch_window,
            "local_attention_radius": args.local_attention_radius,
            "spatial_latent_blocks": args.spatial_latent_blocks,
            "blank_logit_penalty": args.blank_logit_penalty,
            "image_preprocessing": args.image_preprocessing,
        }
        config = config_for_preset(args.preset, **overrides)
        run_training(
            dataset=args.dataset,
            repo_root=ROOT,
            out_path=args.out,
            report_dir=args.report_dir,
            config=config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            val_fraction=args.val_fraction,
            sample_count=args.sample_count,
            sample_temperature=args.sample_temperature,
            sample_top_k=args.sample_top_k,
            decode_mode=args.decode_mode,
            confidence_threshold=args.confidence_threshold,
            lr_schedule=args.lr_schedule,
            min_lr_ratio=args.min_lr_ratio,
            snapshot_dir=args.snapshot_dir,
            resume_from=args.resume_from,
            limit=args.limit,
            overwrite=args.overwrite,
            command=command,
            mode=args.mode,
            categories=[part.strip() for part in args.categories.split(",") if part.strip()] or None,
            split_file=args.split_file,
            held_out_file=args.held_out_file,
            drop_held_out=args.drop_held_out,
            structure_loss_weight=args.structure_loss_weight,
            blank_class_weight=args.blank_class_weight,
            blank_penalty_weight=args.blank_penalty_weight,
            ink_amount_weight=args.ink_amount_weight,
            contour_loss_weight=args.contour_loss_weight,
            contour_blur_kernel=args.contour_blur_kernel,
            continuity_weight=args.continuity_weight,
            glyph_class_weight=args.glyph_class_weight,
            glyph_cap=args.glyph_cap,
            balanced_density_sampling=args.balanced_density_sampling,
            density_epoch_size=args.density_epoch_size,
            density_bucket_weights=args.density_bucket_weights,
            density_max_row_repeats=args.density_max_row_repeats,
            early_stopping_patience=args.early_stopping_patience,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
