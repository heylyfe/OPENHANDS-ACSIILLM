"""Command line interface for the ASCII-GPT dataset pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import load_config
from .utils import get_logger, read_jsonl

log = get_logger("cli")


def _config(args):
    return load_config(args.config, repo_root=args.repo_root)


def cmd_audit(args) -> int:
    config = _config(args)
    from .converters.registry import available_converters
    from .sources import SourceManifest

    repo_root = Path(config.repo_root)
    manifest = SourceManifest(config.path("paths.sources") / "manifest.jsonl", repo_root)
    report: dict[str, Any] = {
        "repo_root": str(repo_root),
        "categories": {},
        "converters": available_converters(config, repo_root),
        "sources": {"total": len(manifest), "by_category": {}},
        "problems": manifest.validate(),
        "checkpoints": {},
    }
    for category in config.categories():
        items = manifest.items(category)
        report["categories"][category] = {
            "configured": config.category(category),
            "sources": len(items),
            "licences": sorted({item.license for item in items}),
        }
        report["sources"]["by_category"][category] = len(items)
    ckpt_dir = config.path("paths.checkpoints")
    if ckpt_dir.exists():
        for path in sorted(ckpt_dir.glob("*.pt")):
            report["checkpoints"][path.name] = {"bytes": path.stat().st_size}
    print(json.dumps(report, indent=2))
    return 0


def cmd_converters(args) -> int:
    config = _config(args)
    from .converters.registry import available_converters

    rows = available_converters(config, config.repo_root)
    width = max((len(r["name"]) for r in rows), default=10)
    for row in rows:
        status = "OK " if row.get("available") else "NO "
        print(f"{status} {row['name']:<{width}}  {row.get('type',''):<9} {row.get('reason','')}")
    return 0 if all(r.get("available") for r in rows) else 1


def cmd_generate(args) -> int:
    config = _config(args)
    from .pipeline.generate import generate

    summary = generate(
        config,
        categories=args.category or None,
        limit_per_category=args.limit,
        force=args.force,
        retry_failed=args.retry_failed,
        allow_vlm=not args.no_vlm,
        provider_override=args.caption_provider,
        only_ids=args.ids,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_validate(args) -> int:
    config = _config(args)
    from .pipeline.validate import validate_candidates

    summary = validate_candidates(
        config,
        candidates_path=args.candidates,
        accepted_path=args.accepted,
        rejected_path=args.rejected,
        check_duplicates=not args.no_duplicates,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_export(args) -> int:
    config = _config(args)
    from .pipeline.export import export_dataset

    stats = export_dataset(
        config,
        accepted_path=args.accepted,
        output_dir=args.out,
        exclude_unreviewed=args.exclude_unreviewed,
        copy_to=args.copy_to,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_finetune(args) -> int:
    config = _config(args)
    from .asciinet.finetune import finetune

    meta = finetune(
        config,
        cols=args.cols,
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        freeze=args.freeze,
        out_path=args.out,
        overwrite=args.overwrite,
        max_items=args.max_items,
        val_fraction=args.val_fraction,
        seed=args.seed,
        eval_every=args.eval_every,
        snapshot_every=args.snapshot_every,
        teacher_mode=args.teacher_mode,
        teacher_source_cols=args.teacher_source_cols,
        teacher_no_fade=args.teacher_no_fade,
        teacher_local_contrast=args.teacher_local_contrast,
        teacher_edge_sensitivity=args.teacher_edge_sensitivity,
        teacher_edge_sigma=args.teacher_edge_sigma,
        teacher_min_edge_px=args.teacher_min_edge_px,
        teacher_min_stroke_match=args.teacher_min_stroke_match,
        teacher_tone_weight=args.teacher_tone_weight,
        loss_weighting=args.loss_weighting,
        edge_loss_weight=args.edge_loss_weight,
        notes=args.notes,
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2))
    return 0


def cmd_benchmark(args) -> int:
    config = _config(args)
    from .pipeline.benchmark import run_benchmark

    payload = run_benchmark(
        config,
        cols=args.cols,
        out_dir=args.out,
        test_fraction=args.test_fraction,
        ids=args.ids,
        base_name=args.base,
        finetuned_name=args.finetuned,
        finetuned_checkpoint=args.finetuned_checkpoint,
    )
    print(json.dumps({k: v for k, v in payload.items() if k != "per_image"}, indent=2))
    return 0


def cmd_review(args) -> int:
    config = _config(args)
    from .quality.report import build_report, merge_decisions

    dataset_dir = config.path("paths.dataset")
    accepted_path = Path(args.accepted) if args.accepted else dataset_dir / "accepted.jsonl"
    rejected_path = Path(args.rejected) if args.rejected else dataset_dir / "rejected.jsonl"
    if args.merge:
        moved = merge_decisions(args.merge, accepted_path, rejected_path)
        print(json.dumps(moved, indent=2))
        return 0
    from .ascii_art import glyph_image  # noqa: F401  (ensures font availability)
    from .quality.report import ascii_png_data_uri  # noqa: F401

    entries = []
    for record in read_jsonl(accepted_path):
        entries.append(
            {
                "id": record.get("id"),
                "title": f"{record.get('id')} · {record.get('category')} · {record.get('converter')}",
                "caption": record.get("caption"),
                "image": str(Path(config.repo_root) / record["source_image"]) if record.get("source_image") else None,
                "panels": [{
                    "label": record.get("source") or "artwork",
                    "badge": f"score {record.get('quality_score')}",
                    "text": record.get("ascii_output", ""),
                    "metrics": record.get("metrics", {}),
                }],
                "notes": "accepted automatically; confirm by eye",
            }
        )
    for record in read_jsonl(rejected_path):
        example = record.get("example", record)
        entries.append(
            {
                "id": example.get("id"),
                "title": f"REJECTED · {example.get('id')} · {example.get('category')}",
                "caption": example.get("caption"),
                "image": str(Path(config.repo_root) / record["image_path"]) if record.get("image_path") else None,
                "panels": [{
                    "label": "rejected artwork",
                    "badge": "rejected",
                    "text": example.get("ascii_output", ""),
                    "metrics": record.get("metrics", {}),
                }],
                "notes": "; ".join(record.get("reasons", [])),
            }
        )
    out = Path(args.out) if args.out else config.path("paths.reports") / "review.html"
    build_report("Manual review", "Accept, reject or flag each example. Decisions are stored in your browser and "
                 "can be exported as JSON, then merged with `asciigpt review --merge decisions.json`.",
                 entries, out, review=True)
    print(f"review page: {out}  ({len(entries)} examples)")
    return 0


def cmd_verify_grainrad(args) -> int:
    """Check the internal Grainrad renderer against the saved browser exports."""
    import numpy as np

    from .converters.grainrad import GRAINRAD_CHARSETS, render_grainrad
    from .imaging import load_image_rgb

    samples = Path(args.samples)
    pairs = [
        ("face-crop.jpg", "face-standard-ow240.txt", 240, "STANDARD"),
        ("face-crop.jpg", "face-blocks-ow240.txt", 240, "BLOCKS"),
    ]
    results = []
    for image_name, text_name, rows, charset in pairs:
        image_path = samples / image_name
        text_path = samples / text_name
        if not image_path.exists() or not text_path.exists():
            log.warning("missing %s or %s", image_path, text_path)
            continue
        reference = text_path.read_text(encoding="utf-8").split("\n")
        if reference and reference[-1] == "":
            reference.pop()
        image = load_image_rgb(image_path)
        mine, out_rows, out_cols = render_grainrad(
            image, rows=rows, charset=charset, pad_lines=True
        )
        lines = mine.split("\n")
        ramp = GRAINRAD_CHARSETS[charset]
        width = max(len(line) for line in reference)
        agree = total = 0
        error = 0.0
        for ref, got in zip(reference, lines):
            for a, b in zip(ref.ljust(width), got.ljust(width)):
                agree += int(a == b)
                total += 1
                if a in ramp and b in ramp:
                    error += abs(ramp.index(a) - ramp.index(b))
        results.append(
            {
                "sample": text_name,
                "grid": f"{out_cols}x{out_rows}",
                "reference_grid": f"{width}x{len(reference)}",
                "cell_agreement": round(agree / max(1, total), 4),
                "mean_level_error": round(error / max(1, total), 4),
            }
        )
    print(json.dumps(results, indent=2))
    return 0


def cmd_status(args) -> int:
    config = _config(args)
    from .pipeline.state import StateStore

    state = StateStore(config.path("paths.state") / "generation_state.jsonl")
    dataset_dir = config.path("paths.dataset")
    counts = {
        name.removesuffix(".jsonl"): sum(1 for _ in path.open())
        for name in ("candidates.jsonl", "accepted.jsonl", "rejected.jsonl", "review.jsonl", "dataset.jsonl")
        if (path := (dataset_dir / name)).exists()
    }
    splits = {
        name: sum(1 for _ in (dataset_dir / f"{name}.jsonl").open())
        for name in ("train", "val", "test")
        if (dataset_dir / f"{name}.jsonl").exists()
    }
    print(json.dumps({"state": state.summary(), "dataset": {**counts, "total": counts.get("dataset", 0)}, "splits": splits}, indent=2))
    return 0


def cmd_caption(args) -> int:
    config = _config(args)
    from .captions import CaptionContext
    from .captions.factory import provider_chain
    from .imaging import crop_with_mode, image_stats, load_image_rgb
    from .sources import SourceManifest

    repo_root = Path(config.repo_root)
    manifest = SourceManifest(config.path("paths.sources") / "manifest.jsonl", repo_root)
    chain = provider_chain(config.raw, repo_root, sorted(config.path("paths.sources").glob("**/captions.jsonl")),
                           allow_vlm=not args.no_vlm)
    items = manifest.items(args.category)
    if args.limit:
        items = items[: args.limit]
    for item in items:
        image = load_image_rgb(item.resolved_path(repo_root))
        crop, meta = crop_with_mode(image, mode="face_aware" if item.category == "face" else "center",
                                    target_aspect=0.8 if item.category == "face" else 1.0)
        context = CaptionContext(item=item, image=crop, category=item.category, repo_root=repo_root,
                                 stats=image_stats(crop), face_info=meta)
        text, provider = "(none)", "-"
        for candidate in chain:
            result = candidate.caption(context)
            if result and result.text:
                text, provider = result.text, result.provider
                break
        print(f"{item.id}\t{provider}\t{text}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="asciigpt", description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml", help="pipeline configuration")
    parser.add_argument("--repo-root", default=".", help="repository root")
    parser.add_argument("--debug", action="store_true", help="re-raise exceptions with a traceback")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("audit", help="report sources, converters, checkpoints and problems")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("converters", help="list converters and availability")
    p.set_defaults(func=cmd_converters)

    p = sub.add_parser("generate", help="run batch generation (resumable)")
    p.add_argument("--category", action="append", help="limit to a category (repeatable)")
    p.add_argument("--limit", type=int, help="max new examples per category")
    p.add_argument("--force", action="store_true", help="regenerate even if marked done")
    p.add_argument("--retry-failed", action="store_true", help="retry items that failed")
    p.add_argument("--no-vlm", action="store_true", help="never use the local VLM for captions")
    p.add_argument("--caption-provider", help="force one caption provider")
    p.add_argument("--ids", nargs="*", help="only these source ids")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("validate", help="quality-control staged candidates")
    p.add_argument("--candidates")
    p.add_argument("--accepted")
    p.add_argument("--rejected")
    p.add_argument("--no-duplicates", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("export", help="write the final dataset, splits and card")
    p.add_argument("--accepted")
    p.add_argument("--out")
    p.add_argument("--exclude-unreviewed", action="store_true")
    p.add_argument("--copy-to")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("finetune", help="fine-tune AsciiNet on portraits")
    p.add_argument("--cols", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--freeze", default="context", choices=["none", "context", "context+grid"])
    p.add_argument("--out")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-items", type=int)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--teacher-mode", choices=["pipeline", "hi_res_pool"], default=None)
    p.add_argument("--teacher-source-cols", type=int, default=None)
    p.add_argument("--teacher-no-fade", action="store_true",
                   help="disable the teacher background fade (keeps background edges)")
    p.add_argument("--teacher-local-contrast", type=float, default=None)
    p.add_argument("--teacher-edge-sensitivity", type=float, default=None)
    p.add_argument("--teacher-edge-sigma", type=float, default=None)
    p.add_argument("--teacher-min-edge-px", type=int, default=None)
    p.add_argument("--teacher-min-stroke-match", type=float, default=None)
    p.add_argument("--teacher-tone-weight", type=float, default=None)
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="save intermediate checkpoints every N steps (for visual model selection)")
    p.add_argument("--loss-weighting", choices=["none", "inverse_sqrt", "inverse_sqrt_edge"], default="none",
                   help="inverse_sqrt up-weights rare glyphs; inverse_sqrt_edge also up-weights contour cells")
    p.add_argument("--edge-loss-weight", type=float, default=0.0,
                   help="weight of the differentiable brightness-gradient loss term")
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_finetune)

    p = sub.add_parser("benchmark", help="compare released vs fine-tuned AsciiNet on held-out portraits")
    p.add_argument("--cols", type=int, default=128)
    p.add_argument("--out")
    p.add_argument("--test-fraction", type=float, default=0.3)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--base")
    p.add_argument("--finetuned")
    p.add_argument("--finetuned-checkpoint", help="compare a specific checkpoint instead of the configured one")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("review", help="build a manual review page or merge decisions")
    p.add_argument("--accepted")
    p.add_argument("--rejected")
    p.add_argument("--out")
    p.add_argument("--merge", help="JSON decisions file to apply")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("verify-grainrad", help="check the internal renderer against saved Grainrad exports")
    p.add_argument("--samples", default="experiments/grainrad/samples")
    p.set_defaults(func=cmd_verify_grainrad)

    p = sub.add_parser("status", help="generation state and dataset row counts")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("caption", help="print resolved captions for sources")
    p.add_argument("--category", default="face")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--no-vlm", action="store_true")
    p.set_defaults(func=cmd_caption)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # surface a clean error, not a traceback dump
        log.error("%s: %s", type(exc).__name__, exc)
        if getattr(args, "debug", False):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
