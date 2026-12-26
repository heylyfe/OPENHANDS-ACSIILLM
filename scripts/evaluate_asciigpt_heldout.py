#!/usr/bin/env python3
"""Evaluate ASCII-GPT checkpoints on recorded held-out splits.

Default task ``portrait`` scores checkpoints on the recorded 50-portrait split
(``data/state/held_out.json``). Targets are regenerated with the released
asciinet_face converter and cached under ``data/reports/asciigpt/heldout-eval/``
(gitignored). Task ``lineart`` scores text/style checkpoints on the recorded
2,000-row line-art split (``data/state/held_out_lineart.json``). Each checkpoint
is scored with the same decode settings; raw reports and sample pairs stay out
of git and the tracked experiment note records the score table.

    python scripts/evaluate_asciigpt_heldout.py
    python scripts/evaluate_asciigpt_heldout.py --task lineart
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_CHECKPOINTS = [
    ("baseline", "data/checkpoints/asciigpt_tiny_001.pt"),
    ("improved", "data/checkpoints/asciigpt_tiny_v2_001.pt"),
]
DEFAULT_LINEART_CHECKPOINTS = [
    ("lineart_causal", "data/checkpoints/asciigpt_lineart_text_002.pt"),
]

import torch  # noqa: E402

from asciigpt.asciigpt_eval import (  # noqa: E402
    BlankCollapseError,
    aggregate_metrics,
    check_blank_collapse,
    evaluate_model_on_rows,
)
from asciigpt.asciigpt_model import AsciiGPT, AsciiGPTConfig  # noqa: E402
from asciigpt.config import load_config  # noqa: E402
from asciigpt.converters import get_converter  # noqa: E402
from asciigpt.held_out import (  # noqa: E402
    LINEART_SPLIT_FILENAME,
    PORTRAIT_SPLIT_FILENAME,
    load_held_out_ids,
)
from asciigpt.imaging import crop_with_mode, load_image_rgb  # noqa: E402
from asciigpt.sources import SourceManifest  # noqa: E402
from asciigpt.utils import now_iso, sha256_file, write_json  # noqa: E402


def parse_checkpoint_arg(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must look like name=path")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("checkpoint must look like name=path")
    return name.strip(), path.strip()


def load_curated_captions(sources_dir: Path) -> dict[str, str]:
    """First curated caption per source id from sidecar captions.jsonl files."""
    captions: dict[str, str] = {}
    for path in sorted(sources_dir.glob("**/captions.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            source_id = record.get("id")
            if not source_id or source_id in captions:
                continue
            values = record.get("captions")
            if values is None:
                values = [record.get("caption")]
            for value in values:
                if isinstance(value, dict):
                    value = value.get("caption")
                if value and str(value).strip():
                    captions[str(source_id)] = str(value).strip()
                    break
    return captions


def overlap_source_ids(dataset_path: str | Path, held_ids: list[str]) -> list[str]:
    """Held-out ids that already appeared as image-backed accepted rows."""
    path = Path(dataset_path)
    if not path.is_absolute():
        path = ROOT / path
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("source_image"):
                continue
            source_id = (row.get("provenance") or {}).get("source_item_id")
            if source_id:
                seen.add(str(source_id))
    return sorted(set(held_ids) & seen)


def build_heldout_rows(
    config,
    ids: list[str],
    cache_path: Path,
    *,
    rebuild: bool = False,
) -> list[dict[str, Any]]:
    if cache_path.exists() and not rebuild:
        rows = [
            json.loads(line)
            for line in cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cached_ids = sorted(str(row["id"]) for row in rows)
        if cached_ids == sorted(ids):
            return rows
    manifest = SourceManifest(config.path("paths.sources") / "manifest.jsonl", ROOT)
    items = {item.id: item for item in manifest.items("face")}
    captions = load_curated_captions(config.path("paths.sources"))
    category_cfg = config.category("face")
    converter_name = category_cfg.get("converter")
    converter = get_converter(converter_name, config.converter(converter_name), ROOT)
    ok, reason = converter.available()
    if not ok:
        raise RuntimeError(f"target converter {converter_name} unavailable: {reason}")
    rows: list[dict[str, Any]] = []
    for item_id in sorted(ids):
        if item_id not in items:
            raise KeyError(f"held-out id missing from face manifest: {item_id}")
        item = items[item_id]
        image_path = item.resolved_path(ROOT)
        image_rgb = load_image_rgb(image_path)
        image, meta = crop_with_mode(
            image_rgb,
            mode=category_cfg.get("crop", "none"),
            target_aspect=float(category_cfg.get("target_aspect", 0.8)),
            padding=category_cfg.get("padding"),
        )
        result = converter.convert(image, item)
        caption = captions.get(item_id) or (item.caption or "")
        if not caption.strip():
            raise ValueError(f"held-out portrait has no caption: {item_id}")
        try:
            image_rel = str(image_path.relative_to(ROOT))
        except ValueError:
            image_rel = str(image_path)
        rows.append(
            {
                "id": item_id,
                "category": "face",
                "caption": caption.strip(),
                "image_path": image_rel,
                "target_text": result.text,
                "converter": converter.name,
                "converter_config_hash": result.config_hash,
                "crop": meta,
                "target_chars": len(result.text),
            }
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return rows


def load_model_checkpoint(path: str | Path) -> tuple[AsciiGPT, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = AsciiGPTConfig.from_dict(payload.get("config", {}))
    model = AsciiGPT(config)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    return model, payload


def load_lineart_rows(dataset_path: str | Path, held_ids: list[str]) -> list[dict[str, Any]]:
    """Read held-out line-art rows from accepted JSONL in split-id order."""
    path = Path(dataset_path)
    if not path.is_absolute():
        path = ROOT / path
    wanted = {str(item_id) for item_id in held_ids}
    found: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get("id"))
            provenance = row.get("provenance") or {}
            source_id = str(provenance.get("source_item_id") or "")
            match = row_id if row_id in wanted else (source_id if source_id in wanted else None)
            if match is None or match in found:
                continue
            if str(row.get("category")) != "line_art":
                continue
            caption = str(row.get("caption") or "").strip()
            target = str(row.get("ascii_output") or "")
            if not caption or not target.strip():
                continue
            found[match] = {
                "id": match,
                "category": "line_art",
                "caption": caption,
                "style": str(row.get("style") or "line_art"),
                "target_text": target,
            }
    missing = sorted(wanted - set(found))
    if missing:
        raise KeyError(
            "held-out line-art ids missing from dataset: " + ", ".join(missing[:5])
        )
    return [found[item_id] for item_id in sorted(found)]


def run_evaluation(args) -> dict[str, Any]:
    if getattr(args, "task", "portrait") == "lineart":
        return run_lineart_evaluation(args)
    config = load_config(args.config, repo_root=ROOT)
    held_ids = load_held_out_ids(config, PORTRAIT_SPLIT_FILENAME)
    if not held_ids:
        raise RuntimeError("recorded portrait held-out split is empty or missing")
    out_dir = Path(args.out_dir or "data/reports/asciigpt/heldout-eval")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "heldout_eval_rows.jsonl"
    rows = build_heldout_rows(config, held_ids, cache_path, rebuild=args.rebuild_targets)
    overlap = overlap_source_ids(args.training_dataset, held_ids)
    overlap_set = set(overlap)
    unseen_ids = [item_id for item_id in held_ids if item_id not in overlap_set]

    checkpoints = args.checkpoint or DEFAULT_CHECKPOINTS
    summary: dict[str, Any] = {
        "created_at": now_iso(),
        "command": "python scripts/evaluate_asciigpt_heldout.py " + " ".join(sys.argv[1:]),
        "task": "portrait",
        "split_file": str(config.path("paths.state") / PORTRAIT_SPLIT_FILENAME),
        "held_out_count": len(held_ids),
        "target_generator": {
            "converter": rows[0].get("converter"),
            "converter_config_hash": rows[0].get("converter_config_hash"),
            "rows": len(rows),
            "cache": str(cache_path),
        },
        "decode": {
            "mode": args.decode_mode,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "confidence_threshold": getattr(args, "confidence_threshold", None),
            "seed": args.seed,
        },
        "training_overlap": {
            "source_ids": overlap,
            "overlap_count": len(overlap),
            "unseen_count": len(unseen_ids),
            "note": "accepted image rows in training_dataset that came from held-out portraits",
        },
        "blank_check": {
            "enabled": not getattr(args, "no_blank_check", False),
            "max_blank_acc": getattr(args, "blank_check_acc", 0.70),
            "min_ink_f1": getattr(args, "blank_check_min_ink_f1", 0.35),
        },
        "models": {},
    }
    blank_failures: list[str] = []
    for name, path in checkpoints:
        checkpoint_path = Path(path)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        model, payload = load_model_checkpoint(checkpoint_path)
        vocab = payload.get("vocab", {})
        style_vocab = payload.get("style_vocab", {})
        result = evaluate_model_on_rows(
            model,
            vocab,
            rows,
            style_vocab=style_vocab,
            batch_size=args.batch_size,
            decode_mode=args.decode_mode,
            temperature=args.temperature,
            top_k=args.top_k,
            confidence_threshold=getattr(args, "confidence_threshold", None),
            seed=args.seed,
            include_text=True,
        )
        per_sample = result["per_sample"]
        metrics = result["metrics"]
        unseen_metrics = aggregate_metrics([s for s in per_sample if s["id"] not in overlap_set])
        overlap_metrics = aggregate_metrics([s for s in per_sample if s["id"] in overlap_set])
        blank_check: dict[str, Any] = {"overall": None, "unseen": None}
        if not getattr(args, "no_blank_check", False):
            for label, check_metrics in (("overall", metrics), ("unseen", unseen_metrics)):
                if not check_metrics:
                    continue
                try:
                    blank_check[label] = check_blank_collapse(
                        check_metrics,
                        max_blank_acc=getattr(args, "blank_check_acc", 0.70),
                        min_ink_f1=getattr(args, "blank_check_min_ink_f1", 0.35),
                        context=f"{name} {label}",
                    )
                except BlankCollapseError as exc:
                    blank_failures.append(str(exc))
                    blank_check[label] = {
                        "blank_collapse": True,
                        "blank_acc": float(check_metrics.get("blank_acc", 0.0)),
                        "ink_f1": float(check_metrics.get("ink_f1", 0.0)),
                        "error": str(exc),
                    }
        model_report = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "config": payload.get("config", {}),
            "parameter_count": model.parameter_count(),
            "held_out_count": len(rows),
            "metrics": metrics,
            "metrics_unseen": unseen_metrics,
            "metrics_overlap": overlap_metrics,
            "blank_check": blank_check,
            "per_sample": [
                {key: value for key, value in sample.items() if not key.endswith("_text")}
                for sample in per_sample
            ],
        }
        (out_dir / f"{name}.json").write_text(
            json.dumps(model_report, indent=2) + "\n", encoding="utf-8"
        )
        sample_dir = out_dir / f"{name}_samples"
        sample_dir.mkdir(exist_ok=True)
        for index, sample in enumerate(per_sample[: max(0, args.sample_outputs)]):
            stem = f"sample_{index:02d}_{sample['id']}"
            (sample_dir / f"{stem}_generated.txt").write_text(
                str(sample.get("generated_text", "")) + "\n", encoding="utf-8"
            )
            (sample_dir / f"{stem}_target.txt").write_text(
                str(sample.get("target_text", "")) + "\n", encoding="utf-8"
            )
        summary["models"][name] = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": model_report["checkpoint_sha256"],
            "parameter_count": model.parameter_count(),
            "config": {
                "conditioning": model.config.conditioning,
                "caption_encoder": model.config.caption_encoder,
                "use_pad_token": model.config.use_pad_token,
                "grid_cols": model.config.grid_cols,
                "grid_rows": model.config.grid_rows,
                "d_model": model.config.d_model,
                "n_layers": model.config.n_layers,
            },
            "metrics": metrics,
            "metrics_unseen": unseen_metrics,
            "metrics_overlap": overlap_metrics,
            "blank_check": blank_check,
            "report_path": str(out_dir / f"{name}.json"),
            "samples_dir": str(sample_dir),
        }
    if blank_failures:
        summary["blank_collapse_failures"] = blank_failures
    write_json(out_dir / "summary.json", summary)
    print(
        f"held-out portraits: {len(held_ids)} "
        f"(training overlap {len(overlap)}, unseen {len(unseen_ids)})"
    )
    print(f"{'model':<24} {'rows':>5} {'char_acc':>9} {'ink_acc':>8} {'ink_f1':>8} {'blank_acc':>10}")
    for name, info in summary["models"].items():
        for label, count, metrics in (
            (name, len(held_ids), info["metrics"]),
            (name + "_unseen", len(unseen_ids), info["metrics_unseen"]),
        ):
            if not metrics:
                continue
            print(
                f"{label:<24} {count:>5} {metrics.get('char_acc', 0):>9.4f} "
                f"{metrics.get('ink_acc', 0):>8.4f} {metrics.get('ink_f1', 0):>8.4f} "
                f"{metrics.get('blank_acc', 0):>10.4f}"
            )
    print(f"saved {out_dir / 'summary.json'}")
    if blank_failures:
        raise BlankCollapseError("blank collapse check failed: " + "; ".join(blank_failures))
    return summary


def run_lineart_evaluation(args) -> dict[str, Any]:
    config = load_config(args.config, repo_root=ROOT)
    held_ids = load_held_out_ids(config, LINEART_SPLIT_FILENAME)
    if not held_ids:
        raise RuntimeError("recorded line-art held-out split is empty or missing")
    out_dir = Path(args.out_dir or "data/reports/asciigpt/heldout-eval-lineart")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_lineart_rows(args.training_dataset, held_ids)
    checkpoints = args.checkpoint or DEFAULT_LINEART_CHECKPOINTS
    summary: dict[str, Any] = {
        "created_at": now_iso(),
        "command": "python scripts/evaluate_asciigpt_heldout.py " + " ".join(sys.argv[1:]),
        "task": "lineart",
        "split_file": str(config.path("paths.state") / LINEART_SPLIT_FILENAME),
        "held_out_count": len(rows),
        "dataset": str(args.training_dataset),
        "decode": {
            "mode": args.decode_mode,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "confidence_threshold": getattr(args, "confidence_threshold", None),
            "seed": args.seed,
        },
        "blank_check": {
            "enabled": not getattr(args, "no_blank_check", False),
            "max_blank_acc": getattr(args, "blank_check_acc", 0.70),
            "min_ink_f1": getattr(args, "blank_check_min_ink_f1", 0.35),
        },
        "models": {},
    }
    blank_failures: list[str] = []
    for name, path in checkpoints:
        checkpoint_path = Path(path)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        model, payload = load_model_checkpoint(checkpoint_path)
        if model.config.conditioning != "text_style":
            raise ValueError(
                f"line-art evaluation needs a text_style checkpoint: {checkpoint_path} "
                f"is {model.config.conditioning!r}"
            )
        vocab = payload.get("vocab", {})
        style_vocab = payload.get("style_vocab", {}) or {"line_art": 0}
        result = evaluate_model_on_rows(
            model,
            vocab,
            rows,
            style_vocab=style_vocab,
            batch_size=args.batch_size,
            decode_mode=args.decode_mode,
            temperature=args.temperature,
            top_k=args.top_k,
            confidence_threshold=getattr(args, "confidence_threshold", None),
            seed=args.seed,
            include_text=True,
        )
        per_sample = result["per_sample"]
        metrics = result["metrics"]
        blank_check: dict[str, Any] = {"overall": None}
        if not getattr(args, "no_blank_check", False):
            try:
                blank_check["overall"] = check_blank_collapse(
                    metrics,
                    max_blank_acc=getattr(args, "blank_check_acc", 0.70),
                    min_ink_f1=getattr(args, "blank_check_min_ink_f1", 0.35),
                    context=f"{name} lineart",
                )
            except BlankCollapseError as exc:
                blank_failures.append(str(exc))
                blank_check["overall"] = {
                    "blank_collapse": True,
                    "blank_acc": float(metrics.get("blank_acc", 0.0)),
                    "ink_f1": float(metrics.get("ink_f1", 0.0)),
                    "error": str(exc),
                }
        model_report = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "config": payload.get("config", {}),
            "parameter_count": model.parameter_count(),
            "held_out_count": len(rows),
            "metrics": metrics,
            "blank_check": blank_check,
            "per_sample": [
                {key: value for key, value in sample.items() if not key.endswith("_text")}
                for sample in per_sample
            ],
        }
        (out_dir / f"{name}.json").write_text(
            json.dumps(model_report, indent=2) + "\n", encoding="utf-8"
        )
        sample_dir = out_dir / f"{name}_samples"
        sample_dir.mkdir(exist_ok=True)
        for index, sample in enumerate(per_sample[: max(0, args.sample_outputs)]):
            stem = f"sample_{index:02d}_{sample['id']}"
            (sample_dir / f"{stem}_generated.txt").write_text(
                str(sample.get("generated_text", "")) + "\n", encoding="utf-8"
            )
            (sample_dir / f"{stem}_target.txt").write_text(
                str(sample.get("target_text", "")) + "\n", encoding="utf-8"
            )
        summary["models"][name] = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": model_report["checkpoint_sha256"],
            "parameter_count": model.parameter_count(),
            "config": {
                "conditioning": model.config.conditioning,
                "decoder": model.config.decoder,
                "caption_encoder": model.config.caption_encoder,
                "use_pad_token": model.config.use_pad_token,
                "grid_cols": model.config.grid_cols,
                "grid_rows": model.config.grid_rows,
                "d_model": model.config.d_model,
                "n_layers": model.config.n_layers,
            },
            "metrics": metrics,
            "blank_check": blank_check,
            "report_path": str(out_dir / f"{name}.json"),
            "samples_dir": str(sample_dir),
        }
    if blank_failures:
        summary["blank_collapse_failures"] = blank_failures
    write_json(out_dir / "summary.json", summary)
    print(f"held-out line-art rows: {len(rows)}")
    print(f"{'model':<24} {'rows':>5} {'char_acc':>9} {'ink_acc':>8} {'ink_f1':>8} {'blank_acc':>10}")
    for name, info in summary["models"].items():
        metrics = info["metrics"]
        print(
            f"{name:<24} {len(rows):>5} {metrics.get('char_acc', 0):>9.4f} "
            f"{metrics.get('ink_acc', 0):>8.4f} {metrics.get('ink_f1', 0):>8.4f} "
            f"{metrics.get('blank_acc', 0):>10.4f}"
        )
    print(f"saved {out_dir / 'summary.json'}")
    if blank_failures:
        raise BlankCollapseError("blank collapse check failed: " + "; ".join(blank_failures))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--training-dataset", default="data/dataset/accepted.jsonl")
    parser.add_argument(
        "--task",
        choices=["portrait", "lineart"],
        default="portrait",
        help="held-out split to score: recorded 50 portraits or 2,000 line-art rows",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="output directory (defaults: heldout-eval for portrait, heldout-eval-lineart for lineart)",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=parse_checkpoint_arg,
        default=None,
        help="name=path (repeatable); defaults to baseline and improved checkpoints",
    )
    parser.add_argument("--decode-mode", choices=["sample", "argmax", "confidence"], default="sample")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sample-outputs", type=int, default=3)
    parser.add_argument("--rebuild-targets", action="store_true")
    parser.add_argument(
        "--no-blank-check",
        action="store_true",
        help="disable the loud failure when blank accuracy is high and ink F1 is low",
    )
    parser.add_argument(
        "--blank-check-acc",
        type=float,
        default=0.70,
        help="blank accuracy threshold for the blank-collapse check (default 0.70)",
    )
    parser.add_argument(
        "--blank-check-min-ink-f1",
        type=float,
        default=0.35,
        help="minimum ink F1 below which the blank-collapse check fails (default 0.35)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_evaluation(args)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
