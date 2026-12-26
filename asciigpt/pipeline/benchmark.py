"""Controlled experiment: released AsciiNet vs the portrait fine-tune.

Identical test portraits, identical face-aware crops, identical rendering
options and dimensions, identical captions. Only the checkpoint differs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..captions import CaptionContext
from ..captions.factory import provider_chain
from ..converters import get_converter
from ..imaging import crop_with_mode, image_stats, load_image_rgb
from ..quality.metrics import evaluate_artwork
from ..quality.report import build_report, write_review_csv
from ..sources import SourceItem, SourceManifest
from ..utils import ensure_dir, get_logger, now_iso, write_json
from .splits import split_records

log = get_logger("pipeline.benchmark")

METRIC_KEYS = (
    "composite_score", "tone_spearman", "ssim", "edge_f1", "gradient_correlation",
    "contrast_ratio", "ink_ratio", "face_detected_in_art", "face_iou", "unique_chars",
)


def _caption_for(item: SourceItem, image, repo_root: Path, config) -> str:
    chain = provider_chain(config.raw, repo_root, sorted(config.path("paths.sources").glob("**/captions.jsonl")), allow_vlm=False)
    context = CaptionContext(
        item=item, image=image, category="face", repo_root=repo_root,
        stats=image_stats(image), face_info={},
    )
    for provider in chain:
        try:
            result = provider.caption(context)
        except Exception:
            continue
        if result and result.text:
            return result.text
    return ""


def finetune_val_ids(config) -> list[str]:
    """Portraits the fine-tune held out; the only honest test set for it."""
    report = config.path("paths.reports") / "training" / "asciinet_face_finetuned.json"
    if not report.exists():
        return []
    payload = json.loads(report.read_text())
    return list(payload.get("val_items") or [])


def select_test_items(config, *, test_fraction: float = 0.3, seed: int = 1337, ids: list[str] | None = None) -> list[SourceItem]:
    repo_root = Path(config.repo_root)
    manifest = SourceManifest(config.path("paths.sources") / "manifest.jsonl", repo_root)
    items = manifest.items("face")
    if ids:
        wanted = set(ids)
        return [item for item in items if item.id in wanted]
    from ..held_out import load_held_out_ids

    recorded = load_held_out_ids(config)
    if recorded:
        wanted = set(recorded)
        chosen = [item for item in items if item.id in wanted and item.resolved_path(repo_root).exists()]
        if len(chosen) >= 2:
            log.info("benchmarking on the %d portraits in the recorded held-out split", len(chosen))
            return chosen
    held_out = finetune_val_ids(config)
    if held_out:
        wanted = set(held_out)
        chosen = [item for item in items if item.id in wanted and item.resolved_path(repo_root).exists()]
        if len(chosen) >= 2:
            log.info("benchmarking on the %d portraits held out by the fine-tune", len(chosen))
            return chosen
    records = [{"id": item.id} for item in items]
    splits = split_records(records, {"train": 1.0 - test_fraction, "val": 0.0, "test": test_fraction}, seed)
    test_ids = {r["id"] for r in splits["test"]}
    chosen = [item for item in items if item.id in test_ids]
    # Guarantee a usable benchmark even with a tiny corpus.
    if len(chosen) < 4:
        chosen = sorted(items, key=lambda i: i.id)[-4:]
    return chosen


def finetune_run_teacher(config) -> dict[str, Any]:
    """Teacher options actually used by the latest fine-tune run.

    A run may override the configured teacher (for example --teacher-no-fade).
    Its report records the options, and scoring it against the configured
    teacher instead would compare the student with the wrong targets.
    """
    report = config.path("paths.reports") / "training" / "asciinet_face_finetuned.json"
    if report.exists():
        payload = json.loads(report.read_text())
        teacher = payload.get("teacher")
        if isinstance(teacher, dict) and teacher:
            return dict(teacher)
    return dict(config.section("asciinet_finetune").get("teacher", {}))


def _teacher_scores(config, items: list[SourceItem], cols: int, base, finetuned) -> dict[str, Any]:
    """Score both checkpoints against the portrait teacher on the held-out set."""
    try:
        from ..asciinet.finetune import build_cache, score_checkpoint

        teacher = finetune_run_teacher(config)
        meta = build_cache(
            items,
            config,
            cols=cols,
            cache_dir=config.path("paths.staging") / "finetune_cache",
            teacher_options=teacher,
            split="benchmark",
        )
        base_ckpt = getattr(base, "checkpoint", None)
        fine_ckpt = getattr(finetuned, "checkpoint", None)
        return {
            "base": score_checkpoint(config, meta, base_ckpt),
            "finetuned": score_checkpoint(config, meta, fine_ckpt),
        }
    except Exception as exc:  # a missing vendor clone must not sink the visual comparison
        log.warning("teacher-target scoring skipped: %s: %s", type(exc).__name__, exc)
        return {}


def _aggregate(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0}
    return {
        "mean": round(float(np.mean(values)), 4),
        "median": round(float(np.median(values)), 4),
        "std": round(float(np.std(values)), 4),
    }


def _bootstrap_ci(deltas: list[float], seed: int = 1337, rounds: int = 2000) -> tuple[float, float]:
    if len(deltas) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(deltas, size=len(deltas), replace=True))) for _ in range(rounds)]
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def run_benchmark(
    config,
    *,
    cols: int = 128,
    out_dir: str | Path | None = None,
    test_fraction: float = 0.3,
    ids: list[str] | None = None,
    base_name: str | None = None,
    finetuned_name: str | None = None,
    finetuned_checkpoint: str | None = None,
) -> dict[str, Any]:
    repo_root = Path(config.repo_root)
    bench_cfg = config.section("benchmark")
    base_name = base_name or bench_cfg.get("base_converter", "asciinet_general")
    finetuned_name = finetuned_name or bench_cfg.get("finetuned_converter", "asciinet_face_finetuned")
    min_delta = float(bench_cfg.get("min_delta", 0.02))
    min_win_rate = float(bench_cfg.get("min_win_rate", 0.6))

    base = get_converter(base_name, {**config.converter(base_name), "cols": cols}, repo_root)
    finetuned_cfg = {**config.converter(finetuned_name), "cols": cols}
    if finetuned_checkpoint:
        finetuned_cfg["checkpoint"] = str(finetuned_checkpoint)
    finetuned = get_converter(finetuned_name, finetuned_cfg, repo_root)
    for converter in (base, finetuned):
        ok, reason = converter.available()
        if not ok:
            raise RuntimeError(f"{converter.name} unavailable: {reason}")

    items = select_test_items(config, test_fraction=test_fraction, ids=ids)
    if not items:
        raise RuntimeError("no portrait test items found; run scripts/fetch_sources.py first")
    out_dir = Path(out_dir) if out_dir else config.path("paths.reports") / "portrait_benchmark"
    ensure_dir(out_dir)
    (out_dir / "ascii").mkdir(exist_ok=True)

    entries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for item in items:
        image = load_image_rgb(item.resolved_path(repo_root))
        crop, meta = crop_with_mode(image, mode="face_aware", target_aspect=0.8)
        caption = _caption_for(item, crop, repo_root, config)
        results = {}
        for converter in (base, finetuned):
            conversion = converter.convert(crop, item)
            metrics = evaluate_artwork(
                str(item.resolved_path(repo_root)),
                conversion.text,
                face_box=meta.get("face_box"),
                weights=config.get("quality.composite_weights"),
                polarity=conversion.ink_polarity,
            )
            results[converter.name] = {"conversion": conversion, "metrics": metrics}
            stem = f"{item.id}__{converter.name}"
            (out_dir / "ascii" / f"{stem}.txt").write_text(conversion.text + "\n", encoding="utf-8")
        base_m = results[base.name]["metrics"]
        fine_m = results[finetuned.name]["metrics"]
        row = {
            "id": item.id,
            "caption": caption,
            "cols": cols,
            "base_composite": base_m["composite_score"],
            "finetuned_composite": fine_m["composite_score"],
            "delta_composite": round(fine_m["composite_score"] - base_m["composite_score"], 4),
            "base_face_detected": base_m.get("face_detected_in_art"),
            "finetuned_face_detected": fine_m.get("face_detected_in_art"),
            "base_face_iou": base_m.get("face_iou", 0.0),
            "finetuned_face_iou": fine_m.get("face_iou", 0.0),
            "base_tone": base_m["tone_spearman"],
            "finetuned_tone": fine_m["tone_spearman"],
            "base_ssim": base_m["ssim"],
            "finetuned_ssim": fine_m["ssim"],
            "base_edge_f1": base_m["edge_f1"],
            "finetuned_edge_f1": fine_m["edge_f1"],
            "base_ink": base_m["ink_ratio"],
            "finetuned_ink": fine_m["ink_ratio"],
        }
        rows.append(row)
        entries.append(
            {
                "id": item.id,
                "title": f"{item.id}  ·  {cols} columns",
                "image": str(item.resolved_path(repo_root)),
                "caption": caption,
                "panels": [
                    {
                        "label": "Original AsciiNet (released weights)",
                        "badge": f"score {base_m['composite_score']:.2f}",
                        "text": results[base.name]["conversion"].text,
                        "metrics": base_m,
                    },
                    {
                        "label": "Fine-tuned AsciiNet (portraits)",
                        "badge": f"score {fine_m['composite_score']:.2f}",
                        "text": results[finetuned.name]["conversion"].text,
                        "metrics": fine_m,
                    },
                ],
                "notes": f"face detected in source: {bool(meta.get('face_detected'))}; crop {meta.get('crop_box')}",
            }
        )
        log.info(
            "%s: base %.3f -> finetuned %.3f (delta %+.3f)",
            item.id, base_m["composite_score"], fine_m["composite_score"], row["delta_composite"],
        )

    teacher_scores = _teacher_scores(config, items, cols, base, finetuned)

    deltas = [row["delta_composite"] for row in rows]
    wins = sum(1 for d in deltas if d > 0)
    win_rate = wins / len(deltas)
    ci_low, ci_high = _bootstrap_ci(deltas)

    def collect(key: str) -> list[float]:
        return [float(row[key]) for row in rows if row.get(key) is not None]

    aggregates = {
        "base": {
            "composite": _aggregate([{"v": v} for v in collect("base_composite")], "v"),
            "tone": _aggregate([{"v": v} for v in collect("base_tone")], "v"),
            "ssim": _aggregate([{"v": v} for v in collect("base_ssim")], "v"),
            "edge_f1": _aggregate([{"v": v} for v in collect("base_edge_f1")], "v"),
            "face_iou": _aggregate([{"v": v} for v in collect("base_face_iou")], "v"),
            "face_detection_rate": round(float(np.mean([bool(r["base_face_detected"]) for r in rows])), 4),
        },
        "finetuned": {
            "composite": _aggregate([{"v": v} for v in collect("finetuned_composite")], "v"),
            "tone": _aggregate([{"v": v} for v in collect("finetuned_tone")], "v"),
            "ssim": _aggregate([{"v": v} for v in collect("finetuned_ssim")], "v"),
            "edge_f1": _aggregate([{"v": v} for v in collect("finetuned_edge_f1")], "v"),
            "face_iou": _aggregate([{"v": v} for v in collect("finetuned_face_iou")], "v"),
            "face_detection_rate": round(float(np.mean([bool(r["finetuned_face_detected"]) for r in rows])), 4),
        },
    }
    mean_delta = float(np.mean(deltas))
    improved = bool(mean_delta >= min_delta and win_rate >= min_win_rate and ci_low > 0)
    verdict = (
        "Fine-tuning produced a measurable improvement on the held-out portraits. "
        "Large-scale face generation can proceed after manual review of the comparison report."
        if improved else
        "Fine-tuning did NOT demonstrate a measurable improvement under these settings. "
        "Do not scale face generation; inspect the report and revise the teacher, crops or training budget first."
    )

    metrics_payload = {
        "created_at": now_iso(),
        "cols": cols,
        "test_items": [item.id for item in items],
        "base_converter": base_name,
        "finetuned_converter": finetuned_name,
        "per_image": rows,
        "aggregates": aggregates,
        "teacher_targets": teacher_scores,
        "mean_delta": round(mean_delta, 4),
        "median_delta": round(float(np.median(deltas)), 4),
        "win_rate": round(win_rate, 4),
        "delta_ci95": [ci_low, ci_high],
        "improved": improved,
        "verdict": verdict,
    }
    write_json(out_dir / "metrics.json", metrics_payload)

    summary_lines = [
        "# Portrait benchmark: released AsciiNet vs fine-tuned AsciiNet",
        "",
        f"Run {metrics_payload['created_at']} · {len(rows)} held-out portraits · {cols} columns · identical crops, "
        "identical rendering options, identical captions. Only the checkpoint differs.",
        "",
        "| metric | released | fine-tuned | delta |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("composite score", "composite"), ("tone correlation", "tone"), ("SSIM", "ssim"),
        ("edge F1", "edge_f1"), ("face IoU", "face_iou"), ("face detection rate", "face_detection_rate"),
    ):
        b = aggregates["base"][key]["mean"] if key != "face_detection_rate" else aggregates["base"][key]
        f = aggregates["finetuned"][key]["mean"] if key != "face_detection_rate" else aggregates["finetuned"][key]
        summary_lines.append(f"| {label} | {b} | {f} | {round(f - b, 4):+} |")
    if teacher_scores.get("base") and teacher_scores.get("finetuned"):
        tb, tf = teacher_scores["base"], teacher_scores["finetuned"]
        summary_lines += [
            "",
            "## Agreement with the portrait teacher",
            "",
            "Both checkpoints scored against the same cached teacher targets for these held-out portraits "
            "(the fine-tune's own objective, measured on images neither model trained on).",
            "",
            "| metric | released | fine-tuned | delta |",
            "|---|---:|---:|---:|",
            f"| glyph accuracy | {tb['glyph_accuracy']:.4f} | {tf['glyph_accuracy']:.4f} | "
            f"{tf['glyph_accuracy'] - tb['glyph_accuracy']:+.4f} |",
            f"| teacher loss | {tb['teacher_loss']:.4f} | {tf['teacher_loss']:.4f} | "
            f"{tf['teacher_loss'] - tb['teacher_loss']:+.4f} |",
        ]
    summary_lines += [
        "",
        f"Mean per-image delta: **{mean_delta:+.4f}** (95% bootstrap CI {ci_low:+.4f} to {ci_high:+.4f}), "
        f"fine-tune wins on **{wins}/{len(rows)}** images.",
        "",
        f"**Verdict.** {verdict}",
        "",
        "Scores are automatic proxies. Before trusting them, open `report.html` and compare the panels by eye; "
        "record decisions there and merge them with `asciigpt review --merge`.",
    ]
    (out_dir / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    build_report(
        "Portrait benchmark: released vs fine-tuned AsciiNet",
        f"{len(rows)} held-out portraits at {cols} columns. Same crops, same options, same captions; "
        "only the checkpoint differs. Automatic scores are proxies — judge the panels yourself.",
        entries,
        out_dir / "report.html",
        summary={
            "images": len(rows),
            "mean composite delta": f"{mean_delta:+.3f}",
            "win rate": f"{win_rate:.0%}",
            "improved": "yes" if improved else "no",
        },
        review=True,
    )
    write_review_csv([{**row, "converter": "benchmark"} for row in rows], out_dir / "review.csv")
    log.info("benchmark written to %s (improved=%s, mean delta %+.3f)", out_dir, improved, mean_delta)
    return metrics_payload
