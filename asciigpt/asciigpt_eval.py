"""Evaluation helpers for ASCII-GPT on image+caption and text/style rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .asciigpt_model import AsciiGPT, decode_grid, encode_caption, grid_to_text, resample_ascii_to_grid
from .train_gpt import _prepare_image, style_for_category


def grid_metrics(generated_lines: list[str], target_lines: list[str]) -> dict[str, float]:
    """Cell-level scores between one generated ASCII grid and its target grid."""
    if len(generated_lines) != len(target_lines):
        raise ValueError("generated and target grids have different row counts")
    total = 0
    matches = 0
    target_ink = 0
    target_ink_matches = 0
    generated_ink = 0
    both_ink = 0
    target_blank = 0
    target_blank_matches = 0
    for gen_row, target_row in zip(generated_lines, target_lines):
        if len(gen_row) != len(target_row):
            raise ValueError("generated and target rows have different widths")
        for gen_ch, target_ch in zip(gen_row, target_row):
            total += 1
            match = gen_ch == target_ch
            matches += int(match)
            target_is_ink = target_ch != " "
            gen_is_ink = gen_ch != " "
            if target_is_ink:
                target_ink += 1
                target_ink_matches += int(match)
                if gen_is_ink:
                    both_ink += 1
            if gen_is_ink:
                generated_ink += 1
            if not target_is_ink:
                target_blank += 1
                target_blank_matches += int(not gen_is_ink)
    precision = both_ink / generated_ink if generated_ink else 0.0
    recall = both_ink / target_ink if target_ink else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "char_acc": matches / total if total else 0.0,
        "ink_acc": target_ink_matches / target_ink if target_ink else 0.0,
        "ink_f1": f1,
        "blank_acc": target_blank_matches / target_blank if target_blank else 0.0,
        "target_ink_cells": float(target_ink),
        "generated_ink_cells": float(generated_ink),
    }


class BlankCollapseError(RuntimeError):
    """Raised when predictions are mostly blank while ink F1 is low."""


BLANK_COLLAPSE_DEFAULT_ACC = 0.70
BLANK_COLLAPSE_DEFAULT_MIN_INK_F1 = 0.35


def check_blank_collapse(
    metrics: dict[str, Any],
    *,
    max_blank_acc: float = BLANK_COLLAPSE_DEFAULT_ACC,
    min_ink_f1: float = BLANK_COLLAPSE_DEFAULT_MIN_INK_F1,
    context: str = "",
) -> dict[str, Any]:
    """Fail loudly when blank accuracy is high and ink F1 is low.

    Returns a small check record when healthy, raises ``BlankCollapseError``
    with both scores otherwise. Thresholds are configurable from the held-out
    evaluation script.
    """
    blank_acc = float(metrics.get("blank_acc", 0.0))
    ink_f1 = float(metrics.get("ink_f1", 0.0))
    collapsed = blank_acc >= float(max_blank_acc) and ink_f1 < float(min_ink_f1)
    record = {
        "blank_acc": blank_acc,
        "ink_f1": ink_f1,
        "max_blank_acc": float(max_blank_acc),
        "min_ink_f1": float(min_ink_f1),
        "blank_collapse": collapsed,
    }
    if collapsed:
        where = f" ({context})" if context else ""
        raise BlankCollapseError(
            f"blank collapse detected{where}: blank_acc={blank_acc:.4f} >= {float(max_blank_acc):.2f} "
            f"while ink_f1={ink_f1:.4f} < {float(min_ink_f1):.2f}; argmax is mostly empty"
        )
    return record


def aggregate_metrics(per_sample: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric across samples."""
    if not per_sample:
        return {}
    keys = [key for key in per_sample[0] if isinstance(per_sample[0][key], (int, float))]
    return {
        key: float(np.mean([float(sample.get(key, 0.0)) for sample in per_sample]))
        for key in keys
    }


@torch.no_grad()
def evaluate_model_on_rows(
    model: AsciiGPT,
    vocab: dict[str, int],
    rows: list[dict[str, Any]],
    *,
    style_vocab: dict[str, int] | None = None,
    batch_size: int = 4,
    decode_mode: str = "sample",
    temperature: float | None = 0.9,
    top_k: int | None = 20,
    confidence_threshold: float | None = None,
    seed: int = 1337,
    include_text: bool = False,
) -> dict[str, Any]:
    """Generate ASCII grids for rows and score them against target_text.

    Each row needs ``id``, ``caption`` and ``target_text`` (raw ASCII artwork);
    image+caption rows also need ``image_path``. Rows can carry a ``style`` tag
    (default: derived from ``category``, else ``line_art``) with ``style_vocab``.
    """
    model.eval()
    config = model.config
    caption_max_len = config.caption_max_len
    captions = torch.tensor(
        [encode_caption(str(row.get("caption") or ""), vocab, caption_max_len) for row in rows],
        dtype=torch.long,
    )
    images: torch.Tensor | None = None
    styles: torch.Tensor | None = None
    if config.conditioning == "image_caption":
        missing = [row.get("id") for row in rows if not row.get("image_path")]
        if missing:
            raise ValueError(f"image_caption rows need image_path: {missing[:3]}")
        preprocessing = getattr(config, "image_preprocessing", "legacy")
        images = torch.stack(
            [
                _prepare_image(
                    str(row["image_path"]),
                    config.grid_cols,
                    config.grid_rows,
                    crop_box=row_crop_box(row),
                    preprocessing=preprocessing,
                )
                for row in rows
            ]
        )
    if getattr(model, "style_embedding", None) is not None:
        style_map = style_vocab or config_style_vocab_from_rows(rows)
        style_ids = []
        for row in rows:
            tag = row_style(row)
            if tag not in style_map:
                raise ValueError(f"style tag {tag!r} missing from style_vocab")
            style_ids.append(style_map[tag])
        styles = torch.tensor(style_ids, dtype=torch.long)

    generator = torch.Generator().manual_seed(seed)
    per_sample: list[dict[str, Any]] = []
    for start in range(0, len(rows), max(1, batch_size)):
        batch_rows = rows[start : start + batch_size]
        batch_indices = list(range(start, start + len(batch_rows)))
        style_batch = styles[batch_indices] if styles is not None else None
        if config.conditioning == "image_caption":
            assert images is not None
            generated = model.generate(
                images[batch_indices],
                captions[batch_indices],
                style_ids=style_batch,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
                decode_mode=decode_mode,
                confidence_threshold=confidence_threshold,
            )
        else:
            assert style_batch is not None
            generated = model.generate(
                None,
                captions[batch_indices],
                style_ids=style_batch,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
                decode_mode=decode_mode,
                confidence_threshold=confidence_threshold,
            )
        for position, row in enumerate(batch_rows):
            generated_lines = decode_grid(generated[position], config.grid_rows, config.grid_cols)
            target_lines = resample_ascii_to_grid(
                str(row.get("target_text") or ""), config.grid_rows, config.grid_cols
            )
            metrics = grid_metrics(generated_lines, target_lines)
            entry: dict[str, Any] = {
                "id": str(row.get("id")),
                "category": row.get("category"),
                **metrics,
            }
            if include_text:
                entry["generated_text"] = grid_to_text(generated_lines)
                entry["target_text"] = grid_to_text(target_lines)
            per_sample.append(entry)
    return {
        "metrics": aggregate_metrics(per_sample),
        "per_sample": per_sample,
        "decode_mode": decode_mode,
        "temperature": temperature,
        "top_k": top_k,
        "confidence_threshold": confidence_threshold,
        "seed": seed,
    }


def row_crop_box(row: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Crop box stored with an evaluation row (top-level or under crop)."""
    box = row.get("crop_box")
    if box is None:
        crop = row.get("crop")
        if isinstance(crop, dict):
            box = crop.get("crop_box")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        return tuple(int(value) for value in box)  # type: ignore[return-value]
    return None


def row_style(row: dict[str, Any]) -> str:
    explicit = row.get("style")
    if explicit:
        return str(explicit)
    category = row.get("category")
    if category:
        return style_for_category(str(category))
    return "line_art"


def config_style_vocab_from_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    tags = sorted({row_style(row) for row in rows})
    return {tag: index for index, tag in enumerate(tags)}
