"""Training loop for the small image+caption or text/style -> ASCII baseline (ASCII-GPT)."""

from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .asciigpt_model import (
    CHARSET,
    CHAR_TO_INDEX,
    N_CHARS,
    PAD_ID,
    AsciiGPT,
    AsciiGPTConfig,
    build_caption_vocab,
    config_for_preset,
    decode_grid,
    encode_caption,
    encode_grid,
    grid_to_text,
    resample_ascii_to_grid,
    resample_ascii_to_grid_with_mask,
)
from .imaging import load_image_rgb
from .utils import ensure_dir, now_iso, write_json


STYLE_BY_CATEGORY = {
    "face": "portrait",
    "general_object": "object",
    "detailed_shading": "shading",
    "line_art": "line_art",
}


def style_for_category(category: str) -> str:
    """Map a dataset category to the short style tag used in text/style mode."""
    category = str(category or "unknown")
    return STYLE_BY_CATEGORY.get(category, category)


@dataclass
class SampleRecord:
    id: str
    category: str
    caption: str
    source_image: str
    source_key: str
    ascii_output: str
    style: str = ""
    crop_box: tuple[int, int, int, int] | None = None


@dataclass
class EncodedData:
    images: torch.Tensor
    captions: torch.Tensor
    targets: torch.Tensor
    ids: list[str]
    categories: list[str]
    captions_raw: list[str]
    targets_text: list[str]
    source_keys: list[str]
    vocab: dict[str, int]
    styles: torch.Tensor | None = None
    style_tags: list[str] = field(default_factory=list)
    style_vocab: dict[str, int] = field(default_factory=dict)
    excluded: dict[str, Any] = field(default_factory=dict)
    ink_density: torch.Tensor | None = None


def record_style(record: SampleRecord) -> str:
    return record.style or style_for_category(record.category)


def build_style_vocab(styles: list[str]) -> dict[str, int]:
    """Deterministic style-tag -> id mapping built from training rows only."""
    ordered = sorted({str(style) for style in styles if str(style)})
    if not ordered:
        ordered = ["line_art"]
    return {style: index for index, style in enumerate(ordered)}


DENSITY_BUCKET_EDGES = (0.0, 0.10, 0.25, 0.50, 1.0)
DENSITY_BUCKET_LABELS = ("0-10%", "10-25%", "25-50%", ">50%")
# Sparse buckets get more draws. The weights are renormalized over buckets that
# contain at least one training row.
DENSITY_DEFAULT_BUCKET_WEIGHTS = (0.30, 0.25, 0.25, 0.20)


def density_bucket_index(density: float) -> int:
    """Bucket index for ink density (fraction of non-space cells in a row)."""
    value = float(density)
    if value < 0.10:
        return 0
    if value < 0.25:
        return 1
    if value < 0.50:
        return 2
    return 3


def density_bucket_rows(
    densities: Any, indices: list[int] | None = None
) -> dict[str, list[int]]:
    pool = list(range(len(densities))) if indices is None else [int(index) for index in indices]
    buckets: dict[str, list[int]] = {label: [] for label in DENSITY_BUCKET_LABELS}
    for index in pool:
        label = DENSITY_BUCKET_LABELS[density_bucket_index(float(densities[index]))]
        buckets[label].append(index)
    return buckets


def density_bucket_counts(
    densities: Any, indices: list[int] | None = None
) -> dict[str, int]:
    rows = density_bucket_rows(densities, indices)
    return {label: len(rows[label]) for label in DENSITY_BUCKET_LABELS}


def _normalize_density_weights(weights: Any, active_labels: list[str]) -> dict[str, float]:
    if len(weights) != len(DENSITY_BUCKET_LABELS):
        raise ValueError(
            f"density bucket weights need {len(DENSITY_BUCKET_LABELS)} values, got {len(weights)}"
        )
    values = [float(weight) for weight in weights]
    if any(value < 0.0 for value in values) or sum(values) <= 0.0:
        raise ValueError("density bucket weights must be non-negative and sum above zero")
    raw = {
        label: values[DENSITY_BUCKET_LABELS.index(label)]
        for label in active_labels
    }
    total = sum(raw.values())
    if total <= 0.0:
        raw = {label: 1.0 for label in active_labels}
        total = float(len(active_labels))
    return {label: value / total for label, value in raw.items()}


def _apportion_counts(total: int, weights: dict[str, float]) -> dict[str, int]:
    raw = {label: total * weight for label, weight in weights.items()}
    counts = {label: int(math.floor(value)) for label, value in raw.items()}
    remainder = total - sum(counts.values())
    order = sorted(
        raw,
        key=lambda label: (-(raw[label] - counts[label]), DENSITY_BUCKET_LABELS.index(label)),
    )
    for label in order[:remainder]:
        counts[label] += 1
    return counts


def plan_density_balanced_epoch(
    train_idx: list[int],
    densities: Any,
    *,
    epoch_size: int,
    weights: Any = DENSITY_DEFAULT_BUCKET_WEIGHTS,
    max_row_repeats: int | None = None,
) -> dict[str, dict[str, int | None]]:
    """Plan per-bucket draws for one epoch with sparse-weighted buckets.

    Quotas are proportional to ``weights`` over the non-empty buckets. If a
    bucket has so few rows that repeats would exceed ``max_row_repeats``, its
    unspent quota goes to the other buckets, sparse first.
    """
    if int(epoch_size) < 1:
        raise ValueError("density epoch size must be at least 1")
    if max_row_repeats is not None and int(max_row_repeats) < 1:
        raise ValueError("density max_row_repeats must be at least 1")
    rows = density_bucket_rows(densities, train_idx)
    active = [label for label in DENSITY_BUCKET_LABELS if rows[label]]
    if not active:
        raise ValueError("no training rows to sample")
    normalized = _normalize_density_weights(weights, active)
    quotas = _apportion_counts(int(epoch_size), normalized)
    capacity = {
        label: (len(rows[label]) * int(max_row_repeats) if max_row_repeats is not None else None)
        for label in DENSITY_BUCKET_LABELS
    }
    draws = {label: 0 for label in DENSITY_BUCKET_LABELS}
    remaining = int(epoch_size)
    for label in DENSITY_BUCKET_LABELS:
        if remaining <= 0:
            break
        take = min(int(quotas.get(label, 0)), remaining)
        cap = capacity[label]
        if cap is not None:
            take = min(take, cap)
        draws[label] = take
        remaining -= take
    if remaining > 0:
        for label in DENSITY_BUCKET_LABELS:
            if remaining <= 0:
                break
            cap = capacity[label]
            spare = remaining if cap is None else cap - draws[label]
            if spare <= 0:
                continue
            add = min(spare, remaining)
            draws[label] += add
            remaining -= add
    if remaining > 0:
        raise ValueError(
            "density max_row_repeats is too small to fill the epoch across all buckets"
        )
    plan: dict[str, dict[str, int | None]] = {}
    for label in DENSITY_BUCKET_LABELS:
        plan[label] = {
            "unique_rows": len(rows[label]),
            "quota": int(quotas.get(label, 0)),
            "capacity": capacity[label],
            "draws": int(draws[label]),
        }
    return plan


def sample_density_balanced_indices(
    train_idx: list[int],
    densities: Any,
    *,
    epoch_seed: int,
    epoch_size: int,
    weights: Any = DENSITY_DEFAULT_BUCKET_WEIGHTS,
    max_row_repeats: int | None = None,
) -> list[int]:
    """Return one epoch of training row indices, sampled across density buckets."""
    plan = plan_density_balanced_epoch(
        train_idx,
        densities,
        epoch_size=epoch_size,
        weights=weights,
        max_row_repeats=max_row_repeats,
    )
    rows = density_bucket_rows(densities, train_idx)
    generator = torch.Generator().manual_seed(int(epoch_seed))
    picked: list[int] = []
    for label in DENSITY_BUCKET_LABELS:
        draws = int(plan[label]["draws"] or 0)
        pool = rows[label]
        if draws <= 0 or not pool:
            continue
        if max_row_repeats is not None:
            expanded = pool * int(max_row_repeats)
            perm = torch.randperm(len(expanded), generator=generator).tolist()
            picked.extend(expanded[position] for position in perm[:draws])
        else:
            choices = torch.randint(0, len(pool), (draws,), generator=generator).tolist()
            picked.extend(pool[position] for position in choices)
    order = torch.randperm(len(picked), generator=generator).tolist()
    return [picked[position] for position in order]


def build_density_sampling_report(
    ink_density: Any,
    train_idx: list[int],
    val_idx: list[int],
    *,
    balanced: bool,
    epoch_size: int | None,
    weights: Any,
    max_row_repeats: int | None,
) -> dict[str, Any] | None:
    """Bucket counts before (natural) and after (balanced epoch draws)."""
    if ink_density is None:
        return None
    if len(weights) != len(DENSITY_BUCKET_LABELS):
        raise ValueError(
            f"density bucket weights need {len(DENSITY_BUCKET_LABELS)} values, got {len(weights)}"
        )
    train_values = [float(ink_density[index]) for index in train_idx]
    val_values = [float(ink_density[index]) for index in val_idx]
    rows = density_bucket_rows(ink_density, train_idx)
    train_counts = {label: len(rows[label]) for label in DENSITY_BUCKET_LABELS}
    val_counts = density_bucket_counts(ink_density, val_idx)
    active = [label for label in DENSITY_BUCKET_LABELS if rows[label]]
    natural_epoch = len(train_idx)
    draws = dict(train_counts)
    normalized = None
    plan = None
    if balanced:
        chosen_epoch = int(epoch_size) if epoch_size is not None else natural_epoch
        plan = plan_density_balanced_epoch(
            train_idx,
            ink_density,
            epoch_size=chosen_epoch,
            weights=weights,
            max_row_repeats=max_row_repeats,
        )
        normalized = _normalize_density_weights(weights, active)
        draws = {label: int(plan[label]["draws"] or 0) for label in DENSITY_BUCKET_LABELS}
    else:
        chosen_epoch = natural_epoch
    return {
        "bucket_definition": "fraction of non-space, non-PAD target cells in the resampled grid",
        "bucket_edges": list(DENSITY_BUCKET_EDGES),
        "bucket_labels": list(DENSITY_BUCKET_LABELS),
        "train_counts": train_counts,
        "val_counts": val_counts,
        "mean_density_train": round(float(np.mean(train_values)) if train_values else 0.0, 4),
        "mean_density_val": round(float(np.mean(val_values)) if val_values else 0.0, 4),
        "balanced_sampling": bool(balanced),
        "epoch_size": chosen_epoch,
        "bucket_weights": {
            label: float(weights[index]) for index, label in enumerate(DENSITY_BUCKET_LABELS)
        },
        "normalized_bucket_weights": (
            {label: round(value, 4) for label, value in normalized.items()} if normalized else None
        ),
        "max_row_repeats": max_row_repeats,
        "unique_rows": {label: len(rows[label]) for label in DENSITY_BUCKET_LABELS},
        "effective_epoch_counts": draws,
        "effective_epoch_share": {
            label: round(draws[label] / chosen_epoch, 4) if chosen_epoch else 0.0
            for label in DENSITY_BUCKET_LABELS
        },
        "plan": plan,
    }


def load_accepted_records(dataset_path: str | Path, repo_root: str | Path) -> tuple[list[SampleRecord], dict[str, Any]]:
    """Read accepted JSONL rows that have an existing source image."""
    root = Path(repo_root)
    path = Path(dataset_path)
    if not path.is_absolute():
        path = root / path
    records: list[SampleRecord] = []
    excluded = {"total_rows": 0, "no_source_image": 0, "missing_image": 0, "categories_excluded": {}}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            excluded["total_rows"] += 1
            source_image = row.get("source_image")
            if not source_image:
                excluded["no_source_image"] += 1
                category = str(row.get("category") or "unknown")
                excluded["categories_excluded"][category] = excluded["categories_excluded"].get(category, 0) + 1
                continue
            image_path = Path(source_image)
            if not image_path.is_absolute():
                image_path = root / image_path
            if not image_path.exists():
                excluded["missing_image"] += 1
                continue
            provenance = row.get("provenance") or {}
            source_key = str(provenance.get("source_item_id") or source_image)
            crop_info = provenance.get("crop") or {}
            raw_box = crop_info.get("crop_box") if isinstance(crop_info, dict) else None
            crop_box: tuple[int, int, int, int] | None = None
            if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
                crop_box = tuple(int(value) for value in raw_box)  # type: ignore[assignment]
            explicit_style = str(row.get("style") or "")
            records.append(
                SampleRecord(
                    id=str(row["id"]),
                    category=str(row.get("category") or "unknown"),
                    caption=str(row.get("caption") or ""),
                    source_image=str(image_path),
                    source_key=source_key,
                    ascii_output=str(row.get("ascii_output") or ""),
                    style=explicit_style,
                    crop_box=crop_box,
                )
            )
    return records, excluded


def load_style_records(
    dataset_path: str | Path,
    repo_root: str | Path,
    categories: list[str] | None = None,
) -> tuple[list[SampleRecord], dict[str, Any]]:
    """Read accepted JSONL rows that have text and ASCII art; images not needed.

    Used by ``text_style`` mode. The style tag comes from an explicit ``style``
    field when present, otherwise from the category mapping in
    ``STYLE_BY_CATEGORY`` (line_art -> line_art, face -> portrait, ...).
    """
    root = Path(repo_root)
    path = Path(dataset_path)
    if not path.is_absolute():
        path = root / path
    allowed = set(categories) if categories else None
    records: list[SampleRecord] = []
    excluded: dict[str, Any] = {
        "total_rows": 0,
        "empty_caption": 0,
        "empty_ascii": 0,
        "category_filtered": 0,
    }
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            excluded["total_rows"] += 1
            category = str(row.get("category") or "unknown")
            if allowed is not None and category not in allowed:
                excluded["category_filtered"] += 1
                continue
            caption = str(row.get("caption") or "").strip()
            ascii_output = str(row.get("ascii_output") or "")
            if not caption:
                excluded["empty_caption"] += 1
                continue
            if not ascii_output.strip():
                excluded["empty_ascii"] += 1
                continue
            provenance = row.get("provenance") or {}
            source_key = str(provenance.get("source_item_id") or row.get("id"))
            style = str(row.get("style") or style_for_category(category))
            records.append(
                SampleRecord(
                    id=str(row["id"]),
                    category=category,
                    caption=caption,
                    source_image=str(row.get("source_image") or ""),
                    source_key=source_key,
                    ascii_output=ascii_output,
                    style=style,
                )
            )
    return records, excluded


def split_sample_indices(
    records: list[SampleRecord], *, val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Deterministic split grouped by source key so no source straddles splits."""
    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(record.source_key, []).append(index)
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_fraction))) if len(keys) > 1 else 0
    n_val = min(n_val, max(0, len(keys) - 1))
    val_keys = set(keys[:n_val])
    train_idx = sorted(i for key in keys if key not in val_keys for i in groups[key])
    val_idx = sorted(i for key in keys if key in val_keys for i in groups[key])
    return train_idx, val_idx


def load_recorded_split(path: str | Path) -> list[str]:
    """Read ids from a recorded split JSON file (dict with ids, or a list)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = payload.get("ids", []) if isinstance(payload, dict) else payload
    return [str(item_id) for item_id in (ids or [])]


def split_by_recorded_ids(
    records: list[SampleRecord], split_ids: list[str]
) -> tuple[list[int], list[int]]:
    """Use a recorded held-out id list; refuse missing ids and source overlap."""
    wanted = {str(item_id) for item_id in split_ids}
    if not wanted:
        raise ValueError("recorded split file has no ids")
    known_ids = {record.id for record in records}
    known_keys = {record.source_key for record in records}
    missing = sorted(item_id for item_id in wanted if item_id not in known_ids and item_id not in known_keys)
    if missing:
        raise ValueError(
            "recorded split references ids missing from the dataset: " + ", ".join(missing[:5])
        )
    val_idx = sorted(
        index
        for index, record in enumerate(records)
        if record.id in wanted or record.source_key in wanted
    )
    train_idx = [index for index in range(len(records)) if index not in set(val_idx)]
    held_keys = {records[index].source_key for index in val_idx}
    leaked = sorted(records[index].id for index in train_idx if records[index].source_key in held_keys)
    if leaked:
        raise ValueError(
            "recorded split overlaps source keys between train and held-out: " + ", ".join(leaked[:5])
        )
    if not train_idx:
        raise ValueError("recorded split leaves no training rows")
    return train_idx, val_idx


def _apply_crop_box(
    rgb: np.ndarray, crop_box: tuple[int, int, int, int] | list[int] | None
) -> np.ndarray:
    if not crop_box:
        return rgb
    height, width = rgb.shape[:2]
    x, y, box_w, box_h = (int(value) for value in crop_box)
    x0 = max(0, min(x, width - 1))
    y0 = max(0, min(y, height - 1))
    x1 = max(x0 + 1, min(width, x + box_w))
    y1 = max(y0 + 1, min(height, y + box_h))
    return rgb[y0:y1, x0:x1]


def _prepare_image(
    path: str,
    cols: int,
    rows: int,
    *,
    crop_box: tuple[int, int, int, int] | list[int] | None = None,
    preprocessing: str = "legacy",
) -> torch.Tensor:
    """Load one image for a model.

    ``legacy`` keeps the old raw uncropped RGB path used by old checkpoints.
    ``matched`` applies the stored converter crop and converts to grayscale,
    which is the image the AsciiNet/Grainrad targets were generated from.
    """
    if preprocessing not in ("legacy", "matched"):
        raise ValueError(
            f"unknown image_preprocessing {preprocessing!r}; expected 'legacy' or 'matched'"
        )
    rgb = load_image_rgb(path)
    if preprocessing == "matched":
        rgb = _apply_crop_box(rgb, crop_box)
        image = Image.fromarray(rgb).convert("L").convert("RGB")
    else:
        image = Image.fromarray(rgb).convert("RGB")
    image = image.resize((cols, rows), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def encode_dataset(
    records: list[SampleRecord],
    train_idx: list[int],
    *,
    cols: int,
    rows: int,
    caption_max_len: int,
    mode: str = "image_caption",
    style_vocab: dict[str, int] | None = None,
    use_pad_token: bool = False,
    image_preprocessing: str = "matched",
) -> EncodedData:
    if mode not in ("image_caption", "text_style"):
        raise ValueError(f"unknown conditioning mode {mode!r}")
    vocab = build_caption_vocab([records[i].caption for i in train_idx] or [r.caption for r in records])
    images: torch.Tensor | None = None
    styles: torch.Tensor | None = None
    style_tags = [record_style(record) for record in records]
    style_map = dict(style_vocab) if style_vocab is not None else build_style_vocab(style_tags)
    missing = sorted({tag for tag in style_tags if tag not in style_map})
    if missing:
        raise ValueError(f"style tags missing from style_vocab: {missing[:5]}")
    styles = torch.tensor([style_map[tag] for tag in style_tags], dtype=torch.long)
    if mode == "image_caption":
        images = torch.stack(
            [
                _prepare_image(
                    record.source_image,
                    cols,
                    rows,
                    crop_box=record.crop_box,
                    preprocessing=image_preprocessing,
                )
                for record in records
            ]
        )
    captions = torch.tensor(
        [encode_caption(record.caption, vocab, caption_max_len) for record in records], dtype=torch.long
    )
    if use_pad_token:
        masked = [resample_ascii_to_grid_with_mask(record.ascii_output, rows, cols) for record in records]
        grid_rows = [item[0] for item in masked]
        pad_masks = [item[1] for item in masked]
        targets = torch.tensor(
            [encode_grid(lines, pad_mask=mask, use_pad_token=True) for lines, mask in zip(grid_rows, pad_masks)],
            dtype=torch.long,
        )
    else:
        grid_rows = [resample_ascii_to_grid(record.ascii_output, rows, cols) for record in records]
        targets = torch.tensor([encode_grid(lines) for lines in grid_rows], dtype=torch.long)
    ink_mask = targets != 0
    if use_pad_token:
        ink_mask = ink_mask & (targets != PAD_ID)
    ink_density = ink_mask.float().sum(dim=1) / max(1, rows * cols)
    return EncodedData(
        images=images,
        captions=captions,
        targets=targets,
        ids=[record.id for record in records],
        categories=[record.category for record in records],
        captions_raw=[record.caption for record in records],
        targets_text=[grid_to_text(lines) for lines in grid_rows],
        source_keys=[record.source_key for record in records],
        vocab=vocab,
        styles=styles,
        style_tags=style_tags,
        style_vocab=style_map,
        ink_density=ink_density,
    )


def batch_logits(model: AsciiGPT, data: EncodedData, batch: torch.Tensor) -> torch.Tensor:
    """Run one batch through the conditioning mode the model was built for."""
    style_ids = None
    if data.styles is not None and getattr(model, "style_embedding", None) is not None:
        style_ids = data.styles[batch]
    if model.config.conditioning == "text_style":
        if style_ids is None:
            raise RuntimeError("text_style model needs data.styles")
        return model(None, data.captions[batch], data.targets[batch], style_ids=style_ids)
    return model(data.images[batch], data.captions[batch], data.targets[batch], style_ids=style_ids)


def _blank_probabilities(
    logits: torch.Tensor, pad_id: int | None = None
) -> torch.Tensor:
    """Softmax probability of a blank cell (space plus optional PAD class)."""
    probs = torch.softmax(logits, dim=-1)
    blank = probs[..., 0]
    if pad_id is not None and pad_id < probs.shape[-1]:
        blank = blank + probs[..., pad_id]
    return blank


def structure_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pad_id: int | None = None,
    grid_rows: int | None = None,
    grid_cols: int | None = None,
) -> torch.Tensor:
    """Light silhouette edge/gradient loss on the ink mask.

    Compares horizontal and vertical gradients of the predicted expected ink
    mask with those of the target ink mask. Ink is any non-space target cell
    (PAD cells count as blank). A broken or empty silhouette gives mismatched
    edges and is punished next to the character cross-entropy.
    """
    batch, n_cells, vocab = logits.shape
    if grid_rows is None or grid_cols is None:
        grid_rows, grid_cols = 1, n_cells
    if grid_rows * grid_cols != n_cells:
        raise ValueError(
            f"grid {grid_rows}x{grid_cols} does not match {n_cells} predicted cells"
        )
    pred_ink = (1.0 - _blank_probabilities(logits, pad_id)).view(batch, grid_rows, grid_cols)
    if pad_id is not None and pad_id < vocab:
        target_ink = ((targets != 0) & (targets != pad_id)).float()
    else:
        target_ink = (targets != 0).float()
    target_ink = target_ink.view(batch, grid_rows, grid_cols)
    loss_terms: list[torch.Tensor] = []
    if grid_cols > 1:
        loss_terms.append(
            (pred_ink[:, :, 1:] - pred_ink[:, :, :-1])
            .sub(target_ink[:, :, 1:] - target_ink[:, :, :-1])
            .abs()
            .mean()
        )
    if grid_rows > 1:
        loss_terms.append(
            (pred_ink[:, 1:, :] - pred_ink[:, :-1, :])
            .sub(target_ink[:, 1:, :] - target_ink[:, :-1, :])
            .abs()
            .mean()
        )
    if not loss_terms:
        return logits.sum() * 0.0
    return sum(loss_terms) / len(loss_terms)


def blank_penalty_loss(
    logits: torch.Tensor, targets: torch.Tensor, pad_id: int | None = None
) -> torch.Tensor:
    """Penalise predicted blank probability on cells whose target has ink."""
    blank = _blank_probabilities(logits, pad_id)
    ink_mask = targets != 0
    if pad_id is not None:
        ink_mask = ink_mask & (targets != pad_id)
    if bool(ink_mask.any()):
        return blank[ink_mask].mean()
    return logits.sum() * 0.0


def _target_ink_mask(targets: torch.Tensor, pad_id: int | None = None) -> torch.Tensor:
    ink_mask = targets != 0
    if pad_id is not None:
        ink_mask = ink_mask & (targets != pad_id)
    return ink_mask


def ink_amount_loss(
    logits: torch.Tensor, targets: torch.Tensor, pad_id: int | None = None
) -> torch.Tensor:
    """Mean absolute gap between expected inked cells and target ink cells.

    The gap is divided by the number of cells, so it is the fraction of the
    whole grid that is over- or under-inked. This punishes both overdraw and
    empty output.
    """
    _, n_cells, _ = logits.shape
    predicted_ink = (1.0 - _blank_probabilities(logits, pad_id)).sum(dim=-1)
    target_ink = _target_ink_mask(targets, pad_id).float().sum(dim=-1)
    return (predicted_ink - target_ink).abs().mean() / max(1, n_cells)


def _blur_ink_mask(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if int(kernel_size) <= 1:
        return mask
    if int(kernel_size) % 2 == 0:
        raise ValueError("contour blur kernel must be odd")
    pad = int(kernel_size) // 2
    padded = F.pad(mask.unsqueeze(1), (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=int(kernel_size), stride=1).squeeze(1)


def contour_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int | None = None,
    *,
    grid_rows: int | None = None,
    grid_cols: int | None = None,
    blur_kernel: int = 5,
) -> torch.Tensor:
    """Coarse silhouette loss: compare blurred predicted and target ink masks.

    Both ink masks are blurred with a box filter, so the loss cares about the
    rough shape and placement of the blob rather than individual cells. Noise
    or an empty grid misses the blurred silhouette and is punished.
    """
    batch, n_cells, _ = logits.shape
    if grid_rows is None or grid_cols is None:
        grid_rows, grid_cols = 1, n_cells
    if grid_rows * grid_cols != n_cells:
        raise ValueError(
            f"grid {grid_rows}x{grid_cols} does not match {n_cells} predicted cells"
        )
    predicted_ink = (1.0 - _blank_probabilities(logits, pad_id)).view(
        batch, grid_rows, grid_cols
    )
    target_ink = _target_ink_mask(targets, pad_id).float().view(batch, grid_rows, grid_cols)
    predicted_blur = _blur_ink_mask(predicted_ink, int(blur_kernel))
    target_blur = _blur_ink_mask(target_ink, int(blur_kernel))
    return F.l1_loss(predicted_blur, target_blur)


GLYPH_CLASS_LIGHT = set(".,:;`'^~-_\"")
GLYPH_CLASS_MEDIUM = set("=+*!/\\|<>()[]{}?")


def glyph_class_index(char_index: int) -> int:
    """Ink-weight class for a CHARSET index: 0 blank, 1 light, 2 medium, 3 heavy."""
    if int(char_index) == 0:
        return 0
    if char_index < 0 or char_index >= N_CHARS:
        return 0
    ch = CHARSET[int(char_index)]
    if ch in GLYPH_CLASS_LIGHT:
        return 1
    if ch in GLYPH_CLASS_MEDIUM:
        return 2
    return 3


GLYPH_CLASS_INDEX = tuple(glyph_class_index(i) for i in range(N_CHARS))


def glyph_class_loss(
    logits: torch.Tensor, targets: torch.Tensor, pad_id: int | None = None
) -> torch.Tensor:
    """Cross-entropy on ink-weight glyph classes instead of exact characters.

    Punctuation noise often picks a glyph of the wrong visual weight for a cell.
    This loss groups chars into blank / light / medium / heavy classes and asks
    the model to put its glyph probability mass in the target's class. PAD cells
    count as blank.
    """
    vocab = logits.shape[-1]
    probs = torch.softmax(logits, dim=-1)
    class_members: list[list[int]] = [[] for _ in range(4)]
    for index in range(min(N_CHARS, vocab)):
        class_members[GLYPH_CLASS_INDEX[index]].append(index)
    class_probs = []
    for members in class_members:
        if members:
            class_probs.append(probs[..., members].sum(dim=-1))
        else:
            class_probs.append(torch.zeros_like(probs[..., 0]))
    stacked = torch.stack(class_probs, dim=-1)
    lookup = torch.zeros(max(vocab, N_CHARS + 1), dtype=torch.long, device=logits.device)
    for index in range(min(N_CHARS, vocab)):
        lookup[index] = GLYPH_CLASS_INDEX[index]
    target_classes = lookup[targets.clamp(min=0, max=lookup.shape[0] - 1)]
    return F.nll_loss(
        torch.log(stacked.clamp_min(1e-8)).reshape(-1, 4),
        target_classes.reshape(-1),
    )


def continuity_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int | None = None,
    *,
    grid_rows: int | None = None,
    grid_cols: int | None = None,
) -> torch.Tensor:
    """Local stroke-continuity loss on neighbouring cell pairs.

    For each horizontal and vertical neighbour pair, compare the predicted
    probability that both cells are inked with the target both-inked state, and
    the probability that both are blank with the target both-blank state. This
    rewards neighbouring inked cells that form strokes and penalises isolated
    ink dots or extra ink in blank regions.
    """
    batch, n_cells, _ = logits.shape
    if grid_rows is None or grid_cols is None:
        grid_rows, grid_cols = 1, n_cells
    if grid_rows * grid_cols != n_cells:
        raise ValueError(
            f"grid {grid_rows}x{grid_cols} does not match {n_cells} predicted cells"
        )
    predicted_ink = (1.0 - _blank_probabilities(logits, pad_id)).view(
        batch, grid_rows, grid_cols
    )
    target_ink = _target_ink_mask(targets, pad_id).float().view(batch, grid_rows, grid_cols)
    terms: list[torch.Tensor] = []
    if grid_cols > 1:
        pi, pj = predicted_ink[:, :, :-1], predicted_ink[:, :, 1:]
        ti, tj = target_ink[:, :, :-1], target_ink[:, :, 1:]
        terms.append(F.l1_loss(pi * pj, ti * tj))
        terms.append(F.l1_loss((1.0 - pi) * (1.0 - pj), (1.0 - ti) * (1.0 - tj)))
    if grid_rows > 1:
        pi, pj = predicted_ink[:, :-1, :], predicted_ink[:, 1:, :]
        ti, tj = target_ink[:, :-1, :], target_ink[:, 1:, :]
        terms.append(F.l1_loss(pi * pj, ti * tj))
        terms.append(F.l1_loss((1.0 - pi) * (1.0 - pj), (1.0 - ti) * (1.0 - tj)))
    if not terms:
        return logits.sum() * 0.0
    return sum(terms) / len(terms)


def build_allowed_glyphs(targets: torch.Tensor, glyph_cap: int, train_idx: list[int]) -> str:
    """Top ``glyph_cap`` non-blank glyph types by training-target frequency."""
    if int(glyph_cap) <= 0:
        return ""
    counts: dict[int, int] = {}
    for index in train_idx:
        values = targets[index].tolist()
        for value in values:
            value = int(value)
            if value <= 0 or value >= N_CHARS:
                continue
            counts[value] = counts.get(value, 0) + 1
    ordered = sorted(counts, key=lambda idx: (-counts[idx], idx))
    picked = ordered[: int(glyph_cap)]
    return "".join(CHARSET[idx] for idx in sorted(picked))


def _loss_and_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int | None = None,
    *,
    structure_weight: float = 0.0,
    blank_class_weight: float = 1.0,
    blank_penalty_weight: float = 0.0,
    ink_amount_weight: float = 0.0,
    contour_weight: float = 0.0,
    contour_blur_kernel: int = 5,
    continuity_weight: float = 0.0,
    glyph_class_weight: float = 0.0,
    grid_rows: int | None = None,
    grid_cols: int | None = None,
) -> tuple[torch.Tensor, float, float]:
    vocab = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab)
    flat_targets = targets.reshape(-1)
    weights: torch.Tensor | None = None
    if float(blank_class_weight) != 1.0:
        weights = torch.ones(vocab, device=logits.device, dtype=logits.dtype)
        weights[0] = float(blank_class_weight)
        if pad_id is not None and pad_id < vocab:
            weights[pad_id] = float(blank_class_weight)
    loss = F.cross_entropy(flat_logits, flat_targets, weight=weights)
    if float(structure_weight) > 0.0:
        loss = loss + float(structure_weight) * structure_loss(
            logits,
            targets,
            pad_id=pad_id,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
        )
    if float(blank_penalty_weight) > 0.0:
        loss = loss + float(blank_penalty_weight) * blank_penalty_loss(
            logits, targets, pad_id=pad_id
        )
    if float(ink_amount_weight) > 0.0:
        loss = loss + float(ink_amount_weight) * ink_amount_loss(
            logits, targets, pad_id=pad_id
        )
    if float(contour_weight) > 0.0:
        loss = loss + float(contour_weight) * contour_loss(
            logits,
            targets,
            pad_id=pad_id,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            blur_kernel=contour_blur_kernel,
        )
    if float(continuity_weight) > 0.0:
        loss = loss + float(continuity_weight) * continuity_loss(
            logits,
            targets,
            pad_id=pad_id,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
        )
    if float(glyph_class_weight) > 0.0:
        loss = loss + float(glyph_class_weight) * glyph_class_loss(
            logits, targets, pad_id=pad_id
        )
    predictions = logits.argmax(dim=-1)
    correct = (predictions == targets)
    char_acc = float(correct.float().mean().item())
    nonspace = targets != 0  # space is index 0 in CHARSET
    if pad_id is not None:
        nonspace = nonspace & (targets != pad_id)
    if bool(nonspace.any()):
        ink_acc = float(correct[nonspace].float().mean().item())
    else:
        ink_acc = 0.0
    return loss, char_acc, ink_acc


def _pad_accuracy(logits: torch.Tensor, targets: torch.Tensor, pad_id: int | None) -> float | None:
    """Fraction of target padding cells predicted as PAD (not as content)."""
    if pad_id is None:
        return None
    mask = targets == pad_id
    if not bool(mask.any()):
        return None
    predictions = logits.argmax(dim=-1)
    return float((predictions[mask] == targets[mask]).float().mean().item())


def _clone_state(model: AsciiGPT) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def train_epochs(
    model: AsciiGPT,
    data: EncodedData,
    train_idx: list[int],
    val_idx: list[int],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    lr_schedule: str = "constant",
    min_lr_ratio: float = 0.1,
    start_epoch: int = 1,
    initial_history: list[dict[str, Any]] | None = None,
    initial_step_losses: list[dict[str, Any]] | None = None,
    initial_step: int = 0,
    optimizer_state: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
    best_epoch: int | None = None,
    best_val_loss: float | None = None,
    best_state: dict[str, torch.Tensor] | None = None,
    snapshot_callback: Any = None,
    snapshot_extra: dict[str, Any] | None = None,
    structure_loss_weight: float = 0.0,
    blank_class_weight: float = 1.0,
    blank_penalty_weight: float = 0.0,
    ink_amount_weight: float = 0.0,
    contour_weight: float = 0.0,
    contour_blur_kernel: int = 5,
    continuity_weight: float = 0.0,
    glyph_class_weight: float = 0.0,
    balanced_density_sampling: bool = False,
    density_epoch_size: int | None = None,
    density_bucket_weights: tuple[float, ...] = DENSITY_DEFAULT_BUCKET_WEIGHTS,
    density_max_row_repeats: int | None = None,
    early_stopping_patience: int | None = None,
    log: Any = print,
) -> dict[str, Any]:
    if lr_schedule not in ("constant", "cosine", "plateau"):
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}; expected constant, cosine or plateau")
    if start_epoch > epochs:
        raise ValueError(f"nothing to train: start_epoch={start_epoch} is past target epochs={epochs}")
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    scheduler: Any = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=lr * float(min_lr_ratio)
        )
    elif lr_schedule == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=lr * float(min_lr_ratio)
        )
    if scheduler is not None and scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)
    history: list[dict[str, Any]] = list(initial_history or [])
    step_losses: list[dict[str, Any]] = list(initial_step_losses or [])
    global_step = int(initial_step)
    stopped_early = False
    start = time.time()
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        # Per-epoch generator makes resume deterministic without saving RNG state.
        generator = torch.Generator().manual_seed(seed + epoch * 1009)
        model.train()
        if balanced_density_sampling:
            epoch_densities = data.ink_density
            if epoch_densities is None:
                epoch_densities = torch.zeros(len(data.targets))
            order = sample_density_balanced_indices(
                train_idx,
                epoch_densities,
                epoch_seed=seed + epoch * 1009,
                epoch_size=int(density_epoch_size or len(train_idx)),
                weights=density_bucket_weights,
                max_row_repeats=density_max_row_repeats,
            )
        else:
            perm = torch.randperm(len(train_idx), generator=generator).tolist()
            order = [train_idx[position] for position in perm]
        train_losses: list[float] = []
        train_accs: list[float] = []
        for start_i in range(0, len(order), batch_size):
            batch_indices = order[start_i : start_i + batch_size]
            batch = torch.tensor(batch_indices, dtype=torch.long)
            targets = data.targets[batch]
            logits = batch_logits(model, data, batch)
            loss, char_acc, _ = _loss_and_accuracy(
                logits,
                targets,
                pad_id=model.pad_id,
                structure_weight=structure_loss_weight,
                blank_class_weight=blank_class_weight,
                blank_penalty_weight=blank_penalty_weight,
                ink_amount_weight=ink_amount_weight,
                contour_weight=contour_weight,
                contour_blur_kernel=contour_blur_kernel,
                continuity_weight=continuity_weight,
                glyph_class_weight=glyph_class_weight,
                grid_rows=model.config.grid_rows,
                grid_cols=model.config.grid_cols,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            value = float(loss.item())
            train_losses.append(value)
            train_accs.append(char_acc)
            step_losses.append({"step": global_step, "epoch": epoch, "loss": round(value, 6)})
        model.eval()
        val_loss = float("nan")
        val_acc = float("nan")
        val_ink_acc = float("nan")
        val_ink_gap = float("nan")
        val_pad_values: list[float] = []
        if val_idx:
            losses: list[float] = []
            accs: list[float] = []
            ink_accs: list[float] = []
            ink_gaps: list[float] = []
            with torch.no_grad():
                for start_i in range(0, len(val_idx), batch_size):
                    batch = torch.tensor(val_idx[start_i : start_i + batch_size], dtype=torch.long)
                    logits = batch_logits(model, data, batch)
                    loss, char_acc, ink_acc = _loss_and_accuracy(
                        logits,
                        data.targets[batch],
                        pad_id=model.pad_id,
                        structure_weight=structure_loss_weight,
                        blank_class_weight=blank_class_weight,
                        blank_penalty_weight=blank_penalty_weight,
                        ink_amount_weight=ink_amount_weight,
                        contour_weight=contour_weight,
                        contour_blur_kernel=contour_blur_kernel,
                        continuity_weight=continuity_weight,
                        glyph_class_weight=glyph_class_weight,
                        grid_rows=model.config.grid_rows,
                        grid_cols=model.config.grid_cols,
                    )
                    losses.append(float(loss.item()))
                    accs.append(char_acc)
                    ink_accs.append(ink_acc)
                    ink_gaps.append(
                        float(ink_amount_loss(logits, data.targets[batch], pad_id=model.pad_id).item())
                    )
                    pad_acc = _pad_accuracy(logits, data.targets[batch], model.pad_id)
                    if pad_acc is not None:
                        val_pad_values.append(pad_acc)
            val_loss = float(np.mean(losses))
            val_acc = float(np.mean(accs))
            val_ink_acc = float(np.mean(ink_accs))
            val_ink_gap = float(np.mean(ink_gaps))
        entry = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(float(np.mean(train_losses)) if train_losses else 0.0, 6),
            "train_char_acc": round(float(np.mean(train_accs)) if train_accs else 0.0, 4),
            "val_loss": None if math.isnan(val_loss) else round(val_loss, 6),
            "val_char_acc": None if math.isnan(val_acc) else round(val_acc, 4),
            "val_ink_acc": None if math.isnan(val_ink_acc) else round(val_ink_acc, 4),
            "val_ink_gap": None if math.isnan(val_ink_gap) else round(val_ink_gap, 4),
            "val_pad_acc": (
                round(float(np.mean(val_pad_values)), 4)
                if val_pad_values
                else None
            ),
            "steps": len(train_losses),
            "seconds": round(time.time() - epoch_start, 2),
        }
        selection_value = val_loss if val_idx else entry["train_loss"]
        if not math.isnan(selection_value) and (
            best_val_loss is None or float(selection_value) < float(best_val_loss)
        ):
            best_val_loss = float(selection_value)
            best_epoch = epoch
            best_state = _clone_state(model)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(float(selection_value) if not math.isnan(selection_value) else 0.0)
            else:
                scheduler.step()
        entry["lr_after"] = round(float(optimizer.param_groups[0]["lr"]), 8)
        history.append(entry)
        log(
            f"epoch {epoch:02d}/{epochs} lr={entry['lr']:.6f} train_loss={entry['train_loss']:.4f} "
            f"val_loss={entry['val_loss']} val_acc={entry['val_char_acc']} "
            f"val_ink_acc={entry['val_ink_acc']} val_ink_gap={entry['val_ink_gap']} "
            f"val_pad_acc={entry['val_pad_acc']} best_epoch={best_epoch} ({entry['seconds']}s)"
        )
        if snapshot_callback is not None:
            payload: dict[str, Any] = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "history": [dict(item) for item in history],
                "step_losses": list(step_losses),
                "steps": global_step,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_state": best_state,
                "lr_schedule": lr_schedule,
                "min_lr_ratio": min_lr_ratio,
            }
            if snapshot_extra:
                payload.update(snapshot_extra)
            snapshot_callback(payload)
        if (
            early_stopping_patience is not None
            and best_epoch is not None
            and epoch - int(best_epoch) >= int(early_stopping_patience)
            and epoch < epochs
        ):
            log(
                f"early stopping at epoch {epoch}: no val_loss improvement for "
                f"{int(early_stopping_patience)} epoch(s) (best_epoch={best_epoch})"
            )
            stopped_early = True
            break
    if best_state is None:
        best_state = _clone_state(model)
        best_epoch = epochs
    return {
        "history": history,
        "step_losses": step_losses,
        "steps": global_step,
        "elapsed_seconds": round(time.time() - start, 2),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_state": best_state,
        "selected_metric": "val_loss" if val_idx else "last_epoch",
        "epochs_run": len(history),
        "stopped_early": stopped_early,
    }


def _hardware_summary() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }


def _write_sample_outputs(
    model: AsciiGPT,
    data: EncodedData,
    sample_indices: list[int],
    report_dir: Path,
    cols: int,
    rows: int,
    *,
    temperature: float = 0.9,
    top_k: int = 20,
    seed: int = 1337,
    decode_mode: str = "sample",
    confidence_threshold: float = 0.6,
) -> list[dict[str, Any]]:
    if not sample_indices:
        return []
    batch = torch.tensor(sample_indices, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    style_batch = data.styles[batch] if data.styles is not None else None
    uses_style = style_batch is not None and getattr(model, "style_embedding", None) is not None
    style_arg = style_batch if uses_style else None
    if model.config.conditioning == "text_style":
        if style_batch is None:
            raise RuntimeError("text_style model needs data.styles")
        generated = model.generate(
            None,
            data.captions[batch],
            style_ids=style_arg,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            decode_mode=decode_mode,
            confidence_threshold=confidence_threshold,
        )
        greedy = model.generate(
            None, data.captions[batch], style_ids=style_arg, decode_mode="argmax"
        )
    else:
        generated = model.generate(
            data.images[batch],
            data.captions[batch],
            style_ids=style_arg,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            decode_mode=decode_mode,
            confidence_threshold=confidence_threshold,
        )
        greedy = model.generate(
            data.images[batch], data.captions[batch], style_ids=style_arg, decode_mode="argmax"
        )
    samples: list[dict[str, Any]] = []
    for position, index in enumerate(sample_indices):
        lines = decode_grid(generated[position], rows, cols)
        text = grid_to_text(lines)
        greedy_text = grid_to_text(decode_grid(greedy[position], rows, cols))
        stem = f"sample_{position:02d}_{data.ids[index]}"
        generated_path = report_dir / f"{stem}_generated.txt"
        target_path = report_dir / f"{stem}_target.txt"
        greedy_path = report_dir / f"{stem}_greedy.txt"
        generated_path.write_text(text + "\n", encoding="utf-8")
        target_path.write_text(data.targets_text[index] + "\n", encoding="utf-8")
        greedy_path.write_text(greedy_text + "\n", encoding="utf-8")
        sample: dict[str, Any] = {
            "id": data.ids[index],
            "category": data.categories[index],
            "caption": data.captions_raw[index],
            "generated_path": str(generated_path),
            "target_path": str(target_path),
            "greedy_path": str(greedy_path),
            "generated": text,
            "target": data.targets_text[index],
            "greedy": greedy_text,
            "decode_mode": decode_mode,
            "confidence_threshold": confidence_threshold if decode_mode == "confidence" else None,
        }
        if data.style_tags:
            sample["style"] = data.style_tags[index]
        samples.append(sample)
    return samples


def _markdown_report(report: dict[str, Any], samples: list[dict[str, Any]]) -> str:
    lines = [
        "# ASCII-GPT baseline training report",
        "",
        f"- Command: `{report['command']}`",
        f"- Created: {report['created_at']}",
        f"- Model: {report['config']['preset']} preset, {report['parameter_count']:,} parameters",
        f"- Grid: {report['config']['grid_cols']}x{report['config']['grid_rows']} cells, "
        f"{report['config']['n_layers']} layers, d_model={report['config']['d_model']}",
        f"- Conditioning mode: `{report.get('mode', report['config'].get('conditioning', 'image_caption'))}`",
        f"- Decoder: `{report.get('decoder', report['config'].get('decoder', 'causal'))}`",
        f"- Local self-attention radius: {report['config'].get('local_attention_radius', 0)}",
        f"- Loss weights: structure={report.get('hyperparameters', {}).get('structure_loss_weight', 0.0)}, "
        f"blank class={report.get('hyperparameters', {}).get('blank_class_weight', 1.0)}, "
        f"blank penalty={report.get('hyperparameters', {}).get('blank_penalty_weight', 0.0)}, "
        f"ink amount={report.get('hyperparameters', {}).get('ink_amount_weight', 0.0)}, "
        f"contour={report.get('hyperparameters', {}).get('contour_loss_weight', 0.0)} "
        f"(blur kernel {report.get('hyperparameters', {}).get('contour_blur_kernel', 5)}), "
        f"continuity={report.get('hyperparameters', {}).get('continuity_weight', 0.0)}, "
        f"glyph class={report.get('hyperparameters', {}).get('glyph_class_weight', 0.0)}, "
        f"glyph cap={report.get('hyperparameters', {}).get('glyph_cap', 0)} "
        f"({report.get('hyperparameters', {}).get('allowed_glyphs', '')!r})",
        f"- Spatial latent blocks: {report['config'].get('spatial_latent_blocks', 0)}",
        f"- Balanced density sampling: {report.get('hyperparameters', {}).get('balanced_density_sampling', False)} "
        f"(epoch size {report.get('hyperparameters', {}).get('density_epoch_size')}, "
        f"weights {report.get('hyperparameters', {}).get('density_bucket_weights')}, "
        f"max row repeats {report.get('hyperparameters', {}).get('density_max_row_repeats')})",
        f"- Early stopping patience: {report.get('hyperparameters', {}).get('early_stopping_patience')}",
        f"- Dataset rows used: {report['records_used']} ({report['train_count']} train / {report['val_count']} val)",
        f"- Categories: {report['category_counts']}",
        f"- Excluded rows: {report['excluded']}",
        f"- Vocabulary: {report['vocab_size']} caption tokens",
        f"- Elapsed: {report['training']['elapsed_seconds']}s",
        f"- Checkpoint selection: {report.get('selection', {})}",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Sample decoding: {report.get('sampling', {'mode': 'greedy'})}",
        "",
        "## Loss curve",
        "",
        "| epoch | train_loss | train_char_acc | val_loss | val_char_acc | val_ink_acc | val_ink_gap | val_pad_acc | seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in report["training"]["history"]:
        lines.append(
            f"| {entry['epoch']} | {entry['train_loss']:.4f} | {entry['train_char_acc']:.3f} | "
            f"{entry['val_loss']} | {entry['val_char_acc']} | {entry['val_ink_acc']} | "
            f"{entry.get('val_ink_gap')} | {entry.get('val_pad_acc')} | {entry['seconds']} |"
        )
    density_report = report.get("density_sampling")
    if density_report:
        lines += [
            "",
            "## Ink-density buckets (train, before vs balanced epoch draws after)",
            "",
            f"- Mean target ink density: train {density_report.get('mean_density_train')}, "
            f"val {density_report.get('mean_density_val')}",
            f"- Balanced sampling: {density_report.get('balanced_sampling')}, "
            f"epoch size {density_report.get('epoch_size')}, "
            f"max row repeats {density_report.get('max_row_repeats')}",
            "",
            "| bucket | unique train rows | val rows | epoch draws | share |",
            "|---|---|---|---|---|",
        ]
        for label in density_report["bucket_labels"]:
            lines.append(
                f"| {label} | {density_report['train_counts'][label]} | "
                f"{density_report['val_counts'][label]} | "
                f"{density_report['effective_epoch_counts'][label]} | "
                f"{density_report['effective_epoch_share'][label]:.4f} |"
            )
    lines += ["", "## Samples", ""]
    for sample in samples:
        lines += [
            f"### {sample['id']} ({sample['category']})",
            f"Caption: {sample['caption']}",
            "",
            "Target:",
            "```text",
            sample["target"],
            "```",
            "",
            "Generated (" + (
                "per-cell argmax"
                if sample.get("decode_mode") == "argmax"
                else (
                    f"confidence hybrid, threshold {sample.get('confidence_threshold')}"
                    if sample.get("decode_mode") == "confidence"
                    else "top-k temperature sample"
                )
            ) + "):",
            "```text",
            sample["generated"],
            "```",
            "",
            "Greedy decoding (diagnostic):",
            "```text",
            sample.get("greedy", ""),
            "```",
            "",
            f"Files: `{sample['generated_path']}` / `{sample['target_path']}` / `{sample.get('greedy_path', '')}`",
            "",
        ]
    return "\n".join(lines)


def run_training(
    *,
    dataset: str | Path,
    repo_root: str | Path,
    out_path: str | Path,
    report_dir: str | Path,
    config: AsciiGPTConfig,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    val_fraction: float,
    sample_count: int,
    sample_temperature: float,
    sample_top_k: int,
    decode_mode: str = "sample",
    confidence_threshold: float = 0.6,
    lr_schedule: str = "constant",
    min_lr_ratio: float = 0.1,
    snapshot_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    limit: int | None,
    overwrite: bool,
    command: str,
    mode: str = "image_caption",
    categories: list[str] | None = None,
    split_file: str | Path | None = None,
    held_out_file: str | Path | None = None,
    drop_held_out: bool = False,
    structure_loss_weight: float = 0.0,
    blank_class_weight: float = 1.0,
    blank_penalty_weight: float = 0.0,
    ink_amount_weight: float = 0.0,
    contour_loss_weight: float = 0.0,
    contour_blur_kernel: int = 5,
    continuity_weight: float = 0.0,
    glyph_class_weight: float = 0.0,
    glyph_cap: int = 0,
    balanced_density_sampling: bool = False,
    density_epoch_size: int | None = None,
    density_bucket_weights: tuple[float, ...] = DENSITY_DEFAULT_BUCKET_WEIGHTS,
    density_max_row_repeats: int | None = None,
    early_stopping_patience: int | None = None,
    log: Any = print,
) -> dict[str, Any]:
    if mode not in ("image_caption", "text_style"):
        raise ValueError(f"unknown conditioning mode {mode!r}")
    if lr_schedule not in ("constant", "cosine", "plateau"):
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}; expected constant, cosine or plateau")
    if not 0.0 <= float(confidence_threshold) <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if float(ink_amount_weight) < 0.0 or float(contour_loss_weight) < 0.0:
        raise ValueError("ink_amount_weight and contour_loss_weight must be non-negative")
    if float(continuity_weight) < 0.0 or float(glyph_class_weight) < 0.0:
        raise ValueError("continuity_weight and glyph_class_weight must be non-negative")
    if int(glyph_cap) < 0:
        raise ValueError("glyph_cap must be non-negative")
    if int(contour_blur_kernel) < 1 or int(contour_blur_kernel) % 2 == 0:
        raise ValueError("contour_blur_kernel must be a positive odd integer")
    _normalize_density_weights(density_bucket_weights, list(DENSITY_BUCKET_LABELS))
    if density_epoch_size is not None and int(density_epoch_size) < 1:
        raise ValueError("density_epoch_size must be at least 1")
    if density_max_row_repeats is not None and int(density_max_row_repeats) < 1:
        raise ValueError("density_max_row_repeats must be at least 1")
    if early_stopping_patience is not None and int(early_stopping_patience) < 1:
        raise ValueError("early_stopping_patience must be at least 1")
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists; training never overwrites checkpoints (pass --overwrite)")
    resume_payload: dict[str, Any] | None = None
    resume_path: Path | None = None
    if resume_from:
        resume_path = Path(resume_from)
        if not resume_path.is_absolute():
            resume_path = Path(repo_root) / resume_path
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not isinstance(resume_payload, dict) or "model_state" not in resume_payload:
            raise ValueError(f"not an ASCII-GPT training snapshot: {resume_path}")
    held_out_path: Path | None = None
    held_out_dropped: list[str] = []
    if mode == "text_style":
        records, excluded = load_style_records(dataset, repo_root, categories=categories)
    else:
        records, excluded = load_accepted_records(dataset, repo_root)
        if held_out_file:
            held_out_path = Path(held_out_file)
            if not held_out_path.is_absolute():
                held_out_path = Path(repo_root) / held_out_path
            if not held_out_path.exists():
                raise FileNotFoundError(f"held-out file not found: {held_out_path}")
            held_ids = set(load_recorded_split(held_out_path))
            matched = [
                record
                for record in records
                if record.id in held_ids or record.source_key in held_ids
            ]
            if matched and not drop_held_out:
                names = ", ".join(sorted({record.source_key for record in matched})[:5])
                raise ValueError(
                    f"image_caption training rows include {len(matched)} held-out portrait rows ({names}); "
                    "remove them from the dataset or pass --drop-held-out to exclude them"
                )
            if matched:
                matched_ids = {record.id for record in matched}
                held_out_dropped = sorted(record.id for record in matched)
                records = [record for record in records if record.id not in matched_ids]
                excluded["held_out_dropped"] = len(held_out_dropped)
                excluded["held_out_dropped_ids"] = held_out_dropped
            else:
                excluded["held_out_dropped"] = 0
    if limit is not None:
        records = records[:limit]
    if len(records) < 2:
        need = "accepted rows with captions and ASCII art" if mode == "text_style" else "accepted rows with source images"
        raise RuntimeError(
            f"need at least 2 {need} to train, found {len(records)}; excluded={excluded}"
        )
    split_source = "deterministic_seed"
    split_path: Path | None = None
    if split_file:
        if mode != "text_style":
            raise ValueError("split_file is only supported for text_style mode")
        split_path = Path(split_file)
        if not split_path.is_absolute():
            split_path = Path(repo_root) / split_path
        split_ids = load_recorded_split(split_path)
        train_idx, val_idx = split_by_recorded_ids(records, split_ids)
        split_source = "recorded_split_file"
    else:
        train_idx, val_idx = split_sample_indices(records, val_fraction=val_fraction, seed=seed)
    style_vocab = build_style_vocab([record_style(record) for record in records])
    config.style_vocab_size = len(style_vocab)
    config.conditioning = mode
    data = encode_dataset(
        records,
        train_idx,
        cols=config.grid_cols,
        rows=config.grid_rows,
        caption_max_len=config.caption_max_len,
        mode=mode,
        style_vocab=style_vocab,
        use_pad_token=config.use_pad_token,
        image_preprocessing=config.image_preprocessing,
    )
    density_sampling = build_density_sampling_report(
        data.ink_density,
        train_idx,
        val_idx,
        balanced=balanced_density_sampling,
        epoch_size=density_epoch_size,
        weights=density_bucket_weights,
        max_row_repeats=density_max_row_repeats,
    )
    if int(glyph_cap) > 0:
        config.allowed_glyphs = build_allowed_glyphs(data.targets, int(glyph_cap), train_idx)
    config.vocab_size = len(data.vocab)
    model = AsciiGPT(config)
    log(
        f"training ASCII-GPT {config.preset} [{mode}]: {model.parameter_count():,} params, "
        f"{len(records)} {'text/style' if mode == 'text_style' else 'image+caption'} rows "
        f"({len(train_idx)} train / {len(val_idx)} val), "
        f"grid {config.grid_cols}x{config.grid_rows}, vocab {len(data.vocab)}, "
        f"styles {data.style_vocab}"
    )
    if density_sampling is not None:
        log(
            "ink-density buckets (train, before): "
            + ", ".join(
                f"{label}={density_sampling['train_counts'][label]}"
                for label in DENSITY_BUCKET_LABELS
            )
            + f"; mean_density={density_sampling['mean_density_train']}"
        )
        if balanced_density_sampling:
            log(
                f"balanced density sampling (after, {density_sampling['epoch_size']} draws/epoch, "
                f"max_row_repeats={density_sampling['max_row_repeats']}): "
                + ", ".join(
                    f"{label}={density_sampling['effective_epoch_counts'][label]}"
                    for label in DENSITY_BUCKET_LABELS
                )
            )
    snapshot_paths: list[str] = []
    snapshot_callback: Any = None
    snapshot_dir_path: Path | None = None
    if snapshot_dir:
        snapshot_dir_path = Path(snapshot_dir)
        if not snapshot_dir_path.is_absolute():
            snapshot_dir_path = Path(repo_root) / snapshot_dir_path
        ensure_dir(snapshot_dir_path)

        def _snapshot_callback(payload: dict[str, Any]) -> None:
            path = snapshot_dir_path / f"{out_path.stem}_epoch_{int(payload['epoch']):02d}.pt"
            if path.exists():
                raise FileExistsError(
                    f"{path} exists; snapshots never overwrite checkpoints"
                )
            snapshot_payload = {
                **payload,
                "config": config.to_dict(),
                "vocab": data.vocab,
                "style_vocab": data.style_vocab,
                "command": command,
                "created_at": now_iso(),
            }
            torch.save(snapshot_payload, path)
            snapshot_paths.append(str(path))

        snapshot_callback = _snapshot_callback
    start_epoch = 1
    initial_history: list[dict[str, Any]] | None = None
    initial_step_losses: list[dict[str, Any]] | None = None
    initial_step = 0
    optimizer_state: dict[str, Any] | None = None
    scheduler_state: dict[str, Any] | None = None
    best_epoch: int | None = None
    best_val_loss: float | None = None
    best_state: dict[str, torch.Tensor] | None = None
    resumed_from_str: str | None = None
    if resume_payload is not None:
        saved_config = resume_payload.get("config") or {}
        for field in (
            "grid_cols", "grid_rows", "d_model", "n_layers", "n_heads",
            "dim_feedforward", "caption_dim", "caption_max_len",
            "caption_encoder", "use_pad_token", "style_vocab_size",
            "decoder", "patch_size", "patch_dim", "patch_window",
            "local_attention_radius", "spatial_latent_blocks", "image_preprocessing",
            "allowed_glyphs",
        ):
            if field in saved_config:
                saved_value = saved_config[field]
            elif field == "allowed_glyphs":
                saved_value = ""
            elif field == "decoder":
                saved_value = "causal"  # old snapshots predate the decoder field
            elif field == "image_preprocessing":
                saved_value = "legacy"  # old snapshots used raw RGB
            elif field == "local_attention_radius":
                saved_value = 0  # old snapshots had no local cell self-attention
            elif field == "spatial_latent_blocks":
                saved_value = 0  # old snapshots had no spatial latent grid
            else:
                continue
            if getattr(config, field) != saved_value:
                raise ValueError(
                    f"resume checkpoint config mismatch for {field}: "
                    f"checkpoint={saved_value!r}, current={getattr(config, field)!r}"
                )
        if saved_config.get("conditioning", mode) != mode:
            raise ValueError(
                f"resume checkpoint conditioning mismatch: "
                f"checkpoint={saved_config.get('conditioning')!r}, current={mode!r}"
            )
        if resume_payload.get("vocab") != data.vocab:
            raise ValueError("resume checkpoint vocabulary does not match dataset/split")
        legacy_image_causal = (
            saved_config.get("decoder", "causal") == "causal"
            and saved_config.get("conditioning") == "image_caption"
        )
        # Old causal image snapshots had no style token and saved an empty map.
        if not legacy_image_causal and resume_payload.get("style_vocab", {}) != data.style_vocab:
            raise ValueError("resume checkpoint style vocabulary does not match dataset/split")
        model.load_state_dict(resume_payload["model_state"], strict=True)
        start_epoch = int(resume_payload.get("epoch", 0)) + 1
        if start_epoch > epochs:
            raise ValueError(
                f"resume checkpoint is already at epoch {start_epoch - 1}; "
                f"choose a larger --epochs than {epochs}"
            )
        initial_history = resume_payload.get("history")
        initial_step_losses = resume_payload.get("step_losses")
        initial_step = int(resume_payload.get("steps", 0))
        optimizer_state = resume_payload.get("optimizer_state")
        scheduler_state = resume_payload.get("scheduler_state")
        best_epoch = resume_payload.get("best_epoch")
        best_val_loss = resume_payload.get("best_val_loss")
        best_state = resume_payload.get("best_state")
        resumed_from_str = str(resume_path)
        log(
            f"resuming from {resume_path} at epoch {start_epoch - 1}/{epochs}; "
            f"best_epoch={best_epoch} best_val_loss={best_val_loss}"
        )
    training = train_epochs(
        model,
        data,
        train_idx,
        val_idx,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        lr_schedule=lr_schedule,
        min_lr_ratio=min_lr_ratio,
        start_epoch=start_epoch,
        initial_history=initial_history,
        initial_step_losses=initial_step_losses,
        initial_step=initial_step,
        optimizer_state=optimizer_state,
        scheduler_state=scheduler_state,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_state=best_state,
        snapshot_callback=snapshot_callback,
        structure_loss_weight=structure_loss_weight,
        blank_class_weight=blank_class_weight,
        blank_penalty_weight=blank_penalty_weight,
        ink_amount_weight=ink_amount_weight,
        contour_weight=contour_loss_weight,
        contour_blur_kernel=contour_blur_kernel,
        continuity_weight=continuity_weight,
        glyph_class_weight=glyph_class_weight,
        balanced_density_sampling=balanced_density_sampling,
        density_epoch_size=density_epoch_size,
        density_bucket_weights=density_bucket_weights,
        density_max_row_repeats=density_max_row_repeats,
        early_stopping_patience=early_stopping_patience,
        log=log,
    )
    selected_best_state = training.pop("best_state", None)
    if selected_best_state is not None:
        model.load_state_dict(selected_best_state, strict=True)
    log(
        f"selected epoch {training.get('best_epoch')} by {training.get('selected_metric')} "
        f"(val_loss={training.get('best_val_loss')})"
    )
    report_dir = Path(report_dir)
    ensure_dir(report_dir)
    sample_pool = val_idx or train_idx
    sample_indices = sample_pool[: max(0, sample_count)]
    samples = _write_sample_outputs(
        model,
        data,
        sample_indices,
        report_dir,
        config.grid_cols,
        config.grid_rows,
        temperature=sample_temperature,
        top_k=sample_top_k,
        seed=seed,
        decode_mode=decode_mode,
        confidence_threshold=confidence_threshold,
    )
    ensure_dir(out_path.parent)
    checkpoint = {
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "vocab": data.vocab,
        "style_vocab": data.style_vocab,
        "epochs": epochs,
        "epochs_run": training.get("epochs_run", len(training.get("history", []))),
        "stopped_early": bool(training.get("stopped_early", False)),
        "selected_epoch": training.get("best_epoch"),
        "selection_metric": training.get("selected_metric"),
        "best_epoch": training.get("best_epoch"),
        "best_val_loss": training.get("best_val_loss"),
        "lr_schedule": lr_schedule,
        "min_lr_ratio": min_lr_ratio,
        "resumed_from": resumed_from_str,
        "steps": training["steps"],
        "history": training["history"],
        "command": command,
        "created_at": now_iso(),
    }
    torch.save(checkpoint, out_path)
    category_counts: dict[str, int] = {}
    for record in records:
        category_counts[record.category] = category_counts.get(record.category, 0) + 1
    report = {
        "created_at": now_iso(),
        "command": command,
        "checkpoint": str(out_path),
        "report_dir": str(report_dir),
        "config": config.to_dict(),
        "parameter_count": model.parameter_count(),
        "hardware": _hardware_summary(),
        "dataset": str(dataset),
        "mode": mode,
        "decoder": config.decoder,
        "categories_filter": categories,
        "split_source": split_source,
        "split_file": str(split_path) if split_path is not None else None,
        "held_out_file": str(held_out_path) if held_out_path is not None else None,
        "held_out_dropped": len(held_out_dropped),
        "held_out_dropped_ids": held_out_dropped,
        "style_vocab": data.style_vocab,
        "style_counts": (
            {tag: data.style_tags.count(tag) for tag in sorted(set(data.style_tags))}
            if data.style_tags
            else {}
        ),
        "records_used": len(records),
        "train_count": len(train_idx),
        "val_count": len(val_idx),
        "train_ids": [data.ids[i] for i in train_idx],
        "val_ids": [data.ids[i] for i in val_idx],
        "category_counts": category_counts,
        "excluded": excluded,
        "vocab_size": len(data.vocab),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "val_fraction": val_fraction,
            "limit": limit,
            "lr_schedule": lr_schedule,
            "min_lr_ratio": min_lr_ratio,
            "confidence_threshold": confidence_threshold,
            "structure_loss_weight": float(structure_loss_weight),
            "blank_class_weight": float(blank_class_weight),
            "blank_penalty_weight": float(blank_penalty_weight),
            "ink_amount_weight": float(ink_amount_weight),
            "contour_loss_weight": float(contour_loss_weight),
            "contour_blur_kernel": int(contour_blur_kernel),
            "continuity_weight": float(continuity_weight),
            "glyph_class_weight": float(glyph_class_weight),
            "glyph_cap": int(glyph_cap),
            "allowed_glyphs": config.allowed_glyphs,
            "balanced_density_sampling": bool(balanced_density_sampling),
            "density_epoch_size": density_epoch_size,
            "density_bucket_weights": [float(weight) for weight in density_bucket_weights],
            "density_max_row_repeats": density_max_row_repeats,
            "early_stopping_patience": early_stopping_patience,
            "snapshot_dir": str(snapshot_dir_path) if snapshot_dir_path is not None else None,
            "resume_from": resumed_from_str,
        },
        "density_sampling": density_sampling,
        "selection": {
            "metric": training.get("selected_metric"),
            "best_epoch": training.get("best_epoch"),
            "best_val_loss": training.get("best_val_loss"),
            "epochs_completed": int(training.get("epochs_run", len(training.get("history", [])))),
            "stopped_early": bool(training.get("stopped_early", False)),
        },
        "snapshots": snapshot_paths,
        "training": training,
        "sampling": {
            "mode": decode_mode,
            "temperature": sample_temperature if decode_mode in ("sample", "confidence") else 0.0,
            "top_k": sample_top_k if decode_mode in ("sample", "confidence") else 0,
            "confidence_threshold": confidence_threshold if decode_mode == "confidence" else None,
            "seed": seed,
            "argmax_also_saved": True,
            "use_pad_token": config.use_pad_token,
            "padding_maps_to_space": True,
        },
        "samples": [
            {
                key: sample[key]
                for key in ("id", "category", "style", "caption", "generated_path", "target_path", "greedy_path")
                if key in sample
            }
            for sample in samples
        ],
    }
    write_json(report_dir / "report.json", report)
    (report_dir / "report.md").write_text(_markdown_report(report, samples), encoding="utf-8")
    log(f"saved checkpoint {out_path}")
    log(f"saved report {report_dir / 'report.md'}")
    return report


def run_smoke(
    *,
    out_path: str | Path,
    report_dir: str | Path,
    command: str,
    seed: int = 1337,
    log: Any = print,
) -> dict[str, Any]:
    """Tiny synthetic in-memory smoke training (no real dataset needed)."""
    torch.manual_seed(seed)
    config = config_for_preset(
        "tiny", grid_cols=16, grid_rows=8, d_model=32, n_layers=1, n_heads=2,
        dim_feedforward=64, caption_dim=16, caption_max_len=8,
    )
    vocab = {"<pad>": 0, "<unk>": 1, "cat": 2, "sits": 3, "on": 4, "mat": 5}
    config.vocab_size = len(vocab)
    n = 4
    images = torch.rand(n, 3, config.grid_rows, config.grid_cols) * 2 - 1
    captions = torch.tensor([encode_caption("cat sits on mat", vocab, config.caption_max_len)] * n)
    targets = torch.randint(0, N_CHARS, (n, config.n_cells))
    data = EncodedData(
        images=images,
        captions=captions,
        targets=targets,
        ids=[f"smoke_{i}" for i in range(n)],
        categories=["smoke"] * n,
        captions_raw=["cat sits on mat"] * n,
        targets_text=[
            grid_to_text(decode_grid(targets[i], config.grid_rows, config.grid_cols)) for i in range(n)
        ],
        source_keys=[f"smoke_{i}" for i in range(n)],
        vocab=vocab,
    )
    model = AsciiGPT(config)
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; training never overwrites checkpoints")
    train_idx, val_idx = split_sample_indices(
        [
            SampleRecord(f"smoke_{i}", "smoke", "cat sits on mat", "synthetic", f"smoke_{i}", "")
            for i in range(n)
        ],
        val_fraction=0.25,
        seed=seed,
    )
    training = train_epochs(
        model, data, train_idx, val_idx, epochs=2, batch_size=2, lr=1e-2, weight_decay=0.0, seed=seed, log=log
    )
    report_dir = Path(report_dir)
    ensure_dir(report_dir)
    samples = _write_sample_outputs(
        model,
        data,
        val_idx or train_idx,
        report_dir,
        config.grid_cols,
        config.grid_rows,
        temperature=0.9,
        top_k=20,
        seed=seed,
    )
    ensure_dir(out_path.parent)
    torch.save(
        {"model_state": model.state_dict(), "config": config.to_dict(), "vocab": vocab, "history": training["history"]},
        out_path,
    )
    report = {
        "created_at": now_iso(),
        "command": command,
        "synthetic": True,
        "checkpoint": str(out_path),
        "report_dir": str(report_dir),
        "config": config.to_dict(),
        "parameter_count": model.parameter_count(),
        "hardware": _hardware_summary(),
        "records_used": n,
        "train_count": len(train_idx),
        "val_count": len(val_idx),
        "category_counts": {"smoke": n},
        "excluded": {},
        "vocab_size": len(vocab),
        "hyperparameters": {"epochs": 2, "batch_size": 2, "lr": 1e-2, "weight_decay": 0.0, "seed": seed},
        "training": training,
        "sampling": {"mode": "top_k_temperature", "temperature": 0.9, "top_k": 20, "seed": seed},
        "samples": [
            {key: sample[key] for key in ("id", "category", "caption", "generated_path", "target_path", "greedy_path")}
            for sample in samples
        ],
    }
    write_json(report_dir / "report.json", report)
    (report_dir / "report.md").write_text(_markdown_report(report, samples), encoding="utf-8")
    log(f"smoke test ok; saved {out_path} and {report_dir / 'report.md'}")
    return report
