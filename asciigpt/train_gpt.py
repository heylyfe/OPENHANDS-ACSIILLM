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


def record_style(record: SampleRecord) -> str:
    return record.style or style_for_category(record.category)


def build_style_vocab(styles: list[str]) -> dict[str, int]:
    """Deterministic style-tag -> id mapping built from training rows only."""
    ordered = sorted({str(style) for style in styles if str(style)})
    if not ordered:
        ordered = ["line_art"]
    return {style: index for index, style in enumerate(ordered)}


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
            records.append(
                SampleRecord(
                    id=str(row["id"]),
                    category=str(row.get("category") or "unknown"),
                    caption=str(row.get("caption") or ""),
                    source_image=str(image_path),
                    source_key=source_key,
                    ascii_output=str(row.get("ascii_output") or ""),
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


def _prepare_image(path: str, cols: int, rows: int) -> torch.Tensor:
    rgb = load_image_rgb(path)
    image = Image.fromarray(rgb).convert("RGB").resize((cols, rows), Image.Resampling.BILINEAR)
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
) -> EncodedData:
    if mode not in ("image_caption", "text_style"):
        raise ValueError(f"unknown conditioning mode {mode!r}")
    vocab = build_caption_vocab([records[i].caption for i in train_idx] or [r.caption for r in records])
    images: torch.Tensor | None = None
    styles: torch.Tensor | None = None
    style_tags: list[str] = []
    style_map: dict[str, int] = {}
    if mode == "text_style":
        style_tags = [record_style(record) for record in records]
        style_map = dict(style_vocab) if style_vocab is not None else build_style_vocab(style_tags)
        missing = sorted({tag for tag in style_tags if tag not in style_map})
        if missing:
            raise ValueError(f"style tags missing from style_vocab: {missing[:5]}")
        styles = torch.tensor([style_map[tag] for tag in style_tags], dtype=torch.long)
    else:
        images = torch.stack([_prepare_image(record.source_image, cols, rows) for record in records])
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
    )


def batch_logits(model: AsciiGPT, data: EncodedData, batch: torch.Tensor) -> torch.Tensor:
    """Run one batch through the conditioning mode the model was built for."""
    if model.config.conditioning == "text_style":
        if data.styles is None:
            raise RuntimeError("text_style model needs data.styles")
        return model(None, data.captions[batch], data.targets[batch], style_ids=data.styles[batch])
    return model(data.images[batch], data.captions[batch], data.targets[batch])


def _loss_and_accuracy(
    logits: torch.Tensor, targets: torch.Tensor, pad_id: int | None = None
) -> tuple[torch.Tensor, float, float]:
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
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
    log: Any = print,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict[str, Any]] = []
    step_losses: list[dict[str, float]] = []
    global_step = 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        order = torch.randperm(len(train_idx), generator=generator).tolist()
        train_losses: list[float] = []
        train_accs: list[float] = []
        for start_i in range(0, len(order), batch_size):
            batch_indices = [train_idx[position] for position in order[start_i : start_i + batch_size]]
            batch = torch.tensor(batch_indices, dtype=torch.long)
            targets = data.targets[batch]
            logits = batch_logits(model, data, batch)
            loss, char_acc, _ = _loss_and_accuracy(logits, targets, pad_id=model.pad_id)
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
        val_pad_values: list[float] = []
        if val_idx:
            losses: list[float] = []
            accs: list[float] = []
            ink_accs: list[float] = []
            with torch.no_grad():
                for start_i in range(0, len(val_idx), batch_size):
                    batch = torch.tensor(val_idx[start_i : start_i + batch_size], dtype=torch.long)
                    logits = batch_logits(model, data, batch)
                    loss, char_acc, ink_acc = _loss_and_accuracy(
                        logits, data.targets[batch], pad_id=model.pad_id
                    )
                    losses.append(float(loss.item()))
                    accs.append(char_acc)
                    ink_accs.append(ink_acc)
                    pad_acc = _pad_accuracy(logits, data.targets[batch], model.pad_id)
                    if pad_acc is not None:
                        val_pad_values.append(pad_acc)
            val_loss = float(np.mean(losses))
            val_acc = float(np.mean(accs))
            val_ink_acc = float(np.mean(ink_accs))
        entry = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(train_losses)) if train_losses else 0.0, 6),
            "train_char_acc": round(float(np.mean(train_accs)) if train_accs else 0.0, 4),
            "val_loss": None if math.isnan(val_loss) else round(val_loss, 6),
            "val_char_acc": None if math.isnan(val_acc) else round(val_acc, 4),
            "val_ink_acc": None if math.isnan(val_ink_acc) else round(val_ink_acc, 4),
            "val_pad_acc": (
                round(float(np.mean(val_pad_values)), 4)
                if val_pad_values
                else None
            ),
            "steps": len(train_losses),
            "seconds": round(time.time() - epoch_start, 2),
        }
        history.append(entry)
        log(
            f"epoch {epoch:02d}/{epochs} train_loss={entry['train_loss']:.4f} "
            f"val_loss={entry['val_loss']} val_acc={entry['val_char_acc']} "
            f"val_ink_acc={entry['val_ink_acc']} val_pad_acc={entry['val_pad_acc']} "
            f"({entry['seconds']}s)"
        )
    return {
        "history": history,
        "step_losses": step_losses,
        "steps": global_step,
        "elapsed_seconds": round(time.time() - start, 2),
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
) -> list[dict[str, Any]]:
    if not sample_indices:
        return []
    batch = torch.tensor(sample_indices, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    if model.config.conditioning == "text_style":
        if data.styles is None:
            raise RuntimeError("text_style model needs data.styles")
        generated = model.generate(
            None,
            data.captions[batch],
            style_ids=data.styles[batch],
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            decode_mode=decode_mode,
        )
        greedy = model.generate(
            None, data.captions[batch], style_ids=data.styles[batch], decode_mode="argmax"
        )
    else:
        generated = model.generate(
            data.images[batch],
            data.captions[batch],
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            decode_mode=decode_mode,
        )
        greedy = model.generate(data.images[batch], data.captions[batch], decode_mode="argmax")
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
        f"- Dataset rows used: {report['records_used']} ({report['train_count']} train / {report['val_count']} val)",
        f"- Categories: {report['category_counts']}",
        f"- Excluded rows: {report['excluded']}",
        f"- Vocabulary: {report['vocab_size']} caption tokens",
        f"- Elapsed: {report['training']['elapsed_seconds']}s",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Sample decoding: {report.get('sampling', {'mode': 'greedy'})}",
        "",
        "## Loss curve",
        "",
        "| epoch | train_loss | train_char_acc | val_loss | val_char_acc | val_ink_acc | val_pad_acc | seconds |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for entry in report["training"]["history"]:
        lines.append(
            f"| {entry['epoch']} | {entry['train_loss']:.4f} | {entry['train_char_acc']:.3f} | "
            f"{entry['val_loss']} | {entry['val_char_acc']} | {entry['val_ink_acc']} | "
            f"{entry.get('val_pad_acc')} | {entry['seconds']} |"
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
            "Generated (" + ("per-cell argmax" if sample.get("decode_mode") == "argmax" else "top-k temperature sample") + "):",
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
    limit: int | None,
    overwrite: bool,
    command: str,
    mode: str = "image_caption",
    categories: list[str] | None = None,
    split_file: str | Path | None = None,
    held_out_file: str | Path | None = None,
    drop_held_out: bool = False,
    log: Any = print,
) -> dict[str, Any]:
    if mode not in ("image_caption", "text_style"):
        raise ValueError(f"unknown conditioning mode {mode!r}")
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists; training never overwrites checkpoints (pass --overwrite)")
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
    style_vocab: dict[str, int] = {}
    if mode == "text_style":
        style_vocab = build_style_vocab(
            [record_style(records[i]) for i in train_idx] or [record_style(record) for record in records]
        )
        config.style_vocab_size = len(style_vocab)
    config.conditioning = mode
    data = encode_dataset(
        records,
        train_idx,
        cols=config.grid_cols,
        rows=config.grid_rows,
        caption_max_len=config.caption_max_len,
        mode=mode,
        style_vocab=style_vocab if mode == "text_style" else None,
        use_pad_token=config.use_pad_token,
    )
    config.vocab_size = len(data.vocab)
    model = AsciiGPT(config)
    log(
        f"training ASCII-GPT {config.preset} [{mode}]: {model.parameter_count():,} params, "
        f"{len(records)} {'text/style' if mode == 'text_style' else 'image+caption'} rows "
        f"({len(train_idx)} train / {len(val_idx)} val), "
        f"grid {config.grid_cols}x{config.grid_rows}, vocab {len(data.vocab)}"
        + (f", styles {data.style_vocab}" if mode == "text_style" else "")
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
        log=log,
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
    )
    ensure_dir(out_path.parent)
    checkpoint = {
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "vocab": data.vocab,
        "style_vocab": data.style_vocab if mode == "text_style" else {},
        "epochs": epochs,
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
        "categories_filter": categories,
        "split_source": split_source,
        "split_file": str(split_path) if split_path is not None else None,
        "held_out_file": str(held_out_path) if held_out_path is not None else None,
        "held_out_dropped": len(held_out_dropped),
        "held_out_dropped_ids": held_out_dropped,
        "style_vocab": data.style_vocab if mode == "text_style" else {},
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
        },
        "training": training,
        "sampling": {
            "mode": decode_mode,
            "temperature": sample_temperature if decode_mode != "argmax" else 0.0,
            "top_k": sample_top_k if decode_mode != "argmax" else 0,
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
