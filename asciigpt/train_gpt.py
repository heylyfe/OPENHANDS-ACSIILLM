"""Training loop for the small image+caption -> ASCII baseline (ASCII-GPT)."""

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
    AsciiGPT,
    AsciiGPTConfig,
    build_caption_vocab,
    config_for_preset,
    decode_grid,
    encode_caption,
    encode_grid,
    grid_to_text,
    resample_ascii_to_grid,
)
from .imaging import load_image_rgb
from .utils import ensure_dir, now_iso, write_json


@dataclass
class SampleRecord:
    id: str
    category: str
    caption: str
    source_image: str
    source_key: str
    ascii_output: str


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
    excluded: dict[str, Any] = field(default_factory=dict)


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
) -> EncodedData:
    vocab = build_caption_vocab([records[i].caption for i in train_idx] or [r.caption for r in records])
    images = torch.stack([_prepare_image(record.source_image, cols, rows) for record in records])
    captions = torch.tensor(
        [encode_caption(record.caption, vocab, caption_max_len) for record in records], dtype=torch.long
    )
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
    )


def _loss_and_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    loss = F.cross_entropy(logits.reshape(-1, N_CHARS), targets.reshape(-1))
    predictions = logits.argmax(dim=-1)
    correct = (predictions == targets)
    char_acc = float(correct.float().mean().item())
    nonspace = targets != 0  # space is index 0 in CHARSET
    if bool(nonspace.any()):
        ink_acc = float(correct[nonspace].float().mean().item())
    else:
        ink_acc = 0.0
    return loss, char_acc, ink_acc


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
            images = data.images[batch]
            captions = data.captions[batch]
            targets = data.targets[batch]
            logits = model(images, captions, targets)
            loss, char_acc, _ = _loss_and_accuracy(logits, targets)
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
        if val_idx:
            losses: list[float] = []
            accs: list[float] = []
            ink_accs: list[float] = []
            with torch.no_grad():
                for start_i in range(0, len(val_idx), batch_size):
                    batch = torch.tensor(val_idx[start_i : start_i + batch_size], dtype=torch.long)
                    logits = model(data.images[batch], data.captions[batch], data.targets[batch])
                    loss, char_acc, ink_acc = _loss_and_accuracy(logits, data.targets[batch])
                    losses.append(float(loss.item()))
                    accs.append(char_acc)
                    ink_accs.append(ink_acc)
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
            "steps": len(train_losses),
            "seconds": round(time.time() - epoch_start, 2),
        }
        history.append(entry)
        log(
            f"epoch {epoch:02d}/{epochs} train_loss={entry['train_loss']:.4f} "
            f"val_loss={entry['val_loss']} val_acc={entry['val_char_acc']} "
            f"val_ink_acc={entry['val_ink_acc']} ({entry['seconds']}s)"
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
) -> list[dict[str, Any]]:
    if not sample_indices:
        return []
    batch = torch.tensor(sample_indices, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    generated = model.generate(
        data.images[batch], data.captions[batch], temperature=temperature, top_k=top_k, generator=generator
    )
    greedy = model.generate(data.images[batch], data.captions[batch], temperature=0.0)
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
        samples.append(
            {
                "id": data.ids[index],
                "category": data.categories[index],
                "caption": data.captions_raw[index],
                "generated_path": str(generated_path),
                "target_path": str(target_path),
                "greedy_path": str(greedy_path),
                "generated": text,
                "target": data.targets_text[index],
                "greedy": greedy_text,
            }
        )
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
        "| epoch | train_loss | train_char_acc | val_loss | val_char_acc | val_ink_acc | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in report["training"]["history"]:
        lines.append(
            f"| {entry['epoch']} | {entry['train_loss']:.4f} | {entry['train_char_acc']:.3f} | "
            f"{entry['val_loss']} | {entry['val_char_acc']} | {entry['val_ink_acc']} | {entry['seconds']} |"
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
            "Generated (top-k temperature sample):",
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
    limit: int | None,
    overwrite: bool,
    command: str,
    log: Any = print,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists; training never overwrites checkpoints (pass --overwrite)")
    records, excluded = load_accepted_records(dataset, repo_root)
    if limit is not None:
        records = records[:limit]
    if len(records) < 2:
        raise RuntimeError(
            f"need at least 2 accepted rows with source images to train, found {len(records)}; "
            f"excluded={excluded}"
        )
    train_idx, val_idx = split_sample_indices(records, val_fraction=val_fraction, seed=seed)
    data = encode_dataset(
        records,
        train_idx,
        cols=config.grid_cols,
        rows=config.grid_rows,
        caption_max_len=config.caption_max_len,
    )
    config.vocab_size = len(data.vocab)
    model = AsciiGPT(config)
    log(
        f"training ASCII-GPT {config.preset}: {model.parameter_count():,} params, "
        f"{len(records)} image+caption rows ({len(train_idx)} train / {len(val_idx)} val), "
        f"grid {config.grid_cols}x{config.grid_rows}, vocab {len(data.vocab)}"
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
    )
    ensure_dir(out_path.parent)
    checkpoint = {
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "vocab": data.vocab,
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
            "mode": "top_k_temperature",
            "temperature": sample_temperature,
            "top_k": sample_top_k,
            "seed": seed,
            "greedy_also_saved": True,
        },
        "samples": [
            {key: sample[key] for key in ("id", "category", "caption", "generated_path", "target_path", "greedy_path")}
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
