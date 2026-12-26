"""Portrait fine-tuning for AsciiNet.

The released checkpoint is used as the starting point and is never modified:
the fine-tune is written to a new file. Targets come from a deterministic
portrait teacher (the upstream pipeline renderer on a face-aware crop, with the
background faded outside the head-and-shoulders region), so fine-tuning is a
distillation of a curated portrait render profile rather than new labels from
human annotators.

Checkpoints are written in the upstream format, so ``asciiart.neural`` loads
them without changes:

    {"model": state_dict, "chars": charset, "step": steps, "meta": {...}}
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import cv2

from ..imaging import crop_with_mode, load_image_rgb
from ..portrait import face_box_in_crop, fade_background, subject_mask
from ..sources import SourceItem
from ..utils import config_hash, ensure_dir, get_logger, now_iso, set_seed, sha256_file, write_json

log = get_logger("asciinet.finetune")


def _upstream(repo_root: Path):
    repo = repo_root / "vendor/text-to-ascii-ai"
    if not (repo / "asciiart" / "neural.py").exists():
        raise RuntimeError(
            "upstream AsciiNet code missing; run scripts/setup_asciinet.sh"
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from . import ensure_glyph_font

    ensure_glyph_font(repo_root)
    import asciiart.core as core
    import asciiart.model as model_mod
    import asciiart.neural as neural
    import asciiart.pipeline as pipeline

    return core, model_mod, neural, pipeline


def edge_cell_weights(
    ids: np.ndarray, charset: str, *, boost: float = 2.0, quantile: float = 0.75
) -> np.ndarray:
    """Per-cell loss weights that emphasise contour cells of the teacher grid.

    Edge F1 compares Sobel edges of the rendered ASCII density grid with the
    source image edges, so the cells on density contours carry the structural
    signal. We up-weight them (and normalise to mean 1) instead of training on
    a flat cross-entropy that is dominated by smooth fill cells.
    """
    from ..ascii_art import char_density

    levels = np.array([char_density(ch) for ch in charset], dtype=np.float32)
    density = levels[ids]
    weights = np.ones_like(density, dtype=np.float32)
    for i in range(density.shape[0]):
        grid = density[i]
        dx = cv2.Sobel(grid, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(grid, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(dx, dy)
        if float(mag.max()) <= 1e-6:
            continue
        threshold = max(float(np.quantile(mag, quantile)), 1e-6)
        weights[i][(mag > 1e-6) & (mag >= threshold)] = boost
    return weights / max(float(weights.mean()), 1e-6)


def edge_brightness_loss(pred: "torch.Tensor", target: "torch.Tensor") -> "torch.Tensor":
    """Normalised gradient mismatch between predicted and target brightness grids.

    Edge F1 is computed from Sobel-like gradients of the rendered density grid,
    so a differentiable gradient term gives the fine-tune a direct structural
    signal instead of relying on glyph class frequencies alone.
    """
    import torch.nn.functional as F

    dx_p = pred[:, :, 1:] - pred[:, :, :-1]
    dx_t = target[:, :, 1:] - target[:, :, :-1]
    dy_p = pred[:, 1:, :] - pred[:, :-1, :]
    dy_t = target[:, 1:, :] - target[:, :-1, :]
    scale = ((dx_t.pow(2).mean() + dy_t.pow(2).mean()) / 2).sqrt().clamp_min(1e-6)
    return (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)) / (2 * scale)


def teacher_pipeline_options(options: dict[str, Any]) -> dict[str, Any]:
    """Map teacher metadata to upstream pipeline Options fields.

    Kept in one place so every option that changes the teacher targets is both
    passed to the renderer and recorded in the cache fingerprint.
    """
    return {
        "background": options.get("background", "light"),
        "invert": options.get("invert", "auto"),
        "focus": "off",
        "keep_background": float(options.get("keep_background", 0.0)),
        "local_contrast": float(options.get("local_contrast", 0.6)),
        "edge_sensitivity": float(options.get("edge_sensitivity", 0.88)),
        "edge_sigma": float(options.get("edge_sigma", 1.5)),
        "min_edge_px": int(options.get("min_edge_px", 5)),
        "min_stroke_match": float(options.get("min_stroke_match", 0.45)),
        "fill": options.get("fill", "match"),
        "tone_weight": float(options.get("tone_weight", 0.5)),
        "strokes": bool(options.get("strokes", True)),
        "coarse_sigma": float(options.get("coarse_sigma", 0.0)),
        "fill_sigma": float(options.get("fill_sigma", 1.0)),
    }


def portrait_teacher_text(
    pil: Image.Image,
    *,
    cols: int,
    options: dict[str, Any],
    mask_info: tuple[int, int, list[int] | None] | None = None,
    pipeline_module=None,
) -> str:
    """Deterministic portrait render: pipeline conversion + background fade."""
    from asciiart.pipeline import Converter, Options  # noqa: F401  (imported for callers)

    converter = Converter(device="cpu", matte=False, selector=False)
    opt = Options(cols=int(cols), **teacher_pipeline_options(options))
    text = converter.text(pil, opt)
    if mask_info and options.get("fade_background", True):
        crop_hw, _, face_box = mask_info
        rows = len(text.split("\n"))
        width = max(len(line) for line in text.split("\n"))
        mask = subject_mask(rows, width, crop_hw, face_box)
        text = fade_background(text, mask)
    return text


def pool_text(text: str, rows: int, cols: int, charset: str) -> str:
    """Pool a high-resolution glyph grid down to (rows, cols).

    Each output cell takes the mean ink density of the cells it covers and is
    mapped back to the closest glyph in ``charset``. Rendering at twice the
    target width and pooling keeps the fine detail the model produces at high
    resolution, which direct low-resolution rendering loses.
    """
    from ..ascii_art import char_density, ink_grid

    grid, _ = ink_grid(text)
    ramp = sorted(charset, key=char_density)
    levels = np.array([char_density(ch) for ch in ramp], dtype=np.float32)
    pooled = cv2.resize(grid.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    out = []
    for row in pooled:
        out.append("".join(ramp[int(np.abs(levels - value).argmin())] for value in row))
    return "\n".join(out)


def cache_paths(
    cache_dir: str | Path, cols: int, split: str, fingerprint: str | None = None
) -> tuple[Path, Path]:
    """Cache files are per split and per corpus.

    The corpus is part of the name because a run reads its cache lazily: several
    steps in, ``train_data["ids"]`` is still decompressing from the file. Two
    runs over different portrait sets sharing one path let the later run rewrite
    the file under the earlier one, which surfaces much later as a BadZipFile.
    """
    cache_dir = Path(cache_dir)
    suffix = f"_{fingerprint[:12]}" if fingerprint else ""
    stem = f"portrait_cache_{split}_{cols}c{suffix}"
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def build_cache(
    items: list[SourceItem],
    config,
    *,
    cols: int,
    cache_dir: str | Path,
    teacher_options: dict[str, Any],
    split: str = "train",
    crop_mode: str = "face_aware",
    target_aspect: float = 0.8,
    force: bool = False,
) -> dict[str, Any]:
    repo_root = Path(config.repo_root)
    core, model_mod, neural, pipeline = _upstream(repo_root)
    cache_dir = ensure_dir(cache_dir)
    fingerprint = config_hash(
        {
            "ids": [item.id for item in items],
            "split": split,
            "cols": cols,
            "crop": crop_mode,
            "aspect": target_aspect,
            "teacher": teacher_options,
        }
    )
    cache_path, meta_path = cache_paths(cache_dir, cols, split, fingerprint)
    if cache_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") != fingerprint:
            log.info("portrait cache is stale (sources or settings changed); rebuilding")
            meta = {"fingerprint": None}
        if meta.get("fingerprint") == fingerprint:
            log.info("using cached portrait targets: %s (%d items)", cache_path, len(meta["items"]))
            return meta

    mode = str(teacher_options.get("mode", "pipeline"))
    source_cols = int(teacher_options.get("source_cols", cols * 2))
    x_list, ctx_list, ids_list, entries = [], [], [], []
    charset = pipeline.CHARSET
    char_to_id = {ch: i for i, ch in enumerate(charset)}
    for item in items:
        image = load_image_rgb(item.resolved_path(repo_root))
        crop, meta = crop_with_mode(image, mode=crop_mode, target_aspect=target_aspect)
        pil = Image.fromarray(crop)
        # Fix one canonical grid for every portrait so batches stack cleanly.
        rows = max(1, int(round(cols * (1.0 / target_aspect) * (core.CELL_W / core.CELL_H))))
        pil = pil.resize((cols * core.CELL_W, rows * core.CELL_H), Image.LANCZOS)
        text = portrait_teacher_text(
            pil,
            cols=source_cols if mode == "hi_res_pool" else cols,
            options=teacher_options,
            mask_info=(crop.shape[:2], None, face_box_in_crop(meta)),
        )
        if mode == "hi_res_pool":
            text = pool_text(text, rows, cols, pipeline.CHARSET)
        lines = text.split("\n")[:rows]
        lines += [""] * (rows - len(lines))
        ids = np.zeros((rows, cols), dtype=np.int16)
        for r, line in enumerate(lines):
            for c, ch in enumerate(line[:cols]):
                ids[r, c] = char_to_id.get(ch, 0)
        x = core.image_to_tensor(pil, cols=cols, rows=rows).numpy()
        hc, wc = model_mod.ctx_size(rows, cols)
        ctx = np.asarray(pil.resize((wc, hc), Image.LANCZOS), dtype=np.float32) / 255.0
        ctx = ctx.transpose(2, 0, 1)
        x_list.append((np.clip(x, 0, 1) * 255).astype(np.uint8))
        ctx_list.append((np.clip(ctx, 0, 1) * 255).astype(np.uint8))
        ids_list.append(ids)
        entries.append(
            {
                "id": item.id,
                "rows": int(rows),
                "cols": int(cols),
                "crop": meta,
                "face_box": meta.get("face_box"),
                "teacher_ink": round(float((ids > 0).mean()), 4),
            }
        )
        log.info("teacher target %s: %dx%d", item.id, cols, rows)

    shapes = {(arr.shape) for arr in ids_list}
    if len(shapes) != 1:
        raise RuntimeError(f"teacher grids differ in shape: {sorted(shapes)}; use a fixed target aspect")
    np.savez_compressed(
        cache_path,
        x=np.stack(x_list),
        ctx=np.stack(ctx_list),
        ids=np.stack(ids_list),
    )
    meta = {
        "fingerprint": fingerprint,
        "cols": cols,
        "rows": int(ids_list[0].shape[0]),
        "charset": charset,
        "teacher_options": teacher_options,
        "created_at": now_iso(),
        "items": entries,
        "cache_path": str(cache_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info("wrote %s (%d items, %dx%d)", cache_path, len(entries), meta["cols"], meta["rows"])
    return meta


def _freeze(model, mode: str) -> list[str]:
    prefixes = {
        "context": ("c_stem", "c_s0", "c_d1", "c_s1", "c_d2", "c_s2", "c_d3", "c_attn", "cond", "lat", "top", "f1", "f2", "matte_head"),
        "context+grid": (
            "c_stem", "c_s0", "c_d1", "c_s1", "c_d2", "c_s2", "c_d3", "c_attn", "cond", "lat", "top", "f1", "f2", "matte_head",
            "g_stem", "g_s0", "g_d1", "g_s1", "g_d2", "cell_pix",
        ),
        "none": (),
    }
    if mode not in prefixes:
        raise ValueError(f"unknown freeze mode {mode!r}")
    frozen = []
    for name, param in model.named_parameters():
        if any(name.startswith(p) for p in prefixes[mode]):
            param.requires_grad_(False)
            frozen.append(name)
    return frozen


def score_checkpoint(config, cache_meta: dict[str, Any], checkpoint: str | Path | None, batch_size: int = 4) -> dict[str, Any]:
    """Teacher-target loss and glyph agreement for one checkpoint.

    The fine-tune reports its own validation curve; this lets any checkpoint be
    scored against the same cached targets, which is how the released model and
    a fine-tune are compared on equal terms.
    """
    import torch
    import torch.nn.functional as F

    core, model_mod, neural, pipeline = _upstream(Path(config.repo_root))
    data = np.load(cache_meta["cache_path"])
    path = Path(checkpoint) if checkpoint else neural.find_checkpoint()
    state, chars, step = neural.load_checkpoint(path)
    model = model_mod.AsciiNet(len(chars))
    model.load_state_dict(state)
    model.eval()

    cond_value = model_mod.AsciiNet.cond_index("light", "auto", "auto")
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for start in range(0, len(data["ids"]), batch_size):
            idx = np.arange(start, min(start + batch_size, len(data["ids"])))
            x = torch.from_numpy(data["x"][idx].astype(np.float32) / 255.0)
            ctx = torch.from_numpy(data["ctx"][idx].astype(np.float32) / 255.0)
            ids = torch.from_numpy(data["ids"][idx].astype(np.int64))
            cond = torch.full((len(idx),), cond_value, dtype=torch.long)
            logits, _, _ = model(x, ctx, cond)
            total_loss += float(F.cross_entropy(logits, ids).detach()) * len(idx)
            correct += int((logits.argmax(1) == ids).sum())
            total += ids.numel()
    return {
        "checkpoint": str(path),
        "checkpoint_step": step,
        "teacher_loss": round(total_loss / max(1, len(data["ids"])), 5),
        "glyph_accuracy": round(correct / max(1, total), 5),
        "items": len(data["ids"]),
    }


def teacher_options_for(
    config,
    *,
    mode: str | None = None,
    source_cols: int | None = None,
    no_fade: bool = False,
    local_contrast: float | None = None,
    edge_sensitivity: float | None = None,
    edge_sigma: float | None = None,
    min_edge_px: int | None = None,
    min_stroke_match: float | None = None,
    tone_weight: float | None = None,
) -> dict[str, Any]:
    """Resolve teacher options from config plus CLI overrides.

    The overrides are part of the cache fingerprint, so each teacher variant
    gets its own target cache and stays reproducible from the saved metadata.
    """
    options = dict(config.section("asciinet_finetune").get("teacher", {}))
    if mode:
        options["mode"] = mode
    if source_cols:
        options["source_cols"] = int(source_cols)
    if no_fade:
        options["fade_background"] = False
    for key, value in (
        ("local_contrast", local_contrast),
        ("edge_sensitivity", edge_sensitivity),
        ("edge_sigma", edge_sigma),
        ("min_edge_px", min_edge_px),
        ("min_stroke_match", min_stroke_match),
        ("tone_weight", tone_weight),
    ):
        if value is not None:
            options[key] = value
    return options


def finetune(
    config,
    *,
    cols: int = 128,
    steps: int = 200,
    lr: float = 2e-4,
    batch_size: int = 2,
    freeze: str = "context",
    out_path: str | Path | None = None,
    overwrite: bool = False,
    max_items: int | None = None,
    val_fraction: float = 0.2,
    seed: int = 1337,
    eval_every: int = 25,
    notes: str = "",
    snapshot_every: int = 0,
    teacher_mode: str | None = None,
    teacher_source_cols: int | None = None,
    teacher_no_fade: bool = False,
    teacher_local_contrast: float | None = None,
    teacher_edge_sensitivity: float | None = None,
    teacher_edge_sigma: float | None = None,
    teacher_min_edge_px: int | None = None,
    teacher_min_stroke_match: float | None = None,
    teacher_tone_weight: float | None = None,
    loss_weighting: str = "none",
    edge_loss_weight: float = 0.0,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    repo_root = Path(config.repo_root)
    core, model_mod, neural, pipeline = _upstream(repo_root)
    set_seed(seed)

    out_path = Path(out_path) if out_path else config.path("paths.checkpoints") / "asciinet_face_finetuned.pt"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists; fine-tunes never overwrite checkpoints (pass --overwrite)")

    finetune_cfg = config.section("asciinet_finetune")
    teacher_options = teacher_options_for(
        config,
        mode=teacher_mode,
        source_cols=teacher_source_cols,
        no_fade=teacher_no_fade,
        local_contrast=teacher_local_contrast,
        edge_sensitivity=teacher_edge_sensitivity,
        edge_sigma=teacher_edge_sigma,
        min_edge_px=teacher_min_edge_px,
        min_stroke_match=teacher_min_stroke_match,
        tone_weight=teacher_tone_weight,
    )
    from ..sources import SourceManifest

    manifest = SourceManifest(config.path("paths.sources") / "manifest.jsonl", repo_root)
    items = [item for item in manifest.items("face") if item.resolved_path(repo_root).exists()]
    if max_items:
        items = items[:max_items]
    if len(items) < 4:
        raise RuntimeError(f"need at least 4 portraits to fine-tune, found {len(items)}")

    # Use the recorded held-out split when present; otherwise shuffle by seed.
    from ..held_out import split_portrait_items

    train_items, val_items, split_source = split_portrait_items(
        config, items, seed=seed, val_fraction=val_fraction
    )

    cache_dir = config.path("paths.staging") / "finetune_cache"
    train_meta = build_cache(
        train_items, config, cols=cols, cache_dir=cache_dir, teacher_options=teacher_options, split="train"
    )
    val_meta = build_cache(
        val_items, config, cols=cols, cache_dir=cache_dir, teacher_options=teacher_options, split="val"
    )
    train_data = np.load(train_meta["cache_path"])
    val_data = np.load(val_meta["cache_path"])
    leaked = {entry["id"] for entry in train_meta["items"]} & {entry["id"] for entry in val_meta["items"]}
    if leaked:
        raise RuntimeError(f"validation split overlaps training portraits: {sorted(leaked)[:5]}")

    charset = train_meta["charset"]
    n_chars = len(charset)

    state, released_chars, released_step = neural.load_checkpoint(
        neural.find_checkpoint() if not finetune_cfg.get("init_from") else finetune_cfg["init_from"]
    )
    if released_chars != charset:
        raise RuntimeError("charset mismatch between checkpoint and teacher")
    model = model_mod.AsciiNet(n_chars)
    model.load_state_dict(state)
    model.train()
    frozen = _freeze(model, freeze)
    trainable = [p for p in model.parameters() if p.requires_grad]
    log.info(
        "fine-tuning %d params (%d frozen) at %dx%d, batch %d, %d steps",
        sum(p.numel() for p in trainable), len(frozen), train_meta["cols"], train_meta["rows"], batch_size, steps,
    )

    class_weights = None
    cell_weights = None
    if loss_weighting in ("inverse_sqrt", "inverse_sqrt_edge"):
        # Plain cross-entropy over glyph ids is dominated by whichever glyph the
        # teacher uses most, so the network hedges with the marginal glyph and the
        # artwork blurs: tone goes up, edges go. Inverse-sqrt frequency keeps rare
        # edge glyphs (| / \ _) in play without letting spaces dominate the sum.
        counts = np.bincount(train_data["ids"].ravel(), minlength=n_chars).astype(np.float64)
        freq = np.maximum(counts, 1.0) / max(1.0, counts.sum())
        weights = np.clip(freq ** -0.5, 0.5, 12.0)
        weighted_mean = float((weights * freq).sum())
        class_weights = torch.tensor(weights / max(weighted_mean, 1e-6), dtype=torch.float32)
        log.info(
            "class-weighted loss: %d glyphs, weight range %.2f-%.2f, rarest glyph weight %.2f",
            int((counts > 0).sum()), float(class_weights.min()), float(class_weights.max()),
            float(class_weights[counts.argmin()]),
        )
    if loss_weighting == "inverse_sqrt_edge":
        cell_weights = torch.from_numpy(edge_cell_weights(train_data["ids"], charset))
        log.info("edge-cell weighted loss: mean weight 1.0, edge cells x2.0")
    elif loss_weighting not in ("none", "inverse_sqrt"):
        raise ValueError(f"unknown loss_weighting {loss_weighting!r}")
    density_vector = None
    if edge_loss_weight > 0:
        from ..ascii_art import char_density

        density_vector = torch.tensor([char_density(ch) for ch in charset], dtype=torch.float32)
        log.info("edge-brightness loss: weight %.2f", edge_loss_weight)

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))

    def make_batch(data, indices: np.ndarray, augment: bool):
        x = torch.from_numpy(data["x"][indices].astype(np.float32) / 255.0)
        ctx = torch.from_numpy(data["ctx"][indices].astype(np.float32) / 255.0)
        ids = torch.from_numpy(data["ids"][indices].astype(np.int64))
        cond = torch.full((len(indices),), model_mod.AsciiNet.cond_index("light", "auto", "auto"), dtype=torch.long)
        cell_w = None
        if cell_weights is not None:
            cell_w = cell_weights[indices]
        if augment:
            flip = torch.rand(len(indices)) < 0.5
            x[flip] = torch.flip(x[flip], dims=[3])
            ctx[flip] = torch.flip(ctx[flip], dims=[3])
            ids[flip] = torch.flip(ids[flip], dims=[2])
            if cell_w is not None:
                cell_w[flip] = torch.flip(cell_w[flip], dims=[2])
        return x, ctx, cond, ids, cell_w

    def loss_for(logits, ids, cell_w, x):
        loss = F.cross_entropy(logits, ids, weight=class_weights, reduction="none")
        if cell_w is not None:
            loss = (loss * cell_w).mean()
        else:
            loss = loss.mean()
        if density_vector is not None:
            density = torch.einsum(
                "bchw,c->bhw", torch.softmax(logits, dim=1), density_vector
            )
            bright_pred = 1.0 - density
            gray = x.mean(dim=1)
            target = F.adaptive_avg_pool2d(
                gray.unsqueeze(1), (ids.shape[1], ids.shape[2])
            ).squeeze(1)
            loss = loss + edge_loss_weight * edge_brightness_loss(bright_pred, target)
        return loss

    @torch.no_grad()
    def evaluate(data) -> dict[str, float]:
        model.eval()
        total_loss, correct, total = 0.0, 0, 0
        for start in range(0, len(data["ids"]), batch_size):
            idx = np.arange(start, min(start + batch_size, len(data["ids"])))
            x, ctx, cond, ids, cell_w = make_batch(data, idx, augment=False)
            logits, _, _ = model(x, ctx, cond)
            loss = loss_for(logits, ids, cell_w, x)
            total_loss += float(loss.detach()) * len(idx)
            correct += int((logits.argmax(1) == ids).sum())
            total += ids.numel()
        model.train()
        return {"val_loss": total_loss / max(1, len(data["ids"])), "val_glyph_accuracy": correct / max(1, total)}

    history: list[dict[str, Any]] = []
    best = {"val_loss": float("inf"), "step": 0, "state": None, "metrics": {}}
    started = time.time()
    for step in range(1, steps + 1):
        idx = np.random.default_rng(seed + step).integers(0, len(train_data["ids"]), size=min(batch_size, len(train_data["ids"])))
        x, ctx, cond, ids, cell_w = make_batch(train_data, idx, augment=True)
        logits, _, _ = model(x, ctx, cond)
        loss = loss_for(logits, ids, cell_w, x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if step % eval_every == 0 or step == steps:
            metrics = evaluate(val_data)
            entry = {"step": step, "train_loss": round(float(loss.detach()), 5), **{k: round(v, 5) for k, v in metrics.items()},
                     "seconds": round(time.time() - started, 1)}
            history.append(entry)
            log.info("step %d train_loss=%.4f val_loss=%.4f val_acc=%.3f (%.0fs)",
                     step, float(loss.detach()), metrics["val_loss"], metrics["val_glyph_accuracy"], time.time() - started)
            if snapshot_every and step % snapshot_every == 0:
                snapshot_dir = ensure_dir(out_path.parent / "snapshots" / out_path.stem)
                torch.save(
                    {"model": model.state_dict(), "chars": charset, "step": step, "meta": {"val_loss": metrics["val_loss"]}},
                    snapshot_dir / f"step{step:04d}.pt",
                )
            if metrics["val_loss"] < best["val_loss"]:
                best = {"val_loss": metrics["val_loss"], "step": step, "state": {k: v.clone() for k, v in model.state_dict().items()}, "metrics": metrics}

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    base_path = neural.find_checkpoint()
    meta = {
        "tag": "asciinet_face_finetuned",
        "created_at": now_iso(),
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": sha256_file(base_path),
        "base_step": released_step,
        "cols": cols,
        "rows": train_meta["rows"],
        "charset": charset,
        "teacher": teacher_options,
        "freeze": freeze,
        "train_items": [entry["id"] for entry in train_meta["items"]],
        "val_items": [entry["id"] for entry in val_meta["items"]],
        "split_source": split_source,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "loss_weighting": loss_weighting,
        "edge_loss_weight": edge_loss_weight,
        "seed": seed,
        "best": {"step": best["step"], **{k: round(v, 5) for k, v in best["metrics"].items()}},
        "history": history,
        "notes": notes,
        "seconds": round(time.time() - started, 1),
    }
    ensure_dir(out_path.parent)
    torch.save({"model": model.state_dict(), "chars": charset, "step": steps, "meta": meta}, out_path)
    reports_dir = config.path("paths.reports") / "training"
    ensure_dir(reports_dir)
    write_json(reports_dir / "asciinet_face_finetuned.json", {k: v for k, v in meta.items() if k != "history"} | {"history": history})
    log.info("saved fine-tuned checkpoint %s (best val_loss %.4f at step %d)", out_path, best["val_loss"], best["step"])
    return meta
