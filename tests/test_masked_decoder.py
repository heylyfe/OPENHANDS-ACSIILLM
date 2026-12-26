from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from asciigpt.asciigpt_model import (
    N_CHARS,
    AsciiGPT,
    AsciiGPTConfig,
    config_for_preset,
)
from asciigpt.train_gpt import run_training


def small_config(**overrides):
    values = dict(
        grid_cols=12,
        grid_rows=6,
        d_model=24,
        n_layers=2,
        n_heads=2,
        dim_feedforward=48,
        caption_dim=12,
        caption_max_len=6,
        vocab_size=16,
        patch_size=3,
    )
    values.update(overrides)
    return config_for_preset("tiny", **values)


def load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_masked_image_model_uses_local_patch_cross_attention():
    torch.manual_seed(0)
    config = small_config(conditioning="image_caption", patch_window=1)
    model = AsciiGPT(config)
    assert model.config.decoder == "masked_cell"
    assert model.image_encoder is None
    assert model.patch_encoder is not None
    assert model.patch_encoder.n_patches == 2 * 4
    assert not any(isinstance(module, nn.AdaptiveAvgPool2d) for module in model.modules())

    images = torch.rand(2, 3, 6, 12) * 2 - 1
    captions = torch.randint(1, 16, (2, 6))
    captions[1, 0] = 0
    targets_a = torch.randint(0, N_CHARS, (2, config.n_cells))
    targets_b = torch.randint(0, N_CHARS, (2, config.n_cells))
    logits_a = model(images, captions, targets_a)
    logits_b = model(images, captions, targets_b)
    assert logits_a.shape == (2, config.n_cells, N_CHARS)
    # Every cell is predicted in parallel: previous/target cells do not change logits.
    assert torch.allclose(logits_a, logits_b)
    loss = F.cross_entropy(logits_a.reshape(-1, N_CHARS), targets_a.reshape(-1))
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())

    memory, allowed = model._masked_memory_and_mask(images, captions, None)
    assert memory.shape == (2, 6 + model.patch_encoder.n_patches, config.d_model)
    assert allowed.shape == (2, config.n_cells, 6 + model.patch_encoder.n_patches)
    assert not bool(allowed[1, :, 0].any())  # padded caption token is masked out
    assert torch.equal(
        allowed[:, :, 6:],
        model.local_patch_mask.unsqueeze(0).expand(2, -1, -1),
    )
    styled_memory, styled_allowed = model._masked_memory_and_mask(
        images, captions, torch.tensor([0, 1])
    )
    assert styled_memory.shape == (2, 6 + 1 + model.patch_encoder.n_patches, config.d_model)
    assert styled_allowed.shape == styled_memory.shape[:1] + (config.n_cells, styled_memory.shape[1])
    assert bool(styled_allowed[:, :, 6].all())  # style token is visible to every cell
    assert torch.equal(
        styled_allowed[:, :, 7:],
        model.local_patch_mask.unsqueeze(0).expand(2, -1, -1),
    )
    styled_logits = model(images, captions, targets_a, style_ids=torch.tensor([0, 1]))
    plain_logits = model(images, captions, targets_a, style_ids=torch.tensor([1, 0]))
    assert not torch.allclose(styled_logits, plain_logits)

    mask = model.local_patch_mask
    assert mask.shape == (config.n_cells, model.patch_encoder.n_patches)
    assert mask[0].nonzero().flatten().tolist() == [0, 1, 4, 5]
    assert not bool(mask[0, 7])  # far patch (row 1, col 3) is outside cell (0, 0) window
    assert bool(mask.any(dim=1).all())  # every cell has at least its own patch

    model.eval()
    changed = images.clone()
    changed[:, :, 3:6, 9:12] += 0.5  # patch (row 1, col 3), index 7
    with torch.no_grad():
        base_logits = model(images, captions, targets_a)
        changed_logits = model(changed, captions, targets_a)
    # Cell (0, 0) cannot see the far patch; cell (5, 11) sits on it.
    assert torch.allclose(base_logits[:, 0], changed_logits[:, 0], atol=1e-6)
    assert not torch.allclose(base_logits[:, 71], changed_logits[:, 71], atol=1e-6)

    argmax = model.generate(images, captions, decode_mode="argmax")
    assert torch.equal(argmax, base_logits.argmax(dim=-1))
    sampled = model.generate(
        images,
        captions,
        temperature=0.9,
        top_k=5,
        generator=torch.Generator().manual_seed(1),
    )
    assert sampled.shape == (2, config.n_cells)
    assert int(sampled.min()) >= 0 and int(sampled.max()) < N_CHARS
    confidence = model.generate(images, captions, decode_mode="confidence")
    assert confidence.shape == (2, config.n_cells)


def test_masked_text_style_attends_to_caption_tokens_and_style():
    torch.manual_seed(0)
    config = small_config(conditioning="text_style", style_vocab_size=3)
    model = AsciiGPT(config)
    assert model.patch_encoder is None
    assert model.image_encoder is None
    assert model.style_embedding is not None
    captions = torch.randint(1, 16, (2, 6))
    captions[1, 0] = 0
    styles = torch.tensor([0, 2])
    targets = torch.randint(0, N_CHARS, (2, config.n_cells))
    with pytest.raises(ValueError, match="style_ids"):
        model(None, captions, targets)
    logits = model(None, captions, targets, style_ids=styles)
    assert logits.shape == (2, config.n_cells, N_CHARS)
    loss = F.cross_entropy(logits.reshape(-1, N_CHARS), targets.reshape(-1))
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())

    memory, allowed = model._masked_memory_and_mask(None, captions, styles)
    assert memory.shape == (2, 6 + 1, config.d_model)
    assert allowed.shape == (2, config.n_cells, 6 + 1)
    assert not bool(allowed[1, :, 0].any())
    assert bool(allowed[:, :, -1].all())

    generated = model.generate(None, captions, style_ids=styles, decode_mode="argmax")
    assert generated.shape == (2, config.n_cells)
    assert torch.equal(generated, logits.argmax(dim=-1))
    assert model.generate(None, captions, style_ids=styles).shape == (2, config.n_cells)


def test_legacy_config_without_decoder_loads_causal_checkpoint():
    torch.manual_seed(0)
    config = small_config(conditioning="image_caption", decoder="causal")
    causal = AsciiGPT(config)
    assert causal.image_encoder is not None
    assert causal.patch_encoder is None
    payload = config.to_dict()
    payload.pop("decoder")
    payload.pop("image_preprocessing")
    restored_config = AsciiGPTConfig.from_dict(payload)
    assert restored_config.decoder == "causal"
    assert restored_config.image_preprocessing == "legacy"
    restored = AsciiGPT(restored_config)
    restored.load_state_dict(causal.state_dict(), strict=True)
    assert restored.parameter_count() == causal.parameter_count()
    images = torch.rand(2, 3, 6, 12) * 2 - 1
    captions = torch.randint(1, 16, (2, 6))
    assert restored.generate(images, captions, decode_mode="argmax").shape == (
        2,
        config.n_cells,
    )
    with pytest.raises(ValueError, match="decoder"):
        AsciiGPT(small_config(decoder="bogus"))


def _write_image_rows(tmp_path: Path):
    for index in range(4):
        Image.new("RGB", (12, 6), (30 * index, 80, 120)).save(tmp_path / f"img_{index}.png")
    rows = [
        {
            "id": f"face_{i}",
            "category": "face",
            "caption": f"a simple portrait number {i}",
            "ascii_output": " /\\ \n/  \\\n|__|",
            "source_image": f"img_{i}.png",
            "provenance": {"source_item_id": f"src_{i}"},
        }
        for i in range(4)
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return dataset


def test_masked_training_smoke_for_both_modes(tmp_path):
    image_dataset = _write_image_rows(tmp_path)
    image_report = run_training(
        dataset=image_dataset,
        repo_root=tmp_path,
        out_path=tmp_path / "image_masked.pt",
        report_dir=tmp_path / "report_image",
        config=small_config(conditioning="image_caption"),
        epochs=1,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=7,
        val_fraction=0.34,
        sample_count=2,
        sample_temperature=0.9,
        sample_top_k=5,
        decode_mode="argmax",
        limit=None,
        overwrite=False,
        command="pytest masked image smoke",
        mode="image_caption",
        log=lambda *_: None,
    )
    assert image_report["decoder"] == "masked_cell"
    assert image_report["config"]["decoder"] == "masked_cell"
    image_state = torch.load(tmp_path / "image_masked.pt", map_location="cpu", weights_only=False)[
        "model_state"
    ]
    assert "patch_encoder.embed.weight" in image_state
    assert "decoder_blocks.0.q_proj.weight" in image_state
    assert not any(key.startswith("image_encoder.") for key in image_state)
    assert image_report["samples"]

    line_rows = [
        {
            "id": f"line_{i}",
            "category": "line_art",
            "caption": f"a small line drawing number {i}",
            "ascii_output": "/\\\n\\/\n[]" if i % 2 else "( )\n/|\\",
            "provenance": {"source_item_id": f"lsrc_{i}"},
        }
        for i in range(4)
    ]
    line_dataset = tmp_path / "line.jsonl"
    line_dataset.write_text(
        "\n".join(json.dumps(row) for row in line_rows) + "\n", encoding="utf-8"
    )
    line_report = run_training(
        dataset=line_dataset,
        repo_root=tmp_path,
        out_path=tmp_path / "text_masked.pt",
        report_dir=tmp_path / "report_text",
        config=small_config(conditioning="text_style"),
        epochs=1,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=7,
        val_fraction=0.34,
        sample_count=2,
        sample_temperature=0.9,
        sample_top_k=5,
        decode_mode="sample",
        limit=None,
        overwrite=False,
        command="pytest masked text smoke",
        mode="text_style",
        categories=["line_art"],
        log=lambda *_: None,
    )
    assert line_report["decoder"] == "masked_cell"
    text_state = torch.load(tmp_path / "text_masked.pt", map_location="cpu", weights_only=False)[
        "model_state"
    ]
    assert "style_embedding.weight" in text_state
    assert "decoder_blocks.0.kv_proj.weight" in text_state
    assert not any(key.startswith(("image_encoder.", "patch_encoder.")) for key in text_state)
    assert line_report["samples"]


def test_cli_exposes_decoder_and_patch_flags():
    module = load_script("train_asciigpt.py")
    parser = module.build_parser()
    defaults = parser.parse_args([])
    assert defaults.decoder == "masked_cell"
    assert defaults.patch_size is None
    assert defaults.patch_dim is None
    assert defaults.patch_window is None
    assert defaults.image_preprocessing == "matched"
    args = parser.parse_args(
        [
            "--decoder", "causal", "--patch-size", "4", "--patch-dim", "32",
            "--patch-window", "2", "--image-preprocessing", "legacy",
        ]
    )
    assert args.decoder == "causal"
    assert args.patch_size == 4
    assert args.patch_dim == 32
    assert args.patch_window == 2
    assert args.image_preprocessing == "legacy"


def test_matched_image_preprocessing_uses_stored_crop_and_grayscale(tmp_path):
    from asciigpt.asciigpt_eval import row_crop_box
    from asciigpt.train_gpt import _prepare_image, load_accepted_records

    image = Image.new("RGB", (12, 8), (0, 0, 0))
    pixels = image.load()
    for y in range(8):
        for x in range(12):
            pixels[x, y] = (255, 0, 0) if x >= 6 else (0, 0, 255)
    image.save(tmp_path / "split.png")
    raw = _prepare_image(str(tmp_path / "split.png"), 4, 2, preprocessing="legacy")
    assert not torch.allclose(raw[0], raw[2])
    matched = _prepare_image(
        str(tmp_path / "split.png"), 4, 2, crop_box=(6, 0, 6, 8), preprocessing="matched"
    )
    # Cropped to the red right half and converted to grayscale (R=G=B channels).
    assert torch.allclose(matched[0], matched[1]) and torch.allclose(matched[1], matched[2])
    assert torch.allclose(raw, _prepare_image(str(tmp_path / "split.png"), 4, 2))

    rows = [
        {
            "id": "row_a",
            "category": "face",
            "caption": "a face",
            "ascii_output": "@@\n@@",
            "source_image": "split.png",
            "provenance": {"source_item_id": "src_a", "crop": {"crop_box": [6, 0, 6, 8]}},
        }
    ]
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    records, _ = load_accepted_records(dataset, tmp_path)
    assert records[0].crop_box == (6, 0, 6, 8)
    assert row_crop_box({"crop": {"crop_box": [1, 2, 3, 4]}}) == (1, 2, 3, 4)
    assert row_crop_box({"crop_box": [5, 6, 7, 8]}) == (5, 6, 7, 8)
    assert row_crop_box({}) is None


def test_eval_script_lineart_task_rows_and_parser(tmp_path):
    module = load_script("evaluate_asciigpt_heldout.py")
    parser = module.build_parser()
    args = parser.parse_args(["--task", "lineart", "--decode-mode", "argmax"])
    assert args.task == "lineart"
    assert args.decode_mode == "argmax"
    assert args.out_dir is None
    assert parser.parse_args([]).task == "portrait"
    assert [name for name, _ in module.DEFAULT_LINEART_CHECKPOINTS] == ["lineart_causal"]

    dataset = tmp_path / "accepted.jsonl"
    rows = [
        {
            "id": "line_a",
            "category": "line_art",
            "caption": "a cat",
            "ascii_output": "/\\\n\\/",
            "style": "line_art",
        },
        {"id": "face_a", "category": "face", "caption": "a face", "ascii_output": "@@\n@@"},
        {"id": "line_b", "category": "line_art", "caption": "  ", "ascii_output": "xx"},
    ]
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    loaded = module.load_lineart_rows(dataset, ["line_a"])
    assert loaded == [
        {
            "id": "line_a",
            "category": "line_art",
            "caption": "a cat",
            "style": "line_art",
            "target_text": "/\\\n\\/",
        }
    ]
    with pytest.raises(KeyError, match="missing from dataset"):
        module.load_lineart_rows(dataset, ["line_a", "missing"])
    with pytest.raises(KeyError, match="missing from dataset"):
        module.load_lineart_rows(dataset, ["face_a"])
