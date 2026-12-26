from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from asciigpt.asciigpt_model import (
    N_CHARS,
    AsciiGPT,
    config_for_preset,
    encode_caption,
)
from asciigpt.train_gpt import (
    STYLE_BY_CATEGORY,
    build_style_vocab,
    encode_dataset,
    load_style_records,
    run_training,
    style_for_category,
)


def small_config(**overrides):
    values = dict(
        grid_cols=10,
        grid_rows=4,
        d_model=24,
        n_layers=1,
        n_heads=2,
        dim_feedforward=48,
        caption_dim=12,
        caption_max_len=6,
        vocab_size=16,
    )
    values.update(overrides)
    return config_for_preset("tiny", **values)


def test_text_style_model_forward_backward_and_generate():
    torch.manual_seed(0)
    config = small_config(conditioning="text_style", style_vocab_size=4)
    model = AsciiGPT(config)
    assert model.image_encoder is None
    assert model.style_embedding is not None
    captions = torch.randint(1, 16, (2, config.caption_max_len))
    styles = torch.tensor([0, 3], dtype=torch.long)
    targets = torch.randint(0, N_CHARS, (2, config.n_cells))
    logits = model(None, captions, targets, style_ids=styles)
    assert logits.shape == (2, config.n_cells, N_CHARS)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, N_CHARS), targets.reshape(-1))
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError, match="style_ids"):
        model(None, captions, targets)
    generated = model.generate(None, captions, style_ids=styles)
    assert generated.shape == (2, config.n_cells)
    assert int(generated.min()) >= 0 and int(generated.max()) < N_CHARS
    sampled = model.generate(
        None,
        captions,
        style_ids=styles,
        temperature=0.9,
        top_k=5,
        generator=torch.Generator().manual_seed(0),
    )
    assert sampled.shape == (2, config.n_cells)
    assert int(sampled.min()) >= 0 and int(sampled.max()) < N_CHARS


def test_image_mode_still_requires_images_and_uses_style_tag():
    torch.manual_seed(0)
    config = small_config(conditioning="image_caption")
    model = AsciiGPT(config)
    # Default decoder is the per-cell masked decoder with patch cross-attention.
    assert config.decoder == "masked_cell"
    assert model.image_encoder is None
    assert model.patch_encoder is not None
    assert model.style_embedding is not None
    assert "style_embedding.weight" in model.state_dict()
    captions = torch.randint(1, 16, (2, config.caption_max_len))
    targets = torch.randint(0, N_CHARS, (2, config.n_cells))
    with pytest.raises(ValueError, match="images"):
        model(None, captions, targets)
    images = torch.rand(2, 3, config.grid_rows, config.grid_cols) * 2 - 1
    logits = model(images, captions, targets, style_ids=torch.tensor([0, 1]))
    assert logits.shape == (2, config.n_cells, N_CHARS)
    generated = model.generate(images, captions, temperature=0.0)
    assert generated.shape == (2, config.n_cells)
    styled = model.generate(
        images, captions, style_ids=torch.tensor([0, 1]), decode_mode="argmax"
    )
    assert styled.shape == (2, config.n_cells)


def test_unknown_conditioning_mode_is_rejected():
    with pytest.raises(ValueError, match="conditioning"):
        AsciiGPT(small_config(conditioning="something_else"))


def test_style_loader_reads_rows_without_source_images(tmp_path):
    rows = [
        {"id": "line_1", "category": "line_art", "caption": "a cat", "ascii_output": "/\\\n\\/",
         "provenance": {"source_item_id": "src_1"}},
        {"id": "face_1", "category": "face", "caption": "a portrait", "ascii_output": "@@@\n@@@"},
        {"id": "obj_1", "category": "general_object", "caption": "a cup", "ascii_output": "|_|",
         "style": "custom_object"},
        {"id": "empty_cap", "category": "line_art", "caption": "  ", "ascii_output": "xx"},
        {"id": "empty_art", "category": "line_art", "caption": "words", "ascii_output": "  \n"},
        {"id": "scene_1", "category": "detailed_shading", "caption": "a landscape", "ascii_output": "..."},
    ]
    path = tmp_path / "accepted.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    records, excluded = load_style_records(path, tmp_path, categories=["line_art"])
    assert [r.id for r in records] == ["line_1"]
    assert records[0].style == "line_art"
    assert records[0].source_key == "src_1"
    assert excluded["category_filtered"] == 3
    assert excluded["empty_caption"] == 1
    assert excluded["empty_ascii"] == 1

    all_records, _ = load_style_records(path, tmp_path)
    by_id = {r.id: r for r in all_records}
    assert by_id["face_1"].style == "portrait"
    assert by_id["obj_1"].style == "custom_object"
    assert by_id["scene_1"].style == "shading"
    assert style_for_category("line_art") == "line_art"
    assert STYLE_BY_CATEGORY["general_object"] == "object"
    assert build_style_vocab(["portrait", "line_art", "portrait"]) == {"line_art": 0, "portrait": 1}


def test_text_style_encode_dataset_has_no_images_and_uses_style_ids(tmp_path):
    path = tmp_path / "tiny.jsonl"
    rows = [
        {"id": f"l{i}", "category": "line_art", "caption": f"line drawing {i}",
         "ascii_output": "/\\\n\\/" if i % 2 else "[]\n/\\"}
        for i in range(4)
    ] + [
        {"id": "p0", "category": "face", "caption": "a portrait", "ascii_output": "()\n||"}
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    records, _ = load_style_records(path, tmp_path)
    style_vocab = build_style_vocab([r.style for r in records])
    data = encode_dataset(
        records, [0, 1, 2], cols=10, rows=4, caption_max_len=6, mode="text_style", style_vocab=style_vocab
    )
    assert data.images is None
    assert data.styles is not None and data.styles.tolist()[:3] == [0, 0, 0]
    assert data.style_vocab == style_vocab
    assert data.style_tags[:3] == ["line_art", "line_art", "line_art"]
    with pytest.raises(ValueError, match="missing from style_vocab"):
        encode_dataset(
            records,
            [0, 1],
            cols=10,
            rows=4,
            caption_max_len=6,
            mode="text_style",
            style_vocab=build_style_vocab([r.style for r in records[:3]]),
        )


def test_run_training_text_style_smoke(tmp_path):
    rows = [
        {
            "id": f"line_{i}",
            "category": "line_art",
            "caption": f"a small line drawing number {i}",
            "ascii_output": "/\\\n\\/\n[]" if i % 2 else "( )\n/|\\",
            "provenance": {"source_item_id": f"src_{i}"},
        }
        for i in range(6)
    ]
    dataset = tmp_path / "accepted.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config = small_config(conditioning="text_style")
    out = tmp_path / "text.pt"
    report_dir = tmp_path / "report"
    report = run_training(
        dataset=dataset,
        repo_root=tmp_path,
        out_path=out,
        report_dir=report_dir,
        config=config,
        epochs=1,
        batch_size=2,
        lr=0.01,
        weight_decay=0.0,
        seed=7,
        val_fraction=0.34,
        sample_count=2,
        sample_temperature=0.9,
        sample_top_k=5,
        limit=None,
        overwrite=False,
        command="pytest text_style smoke",
        mode="text_style",
        categories=["line_art"],
        log=lambda *_: None,
    )
    assert report["mode"] == "text_style"
    assert report["config"]["conditioning"] == "text_style"
    assert report["records_used"] == 6
    assert report["style_vocab"] == {"line_art": 0}
    saved = torch.load(out, map_location="cpu", weights_only=False)
    assert "style_embedding.weight" in saved["model_state"]
    assert not any(key.startswith("image_encoder.") for key in saved["model_state"])
    assert saved["style_vocab"] == {"line_art": 0}
    assert report["samples"] and all(sample["style"] == "line_art" for sample in report["samples"])
    for sample in report["samples"]:
        for key in ("generated_path", "target_path", "greedy_path"):
            assert Path(sample[key]).exists()
